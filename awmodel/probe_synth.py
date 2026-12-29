"""Zero-boilerplate auto-probe synthesis and PR/diff verification for ``awmodel``.

Given ONLY a raw unified diff (or a local file, git diff range, or GitHub PR ID),
automatically:
  1. Parses touched files and modified Python symbols from the diff.
  2. Discovers the blast radius (optional ``awgraph callers`` + bounded local test scan).
  3. Synthesizes AST syntax + module import smoke probes and pytest/unittest commands.
  4. Executes ``FutureVerifier`` inside an isolated parallel-universe sandbox.
  5. Emits ``X-Aither-Verified-Receipt`` git trailers and a PR attestation Markdown block.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

from awmodel.unified import UnifiedWorldModel
from awmodel.verifier import FutureVerifier

logger = logging.getLogger("awmodel.probe_synth")

_IGNORED_SCAN_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        ".worktrees",
        "dist",
        "build",
        ".next",
        "target",
    }
)

_MAX_SCAN_DIRS = 2000
_MAX_SCAN_FILES = 10000
_MAX_AWGRAPH_SYMBOLS = 5
_AWGRAPH_TIMEOUT_S = 2.5

_DIFF_GIT_RE = re.compile(r"^diff --git\s+(?:\"a/|a/)(.+?)(?:\"\s+|\s+)(?:\"b/|b/)(.+?)\"?$")
_HUNK_HEADER_RE = re.compile(r"^@@\s+-\d+(?:,\d+)?\s+\+\d+(?:,\d+)?\s+@@\s*(.*)$")
_PY_SYMBOL_RE = re.compile(r"(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)\b")
_ADDED_PY_SYMBOL_RE = re.compile(r"^\+\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)\b")
_GITHUB_PR_URL_RE = re.compile(r"^https?://github\.com/[^/]+/[^/]+/pull/\d+(?:/.*)?$")


def _clean_diff_path(raw: str) -> str:
    token = raw.split("\t", 1)[0].strip()
    if len(token) >= 2 and token[0] == '"' and token[-1] == '"':
        token = token[1:-1]
    token = token.replace("\\", "/")
    if token in ("", "/dev/null"):
        return ""
    if token.startswith(("a/", "b/")):
        token = token[2:]
    while token.startswith("./"):
        token = token[2:]
    return token.strip()


def parse_diff_touched_files(diff_text: str) -> list[str]:
    """Extract clean relative file paths from ``+++ b/...`` / ``diff --git`` headers."""
    touched: list[str] = []
    seen: set[str] = set()
    pending_git_path = ""

    def _add(path_str: str) -> None:
        if path_str and path_str not in seen:
            seen.add(path_str)
            touched.append(path_str)

    for raw_line in (diff_text or "").splitlines():
        if raw_line.startswith("diff --git "):
            if pending_git_path:
                _add(pending_git_path)
                pending_git_path = ""
            m = _DIFF_GIT_RE.match(raw_line.strip())
            if m:
                pending_git_path = _clean_diff_path(m.group(2))
            continue

        if raw_line.startswith("+++ "):
            raw_target = raw_line[4:].split("\t", 1)[0].strip()
            if raw_target == "/dev/null":
                # Deleted file: ignore rather than treating as an active touched target.
                pending_git_path = ""
                continue
            cleaned = _clean_diff_path(raw_target)
            if cleaned:
                _add(cleaned)
            pending_git_path = ""
            continue

    if pending_git_path:
        _add(pending_git_path)

    return touched


def parse_diff_symbols(diff_text: str) -> list[str]:
    """Extract modified/added Python ``def``/``class`` names and hunk header symbols."""
    symbols: list[str] = []
    seen: set[str] = set()

    def _add(name: str) -> None:
        if name and name not in seen:
            seen.add(name)
            symbols.append(name)

    for raw_line in (diff_text or "").splitlines():
        if raw_line.startswith("@@ "):
            hm = _HUNK_HEADER_RE.match(raw_line)
            if hm:
                tail = hm.group(1).strip()
                if tail:
                    sm = _PY_SYMBOL_RE.search(tail)
                    if sm:
                        _add(sm.group(1))
            continue

        if raw_line.startswith("+") and not raw_line.startswith("+++"):
            am = _ADDED_PY_SYMBOL_RE.match(raw_line)
            if am:
                _add(am.group(1))

    return symbols


def _is_test_filename(name: str) -> bool:
    low = name.lower()
    if low.endswith(".py") and (low.startswith("test_") or low.endswith("_test.py")):
        return True
    if low.endswith("_test.go"):
        return True
    if low.endswith((".test.ts", ".spec.ts", ".test.tsx", ".spec.tsx")):
        return True
    return False


def _query_awgraph_callers(
    symbols: Sequence[str],
    cwd: str,
    *,
    timeout_s: float = _AWGRAPH_TIMEOUT_S,
) -> list[dict[str, Any]]:
    """Query ``awgraph callers`` for touched symbols (bounded, non-blocking, fail-soft)."""
    if not symbols:
        return []
    awgraph_bin = shutil.which("awgraph")
    if not awgraph_bin:
        return []

    root = str(Path(cwd).resolve())
    deadline = time.monotonic() + max(0.1, float(timeout_s))
    callers: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()

    for sym in list(symbols)[:_MAX_AWGRAPH_SYMBOLS]:
        remaining = deadline - time.monotonic()
        if remaining <= 0.05:
            break
        try:
            proc = subprocess.run(
                [awgraph_bin, "callers", "--path", root, "--json", sym],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=remaining,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            logger.debug("awgraph callers skipped for %s: %s", sym, exc)
            break

        if proc.returncode != 0:
            err_low = (proc.stderr or proc.stdout or "").lower()
            if "no index" in err_low:
                logger.debug("awgraph has no index for %s; skipping remaining symbols", root)
                break
            continue

        raw_out = (proc.stdout or "").strip()
        if not raw_out:
            continue
        try:
            parsed = json.loads(raw_out)
        except ValueError as exc:
            logger.debug("awgraph callers JSON parse skipped for %s: %s", sym, exc)
            continue

        rows: list[Any]
        if isinstance(parsed, list):
            rows = parsed
        elif isinstance(parsed, dict):
            rows = list(parsed.get("callers") or parsed.get("rows") or parsed.get("results") or [])
        else:
            continue

        for row in rows:
            if isinstance(row, dict):
                caller_name = str(row.get("name") or row.get("caller") or "").strip()
                caller_path = _clean_diff_path(str(row.get("path") or ""))
                line_no = int(row.get("line") or 0)
            elif isinstance(row, str):
                caller_name = row.strip()
                caller_path = ""
                line_no = 0
            else:
                continue
            dedup_key = (sym, caller_name, caller_path)
            if not caller_name and not caller_path:
                continue
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            callers.append(
                {
                    "symbol": sym,
                    "caller": caller_name,
                    "path": caller_path,
                    "line": line_no,
                }
            )

    return callers


def _collect_target_test_names(touched_files: Sequence[str]) -> tuple[set[str], set[str], set[str]]:
    """Return ``(exact_names, go_dirs, ts_dirs)`` derived from touched file paths."""
    exact_names: set[str] = set()
    go_dirs: set[str] = set()
    ts_dirs: set[str] = set()

    for rel in touched_files:
        p = Path(rel)
        name = p.name
        stem = p.stem
        suffix = p.suffix.lower()
        parent_posix = p.parent.as_posix()

        if _is_test_filename(name):
            continue

        if suffix == ".py":
            if stem == "__init__":
                pkg_stem = p.parent.name
                if pkg_stem:
                    exact_names.add(f"test_{pkg_stem}.py")
                    exact_names.add(f"{pkg_stem}_test.py")
            elif stem:
                exact_names.add(f"test_{stem}.py")
                exact_names.add(f"{stem}_test.py")
        elif suffix == ".go" and stem:
            exact_names.add(f"{stem}_test.go")
            go_dirs.add(parent_posix)
        elif suffix in (".ts", ".tsx", ".js", ".jsx") and stem:
            exact_names.add(f"{stem}.test.ts")
            exact_names.add(f"{stem}.spec.ts")
            exact_names.add(f"{stem}.test.tsx")
            exact_names.add(f"{stem}.spec.tsx")
            ts_dirs.add(parent_posix)

    return exact_names, go_dirs, ts_dirs


def _scan_matching_tests(
    root: Path,
    touched_files: Sequence[str],
    awgraph_callers: Sequence[dict[str, Any]],
) -> list[str]:
    """Scan ``root`` cleanly (bounded) for matching test files in the blast radius."""
    found: list[str] = []
    seen: set[str] = set()

    def _add_rel(rel_posix: str) -> None:
        cleaned = _clean_diff_path(rel_posix)
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            found.append(cleaned)

    # 1. Include directly touched test files first.
    for rel in touched_files:
        if _is_test_filename(Path(rel).name):
            _add_rel(rel)

    # 2. Include any test files reported by awgraph callers.
    for item in awgraph_callers:
        cpath = str(item.get("path") or "")
        if cpath and _is_test_filename(Path(cpath).name):
            candidate = root / cpath
            if candidate.is_file():
                _add_rel(cpath)

    if not root.is_dir():
        return found

    exact_names, go_dirs, ts_dirs = _collect_target_test_names(touched_files)

    # 3. Targeted local check around touched files and ancestor test directories
    #    (ensures large monorepos still locate sibling tests instantaneously).
    probe_dirs: list[Path] = []
    seen_dirs: set[Path] = set()

    def _queue_dir(d: Path) -> None:
        try:
            resolved = d.resolve()
            resolved.relative_to(root)
        except (OSError, ValueError):
            return
        if resolved.is_dir() and resolved not in seen_dirs:
            seen_dirs.add(resolved)
            probe_dirs.append(resolved)

    for rel in touched_files:
        cur = (root / rel).parent
        for _ in range(5):
            _queue_dir(cur)
            for sub in ("tests", "test", "__tests__"):
                _queue_dir(cur / sub)
            if cur == root or cur.parent == cur:
                break
            cur = cur.parent
    for top_sub in ("tests", "test", "__tests__"):
        _queue_dir(root / top_sub)

    for d in probe_dirs:
        try:
            entries = sorted(os.listdir(d))
        except OSError:
            continue
        for fname in entries:
            fp = d / fname
            if not fp.is_file():
                continue
            try:
                rel_posix = fp.relative_to(root).as_posix()
            except ValueError:
                continue
            parent_posix = Path(rel_posix).parent.as_posix()
            if fname in exact_names:
                _add_rel(rel_posix)
            elif fname.endswith("_test.go") and parent_posix in go_dirs:
                _add_rel(rel_posix)
            elif fname.endswith((".test.ts", ".spec.ts")) and parent_posix in ts_dirs:
                _add_rel(rel_posix)

    # 4. Bounded walk of cwd skipping heavy/VCS directories.
    dirs_visited = 0
    files_visited = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in sorted(dirnames) if d not in _IGNORED_SCAN_DIRS]
        dirs_visited += 1
        if dirs_visited > _MAX_SCAN_DIRS:
            break
        cur_dir = Path(dirpath)
        try:
            dir_rel = cur_dir.relative_to(root).as_posix()
        except ValueError:
            continue
        for fname in sorted(filenames):
            files_visited += 1
            if files_visited > _MAX_SCAN_FILES:
                return found
            matches_exact = fname in exact_names
            matches_go = fname.endswith("_test.go") and dir_rel in go_dirs
            matches_ts = fname.endswith((".test.ts", ".spec.ts")) and dir_rel in ts_dirs
            if matches_exact or matches_go or matches_ts:
                rel_posix = fname if dir_rel == "." else f"{dir_rel}/{fname}"
                _add_rel(rel_posix)

    return found


def discover_blast_radius(diff_text: str, cwd: str = ".") -> dict[str, Any]:
    """Discover touched files, modified symbols, matching test files, and awgraph callers."""
    touched_files = parse_diff_touched_files(diff_text)
    symbols = parse_diff_symbols(diff_text)
    root = Path(cwd).resolve()
    awgraph_callers = _query_awgraph_callers(symbols, str(root))
    test_files = _scan_matching_tests(root, touched_files, awgraph_callers)
    return {
        "touched_files": touched_files,
        "symbols": symbols,
        "test_files": test_files,
        "awgraph_callers": awgraph_callers,
    }


def _build_python_smoke_probe(touched_files: Sequence[str]) -> str:
    """Synthesize an AST syntax + module import smoke probe for touched ``.py`` files."""
    py_files = [f for f in touched_files if f.endswith(".py")][:8]
    if not py_files:
        return ""
    import_files = [f for f in py_files if not _is_test_filename(Path(f).name)]
    return (
        "import ast, importlib, pathlib, sys\n"
        f"_py_files = {py_files!r}\n"
        f"_import_files = {import_files!r}\n"
        "_checked = 0\n"
        "for _rel in _py_files:\n"
        "    _p = pathlib.Path(_rel)\n"
        "    if not _p.is_file():\n"
        "        continue\n"
        "    ast.parse(_p.read_text(encoding='utf-8', errors='replace'), filename=_rel)\n"
        "    _checked += 1\n"
        "_imported = 0\n"
        "for _rel in _import_files:\n"
        "    _p = pathlib.Path(_rel)\n"
        "    if not _p.is_file() or not _p.stem.isidentifier():\n"
        "        continue\n"
        "    _parts = [] if _p.stem == '__init__' else [_p.stem]\n"
        "    _cur = _p.parent\n"
        "    while _cur != pathlib.Path('.') and (_cur / '__init__.py').is_file():\n"
        "        if not _cur.name.isidentifier():\n"
        "            break\n"
        "        _parts.insert(0, _cur.name)\n"
        "        _cur = _cur.parent\n"
        "    if not _parts:\n"
        "        continue\n"
        "    _root_str = str(_cur.resolve())\n"
        "    if _root_str not in sys.path:\n"
        "        sys.path.insert(0, _root_str)\n"
        "    importlib.import_module('.'.join(_parts))\n"
        "    _imported += 1\n"
        "print(f'probe_synth_ok: ast={_checked} imported={_imported}')\n"
    )


def _build_test_cmd(test_files: Sequence[str]) -> str:
    """Build a bounded pytest (or unittest fallback) command for discovered Python tests."""
    py_tests = [t for t in test_files if t.endswith(".py")][:5]
    if not py_tests:
        return ""
    joined = " ".join(shlex.quote(t) for t in py_tests)
    if shutil.which("pytest"):
        return f"pytest -q -o pythonpath=. {joined}"
    if importlib.util.find_spec("pytest") is not None:
        return f"{shlex.quote(sys.executable)} -m pytest -q -o pythonpath=. {joined}"
    return f"python3 -m unittest {joined}"


def synthesize_candidate_for_diff(
    diff_text: str,
    *,
    goal: str = "",
    cwd: str = ".",
    candidate_id: str = "pr_diff",
    title: str = "PR unified diff",
    enable_fuzz: bool = True,
    blast_radius: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Synthesize a ready-to-run ``CandidateFuture`` dict with zero manual probes."""
    radius = blast_radius if blast_radius is not None else discover_blast_radius(diff_text, cwd=cwd)
    touched_files = list(radius.get("touched_files") or [])
    test_files = list(radius.get("test_files") or [])

    python_probe = _build_python_smoke_probe(touched_files)
    test_cmd = _build_test_cmd(test_files)
    hypothesis = goal.strip() or (
        f"Auto-synthesized verification for {len(touched_files)} touched file(s)"
    )

    return {
        "id": candidate_id,
        "title": title,
        "hypothesis": hypothesis,
        "patch_diff": diff_text,
        "target_paths": touched_files,
        "python_probe": python_probe,
        "test_cmd": test_cmd,
        "enable_fuzz": bool(enable_fuzz),
    }


def _format_git_trailers(
    *,
    diff_text: str,
    verdict: str,
    posterior_prob: float,
    receipt_key: str,
    receipt_signature: str,
) -> list[str]:
    if receipt_key and receipt_signature:
        receipt_token = (
            f"key={receipt_key[:16]} sig={receipt_signature[:16]} "
            f"verdict={verdict} posterior={posterior_prob:.4f}"
        )
    elif receipt_key:
        receipt_token = f"key={receipt_key[:16]} verdict={verdict} posterior={posterior_prob:.4f}"
    else:
        diff_sha = hashlib.sha256((diff_text or "").encode("utf-8")).hexdigest()[:16]
        receipt_token = f"diff={diff_sha} verdict={verdict} posterior={posterior_prob:.4f}"
    return [
        f"X-Aither-Verified-Receipt: {receipt_token}",
        f"X-Aither-Verified-Verdict: {verdict}",
        f"X-Aither-Verified-Posterior: {posterior_prob:.4f}",
    ]


def _render_pr_attestation(
    *,
    goal: str,
    verdict: str,
    prior_prob: float,
    posterior_prob: float,
    microsec_verdict: str,
    latency_ms: float,
    cache_hit: bool,
    blast_radius: dict[str, Any],
    synthesized_probes: dict[str, Any],
    what_worked: Sequence[str],
    what_failed: Sequence[str],
    sandbox_receipt: dict[str, Any] | None,
    git_trailers: Sequence[str],
) -> str:
    """Render a copy-pasteable PR attestation Markdown block with signed trailers."""
    status_icon = {
        "VERIFIED_PASS": "PASS",
        "TESTED_MIXED": "MIXED",
        "TESTED_FAILED": "FAIL",
        "REJECTED_MICROSEC": "BLOCKED",
    }.get(verdict, verdict)

    isolation = "none"
    if isinstance(sandbox_receipt, dict):
        cow = sandbox_receipt.get("cow_backend", "copytree")
        mode = sandbox_receipt.get("isolation_mode", "env_scrub")
        net = "netns" if sandbox_receipt.get("net_isolated") else "env-proxy"
        isolation = f"{cow} / {mode} ({net})"

    touched = list(blast_radius.get("touched_files") or [])
    symbols = list(blast_radius.get("symbols") or [])
    tests = list(blast_radius.get("test_files") or [])
    callers = list(blast_radius.get("awgraph_callers") or [])

    lines = [
        f"### Aither World Model PR Verification Attestation (`{status_icon}`)",
        "",
        f"**Goal:** {goal}",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Verdict | `{verdict}` |",
        (
            f"| Posterior Confidence | `{posterior_prob * 100:.1f}%` "
            f"(prior `{prior_prob * 100:.1f}%`) |"
        ),
        f"| MicroSec | `{microsec_verdict}` |",
        f"| Sandbox Isolation | `{isolation}` |",
        f"| Cache Hit | `{'yes' if cache_hit else 'no'}` |",
        f"| Latency | `{latency_ms:.1f} ms` |",
        "",
        "#### Blast Radius & Auto-Synthesized Probes",
        f"- **Touched files ({len(touched)}):** "
        + (", ".join(f"`{f}`" for f in touched[:10]) if touched else "_none_"),
        f"- **Modified symbols ({len(symbols)}):** "
        + (", ".join(f"`{s}`" for s in symbols[:10]) if symbols else "_none_"),
        f"- **Discovered test files ({len(tests)}):** "
        + (", ".join(f"`{t}`" for t in tests[:10]) if tests else "_none_"),
        f"- **awgraph callers ({len(callers)}):** "
        + (
            ", ".join(f"`{c.get('caller') or c.get('path')}`" for c in callers[:8])
            if callers
            else "_none_"
        ),
        "- **Synthesized test command:** "
        + (
            f"`{synthesized_probes['test_cmd']}`"
            if synthesized_probes.get("test_cmd")
            else "_none_"
        ),
    ]

    if what_worked:
        lines.append("")
        lines.append("#### What Worked")
        for item in what_worked[:8]:
            lines.append(f"- {item}")

    if what_failed:
        lines.append("")
        lines.append("#### What Failed")
        for item in what_failed[:8]:
            lines.append(f"- {item}")

    lines.extend(
        [
            "",
            "#### Verification Trailers",
            "```text",
            *git_trailers,
            "```",
        ]
    )
    return "\n".join(lines)


def verify_diff_or_pr(
    diff_text: str,
    *,
    goal: str = "",
    cwd: str = ".",
    enable_fuzz: bool = True,
    use_cache: bool = True,
    world_model: UnifiedWorldModel | None = None,
    enable_neurons: bool = True,
    probe_timeout_s: float = 15.0,
    receipt_ledger_path: str | Path | None = None,
) -> dict[str, Any]:
    """Discover blast radius, synthesize probes, verify diff in sandbox, and emit attestation."""
    blast_radius = discover_blast_radius(diff_text, cwd=cwd)
    touched_files = list(blast_radius.get("touched_files") or [])
    resolved_goal = goal.strip() or (
        f"Verify unified diff touching {', '.join(touched_files[:3])}"
        if touched_files
        else "Verify unified diff"
    )
    candidate = synthesize_candidate_for_diff(
        diff_text,
        goal=resolved_goal,
        cwd=cwd,
        enable_fuzz=enable_fuzz,
        blast_radius=blast_radius,
    )

    verifier = FutureVerifier(
        world_model=world_model,
        cwd=cwd,
        probe_timeout_s=probe_timeout_s,
        enable_neurons=enable_neurons,
        enable_fuzz=enable_fuzz,
        use_receipt_cache=use_cache,
        receipt_ledger_path=receipt_ledger_path,
    )
    dossier = verifier.verify_futures_sync(resolved_goal, [candidate])
    result = dossier.to_dict()

    primary = dossier.futures[0] if dossier.futures else None
    verdict = primary.verdict if primary is not None else "HYPOTHESIZED_ONLY"
    prior_prob = float(primary.prior_prob) if primary is not None else 0.5
    posterior_prob = float(primary.posterior_prob) if primary is not None else 0.0
    microsec_verdict = primary.microsec_verdict if primary is not None else "ALLOW"
    receipt_key = primary.receipt_key if primary is not None else ""
    receipt_signature = primary.receipt_signature if primary is not None else ""
    cache_hit = bool(primary.cache_hit) if primary is not None else False
    what_worked = list(primary.what_worked) if primary is not None else []
    what_failed = list(primary.what_failed) if primary is not None else []
    sandbox_receipt = primary.sandbox_receipt if primary is not None else None

    synthesized_probes = {
        "target_paths": list(candidate["target_paths"]),
        "python_probe": candidate["python_probe"],
        "test_cmd": candidate["test_cmd"],
        "enable_fuzz": bool(candidate["enable_fuzz"]),
    }
    git_trailers = _format_git_trailers(
        diff_text=diff_text,
        verdict=verdict,
        posterior_prob=posterior_prob,
        receipt_key=receipt_key,
        receipt_signature=receipt_signature,
    )
    pr_attestation = _render_pr_attestation(
        goal=resolved_goal,
        verdict=verdict,
        prior_prob=prior_prob,
        posterior_prob=posterior_prob,
        microsec_verdict=microsec_verdict,
        latency_ms=float(dossier.total_latency_ms),
        cache_hit=cache_hit,
        blast_radius=blast_radius,
        synthesized_probes=synthesized_probes,
        what_worked=what_worked,
        what_failed=what_failed,
        sandbox_receipt=sandbox_receipt,
        git_trailers=git_trailers,
    )

    result["verdict"] = verdict
    result["posterior_prob"] = round(posterior_prob, 4)
    result["receipt_key"] = receipt_key
    result["receipt_signature"] = receipt_signature
    result["blast_radius"] = blast_radius
    result["synthesized_probes"] = synthesized_probes
    result["git_trailers"] = git_trailers
    result["pr_attestation"] = pr_attestation
    return result


def fetch_pr_diff(pr_ref: str, *, repo: str = "", cwd: str = ".") -> str:
    """Fetch a unified diff from a local file path, ``git diff`` range/HEAD, or ``gh pr diff``."""
    ref = (pr_ref or "").strip()
    if not ref:
        raise ValueError("pr_ref must not be empty")

    # 1. Existing file path (absolute, cwd-relative, or relative to process cwd).
    direct_path = Path(ref).expanduser()
    if direct_path.is_file():
        return direct_path.read_text(encoding="utf-8", errors="replace")
    if not direct_path.is_absolute():
        cwd_path = Path(cwd).expanduser() / ref
        if cwd_path.is_file():
            return cwd_path.read_text(encoding="utf-8", errors="replace")

    # 2. Git diff reference (HEAD or range like origin/develop..HEAD).
    if ref == "HEAD" or ".." in ref:
        git_bin = shutil.which("git")
        if not git_bin:
            raise FileNotFoundError("git executable not found on PATH")
        proc = subprocess.run(
            [git_bin, "diff", ref],
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30.0,
            check=False,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(f"git diff {ref} failed (exit {proc.returncode}): {err}")
        return proc.stdout

    # 3. GitHub PR number (e.g. "21228" or "#21228") or GitHub PR URL.
    numeric = ref.lstrip("#")
    if numeric.isdigit() or _GITHUB_PR_URL_RE.match(ref):
        gh_bin = shutil.which("gh")
        if not gh_bin:
            raise FileNotFoundError("gh CLI not found on PATH")
        target = numeric if numeric.isdigit() else ref
        cmd = [gh_bin, "pr", "diff", target]
        if repo.strip():
            cmd.extend(["--repo", repo.strip()])
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30.0,
            check=False,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(f"gh pr diff {target} failed (exit {proc.returncode}): {err}")
        return proc.stdout

    raise FileNotFoundError(
        f"Diff target {pr_ref!r} is neither an existing file, git diff ref, nor numeric PR ID"
    )

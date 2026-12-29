"""Polyglot kernel-isolated parallel-universe verification for Rust, Go, TS/JS, SQL, and Python.

Detects project languages, synthesizes native test commands, audits edited files
through ``awneuron.polyglot_fuzz.audit_polyglot_security``, and executes both
transactional ``sqlite3`` migration probes and available native test suites inside
``awmodel.sandbox``'s Copy-on-Write (OverlayFS) + Linux network-namespace
(``unshare -r -n``) isolated universes.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shlex
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping

from awmodel import sandbox as sandbox_mod
from awmodel.sandbox import (
    SandboxPathError,
    SandboxReceipt,
    apply_patch_diff,
    validate_relative_path,
)

logger = logging.getLogger("awmodel.polyglot")

_CANONICAL_LANGUAGES: tuple[str, ...] = (
    "rust",
    "go",
    "typescript",
    "javascript",
    "sql",
    "python",
)

_IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        "node_modules",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        ".worktrees",
        "target",
        "dist",
        "build",
    }
)

_EXT_TO_LANG: dict[str, str] = {
    ".rs": "rust",
    ".go": "go",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".sql": "sql",
    ".py": "python",
    ".pyi": "python",
}

_MAX_SCAN_FILES = 2000


def _run_in_sandbox(cwd: str, **kwargs: Any) -> SandboxReceipt:
    """Invoke ``awmodel.sandbox``'s primary isolated universe runner."""
    runner = getattr(sandbox_mod, "run_in_sandbox", None)
    if callable(runner):
        return runner(cwd, **kwargs)
    return sandbox_mod.run_parallel_universe(cwd, **kwargs)


def _audit_code(code: str, *, language: str = "auto", filename: str = "") -> dict[str, Any]:
    """Delegate static polyglot security auditing to ``awneuron.polyglot_fuzz``."""
    try:
        from awneuron.polyglot_fuzz import audit_polyglot_security

        return audit_polyglot_security(code, language=language, filename=filename)
    except ImportError as exc:
        logger.warning("awneuron.polyglot_fuzz unavailable; failing closed: %s", exc)
        return {
            "ok": False,
            "language": language,
            "findings": [
                {
                    "rule_id": "POLYGLOT-AUDITOR-UNAVAILABLE",
                    "severity": "high",
                    "line": 1,
                    "snippet": filename,
                    "message": f"awneuron.polyglot_fuzz unavailable: {exc}",
                }
            ],
            "summary": f"Polyglot security auditor unavailable: {exc}",
        }


def _extract_patch_file_paths(patch_diff: str) -> list[str]:
    """Extract target relative paths from unified diff ``---``/``+++`` headers."""
    if not patch_diff or not patch_diff.strip():
        return []
    paths: list[str] = []
    lines = patch_diff.splitlines()
    for idx in range(len(lines) - 1):
        old_line = lines[idx]
        new_line = lines[idx + 1]
        if not (old_line.startswith("--- ") and new_line.startswith("+++ ")):
            continue
        old_raw = old_line[4:].split("\t", 1)[0].strip()
        new_raw = new_line[4:].split("\t", 1)[0].strip()
        old_path = "" if old_raw == "/dev/null" else re.sub(r"^a/", "", old_raw)
        new_path = "" if new_raw == "/dev/null" else re.sub(r"^b/", "", new_raw)
        rel = new_path or old_path
        if rel and rel not in paths:
            paths.append(rel)
    return paths


def _read_package_json(root: Path) -> dict[str, Any]:
    pkg_path = root / "package.json"
    if not pkg_path.is_file():
        return {}
    try:
        raw = json.loads(pkg_path.read_text(encoding="utf-8", errors="replace"))
        return raw if isinstance(raw, dict) else {}
    except (OSError, ValueError) as exc:
        logger.debug("Ignoring unreadable package.json in %s: %s", root, exc)
        return {}


def _package_json_uses_typescript(root: Path, pkg: Mapping[str, Any]) -> bool:
    if (root / "tsconfig.json").is_file():
        return True
    for section in ("dependencies", "devDependencies", "peerDependencies"):
        deps = pkg.get(section)
        if isinstance(deps, dict) and "typescript" in deps:
            return True
    return False


def _record_path_language(
    rel_path: str,
    found: set[str],
    *,
    saw_package_json: list[bool],
    saw_tsconfig: list[bool],
) -> None:
    p = Path(rel_path)
    name = p.name
    if name == "Cargo.toml":
        found.add("rust")
        return
    if name == "go.mod":
        found.add("go")
        return
    if name == "pyproject.toml":
        found.add("python")
        return
    if name == "tsconfig.json":
        saw_tsconfig[0] = True
        found.add("typescript")
        return
    if name == "package.json":
        saw_package_json[0] = True
        return
    lang = _EXT_TO_LANG.get(p.suffix.lower())
    if lang:
        found.add(lang)


def detect_project_languages(
    cwd: str,
    touched_files: list[str] | None = None,
) -> list[str]:
    """Detect languages present in ``cwd`` and/or ``touched_files``.

    Inspects manifest files (``Cargo.toml``, ``go.mod``, ``package.json``,
    ``pyproject.toml``, ``tsconfig.json``) and source files (``*.sql``, ``*.rs``,
    ``*.go``, ``*.ts``, ``*.js``, ``*.py``).
    """
    found: set[str] = set()
    saw_package_json = [False]
    saw_tsconfig = [False]

    for rel in touched_files or []:
        _record_path_language(
            str(rel),
            found,
            saw_package_json=saw_package_json,
            saw_tsconfig=saw_tsconfig,
        )

    root = Path(cwd)
    if root.is_dir():
        scanned = 0
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in _IGNORED_DIRS)
            for fname in sorted(filenames):
                _record_path_language(
                    fname,
                    found,
                    saw_package_json=saw_package_json,
                    saw_tsconfig=saw_tsconfig,
                )
                scanned += 1
                if scanned >= _MAX_SCAN_FILES:
                    break
            if scanned >= _MAX_SCAN_FILES:
                break

        if saw_package_json[0]:
            pkg = _read_package_json(root)
            if saw_tsconfig[0] or "typescript" in found or _package_json_uses_typescript(root, pkg):
                found.add("typescript")
            else:
                found.add("javascript")
    elif saw_package_json[0]:
        if saw_tsconfig[0] or "typescript" in found:
            found.add("typescript")
        else:
            found.add("javascript")

    return [lang for lang in _CANONICAL_LANGUAGES if lang in found]


def _resolve_node_test_command(cwd: str) -> str:
    """Choose the best Node/TS/JS test command based on ``package.json`` scripts."""
    pkg = _read_package_json(Path(cwd))
    scripts = pkg.get("scripts")
    test_script = str(scripts.get("test", "")).strip() if isinstance(scripts, dict) else ""

    deps: dict[str, Any] = {}
    for section in ("dependencies", "devDependencies"):
        sec = pkg.get(section)
        if isinstance(sec, dict):
            deps.update(sec)

    if "vitest" in test_script.lower():
        return "npx vitest run"
    if test_script and "no test specified" not in test_script.lower():
        return "npm test"
    if "vitest" in deps:
        return "npx vitest run"
    return "node --test"


def default_test_commands(cwd: str, languages: list[str]) -> list[dict[str, Any]]:
    """Synthesize default test command specifications for ``languages`` in ``cwd``."""
    commands: list[dict[str, Any]] = []
    seen: set[str] = set()
    node_cmd: str | None = None

    for raw_lang in languages:
        lang = str(raw_lang).strip().lower()
        if not lang or lang in seen:
            continue
        seen.add(lang)

        if lang == "rust":
            commands.append(
                {
                    "language": "rust",
                    "command": "cargo test --offline",
                    "available": bool(shutil.which("cargo")),
                }
            )
        elif lang == "go":
            commands.append(
                {
                    "language": "go",
                    "command": "go test ./...",
                    "available": bool(shutil.which("go")),
                }
            )
        elif lang in ("typescript", "javascript"):
            if node_cmd is None:
                node_cmd = _resolve_node_test_command(cwd)
            commands.append(
                {
                    "language": lang,
                    "command": node_cmd,
                    "available": bool(shutil.which("node")),
                }
            )
        elif lang == "sql":
            commands.append(
                {
                    "language": "sql",
                    "command": "sqlite3 :memory: transactional probe",
                    "available": True,
                }
            )
        elif lang == "python":
            commands.append(
                {
                    "language": "python",
                    "command": "pytest -q",
                    "available": True,
                }
            )
    return commands


_SQL_SANDBOX_PROBE_TEMPLATE = r"""
import json
import pathlib
import re
import sqlite3
import sys

SQL_FILES = json.loads(__SQL_FILES_JSON__)

_BEGIN_RE = re.compile(
    r"^\s*BEGIN(?:\s+(?:DEFERRED|IMMEDIATE|EXCLUSIVE))?(?:\s+TRANSACTION)?\s*;?\s*$",
    re.I,
)
_COMMIT_RE = re.compile(r"^\s*(?:COMMIT|END)(?:\s+TRANSACTION)?\s*;?\s*$", re.I)
_ROLLBACK_RE = re.compile(r"^\s*ROLLBACK(?:\s+TRANSACTION)?\s*;?\s*$", re.I)


def _strip_sql_comments(sql: str) -> str:
    out = []
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < n else ""
        if ch == "-" and nxt == "-":
            i += 2
            while i < n and sql[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            i += 2
            while i < n:
                if sql[i] == "*" and i + 1 < n and sql[i + 1] == "/":
                    i += 2
                    break
                i += 1
            continue
        if ch == "'" or ch == '"':
            q = ch
            out.append(ch)
            i += 1
            while i < n:
                c = sql[i]
                out.append(c)
                i += 1
                if c == q:
                    if i < n and sql[i] == q:
                        out.append(sql[i])
                        i += 1
                        continue
                    break
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _split_sql_statements(sql_text: str) -> list[str]:
    stmts: list[str] = []
    buf = ""
    parts = sql_text.split(";")
    for idx, part in enumerate(parts):
        chunk = part + (";" if idx < len(parts) - 1 else "")
        buf += chunk
        if sqlite3.complete_statement(buf):
            if _strip_sql_comments(buf).strip().rstrip(";").strip():
                stmts.append(buf.strip())
            buf = ""
    if _strip_sql_comments(buf).strip():
        stmts.append(buf.strip())
    return stmts


def _main() -> int:
    conn = sqlite3.connect(":memory:", isolation_level=None)
    total_stmts = 0
    savepoint_depth = 0
    current_file = ""
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("BEGIN")
        for rel in SQL_FILES:
            current_file = rel
            path = pathlib.Path(rel)
            if not path.is_file():
                raise FileNotFoundError(f"SQL file not found: {rel}")
            text = path.read_text(encoding="utf-8", errors="replace")
            for stmt in _split_sql_statements(text):
                cleaned = _strip_sql_comments(stmt).strip()
                if not cleaned:
                    continue
                if _BEGIN_RE.match(cleaned):
                    savepoint_depth += 1
                    conn.execute(f"SAVEPOINT _aw_tx_{savepoint_depth}")
                elif _COMMIT_RE.match(cleaned):
                    if savepoint_depth > 0:
                        conn.execute(f"RELEASE SAVEPOINT _aw_tx_{savepoint_depth}")
                        savepoint_depth -= 1
                elif _ROLLBACK_RE.match(cleaned):
                    if savepoint_depth > 0:
                        conn.execute(f"ROLLBACK TO SAVEPOINT _aw_tx_{savepoint_depth}")
                        conn.execute(f"RELEASE SAVEPOINT _aw_tx_{savepoint_depth}")
                        savepoint_depth -= 1
                else:
                    conn.execute(stmt)
                    total_stmts += 1
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        rolled_back = 0 if conn.in_transaction else 1
        print(f"SQL_OK files={len(SQL_FILES)} stmts={total_stmts} rolled_back={rolled_back}")
        return 0 if rolled_back == 1 else 1
    except Exception as exc:
        try:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
        except sqlite3.Error as rb_exc:
            print(f"SQL_ROLLBACK_ERR {rb_exc}", file=sys.stderr)
        msg = f"{type(exc).__name__}: {exc}".replace("\n", " ")[:240]
        print(f"SQL_ERR file={current_file} err={msg}", file=sys.stderr)
        return 1
    finally:
        conn.close()


sys.exit(_main())
"""


def _resolve_post_edit_contents(
    rel_paths: list[str],
    cwd: str,
    *,
    file_edits: Mapping[str, str] | None = None,
    patch_diff: str = "",
) -> dict[str, str]:
    """Resolve post-edit file contents for static security auditing without mutating ``cwd``."""
    edits = dict(file_edits or {})
    root = Path(cwd).resolve()
    resolved: dict[str, str] = {}

    patch_targets = set(_extract_patch_file_paths(patch_diff))
    need_patch_stage = bool(patch_diff.strip() and (patch_targets & set(rel_paths)))

    staged_contents: dict[str, str] = {}
    if need_patch_stage:
        with tempfile.TemporaryDirectory(prefix="awmodel-polyglot-audit-") as tmp_dir:
            stage = Path(tmp_dir)
            for rel in patch_targets:
                try:
                    src = validate_relative_path(rel, root)
                    dst = validate_relative_path(rel, stage)
                except SandboxPathError:
                    continue
                if rel in edits:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_text(str(edits[rel]), encoding="utf-8")
                elif src.is_file():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
            try:
                apply_patch_diff(patch_diff, stage)
                for rel in patch_targets:
                    dst = validate_relative_path(rel, stage)
                    if dst.is_file():
                        staged_contents[rel] = dst.read_text(encoding="utf-8", errors="replace")
            except (ValueError, OSError, SandboxPathError) as exc:
                logger.debug("Could not stage patch_diff for static audit: %s", exc)

    for rel in rel_paths:
        if rel in staged_contents:
            resolved[rel] = staged_contents[rel]
        elif rel in edits:
            resolved[rel] = str(edits[rel])
        else:
            try:
                src = validate_relative_path(rel, root)
            except SandboxPathError:
                continue
            if src.is_file():
                try:
                    resolved[rel] = src.read_text(encoding="utf-8", errors="replace")
                except OSError as exc:
                    logger.debug("Could not read %s for security audit: %s", src, exc)

    return resolved


def _discover_sql_files(
    cwd: str,
    *,
    file_edits: Mapping[str, str] | None = None,
    patch_diff: str = "",
) -> list[str]:
    """Collect relative paths of ``.sql`` files from edits, patch headers, and ``cwd``."""
    found: set[str] = set()
    for rel in (file_edits or {}).keys():
        if Path(rel).suffix.lower() == ".sql":
            found.add(rel)
    for rel in _extract_patch_file_paths(patch_diff):
        if Path(rel).suffix.lower() == ".sql":
            found.add(rel)

    root = Path(cwd)
    if root.is_dir():
        scanned = 0
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in _IGNORED_DIRS)
            for fname in sorted(filenames):
                scanned += 1
                if scanned > _MAX_SCAN_FILES:
                    break
                if Path(fname).suffix.lower() == ".sql":
                    rel = (Path(dirpath) / fname).relative_to(root).as_posix()
                    found.add(rel)
            if scanned > _MAX_SCAN_FILES:
                break
    return sorted(found)


def verify_sql_migration_in_sandbox(
    sql_files: list[str],
    cwd: str,
    *,
    file_edits: dict[str, str] | None = None,
    patch_diff: str = "",
    timeout_s: float = 15.0,
) -> dict[str, Any]:
    """Execute ``sql_files`` inside an isolated ``sqlite3`` `:memory:` transaction in sandbox.

    Runs inside ``awmodel.sandbox`` (inheriting OverlayFS CoW + ``unshare -r -n`` kernel
    isolation), rolls back cleanly, catches syntax and constraint errors, and flags
    destructive ``SQL-*`` security hazards via ``audit_polyglot_security``.
    """
    root = Path(cwd).resolve()
    normalized_files: list[str] = []
    for rel in sql_files:
        try:
            validate_relative_path(rel, root)
        except SandboxPathError as exc:
            return {
                "ok": False,
                "sql_files": list(sql_files),
                "sandbox_ok": False,
                "rolled_back": False,
                "security_findings": [],
                "error": str(exc),
                "receipt": {},
                "isolation_mode": "env_scrub",
                "cow_backend": "copytree",
                "net_isolated": False,
                "probes": [],
            }
        if rel not in normalized_files:
            normalized_files.append(rel)

    if not normalized_files:
        return {
            "ok": True,
            "sql_files": [],
            "sandbox_ok": True,
            "rolled_back": True,
            "security_findings": [],
            "error": "",
            "receipt": {},
            "isolation_mode": "env_scrub",
            "cow_backend": "copytree",
            "net_isolated": False,
            "probes": [],
        }

    # 1. Static SQL-* security audit across all target SQL files.
    contents = _resolve_post_edit_contents(
        normalized_files,
        cwd,
        file_edits=file_edits,
        patch_diff=patch_diff,
    )
    security_findings: list[dict[str, Any]] = []
    for rel in normalized_files:
        sql_text = contents.get(rel, "")
        if not sql_text:
            continue
        audit = _audit_code(sql_text, language="sql", filename=rel)
        for finding in audit.get("findings", []):
            enriched = dict(finding)
            enriched["file"] = rel
            security_findings.append(enriched)

    # 2. Transactional sqlite3 :memory: execution inside kernel-isolated sandbox.
    probe_script = _SQL_SANDBOX_PROBE_TEMPLATE.replace(
        "__SQL_FILES_JSON__",
        repr(json.dumps(normalized_files)),
    )
    receipt = _run_in_sandbox(
        cwd,
        file_edits=file_edits,
        patch_diff=patch_diff,
        python_probe=probe_script,
        allow_shell_probes=False,
        timeout_s=timeout_s,
    )

    py_probe = next((p for p in receipt.probes if p.get("kind") == "python_probe"), None)
    probe_stdout = str(py_probe.get("stdout", "")) if py_probe else ""
    probe_stderr = str(py_probe.get("stderr", "")) if py_probe else ""
    sandbox_ok = bool(receipt.ok and py_probe is not None and py_probe.get("ok"))
    rolled_back = bool(sandbox_ok and "rolled_back=1" in probe_stdout)

    errors: list[str] = []
    if receipt.error:
        errors.append(receipt.error)
    if py_probe is not None and not py_probe.get("ok"):
        errors.append(probe_stderr or str(py_probe.get("summary", "SQL probe failed")))
    if security_findings:
        rules = ", ".join(str(f.get("rule_id", "")) for f in security_findings[:6])
        errors.append(f"SQL security hazard(s) flagged: [{rules}]")

    ok = bool(sandbox_ok and rolled_back and len(security_findings) == 0)
    return {
        "ok": ok,
        "sql_files": normalized_files,
        "sandbox_ok": sandbox_ok,
        "rolled_back": rolled_back,
        "security_findings": security_findings,
        "error": "; ".join(e for e in errors if e),
        "receipt": receipt.to_dict(),
        "isolation_mode": receipt.isolation_mode,
        "cow_backend": receipt.cow_backend,
        "net_isolated": receipt.net_isolated,
        "probes": list(receipt.probes),
    }


def _dedupe_findings(findings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str, int]] = set()
    deduped: list[dict[str, Any]] = []
    for item in findings:
        key = (
            str(item.get("file", "")),
            str(item.get("rule_id", "")),
            int(item.get("line", 0)),
        )
        if key not in seen:
            seen.add(key)
            deduped.append(item)
    return deduped


def _shell_command_for_execution(language: str, command: str) -> str:
    """Resolve the runnable command inside sandbox (handling venv-only pytest cleanly)."""
    if language == "python" and command == "pytest -q" and shutil.which("pytest") is None:
        return f"{shlex.quote(sys.executable)} -m pytest -q"
    return command


def run_polyglot_universe_check(
    cwd: str,
    *,
    file_edits: dict[str, str] | None = None,
    patch_diff: str = "",
    timeout_s: float = 15.0,
) -> dict[str, Any]:
    """Run polyglot security auditing and kernel-isolated verification across ``cwd``.

    Detects project languages, audits all edited/patched files via
    ``audit_polyglot_security``, executes SQL transactional probes and available
    native test commands inside ``awmodel.sandbox``, and returns a unified receipt.
    """
    edits = dict(file_edits or {})
    patch_paths = _extract_patch_file_paths(patch_diff)
    touched_files: list[str] = []
    for rel in list(edits.keys()) + patch_paths:
        if rel not in touched_files:
            touched_files.append(rel)

    languages = detect_project_languages(cwd, touched_files=touched_files)
    test_commands = default_test_commands(cwd, languages)

    # 1. Audit all edited and patched files via Polyglot Ignis static security analyzer.
    security_findings: list[dict[str, Any]] = []
    edited_contents = _resolve_post_edit_contents(
        touched_files,
        cwd,
        file_edits=edits,
        patch_diff=patch_diff,
    )
    for rel in touched_files:
        body = edited_contents.get(rel, "")
        if not body.strip():
            continue
        audit = _audit_code(body, language="auto", filename=rel)
        for finding in audit.get("findings", []):
            enriched = dict(finding)
            enriched["file"] = rel
            enriched.setdefault("language", audit.get("language", "unknown"))
            security_findings.append(enriched)

    sandbox_results: list[dict[str, Any]] = []
    isolation_mode = "env_scrub"
    cow_backend = "copytree"
    net_isolated = False
    executed_any_sandbox = False
    executed_native_cmds: set[str] = set()

    # 2. Execute SQL transactional check in kernel-isolated sandbox when SQL is present.
    if "sql" in languages:
        sql_files = _discover_sql_files(cwd, file_edits=edits, patch_diff=patch_diff)
        sql_res = verify_sql_migration_in_sandbox(
            sql_files,
            cwd,
            file_edits=edits,
            patch_diff=patch_diff,
            timeout_s=timeout_s,
        )
        for f in sql_res.get("security_findings", []):
            enriched = dict(f)
            enriched.setdefault("language", "sql")
            security_findings.append(enriched)
        if sql_files:
            executed_any_sandbox = True
            isolation_mode = str(sql_res.get("isolation_mode", isolation_mode))
            cow_backend = str(sql_res.get("cow_backend", cow_backend))
            net_isolated = bool(sql_res.get("net_isolated", net_isolated))
        sandbox_results.append(
            {
                "language": "sql",
                "command": "sqlite3 :memory: transactional probe",
                "available": True,
                "executed": bool(sql_files),
                "ok": bool(sql_res.get("ok")),
                "sandbox_ok": bool(sql_res.get("sandbox_ok")),
                "rolled_back": bool(sql_res.get("rolled_back")),
                "sql_files": list(sql_res.get("sql_files", [])),
                "error": str(sql_res.get("error", "")),
                "isolation_mode": str(sql_res.get("isolation_mode", isolation_mode)),
                "cow_backend": str(sql_res.get("cow_backend", cow_backend)),
                "probes": list(sql_res.get("probes", [])),
            }
        )

    security_findings = _dedupe_findings(security_findings)

    # 3. Execute available native language test commands in kernel-isolated sandbox.
    for cmd_info in test_commands:
        lang = str(cmd_info["language"])
        if lang == "sql":
            continue
        cmd = str(cmd_info["command"])
        available = bool(cmd_info["available"])

        if not available:
            sandbox_results.append(
                {
                    "language": lang,
                    "command": cmd,
                    "available": False,
                    "executed": False,
                    "skipped": True,
                    "ok": True,
                    "error": "",
                    "summary": f"toolchain unavailable for {lang}; skipped `{cmd}`",
                }
            )
            continue

        if security_findings:
            sandbox_results.append(
                {
                    "language": lang,
                    "command": cmd,
                    "available": True,
                    "executed": False,
                    "blocked_by_security": True,
                    "ok": False,
                    "error": "blocked native test execution due to polyglot security findings",
                }
            )
            continue

        exec_cmd = _shell_command_for_execution(lang, cmd)
        if exec_cmd in executed_native_cmds:
            continue
        executed_native_cmds.add(exec_cmd)

        receipt = _run_in_sandbox(
            cwd,
            file_edits=edits,
            patch_diff=patch_diff,
            test_cmd=exec_cmd,
            allow_shell_probes=True,
            timeout_s=timeout_s,
        )
        executed_any_sandbox = True
        isolation_mode = receipt.isolation_mode
        cow_backend = receipt.cow_backend
        net_isolated = receipt.net_isolated

        tc_probe = next((p for p in receipt.probes if p.get("kind") == "test_cmd"), None)
        patch_failed = any(
            p.get("kind") in ("sandbox_patch", "sandbox_path") and not p.get("ok")
            for p in receipt.probes
        )
        # pytest exits 5 when 0 tests exist in a workspace; do not fail single-file edits.
        no_tests_collected = (
            lang == "python"
            and not patch_failed
            and tc_probe is not None
            and int(tc_probe.get("exit_code", -1)) == 5
        )
        cmd_ok = bool(receipt.ok or no_tests_collected)
        cmd_error = ""
        if not cmd_ok:
            if receipt.error:
                cmd_error = receipt.error
            elif tc_probe is not None:
                cmd_error = str(
                    tc_probe.get("stderr")
                    or tc_probe.get("stdout")
                    or tc_probe.get("summary")
                    or f"{cmd} failed"
                )
        sandbox_results.append(
            {
                "language": lang,
                "command": cmd,
                "available": True,
                "executed": True,
                "ok": cmd_ok,
                "no_tests_collected": no_tests_collected,
                "error": cmd_error,
                "isolation_mode": receipt.isolation_mode,
                "cow_backend": receipt.cow_backend,
                "probes": list(receipt.probes),
                "receipt": receipt.to_dict(),
            }
        )

    # 4. If no sandbox executed yet (e.g., unavailable toolchains or security-blocked native edits),
    #    run a patch-apply-only sandbox probe to record real isolation_mode & cow_backend.
    if not executed_any_sandbox and (edits or patch_diff.strip()):
        receipt = _run_in_sandbox(
            cwd,
            file_edits=edits,
            patch_diff=patch_diff,
            allow_shell_probes=False,
            timeout_s=timeout_s,
        )
        isolation_mode = receipt.isolation_mode
        cow_backend = receipt.cow_backend
        net_isolated = receipt.net_isolated
        sandbox_results.append(
            {
                "language": languages[0] if languages else "unknown",
                "command": "sandbox_patch_apply",
                "available": True,
                "executed": True,
                "ok": bool(receipt.ok),
                "error": receipt.error,
                "isolation_mode": receipt.isolation_mode,
                "cow_backend": receipt.cow_backend,
                "probes": list(receipt.probes),
                "receipt": receipt.to_dict(),
            }
        )

    all_sandboxes_ok = all(bool(r.get("ok")) for r in sandbox_results)
    ok = bool(len(security_findings) == 0 and all_sandboxes_ok)
    if ok:
        summary = (
            f"Polyglot universe check PASSED ({', '.join(languages) or 'none'}): "
            f"0 security findings, {len(sandbox_results)} sandbox check(s) ok "
            f"[{cow_backend}/{isolation_mode}]"
        )
    else:
        summary = (
            f"Polyglot universe check FAILED ({', '.join(languages) or 'none'}): "
            f"{len(security_findings)} security finding(s), "
            f"{sum(1 for r in sandbox_results if not r.get('ok'))} failed sandbox check(s) "
            f"[{cow_backend}/{isolation_mode}]"
        )

    return {
        "ok": ok,
        "languages": languages,
        "test_commands": test_commands,
        "security_findings": security_findings,
        "sandbox_results": sandbox_results,
        "isolation_mode": isolation_mode,
        "cow_backend": cow_backend,
        "net_isolated": net_isolated,
        "summary": summary,
    }


__all__ = [
    "default_test_commands",
    "detect_project_languages",
    "run_polyglot_universe_check",
    "verify_sql_migration_in_sandbox",
]

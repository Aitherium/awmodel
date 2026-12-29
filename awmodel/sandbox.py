"""Parallel-universe ephemeral sandbox execution for candidate patch diffs and file edits.

Each candidate carrying ``patch_diff`` or ``file_edits`` is evaluated inside an
isolated ephemeral workspace copy:
  1. Screen diff/edits/commands through MicroSec BEFORE touching disk.
  2. Strictly reject path traversal (``..``, absolute paths, null bytes, escape symlinks).
  3. Materialize an isolated workspace using a 3-tier Copy-on-Write strategy:
     - Tier 1 (``overlayfs``): instant unprivileged OverlayFS (lowerdir=workspace, upperdir=temp).
     - Tier 2 (``reflink``): ``cp -a --reflink=auto`` for bounded eligible workspace files.
     - Tier 3 (``copytree``): bounded pure-Python file copy excluding heavy/VCS directories.
  4. Apply ``file_edits`` and/or unified ``patch_diff`` (via ``git apply`` with a pure-Python
     unified diff fallback).
  5. Execute probes / ``test_cmd`` under Linux kernel network-namespace isolation
     (``unshare -r -n``) when available, plus a scrubbed secret/network environment.
  6. Always unmount and clean up the ephemeral universe in a ``finally`` block.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

logger = logging.getLogger("awmodel.sandbox")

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
        "dist",
        "build",
    }
)

_MAX_SANDBOX_FILES = 2000
_MAX_SANDBOX_BYTES = 32 * 1024 * 1024  # 32 MiB

_SECRET_KEY_TOKENS: tuple[str, ...] = (
    "TOKEN",
    "SECRET",
    "KEY",
    "PASSWORD",
    "PASSWD",
    "CREDENTIAL",
    "AUTH",
    "COOKIE",
    "BEARER",
    "PRIVATE",
    "AWS_",
    "AZURE_",
    "GCP_",
    "GOOGLE_",
    "OPENAI_",
    "ANTHROPIC_",
    "GEMINI_",
    "HF_",
    "HUGGINGFACE_",
    "GH_",
    "GITHUB_",
    "NPM_",
    "PYPI_",
    "STRIPE_",
    "SLACK_",
    "DISCORD_",
    "DATABASE_URL",
    "REDIS_URL",
)

_SAFE_ENV_ALLOWLIST: frozenset[str] = frozenset(
    {
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "SHELL",
        "TERM",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "TZ",
        "TMPDIR",
        "TEMP",
        "TMP",
        "SYSTEMROOT",
        "COMSPEC",
        "PYTHONPATH",
        "PYTHONUTF8",
        "PYTHONIOENCODING",
        "VIRTUAL_ENV",
        "UV_CACHE_DIR",
    }
)

_HUNK_HEADER_RE = re.compile(r"^@@\s+-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s+@@")


class SandboxPathError(ValueError):
    """Raised when a candidate file edit or patch attempts path traversal."""


@dataclass
class SandboxReceipt:
    """Audit receipt returned from one parallel-universe sandbox execution."""

    ok: bool
    universe_id: str
    applied_files: list[str] = field(default_factory=list)
    patch_applied: bool = False
    patch_method: str = ""
    microsec_verdict: str = "ALLOW"
    microsec_findings: list[dict[str, str]] = field(default_factory=list)
    probes: list[dict[str, Any]] = field(default_factory=list)
    cleaned_up: bool = True
    error: str = ""
    latency_ms: float = 0.0
    cow_backend: str = "copytree"
    net_isolated: bool = False
    isolation_mode: str = "env_scrub"

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "universe_id": self.universe_id,
            "applied_files": list(self.applied_files),
            "patch_applied": self.patch_applied,
            "patch_method": self.patch_method,
            "microsec_verdict": self.microsec_verdict,
            "microsec_findings": list(self.microsec_findings),
            "probes": list(self.probes),
            "cleaned_up": self.cleaned_up,
            "error": self.error,
            "latency_ms": round(float(self.latency_ms), 2),
            "cow_backend": self.cow_backend,
            "net_isolated": self.net_isolated,
            "isolation_mode": self.isolation_mode,
        }


def build_sandbox_env(base_env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return a secret-scrubbed, network-blackholed environment for sandbox probes."""
    source = os.environ if base_env is None else base_env
    clean: dict[str, str] = {}
    for k, v in source.items():
        upper = k.upper()
        if any(tok in upper for tok in _SECRET_KEY_TOKENS):
            continue
        if upper in _SAFE_ENV_ALLOWLIST or upper.startswith(("LC_", "XDG_")):
            clean[k] = v

    # Enforce network isolation via loopback-blackhole proxy vars + NO_PROXY=*
    clean["NO_PROXY"] = "*"
    clean["no_proxy"] = "*"
    clean["HTTP_PROXY"] = "http://127.0.0.1:0"
    clean["http_proxy"] = "http://127.0.0.1:0"
    clean["HTTPS_PROXY"] = "http://127.0.0.1:0"
    clean["https_proxy"] = "http://127.0.0.1:0"
    clean["ALL_PROXY"] = "http://127.0.0.1:0"
    clean["all_proxy"] = "http://127.0.0.1:0"
    clean["AITHER_SANDBOX_UNIVERSE"] = "1"
    clean["PYTHONDONTWRITEBYTECODE"] = "1"
    return clean


def validate_relative_path(rel_path: str, root: Path) -> Path:
    """Strictly validate ``rel_path`` stays inside ``root`` (rejecting traversal/absolutes)."""
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise SandboxPathError("empty relative path")
    if "\x00" in rel_path:
        raise SandboxPathError("null byte in path")

    normalized = rel_path.replace("\\", "/")
    if normalized.startswith("/") or os.path.isabs(rel_path) or os.path.isabs(normalized):
        raise SandboxPathError(f"absolute path rejected: {rel_path}")
    if re.match(r"^[A-Za-z]:", normalized):
        raise SandboxPathError(f"drive-prefixed path rejected: {rel_path}")

    rel = Path(normalized)
    if rel.is_absolute() or ".." in rel.parts:
        raise SandboxPathError(f"path traversal rejected: {rel_path}")

    root_resolved = root.resolve()
    candidate = root_resolved / rel
    # Walk existing parent components to reject symlink escapes before resolving leaf.
    current = root_resolved
    for part in rel.parts:
        current = current / part
        if current.is_symlink():
            target_resolved = current.resolve()
            try:
                target_resolved.relative_to(root_resolved)
            except ValueError as exc:
                raise SandboxPathError(f"symlink escape rejected: {rel_path}") from exc

    resolved = candidate.resolve()
    try:
        resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise SandboxPathError(f"path escapes sandbox root: {rel_path}") from exc
    return resolved


def _extract_patch_paths(patch_diff: str) -> list[str]:
    """Extract target relative paths from unified diff ``---`` / ``+++`` headers."""
    paths: list[str] = []
    for raw_line in patch_diff.splitlines():
        if raw_line.startswith(("+++ ", "--- ")):
            token = raw_line[4:].split("\t", 1)[0].strip()
            if token in ("", "/dev/null"):
                continue
            if token.startswith(("a/", "b/")):
                token = token[2:]
            if token not in paths:
                paths.append(token)
    return paths


def _safe_rmtree(path: Path) -> bool:
    """Remove ``path`` recursively, repairing 0000 overlayfs workdirs if needed."""
    if not path.exists():
        return True
    try:
        shutil.rmtree(path)
        return not path.exists()
    except OSError:
        logger.debug("retrying rmtree after permission repair for %s", path)
    for dirpath, dirnames, _filenames in os.walk(path, topdown=True):
        for dname in dirnames:
            dpath = os.path.join(dirpath, dname)
            try:
                os.chmod(dpath, 0o700)
            except OSError:
                continue
    shutil.rmtree(path, ignore_errors=True)
    return not path.exists()


def _unmount_overlayfs(mount_point: Path) -> bool:
    """Unmount a user-space OverlayFS mount cleanly, falling back to lazy unmount."""
    if not mount_point.exists():
        return True
    fusermount = shutil.which("fusermount3") or shutil.which("fusermount")
    umount = shutil.which("umount")
    commands: list[list[str]] = []
    if fusermount:
        commands.append([fusermount, "-u", str(mount_point)])
        commands.append([fusermount, "-u", "-z", str(mount_point)])
    if umount:
        commands.append([umount, str(mount_point)])
        commands.append([umount, "-l", str(mount_point)])

    for cmd in commands:
        try:
            proc = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=5.0,
                check=False,
            )
            if proc.returncode == 0 and not os.path.ismount(mount_point):
                return True
        except (OSError, subprocess.SubprocessError) as exc:
            logger.debug("overlayfs unmount command %s failed: %s", cmd[0], exc)
    return not os.path.ismount(mount_point)


@lru_cache(maxsize=1)
def probe_kernel_netns_support() -> bool:
    """Probe once whether unprivileged Linux user+net namespaces (``unshare -r -n``) work."""
    if sys.platform != "linux":
        return False
    unshare_bin = shutil.which("unshare")
    if not unshare_bin:
        return False
    try:
        proc = subprocess.run(
            [unshare_bin, "-r", "-n", "--", "true"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=3.0,
            check=False,
        )
        return proc.returncode == 0
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("unshare -r -n probe failed: %s", exc)
        return False


@lru_cache(maxsize=1)
def _probe_fuse_overlayfs() -> bool:
    """Probe once whether unprivileged ``fuse-overlayfs`` mounts and unmounts cleanly."""
    if sys.platform != "linux":
        return False
    fuse_bin = shutil.which("fuse-overlayfs")
    unmount_bin = shutil.which("fusermount3") or shutil.which("fusermount")
    if not fuse_bin or not unmount_bin:
        return False
    probe_dir = Path(tempfile.mkdtemp(prefix="awmodel-fuseovl-probe-"))
    merged = probe_dir / "merged"
    mounted = False
    try:
        lower = probe_dir / "lower"
        upper = probe_dir / "upper"
        work = probe_dir / "work"
        for d in (lower, upper, work, merged):
            d.mkdir()
        opts = f"lowerdir={lower},upperdir={upper},workdir={work}"
        proc = subprocess.run(
            [fuse_bin, "-o", opts, str(merged)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=3.0,
            check=False,
        )
        if proc.returncode == 0:
            mounted = True
            return True
        return False
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("fuse-overlayfs probe failed: %s", exc)
        return False
    finally:
        if mounted:
            _unmount_overlayfs(merged)
        if not os.path.ismount(merged):
            _safe_rmtree(probe_dir)


@lru_cache(maxsize=1)
def _probe_kernel_overlayfs() -> bool:
    """Probe once whether unprivileged ``unshare -r -m`` + ``mount -t overlay`` works."""
    if sys.platform != "linux":
        return False
    unshare_bin = shutil.which("unshare")
    mount_bin = shutil.which("mount")
    if not unshare_bin or not mount_bin:
        return False
    probe_dir = Path(tempfile.mkdtemp(prefix="awmodel-kernovl-probe-"))
    try:
        lower = probe_dir / "lower"
        upper = probe_dir / "upper"
        work = probe_dir / "work"
        merged = probe_dir / "merged"
        for d in (lower, upper, work, merged):
            d.mkdir()
        script = (
            'mount -t overlay overlay -o "lowerdir=$1,upperdir=$2,workdir=$3" "$4" && umount "$4"'
        )
        proc = subprocess.run(
            [
                unshare_bin,
                "-r",
                "-m",
                "--",
                "sh",
                "-c",
                script,
                "sh",
                str(lower),
                str(upper),
                str(work),
                str(merged),
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=3.0,
            check=False,
        )
        return proc.returncode == 0
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("kernel overlayfs probe failed: %s", exc)
        return False
    finally:
        _safe_rmtree(probe_dir)


@lru_cache(maxsize=1)
def probe_overlayfs_support() -> bool:
    """Probe once whether unprivileged OverlayFS (kernel ``unshare`` or FUSE) is available."""
    return _probe_kernel_overlayfs() or _probe_fuse_overlayfs()


def _collect_eligible_workspace_files(
    src_root: Path,
    *,
    priority_paths: Sequence[str] = (),
    max_files: int = _MAX_SANDBOX_FILES,
    max_bytes: int = _MAX_SANDBOX_BYTES,
) -> tuple[list[tuple[str, Path]], int]:
    """Collect bounded eligible non-symlink workspace files (priority paths first)."""
    selected: list[tuple[str, Path]] = []
    seen: set[str] = set()
    total_bytes = 0

    def _consider(rel_str: str, src_file: Path) -> None:
        nonlocal total_bytes
        if rel_str in seen:
            return
        if not src_file.is_file() or src_file.is_symlink():
            return
        try:
            size = src_file.stat().st_size
        except OSError:
            return
        if len(selected) >= max_files or total_bytes + size > max_bytes:
            return
        seen.add(rel_str)
        selected.append((rel_str, src_file))
        total_bytes += size

    for rel in priority_paths:
        try:
            src_candidate = validate_relative_path(rel, src_root)
        except SandboxPathError:
            continue
        if src_candidate.is_file():
            rel_posix = src_candidate.relative_to(src_root).as_posix()
            _consider(rel_posix, src_candidate)

    for dirpath, dirnames, filenames in os.walk(src_root):
        dirnames[:] = [d for d in sorted(dirnames) if d not in _IGNORED_DIRS]
        cur_dir = Path(dirpath)
        for fname in sorted(filenames):
            if len(selected) >= max_files or total_bytes >= max_bytes:
                return selected, total_bytes
            fpath = cur_dir / fname
            try:
                rel_posix = fpath.relative_to(src_root).as_posix()
            except ValueError:
                continue
            _consider(rel_posix, fpath)

    return selected, total_bytes


def _copy_workspace_reflink(
    src: Path,
    dst: Path,
    *,
    priority_paths: Sequence[str] = (),
    max_files: int = _MAX_SANDBOX_FILES,
    max_bytes: int = _MAX_SANDBOX_BYTES,
) -> tuple[bool, int, int]:
    """Tier-2 CoW materialization using GNU ``cp -a --reflink=auto --parents``."""
    if sys.platform != "linux":
        return False, 0, 0
    cp_bin = shutil.which("cp")
    if not cp_bin:
        return False, 0, 0
    src_root = src.resolve()
    dst_root = dst.resolve()
    if not src_root.is_dir():
        return False, 0, 0
    dst_root.mkdir(parents=True, exist_ok=True)

    selected, total_bytes = _collect_eligible_workspace_files(
        src_root,
        priority_paths=priority_paths,
        max_files=max_files,
        max_bytes=max_bytes,
    )
    if not selected:
        return True, 0, 0

    rel_paths = [rel for rel, _ in selected]
    batch_size = 200
    for idx in range(0, len(rel_paths), batch_size):
        batch = rel_paths[idx : idx + batch_size]
        try:
            proc = subprocess.run(
                [cp_bin, "-a", "--reflink=auto", "--parents", "-t", str(dst_root), "--", *batch],
                cwd=str(src_root),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15.0,
                check=False,
            )
            if proc.returncode != 0:
                logger.debug("cp --reflink=auto fell back to copytree: %s", proc.stderr[:200])
                return False, 0, 0
        except (OSError, subprocess.SubprocessError) as exc:
            logger.debug("cp --reflink=auto failed: %s", exc)
            return False, 0, 0

    return True, len(selected), total_bytes


def _copy_workspace_bounded(
    src: Path,
    dst: Path,
    *,
    priority_paths: Sequence[str] = (),
    max_files: int = _MAX_SANDBOX_FILES,
    max_bytes: int = _MAX_SANDBOX_BYTES,
) -> tuple[int, int]:
    """Copy workspace files into ``dst`` bounded by file count and total bytes."""
    src_root = src.resolve()
    dst_root = dst.resolve()
    selected, total_bytes = _collect_eligible_workspace_files(
        src_root,
        priority_paths=priority_paths,
        max_files=max_files,
        max_bytes=max_bytes,
    )
    for rel_str, src_file in selected:
        target = dst_root / rel_str
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_file, target)
    return len(selected), total_bytes


def _overlay_paths_safe(paths: Sequence[Path]) -> bool:
    """Reject paths containing OverlayFS mount-option delimiters (``,`` or ``:``)."""
    for p in paths:
        s = str(p)
        if "," in s or ":" in s:
            return False
    return True


def _materialize_workspace(
    src_root: Path,
    tmp_dir: Path,
    *,
    priority_paths: Sequence[str] = (),
    allow_kernel_overlay: bool = True,
) -> tuple[Path, str, Path | None, tuple[Path, Path, Path, Path] | None]:
    """Materialize an isolated workspace via 3-tier CoW (overlayfs -> reflink -> copytree).

    Returns ``(universe_dir, cow_backend, fuse_mount_point, kernel_overlay_spec)``.
    """
    # Tier 1: Unprivileged OverlayFS (lowerdir=workspace, upperdir=temp).
    if sys.platform == "linux" and src_root.is_dir() and _overlay_paths_safe((src_root, tmp_dir)):
        if _probe_fuse_overlayfs():
            fuse_bin = shutil.which("fuse-overlayfs")
            if fuse_bin:
                upper = tmp_dir / "upper"
                work = tmp_dir / "work"
                merged = tmp_dir / "merged"
                for d in (upper, work, merged):
                    d.mkdir(parents=True, exist_ok=True)
                opts = f"lowerdir={src_root},upperdir={upper},workdir={work}"
                try:
                    proc = subprocess.run(
                        [fuse_bin, "-o", opts, str(merged)],
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=5.0,
                        check=False,
                    )
                    if proc.returncode == 0:
                        return merged, "overlayfs", merged, None
                    logger.debug("fuse-overlayfs mount failed: %s", proc.stderr.strip()[:200])
                except (OSError, subprocess.SubprocessError) as exc:
                    logger.debug("fuse-overlayfs mount error: %s", exc)

        if allow_kernel_overlay and _probe_kernel_overlayfs():
            upper = tmp_dir / "upper"
            work = tmp_dir / "work"
            merged = tmp_dir / "merged"
            for d in (upper, work, merged):
                d.mkdir(parents=True, exist_ok=True)
            return upper, "overlayfs", None, (src_root, upper, work, merged)

    # Tier 2: GNU cp --reflink=auto on bounded eligible workspace files.
    ws_dir = tmp_dir / "ws"
    ok_reflink, _n_files, _n_bytes = _copy_workspace_reflink(
        src_root,
        ws_dir,
        priority_paths=priority_paths,
    )
    if ok_reflink:
        return ws_dir, "reflink", None, None

    # Clean partial Tier-2 workspace before falling back to Tier 3.
    _safe_rmtree(ws_dir)

    # Tier 3: Bounded pure-Python copytree fallback.
    ws_dir.mkdir(parents=True, exist_ok=True)
    _copy_workspace_bounded(src_root, ws_dir, priority_paths=priority_paths)
    return ws_dir, "copytree", None, None


def _wrap_probe_argv(
    argv: list[str],
    *,
    isolate_network: bool,
    kernel_overlay_spec: tuple[Path, Path, Path, Path] | None = None,
) -> list[str]:
    """Wrap a probe argv with Linux ``unshare`` for kernel netns and/or kernel overlayfs."""
    unshare_bin = shutil.which("unshare") if sys.platform == "linux" else None
    if kernel_overlay_spec is not None and unshare_bin:
        lower, upper, work, merged = kernel_overlay_spec
        flags = ["-r", "-m", "-n"] if isolate_network else ["-r", "-m"]
        mount_and_exec = (
            'mount -t overlay overlay -o "lowerdir=$1,upperdir=$2,workdir=$3" "$4" '
            '&& cd "$4" && shift 4 && exec "$@"'
        )
        return [
            unshare_bin,
            *flags,
            "--",
            "sh",
            "-c",
            mount_and_exec,
            "sh",
            str(lower),
            str(upper),
            str(work),
            str(merged),
            *argv,
        ]
    if isolate_network and unshare_bin:
        return [unshare_bin, "-r", "-n", "--", *argv]
    return argv


def _apply_unified_diff_python(patch_diff: str, universe_dir: Path) -> list[str]:
    """Pure-Python unified diff patcher fallback when ``git apply`` is unavailable."""
    lines = patch_diff.splitlines(keepends=True)
    idx = 0
    total = len(lines)
    applied: list[str] = []

    while idx < total:
        line = lines[idx]
        if not line.startswith("--- "):
            idx += 1
            continue
        if idx + 1 >= total or not lines[idx + 1].startswith("+++ "):
            idx += 1
            continue

        old_raw = line[4:].split("\t", 1)[0].strip()
        new_raw = lines[idx + 1][4:].split("\t", 1)[0].strip()
        idx += 2

        old_path = "" if old_raw == "/dev/null" else re.sub(r"^a/", "", old_raw)
        new_path = "" if new_raw == "/dev/null" else re.sub(r"^b/", "", new_raw)
        rel_target = new_path or old_path
        if not rel_target:
            raise ValueError("patch header missing target path")
        target = validate_relative_path(rel_target, universe_dir)

        hunks: list[tuple[int, int, list[str]]] = []
        while idx < total and not lines[idx].startswith(("--- ", "diff --git ")):
            m = _HUNK_HEADER_RE.match(lines[idx])
            if not m:
                idx += 1
                continue
            old_start = int(m.group(1))
            old_count = int(m.group(2)) if m.group(2) is not None else 1
            idx += 1
            hunk_lines: list[str] = []
            while idx < total and not lines[idx].startswith(("@@ ", "--- ", "diff --git ")):
                hl = lines[idx]
                if hl.startswith((" ", "+", "-", "\\")):
                    hunk_lines.append(hl)
                idx += 1
            hunks.append((old_start, old_count, hunk_lines))

        if not hunks:
            continue

        if old_raw == "/dev/null":
            src_lines: list[str] = []
        else:
            if not target.is_file():
                raise ValueError(f"patch target missing: {rel_target}")
            src_lines = target.read_text(encoding="utf-8", errors="replace").splitlines(
                keepends=True
            )

        out_lines: list[str] = []
        cursor = 0
        for old_start, _old_count, hunk_lines in hunks:
            start_idx = max(0, old_start - 1) if old_start > 0 else 0
            if start_idx > len(src_lines):
                raise ValueError(f"hunk start {old_start} past EOF in {rel_target}")
            out_lines.extend(src_lines[cursor:start_idx])
            pos = start_idx
            for hl in hunk_lines:
                if hl.startswith("\\"):
                    continue
                tag = hl[0]
                body = hl[1:]
                if tag == " ":
                    if pos >= len(src_lines) or src_lines[pos].rstrip("\r\n") != body.rstrip(
                        "\r\n"
                    ):
                        raise ValueError(f"context mismatch in {rel_target} near line {pos + 1}")
                    out_lines.append(src_lines[pos])
                    pos += 1
                elif tag == "-":
                    if pos >= len(src_lines) or src_lines[pos].rstrip("\r\n") != body.rstrip(
                        "\r\n"
                    ):
                        raise ValueError(f"deletion mismatch in {rel_target} near line {pos + 1}")
                    pos += 1
                elif tag == "+":
                    out_lines.append(body)
            cursor = pos
        out_lines.extend(src_lines[cursor:])

        if new_raw == "/dev/null":
            if target.exists():
                target.unlink()
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("".join(out_lines), encoding="utf-8")
        applied.append(rel_target)

    if not applied:
        raise ValueError("patch contained no applicable unified diff hunks")
    return applied


def apply_patch_diff(patch_diff: str, universe_dir: Path) -> tuple[list[str], str]:
    """Validate and apply a unified ``patch_diff`` inside ``universe_dir``."""
    touched = _extract_patch_paths(patch_diff)
    if not touched:
        raise ValueError("patch_diff contains no valid ---/+++ file headers")
    for rel in touched:
        validate_relative_path(rel, universe_dir)

    git_bin = shutil.which("git")
    if git_bin:
        proc = subprocess.run(
            [git_bin, "apply", "--whitespace=nowarn", "-"],
            input=patch_diff,
            cwd=str(universe_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10.0,
            check=False,
        )
        if proc.returncode == 0:
            return touched, "git_apply"
        logger.debug("git apply fell back to python patcher: %s", proc.stderr.strip()[:200])

    applied = _apply_unified_diff_python(patch_diff, universe_dir)
    return applied, "python_patcher"


def _run_sandbox_command(
    kind: str,
    argv: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout_s: float,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            argv,
            cwd=str(cwd),
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            check=False,
        )
        dt = (time.perf_counter() - t0) * 1000.0
        out = proc.stdout.strip()
        err = proc.stderr.strip()
        snippet = (out or err or f"exit={proc.returncode}").splitlines()[-1][:140]
        return {
            "kind": kind,
            "ok": proc.returncode == 0,
            "summary": f"{kind} exit={proc.returncode} ({snippet})",
            "exit_code": proc.returncode,
            "latency_ms": round(dt, 2),
            "stdout": out[:400],
            "stderr": err[:400],
        }
    except subprocess.TimeoutExpired:
        dt = (time.perf_counter() - t0) * 1000.0
        return {
            "kind": kind,
            "ok": False,
            "summary": f"{kind} timed out after {timeout_s}s",
            "exit_code": 124,
            "latency_ms": round(dt, 2),
            "stdout": "",
            "stderr": "timeout",
        }
    except OSError as exc:
        dt = (time.perf_counter() - t0) * 1000.0
        return {
            "kind": kind,
            "ok": False,
            "summary": f"{kind} os error: {exc}",
            "exit_code": -1,
            "latency_ms": round(dt, 2),
            "stdout": "",
            "stderr": str(exc)[:400],
        }


def _default_microsec_screen(payload: str) -> dict[str, Any]:
    """Screen payload with MicroSec (fail closed if screener cannot be loaded)."""
    try:
        from awmodel.verifier import microsec_screen_future

        return microsec_screen_future(payload)
    except (ImportError, RuntimeError, ValueError, TypeError) as exc:
        logger.warning("MicroSec screener unavailable; failing closed: %s", exc)
        return {
            "ok": False,
            "verdict": "BLOCK",
            "findings": [
                {
                    "rule_id": "MSEC-UNAVAILABLE",
                    "matched": str(exc)[:80],
                    "severity": "high",
                }
            ],
        }


def apply_winning_patch(
    cwd: str,
    *,
    patch_diff: str = "",
    file_edits: dict[str, str] | None = None,
    microsec_screen_fn: Callable[[str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Screen with MicroSec + path validation, then atomically apply winning edits/patch."""
    edits = dict(file_edits or {})
    has_patch = bool(patch_diff and patch_diff.strip())
    if not edits and not has_patch:
        return {
            "ok": False,
            "applied_files": [],
            "method": "",
            "error": "no patch_diff or file_edits provided",
        }

    # 1. MicroSec screen BEFORE touching disk (fail closed).
    screen_fn = _default_microsec_screen if microsec_screen_fn is None else microsec_screen_fn
    screen_parts = [patch_diff]
    for rel_p, body in edits.items():
        screen_parts.append(f"{rel_p}\n{body}")
    try:
        ms = screen_fn("\n".join(screen_parts))
    except (RuntimeError, ValueError, TypeError, OSError) as exc:
        return {
            "ok": False,
            "applied_files": [],
            "method": "",
            "error": f"MicroSec screening error (fail closed): {exc}",
            "microsec_verdict": "BLOCK",
            "microsec_findings": [],
        }
    if not isinstance(ms, dict) or ms.get("verdict") != "ALLOW":
        return {
            "ok": False,
            "applied_files": [],
            "method": "",
            "error": "MicroSec blocked winning patch before disk write",
            "microsec_verdict": str(ms.get("verdict", "BLOCK"))
            if isinstance(ms, dict)
            else "BLOCK",
            "microsec_findings": list(ms.get("findings") or []) if isinstance(ms, dict) else [],
        }

    # 2. Strictly validate workspace & all target paths BEFORE touching disk.
    root = Path(cwd).resolve()
    if not root.is_dir():
        return {
            "ok": False,
            "applied_files": [],
            "method": "",
            "error": f"workspace directory does not exist: {cwd}",
        }

    patch_targets: list[str] = []
    try:
        for rel_p in edits:
            validate_relative_path(rel_p, root)
        if has_patch:
            patch_targets = _extract_patch_paths(patch_diff)
            if not patch_targets:
                raise SandboxPathError("patch_diff contains no valid file headers")
            for rel_p in patch_targets:
                validate_relative_path(rel_p, root)
    except SandboxPathError as exc:
        return {
            "ok": False,
            "applied_files": [],
            "method": "",
            "error": str(exc),
        }

    # 3. Stage all edits/patches in an isolated temp dir before mutating cwd.
    all_targets: list[str] = []
    for rel_p in list(edits.keys()) + patch_targets:
        if rel_p not in all_targets:
            all_targets.append(rel_p)

    backups: dict[str, tuple[bool, bytes | None, int | None]] = {}
    stage_dir = Path(tempfile.mkdtemp(prefix="awmodel-apply-"))
    applied_files: list[str] = []
    method = ""
    try:
        for rel_p in all_targets:
            src_file = validate_relative_path(rel_p, root)
            if src_file.is_file():
                orig_bytes = src_file.read_bytes()
                orig_mode = stat.S_IMODE(src_file.stat().st_mode)
                backups[rel_p] = (True, orig_bytes, orig_mode)
                staged_dst = validate_relative_path(rel_p, stage_dir)
                staged_dst.parent.mkdir(parents=True, exist_ok=True)
                staged_dst.write_bytes(orig_bytes)
            else:
                backups[rel_p] = (False, None, None)

        if edits:
            for rel_p, content in edits.items():
                staged_dst = validate_relative_path(rel_p, stage_dir)
                staged_dst.parent.mkdir(parents=True, exist_ok=True)
                staged_dst.write_text(str(content), encoding="utf-8")
                if rel_p not in applied_files:
                    applied_files.append(rel_p)
            method = "file_edits"

        if has_patch:
            try:
                patched, patch_method = apply_patch_diff(patch_diff, stage_dir)
            except (ValueError, OSError, subprocess.SubprocessError) as exc:
                return {
                    "ok": False,
                    "applied_files": [],
                    "method": "",
                    "error": f"patch apply failed: {exc}",
                }
            for p_rel in patched:
                if p_rel not in applied_files:
                    applied_files.append(p_rel)
            method = f"{method}+{patch_method}" if method else patch_method

        # 4. Atomically commit staged files via sibling temp + os.replace with rollback.
        committed: list[str] = []
        try:
            for rel_p in applied_files:
                dest = validate_relative_path(rel_p, root)
                staged_src = validate_relative_path(rel_p, stage_dir)
                if staged_src.exists():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    data = staged_src.read_bytes()
                    fd, tmp_name = tempfile.mkstemp(prefix=".awmodel-tmp-", dir=str(dest.parent))
                    try:
                        with os.fdopen(fd, "wb") as fh:
                            fh.write(data)
                            fh.flush()
                            os.fsync(fh.fileno())
                        _existed, _orig_b, orig_mode = backups.get(rel_p, (False, None, None))
                        if orig_mode is not None:
                            os.chmod(tmp_name, orig_mode)
                        os.replace(tmp_name, dest)
                    except OSError:
                        if os.path.exists(tmp_name):
                            os.unlink(tmp_name)
                        raise
                else:
                    if dest.exists():
                        dest.unlink()
                committed.append(rel_p)
        except OSError as exc:
            # Roll back already-committed files so cwd remains consistent.
            for rel_p in reversed(committed):
                try:
                    dest = validate_relative_path(rel_p, root)
                    existed, orig_bytes, orig_mode = backups.get(rel_p, (False, None, None))
                    if existed and orig_bytes is not None:
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        fd, tmp_name = tempfile.mkstemp(prefix=".awmodel-rb-", dir=str(dest.parent))
                        with os.fdopen(fd, "wb") as fh:
                            fh.write(orig_bytes)
                            fh.flush()
                            os.fsync(fh.fileno())
                        if orig_mode is not None:
                            os.chmod(tmp_name, orig_mode)
                        os.replace(tmp_name, dest)
                    elif dest.exists():
                        dest.unlink()
                except OSError as rb_exc:
                    logger.error("rollback failed for %s: %s", rel_p, rb_exc)
            return {
                "ok": False,
                "applied_files": [],
                "method": "",
                "error": f"atomic commit failed: {exc}",
            }

        return {
            "ok": True,
            "applied_files": applied_files,
            "method": method,
            "microsec_verdict": "ALLOW",
        }
    finally:
        _safe_rmtree(stage_dir)


def run_parallel_universe(
    cwd: str,
    *,
    patch_diff: str = "",
    file_edits: Mapping[str, str] | None = None,
    python_probe: str = "",
    shell_probe: str = "",
    test_cmd: str = "",
    target_paths: Sequence[str] = (),
    allow_shell_probes: bool = True,
    timeout_s: float = 8.0,
    isolate_network: bool = True,
    microsec_screen_fn: Callable[[str], dict[str, Any]] | None = None,
    on_universe_ready: Callable[[Path, list[str]], list[dict[str, Any]]] | None = None,
) -> SandboxReceipt:
    """Execute one candidate future inside an ephemeral parallel-universe copy of ``cwd``."""
    t0 = time.perf_counter()
    universe_id = f"u-{uuid.uuid4().hex[:10]}"
    edits = dict(file_edits or {})

    # 1. MicroSec screen BEFORE touching disk.
    if microsec_screen_fn is not None:
        parts = [patch_diff, python_probe, shell_probe, test_cmd]
        for rel_p, body in edits.items():
            parts.append(f"{rel_p}\n{body}")
        ms = microsec_screen_fn("\n".join(parts))
        if ms.get("verdict") == "BLOCK":
            return SandboxReceipt(
                ok=False,
                universe_id=universe_id,
                microsec_verdict="BLOCK",
                microsec_findings=list(ms.get("findings") or []),
                cleaned_up=True,
                error="MicroSec blocked candidate before sandbox creation",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

    # 2. Pre-validate all file_edits & patch_diff paths strictly BEFORE touching disk.
    src_root = Path(cwd).resolve()
    patch_targets: list[str] = []
    try:
        for rel_p in edits:
            validate_relative_path(rel_p, src_root)
        if patch_diff.strip():
            patch_targets = _extract_patch_paths(patch_diff)
            if not patch_targets:
                raise SandboxPathError("patch_diff contains no valid file headers")
            for rel_p in patch_targets:
                validate_relative_path(rel_p, src_root)
    except SandboxPathError as exc:
        return SandboxReceipt(
            ok=False,
            universe_id=universe_id,
            cleaned_up=True,
            error=str(exc),
            probes=[
                {
                    "kind": "sandbox_path",
                    "ok": False,
                    "summary": str(exc),
                    "exit_code": 1,
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "stdout": "",
                    "stderr": str(exc),
                }
            ],
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    # 3. Determine kernel network-namespace isolation availability.
    use_kernel_netns = bool(isolate_network and probe_kernel_netns_support())
    net_isolated = use_kernel_netns
    isolation_mode = "kernel_netns" if use_kernel_netns else "env_scrub"

    # 4. Create ephemeral universe (3-tier CoW) and guarantee unmount + cleanup in finally.
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"awmodel-{universe_id}-"))
    applied_files: list[str] = []
    patch_applied = False
    patch_method = ""
    probes: list[dict[str, Any]] = []
    error = ""
    cow_backend = "copytree"
    fuse_mount_point: Path | None = None
    kernel_overlay_spec: tuple[Path, Path, Path, Path] | None = None

    try:
        priority = list(target_paths) + list(edits.keys()) + patch_targets
        has_patch_deletions = "+++ /dev/null" in patch_diff
        allow_kernel_overlay = on_universe_ready is None and not has_patch_deletions
        universe_dir, cow_backend, fuse_mount_point, kernel_overlay_spec = _materialize_workspace(
            src_root,
            tmp_dir,
            priority_paths=priority,
            allow_kernel_overlay=allow_kernel_overlay,
        )

        # Apply file_edits first.
        if edits:
            for rel_p, content in edits.items():
                dest = validate_relative_path(rel_p, universe_dir)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(str(content), encoding="utf-8")
                if rel_p not in applied_files:
                    applied_files.append(rel_p)
            patch_applied = True
            patch_method = "file_edits"

        # Apply unified patch_diff if provided.
        if patch_diff.strip():
            # In kernel-only overlay mode, seed base files into upperdir before patching.
            if kernel_overlay_spec is not None:
                for rel_p in patch_targets:
                    base_file = validate_relative_path(rel_p, src_root)
                    upper_dst = validate_relative_path(rel_p, universe_dir)
                    if base_file.is_file() and not upper_dst.exists():
                        upper_dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(base_file, upper_dst)
            try:
                patched, method = apply_patch_diff(patch_diff, universe_dir)
                for p_rel in patched:
                    if p_rel not in applied_files:
                        applied_files.append(p_rel)
                patch_applied = True
                patch_method = f"{patch_method}+{method}" if patch_method else method
            except (ValueError, OSError, subprocess.SubprocessError) as exc:
                error = f"patch apply failed: {exc}"
                probes.append(
                    {
                        "kind": "sandbox_patch",
                        "ok": False,
                        "summary": error[:180],
                        "exit_code": 1,
                        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                        "stdout": "",
                        "stderr": str(exc)[:400],
                    }
                )
                return SandboxReceipt(
                    ok=False,
                    universe_id=universe_id,
                    applied_files=applied_files,
                    patch_applied=False,
                    patch_method=patch_method,
                    probes=probes,
                    cleaned_up=True,
                    error=error,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    cow_backend=cow_backend,
                    net_isolated=net_isolated,
                    isolation_mode=isolation_mode,
                )

        if patch_applied:
            probes.append(
                {
                    "kind": "sandbox_patch",
                    "ok": True,
                    "summary": (
                        f"sandbox applied {len(applied_files)} file(s) via {patch_method} "
                        f"in isolated universe {universe_id}"
                    ),
                    "exit_code": 0,
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "stdout": ", ".join(applied_files[:6]),
                    "stderr": "",
                }
            )

        # Optional caller hook while the ephemeral universe is alive (AST checks, fuzzing, etc.).
        if on_universe_ready is not None:
            hook_probes = on_universe_ready(universe_dir, list(applied_files))
            if hook_probes:
                probes.extend(hook_probes)

        sandbox_env = build_sandbox_env()
        shell_bin = shutil.which("bash") or shutil.which("sh") or "/bin/sh"
        probe_cwd = tmp_dir if kernel_overlay_spec is not None else universe_dir

        if python_probe.strip():
            wrapped = (
                "import os as _os, sys as _sys\n_sys.path.insert(0, _os.getcwd())\n" + python_probe
            )
            py_argv = _wrap_probe_argv(
                [sys.executable, "-I", "-c", wrapped],
                isolate_network=use_kernel_netns,
                kernel_overlay_spec=kernel_overlay_spec,
            )
            probes.append(
                _run_sandbox_command(
                    "python_probe",
                    py_argv,
                    cwd=probe_cwd,
                    env=sandbox_env,
                    timeout_s=timeout_s,
                )
            )

        if shell_probe.strip() and allow_shell_probes:
            sh_argv = _wrap_probe_argv(
                [shell_bin, "-c", shell_probe],
                isolate_network=use_kernel_netns,
                kernel_overlay_spec=kernel_overlay_spec,
            )
            probes.append(
                _run_sandbox_command(
                    "shell_probe",
                    sh_argv,
                    cwd=probe_cwd,
                    env=sandbox_env,
                    timeout_s=timeout_s,
                )
            )

        if test_cmd.strip() and allow_shell_probes:
            tc_argv = _wrap_probe_argv(
                [shell_bin, "-c", test_cmd],
                isolate_network=use_kernel_netns,
                kernel_overlay_spec=kernel_overlay_spec,
            )
            probes.append(
                _run_sandbox_command(
                    "test_cmd",
                    tc_argv,
                    cwd=probe_cwd,
                    env=sandbox_env,
                    timeout_s=timeout_s,
                )
            )

        all_ok = all(bool(p.get("ok")) for p in probes) if probes else patch_applied
        return SandboxReceipt(
            ok=all_ok,
            universe_id=universe_id,
            applied_files=applied_files,
            patch_applied=patch_applied,
            patch_method=patch_method,
            probes=probes,
            cleaned_up=True,
            error=error,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            cow_backend=cow_backend,
            net_isolated=net_isolated,
            isolation_mode=isolation_mode,
        )
    finally:
        if fuse_mount_point is not None:
            unmounted = _unmount_overlayfs(fuse_mount_point)
            if not unmounted and os.path.ismount(fuse_mount_point):
                logger.warning(
                    "overlayfs mount %s still active during cleanup; skipping rmtree on mountpoint",
                    fuse_mount_point,
                )
            else:
                _safe_rmtree(tmp_dir)
        else:
            _safe_rmtree(tmp_dir)

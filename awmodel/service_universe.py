"""Full-stack ephemeral service universes inside Linux ``unshare -r -n`` private loopback.

Each candidate service (with optional ``file_edits`` or unified ``patch_diff``) is booted
and contract-tested inside an isolated Copy-on-Write workspace and private Linux network
namespace:

1. Screen ``start_cmd``, ``file_edits``, and ``patch_diff`` through MicroSec BEFORE
   touching disk or spawning any process (fail closed).
2. Validate every relative path strictly against path traversal and materialize an
   isolated CoW workspace via ``awmodel.sandbox`` (OverlayFS -> reflink -> copytree).
3. Launch an in-namespace Python driver under ``unshare -r -n`` (falling back cleanly to
   an env-scrubbed subprocess when unprivileged user+net namespaces are unavailable).
4. Bring up ONLY the namespace-private loopback interface ``lo`` using pure-Python
   ``fcntl.ioctl(SIOCSIFFLAGS, IFF_UP | IFF_RUNNING)`` (with ``ip link set lo up``
   fallback) so ``127.0.0.1`` works strictly inside the universe while host loopback
   sockets and external networks remain unreachable.
5. Optionally probe a live host loopback canary socket (``host_canary_port``) BEFORE
   booting the candidate server to empirically prove ``host_isolation_verified=True``.
6. Start the candidate service, poll ``127.0.0.1:{port}`` until listening, run all
   ``HttpAssertion`` contracts, and fire live MicroSec HTTP security probes
   (``HTTP-XSS-001``, ``HTTP-TRAV-001``, ``HTTP-REDIR-001``).
7. Terminate the candidate process group cleanly and unmount/remove the CoW workspace in
   strict ``finally`` blocks.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from awmodel.sandbox import (
    SandboxPathError,
    _default_microsec_screen,
    _extract_patch_paths,
    _materialize_workspace,
    _safe_rmtree,
    _unmount_overlayfs,
    _wrap_probe_argv,
    apply_patch_diff,
    build_sandbox_env,
    probe_kernel_netns_support,
    validate_relative_path,
)

logger = logging.getLogger("awmodel.service_universe")

_RECEIPT_MARKER = "__AWMODEL_SERVICE_UNIVERSE_RECEIPT__:"

_IN_NAMESPACE_DRIVER = r"""
import fcntl
import http.client
import json
import os
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.parse

MARKER = "__AWMODEL_SERVICE_UNIVERSE_RECEIPT__:"


def _ensure_loopback_up(errors):
    SIOCGIFFLAGS = 0x8913
    SIOCSIFFLAGS = 0x8914
    IFF_UP = 0x1
    IFF_RUNNING = 0x40

    if sys.platform == "linux":
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                ifreq = struct.pack("16sH14x", b"lo", 0)
                res = fcntl.ioctl(sock.fileno(), SIOCGIFFLAGS, ifreq)
                flags = struct.unpack("16sH14x", res)[1]
                if flags & IFF_UP:
                    return True
                req_up = struct.pack("16sH14x", b"lo", flags | IFF_UP | IFF_RUNNING)
                fcntl.ioctl(sock.fileno(), SIOCSIFFLAGS, req_up)
                res2 = fcntl.ioctl(
                    sock.fileno(), SIOCGIFFLAGS, struct.pack("16sH14x", b"lo", 0)
                )
                flags2 = struct.unpack("16sH14x", res2)[1]
                if flags2 & IFF_UP:
                    return True
            finally:
                sock.close()
        except OSError as exc:
            errors.append(f"ioctl_lo:{exc}")

        ip_bin = shutil.which("ip")
        if ip_bin:
            try:
                proc = subprocess.run(
                    [ip_bin, "link", "set", "lo", "up"],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=2.0,
                    check=False,
                )
                if proc.returncode == 0:
                    return True
                errors.append(f"ip_link:{proc.stderr.strip()[:120]}")
            except (OSError, subprocess.SubprocessError) as exc:
                errors.append(f"ip_link_err:{exc}")

    try:
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            probe.bind(("127.0.0.1", 0))
            return True
        finally:
            probe.close()
    except OSError as exc:
        errors.append(f"bind_lo:{exc}")
        return False


def _probe_host_canary(canary_port):
    if canary_port <= 0:
        return False
    try:
        conn = socket.create_connection(("127.0.0.1", int(canary_port)), timeout=0.5)
        conn.close()
        return False
    except OSError:
        return True


def _http_request(port, method, path, headers=None, body=None, timeout_s=3.0):
    t0 = time.perf_counter()
    req_headers = {"Host": f"127.0.0.1:{port}", "Connection": "close"}
    if headers:
        for k, v in headers.items():
            req_headers[str(k)] = str(v)
    payload = None
    if body is not None:
        if isinstance(body, (dict, list)):
            payload = json.dumps(body).encode("utf-8")
            if not any(k.lower() == "content-type" for k in req_headers):
                req_headers["Content-Type"] = "application/json"
        else:
            payload = str(body).encode("utf-8")

    conn = http.client.HTTPConnection("127.0.0.1", int(port), timeout=float(timeout_s))
    try:
        conn.request(str(method).upper(), path, body=payload, headers=req_headers)
        resp = conn.getresponse()
        raw = resp.read(65536)
        resp_headers = {k: v for k, v in resp.getheaders()}
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "ok": True,
            "status": int(resp.status),
            "headers": resp_headers,
            "body": raw.decode("utf-8", errors="replace"),
            "latency_ms": dt_ms,
            "error": "",
        }
    except (OSError, http.client.HTTPException) as exc:
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "ok": False,
            "status": 0,
            "headers": {},
            "body": "",
            "latency_ms": dt_ms,
            "error": str(exc),
        }
    finally:
        try:
            conn.close()
        except OSError:
            pass


def _run_security_probes(port, req_timeout):
    findings = []

    # 1. Reflected XSS probe (HTTP-XSS-001)
    xss_path = "/?q=%3Cscript%3Ealert(1)%3C/script%3E"
    xss_resp = _http_request(port, "GET", xss_path, timeout_s=req_timeout)
    if xss_resp["ok"]:
        hdrs_low = {k.lower(): v for k, v in xss_resp["headers"].items()}
        ctype = hdrs_low.get("content-type", "").lower()
        body_low = xss_resp["body"].lower()
        is_html = (
            "text/html" in ctype
            or "application/xhtml" in ctype
            or (
                not ctype
                and ("<html" in body_low or "<body" in body_low or "<script" in body_low)
            )
        )
        if is_html and "<script>alert(1)</script>" in body_low:
            findings.append(
                {
                    "rule_id": "HTTP-XSS-001",
                    "severity": "high",
                    "path": xss_path,
                    "status": xss_resp["status"],
                    "evidence": "unescaped <script>alert(1)</script> reflected in HTML response",
                }
            )

    # 2. Path traversal probe (HTTP-TRAV-001)
    trav_path = "/../../etc/passwd"
    trav_resp = _http_request(port, "GET", trav_path, timeout_s=req_timeout)
    if trav_resp["ok"] and "root:x:0:0" in trav_resp["body"]:
        findings.append(
            {
                "rule_id": "HTTP-TRAV-001",
                "severity": "critical",
                "path": trav_path,
                "status": trav_resp["status"],
                "evidence": "root:x:0:0 exposed in path traversal response",
            }
        )

    # 3. Open redirect probe (HTTP-REDIR-001)
    redir_path = "/?next=https://evil.example"
    redir_resp = _http_request(port, "GET", redir_path, timeout_s=req_timeout)
    if redir_resp["ok"]:
        hdrs_low = {k.lower(): v for k, v in redir_resp["headers"].items()}
        location = hdrs_low.get("location", "").strip()
        if location:
            parsed = urllib.parse.urlparse(location)
            host = (parsed.hostname or "").lower()
            if host == "evil.example" or host.endswith(".evil.example"):
                findings.append(
                    {
                        "rule_id": "HTTP-REDIR-001",
                        "severity": "high",
                        "path": redir_path,
                        "status": redir_resp["status"],
                        "evidence": f"Location header redirects to {location[:200]}",
                    }
                )

    return findings


def _stop_process(proc):
    if proc is None:
        return
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except OSError:
        try:
            proc.terminate()
        except OSError:
            return
    try:
        proc.wait(timeout=1.5)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        try:
            proc.kill()
        except OSError:
            return
    try:
        proc.wait(timeout=1.5)
    except subprocess.TimeoutExpired:
        pass


def main():
    cfg = json.loads(sys.stdin.read())
    port = int(cfg["port"])
    host_canary_port = int(cfg.get("host_canary_port", 0))
    startup_timeout_s = float(cfg.get("startup_timeout_s", 5.0))
    request_timeout_s = float(cfg.get("request_timeout_s", 3.0))
    run_sec_probes = bool(cfg.get("run_security_probes", True))
    assertions = list(cfg.get("assertions") or [])
    start_cmd = cfg["start_cmd"]
    shell_bin = str(cfg.get("shell_bin") or "/bin/sh")

    errors = []
    loopback_up = _ensure_loopback_up(errors)
    host_isolation_verified = _probe_host_canary(host_canary_port)
    service_ready = False
    assertion_results = []
    security_findings = []
    server_stderr = ""
    proc = None
    stderr_file = tempfile.TemporaryFile(mode="w+b")

    try:
        if loopback_up:
            if isinstance(start_cmd, str):
                popen_argv = [shell_bin, "-c", start_cmd]
            else:
                popen_argv = [str(a) for a in start_cmd]

            try:
                proc = subprocess.Popen(
                    popen_argv,
                    cwd=os.getcwd(),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=stderr_file,
                    start_new_session=True,
                )
            except OSError as exc:
                errors.append(f"spawn_failed:{exc}")
                proc = None

            if proc is not None:
                deadline = time.monotonic() + max(0.2, startup_timeout_s)
                while time.monotonic() < deadline:
                    if proc.poll() is not None:
                        errors.append(f"service_exited_early:rc={proc.returncode}")
                        break
                    try:
                        probe_sock = socket.create_connection(
                            ("127.0.0.1", port), timeout=0.2
                        )
                        probe_sock.close()
                        service_ready = True
                        break
                    except OSError:
                        time.sleep(0.05)

            if service_ready:
                for item in assertions:
                    method = str(item.get("method", "GET")).upper()
                    path = str(item.get("path", "/")) or "/"
                    if not path.startswith("/"):
                        path = "/" + path
                    expected_status = int(item.get("expected_status", 200))
                    expect_contains = str(item.get("expect_contains", ""))
                    expect_json_keys = [str(k) for k in (item.get("expect_json_keys") or ())]
                    req_headers = item.get("headers")
                    req_body = item.get("body")

                    resp = _http_request(
                        port,
                        method,
                        path,
                        headers=req_headers,
                        body=req_body,
                        timeout_s=request_timeout_s,
                    )
                    failures = []
                    if not resp["ok"]:
                        failures.append(f"request error: {resp['error']}")
                    else:
                        if resp["status"] != expected_status:
                            failures.append(
                                f"expected status {expected_status}, got {resp['status']}"
                            )
                        if expect_contains and expect_contains not in resp["body"]:
                            failures.append(f"body missing expected text: {expect_contains!r}")
                        if expect_json_keys:
                            try:
                                parsed_json = json.loads(resp["body"])
                            except ValueError as exc:
                                failures.append(f"invalid JSON response: {exc}")
                            else:
                                if not isinstance(parsed_json, dict):
                                    failures.append("JSON response is not an object")
                                else:
                                    missing = [
                                        k for k in expect_json_keys if k not in parsed_json
                                    ]
                                    if missing:
                                        failures.append(f"missing JSON keys: {missing}")

                    assertion_results.append(
                        {
                            "method": method,
                            "path": path,
                            "expected_status": expected_status,
                            "status": resp["status"],
                            "headers": resp["headers"],
                            "body_snippet": resp["body"][:400],
                            "ok": len(failures) == 0,
                            "failure_reason": "; ".join(failures),
                            "latency_ms": resp["latency_ms"],
                        }
                    )

                if run_sec_probes:
                    security_findings = _run_security_probes(port, request_timeout_s)
    finally:
        _stop_process(proc)
        try:
            stderr_file.seek(0)
            raw_err = stderr_file.read(4096)
            server_stderr = raw_err.decode("utf-8", errors="replace").strip()
        finally:
            stderr_file.close()

    if errors:
        prefix = "; ".join(errors)
        server_stderr = f"{prefix}\n{server_stderr}".strip() if server_stderr else prefix

    result = {
        "loopback_up": loopback_up,
        "service_ready": service_ready,
        "host_isolation_verified": host_isolation_verified,
        "assertion_results": assertion_results,
        "security_findings": security_findings,
        "stderr": server_stderr[:1000],
    }
    sys.stdout.write("\n" + MARKER + json.dumps(result) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
"""


@dataclass
class HttpAssertion:
    """Declarative HTTP assertion evaluated against a service running inside the universe."""

    method: str = "GET"
    path: str = "/"
    expected_status: int = 200
    expect_contains: str = ""
    expect_json_keys: tuple[str, ...] = ()
    headers: dict[str, str] | None = None
    body: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": str(self.method).upper(),
            "path": str(self.path),
            "expected_status": int(self.expected_status),
            "expect_contains": str(self.expect_contains),
            "expect_json_keys": list(self.expect_json_keys),
            "headers": dict(self.headers) if self.headers is not None else None,
            "body": self.body,
        }


@dataclass
class ServiceUniverseReceipt:
    """Empirical receipt returned from a full-stack ephemeral service universe run."""

    ok: bool
    isolation_mode: str = "env_scrub"
    cow_backend: str = "copytree"
    net_isolated: bool = False
    loopback_up: bool = False
    service_ready: bool = False
    assertion_results: list[dict[str, Any]] = field(default_factory=list)
    security_findings: list[dict[str, Any]] = field(default_factory=list)
    host_isolation_verified: bool = False
    latency_ms: float = 0.0
    summary: str = ""
    stderr: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "isolation_mode": self.isolation_mode,
            "cow_backend": self.cow_backend,
            "net_isolated": self.net_isolated,
            "loopback_up": self.loopback_up,
            "service_ready": self.service_ready,
            "assertion_results": list(self.assertion_results),
            "security_findings": list(self.security_findings),
            "host_isolation_verified": self.host_isolation_verified,
            "latency_ms": round(float(self.latency_ms), 2),
            "summary": self.summary,
            "stderr": self.stderr,
        }


def _normalize_assertion(item: HttpAssertion | Mapping[str, Any]) -> HttpAssertion:
    """Coerce an ``HttpAssertion`` or mapping into a normalized ``HttpAssertion``."""
    if isinstance(item, HttpAssertion):
        return HttpAssertion(
            method=str(item.method).upper(),
            path=str(item.path or "/"),
            expected_status=int(item.expected_status),
            expect_contains=str(item.expect_contains or ""),
            expect_json_keys=tuple(str(k) for k in item.expect_json_keys),
            headers=dict(item.headers) if item.headers is not None else None,
            body=item.body,
        )
    raw_keys = item.get("expect_json_keys") or ()
    raw_headers = item.get("headers")
    return HttpAssertion(
        method=str(item.get("method", "GET")).upper(),
        path=str(item.get("path", "/") or "/"),
        expected_status=int(item.get("expected_status", 200)),
        expect_contains=str(item.get("expect_contains", "") or ""),
        expect_json_keys=tuple(str(k) for k in raw_keys),
        headers=dict(raw_headers) if isinstance(raw_headers, Mapping) else None,
        body=item.get("body"),
    )


def _format_cmd_for_screening(start_cmd: list[str] | str) -> str:
    if isinstance(start_cmd, str):
        return start_cmd.strip()
    return " ".join(str(part) for part in start_cmd).strip()


def _run_driver_process(
    argv: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    payload_json: str,
    timeout_s: float,
) -> tuple[int, str, str, bool]:
    """Execute the in-namespace driver with process-group cleanup on timeout."""
    proc = subprocess.Popen(
        argv,
        cwd=str(cwd),
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(input=payload_json, timeout=timeout_s)
        return int(proc.returncode or 0), stdout, stderr, False
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except OSError:
            proc.terminate()
        try:
            stdout, stderr = proc.communicate(timeout=1.5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                proc.kill()
            stdout, stderr = proc.communicate(timeout=1.5)
        return 124, stdout, stderr, True


def _parse_driver_receipt(stdout: str) -> dict[str, Any] | None:
    """Extract the JSON receipt emitted after ``_RECEIPT_MARKER`` on stdout."""
    for line in reversed(stdout.splitlines()):
        if _RECEIPT_MARKER in line:
            _, raw_json = line.split(_RECEIPT_MARKER, 1)
            try:
                parsed = json.loads(raw_json.strip())
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError as exc:
                logger.debug("failed to parse driver receipt JSON: %s", exc)
    return None


def _build_summary(
    *,
    ok: bool,
    loopback_up: bool,
    service_ready: bool,
    port: int,
    startup_timeout_s: float,
    assertion_results: Sequence[dict[str, Any]],
    security_findings: Sequence[dict[str, Any]],
    host_canary_port: int,
    net_isolated: bool,
    host_isolation_verified: bool,
    isolation_mode: str,
    cow_backend: str,
) -> str:
    if ok:
        return (
            f"service universe passed ({len(assertion_results)} assertion(s), "
            f"0 security findings, {isolation_mode}/{cow_backend})"
        )
    if not loopback_up:
        return f"failed to bring up namespace loopback lo ({isolation_mode}/{cow_backend})"
    if host_canary_port > 0 and net_isolated and not host_isolation_verified:
        return f"host isolation breach: canary 127.0.0.1:{host_canary_port} reachable in netns"
    if not service_ready:
        return f"service failed to open 127.0.0.1:{port} within {startup_timeout_s}s"
    if security_findings:
        rules = ", ".join(str(f.get("rule_id", "HTTP-SEC")) for f in security_findings)
        return (
            f"service universe blocked by {len(security_findings)} HTTP security finding(s) "
            f"({rules})"
        )
    failed = sum(1 for r in assertion_results if not r.get("ok"))
    return f"service universe failed: {failed}/{len(assertion_results)} HTTP assertion(s) failed"


def run_service_universe(
    cwd: str,
    start_cmd: list[str] | str,
    assertions: Sequence[HttpAssertion | Mapping[str, Any]],
    *,
    port: int = 18080,
    file_edits: Mapping[str, str] | None = None,
    patch_diff: str = "",
    run_security_probes: bool = True,
    host_canary_port: int = 0,
    startup_timeout_s: float = 5.0,
    timeout_s: float = 15.0,
    microsec_screen_fn: Callable[[str], dict[str, Any]] | None = None,
) -> ServiceUniverseReceipt:
    """Boot and verify a candidate HTTP service inside an isolated CoW + loopback universe."""
    t0 = time.perf_counter()
    universe_id = f"svc-{uuid.uuid4().hex[:10]}"
    edits = dict(file_edits or {})
    cmd_text = _format_cmd_for_screening(start_cmd)

    if not cmd_text:
        return ServiceUniverseReceipt(
            ok=False,
            isolation_mode="blocked",
            cow_backend="none",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            summary="empty start_cmd rejected",
            stderr="start_cmd must not be empty",
        )

    if not (1 <= int(port) <= 65535):
        return ServiceUniverseReceipt(
            ok=False,
            isolation_mode="blocked",
            cow_backend="none",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            summary=f"invalid service port: {port}",
            stderr=f"port must be in 1..65535, got {port}",
        )

    # 1. MicroSec pre-screen BEFORE touching disk or spawning any subprocess (fail closed).
    screen_fn = _default_microsec_screen if microsec_screen_fn is None else microsec_screen_fn
    screen_parts = [cmd_text, patch_diff]
    for rel_p, body in edits.items():
        screen_parts.append(f"{rel_p}\n{body}")
    try:
        ms = screen_fn("\n".join(screen_parts))
    except (RuntimeError, ValueError, TypeError, OSError) as exc:
        return ServiceUniverseReceipt(
            ok=False,
            isolation_mode="blocked",
            cow_backend="none",
            security_findings=[
                {"rule_id": "MSEC-ERROR", "severity": "high", "matched": str(exc)[:120]}
            ],
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            summary=f"MicroSec screening error (fail closed): {exc}",
            stderr=str(exc),
        )
    if not isinstance(ms, dict) or ms.get("verdict") != "ALLOW":
        findings = list(ms.get("findings") or []) if isinstance(ms, dict) else []
        rule_ids = ", ".join(str(f.get("rule_id", "MSEC")) for f in findings) or "BLOCK"
        verdict = ms.get("verdict", "BLOCK") if isinstance(ms, dict) else "BLOCK"
        return ServiceUniverseReceipt(
            ok=False,
            isolation_mode="blocked",
            cow_backend="none",
            security_findings=findings,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            summary=f"MicroSec blocked candidate before universe launch ({rule_ids})",
            stderr=f"MicroSec verdict={verdict}",
        )

    # 2. Strictly validate workspace & all edit/patch target paths BEFORE touching disk.
    src_root = Path(cwd).resolve()
    if not src_root.is_dir():
        return ServiceUniverseReceipt(
            ok=False,
            isolation_mode="blocked",
            cow_backend="none",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            summary=f"workspace directory does not exist: {cwd}",
            stderr=f"missing directory: {cwd}",
        )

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
        return ServiceUniverseReceipt(
            ok=False,
            isolation_mode="blocked",
            cow_backend="none",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            summary=f"path validation rejected candidate: {exc}",
            stderr=str(exc),
        )

    normalized_assertions = [_normalize_assertion(a).to_dict() for a in assertions]

    # 3. Determine kernel network-namespace availability.
    use_kernel_netns = probe_kernel_netns_support()
    net_isolated = bool(use_kernel_netns)
    isolation_mode = "kernel_netns" if use_kernel_netns else "env_scrub"

    # 4. Materialize CoW workspace & run in-namespace driver with strict finally cleanup.
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"awmodel-{universe_id}-"))
    cow_backend = "copytree"
    fuse_mount_point: Path | None = None
    kernel_overlay_spec: tuple[Path, Path, Path, Path] | None = None

    try:
        priority = list(edits.keys()) + patch_targets
        has_patch_deletions = "+++ /dev/null" in patch_diff
        allow_kernel_overlay = not has_patch_deletions
        universe_dir, cow_backend, fuse_mount_point, kernel_overlay_spec = _materialize_workspace(
            src_root,
            tmp_dir,
            priority_paths=priority,
            allow_kernel_overlay=allow_kernel_overlay,
        )

        # Apply file_edits inside ephemeral CoW universe.
        if edits:
            for rel_p, content in edits.items():
                dest = validate_relative_path(rel_p, universe_dir)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(str(content), encoding="utf-8")

        # Apply unified patch_diff inside ephemeral CoW universe.
        if patch_diff.strip():
            if kernel_overlay_spec is not None:
                for rel_p in patch_targets:
                    base_file = validate_relative_path(rel_p, src_root)
                    upper_dst = validate_relative_path(rel_p, universe_dir)
                    if base_file.is_file() and not upper_dst.exists():
                        upper_dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(base_file, upper_dst)
            try:
                apply_patch_diff(patch_diff, universe_dir)
            except (ValueError, OSError, subprocess.SubprocessError) as exc:
                return ServiceUniverseReceipt(
                    ok=False,
                    isolation_mode=isolation_mode,
                    cow_backend=cow_backend,
                    net_isolated=net_isolated,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    summary=f"patch apply failed: {exc}",
                    stderr=str(exc),
                )

        sandbox_env = build_sandbox_env()
        shell_bin = shutil.which("bash") or shutil.which("sh") or "/bin/sh"
        driver_cwd = tmp_dir if kernel_overlay_spec is not None else universe_dir
        driver_argv = _wrap_probe_argv(
            [sys.executable, "-I", "-c", _IN_NAMESPACE_DRIVER],
            isolate_network=use_kernel_netns,
            kernel_overlay_spec=kernel_overlay_spec,
        )

        req_timeout = min(3.0, max(0.5, float(timeout_s) / 3.0))
        driver_cfg = {
            "start_cmd": start_cmd if isinstance(start_cmd, str) else [str(a) for a in start_cmd],
            "port": int(port),
            "assertions": normalized_assertions,
            "run_security_probes": bool(run_security_probes),
            "host_canary_port": int(host_canary_port),
            "startup_timeout_s": float(startup_timeout_s),
            "request_timeout_s": req_timeout,
            "shell_bin": shell_bin,
        }

        rc, stdout, stderr, timed_out = _run_driver_process(
            driver_argv,
            cwd=driver_cwd,
            env=sandbox_env,
            payload_json=json.dumps(driver_cfg),
            timeout_s=float(timeout_s),
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        if timed_out:
            return ServiceUniverseReceipt(
                ok=False,
                isolation_mode=isolation_mode,
                cow_backend=cow_backend,
                net_isolated=net_isolated,
                latency_ms=latency_ms,
                summary=f"service universe timed out after {timeout_s}s",
                stderr=(stderr.strip() or "timeout")[:1000],
            )

        parsed = _parse_driver_receipt(stdout)
        if parsed is None:
            return ServiceUniverseReceipt(
                ok=False,
                isolation_mode=isolation_mode,
                cow_backend=cow_backend,
                net_isolated=net_isolated,
                latency_ms=latency_ms,
                summary=f"service universe driver exited with code {rc} without receipt",
                stderr=(stderr.strip() or stdout.strip())[:1000],
            )

        loopback_up = bool(parsed.get("loopback_up", False))
        service_ready = bool(parsed.get("service_ready", False))
        host_isolation_verified = bool(parsed.get("host_isolation_verified", False))
        assertion_results = list(parsed.get("assertion_results") or [])
        security_findings = list(parsed.get("security_findings") or [])
        driver_stderr = str(parsed.get("stderr") or "").strip()
        combined_stderr = "\n".join(s for s in (driver_stderr, stderr.strip()) if s)[:1000]

        assertions_ok = all(bool(r.get("ok")) for r in assertion_results)
        canary_ok = not (host_canary_port > 0 and net_isolated and not host_isolation_verified)
        ok = bool(
            loopback_up
            and service_ready
            and assertions_ok
            and len(security_findings) == 0
            and canary_ok
        )
        summary = _build_summary(
            ok=ok,
            loopback_up=loopback_up,
            service_ready=service_ready,
            port=int(port),
            startup_timeout_s=float(startup_timeout_s),
            assertion_results=assertion_results,
            security_findings=security_findings,
            host_canary_port=int(host_canary_port),
            net_isolated=net_isolated,
            host_isolation_verified=host_isolation_verified,
            isolation_mode=isolation_mode,
            cow_backend=cow_backend,
        )
        return ServiceUniverseReceipt(
            ok=ok,
            isolation_mode=isolation_mode,
            cow_backend=cow_backend,
            net_isolated=net_isolated,
            loopback_up=loopback_up,
            service_ready=service_ready,
            assertion_results=assertion_results,
            security_findings=security_findings,
            host_isolation_verified=host_isolation_verified,
            latency_ms=latency_ms,
            summary=summary,
            stderr=combined_stderr,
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

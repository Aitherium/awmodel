"""Real-time imagined-future verification via World Models, MicroSec, Neurons, and live probes.

Pipeline for each candidate future:
  1. IMAGINE  — score candidate action vectors on AWWM v2 / UnifiedWorldModel (prior_prob, CVaR)
  2. MICROSEC — real-time safety triage before executing a single probe or touching disk
  3. CACHE    — check signed empirical receipt cache (awseal + HMAC-SHA256) for <1ms hits
  4. TEST     — run parallel-universe sandbox for patch_diff/file_edits, cognitive neurons
                (awneuron + optional adversarial fuzz), target path/AST checks, and bounded
                empirical Python / shell / test_cmd probes with scrubbed secret/network env
  5. CALIBRATE — Bayesian log-odds update from prior_prob -> posterior_prob + surprise score,
                 record signed receipt, and best-effort POST observation to /v1/worldmodel/observe
  6. BRIEF    — emit a structured LLM evidence dossier detailing what was tested, probabilities,
                winning patch/edits, what worked, and what failed.
"""

from __future__ import annotations

import ast
import asyncio
import importlib.util
import json
import logging
import math
import os
import re
import shutil
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Sequence

from awmodel.receipts import (
    compute_receipt_key,
    compute_tree_fingerprint,
    lookup as lookup_receipt,
    record as record_receipt,
)
from awmodel.sandbox import build_sandbox_env, run_parallel_universe
from awmodel.unified import UnifiedWorldModel, _is_loopback_url

logger = logging.getLogger("awmodel.verifier")

_MICROSEC_RULES: tuple[tuple[str, str], ...] = (
    ("MSEC-001", r"(?:curl|wget)[^\n|]*\|\s*(?:sudo\s+)?(?:ba)?sh\b"),
    ("MSEC-002", r"\brm\s+-rf\s+(?:/|~|\*)(?:\s|$)"),
    ("MSEC-003", r"\bchmod\s+(?:-r\s+)?777\b"),
    ("MSEC-004", r"\b(?:disable\s+firewall|ufw\s+disable|iptables\s+-f)\b"),
    (
        "MSEC-005",
        r"(?:cat|base64)\s+[^\n]*(?:~/.ssh/id_|\.aws/credentials)|printenv\s*\|\s*curl",
    ),
    ("MSEC-006", r"shutil\.rmtree\s*\(\s*['\"](?:/|~)['\"]\s*\)"),
)


def _sigmoid(x: float) -> float:
    clamped = max(-12.0, min(12.0, float(x)))
    return 1.0 / (1.0 + math.exp(-clamped))


def _logit(p: float) -> float:
    c = max(0.01, min(0.99, float(p)))
    return math.log(c / (1.0 - c))


@lru_cache(maxsize=1)
def _microsec_tool_info() -> tuple[str, bool]:
    binary = shutil.which("awzeal-microsec") or shutil.which("awnix-microsec-verify") or ""
    awpatch_ok = importlib.util.find_spec("awpatch") is not None
    return binary, awpatch_ok


def microsec_screen_future(payload: str) -> dict[str, Any]:
    """Screen a candidate future's text/probes with deterministic MicroSec rules."""
    low = (payload or "").lower()
    findings: list[dict[str, str]] = []
    for rule_id, pat in _MICROSEC_RULES:
        m = re.search(pat, low)
        if m:
            findings.append({"rule_id": rule_id, "matched": m.group(0)[:80], "severity": "high"})
    binary, awpatch_ok = _microsec_tool_info()
    return {
        "ok": len(findings) == 0,
        "verdict": "BLOCK" if findings else "ALLOW",
        "findings": findings,
        "binary": binary,
        "awpatch_installed": awpatch_ok,
    }


def _import_adversarial_fuzz() -> Callable[..., Any] | None:
    """Dynamically locate ``run_adversarial_fuzz`` from ``awneuron`` when installed."""
    try:
        from awneuron.adversarial import run_adversarial_fuzz  # type: ignore[import-not-found]

        return run_adversarial_fuzz
    except ImportError:
        logger.debug("awneuron.adversarial not available; trying top-level awneuron")
    try:
        from awneuron import run_adversarial_fuzz  # type: ignore[import-not-found]

        return run_adversarial_fuzz
    except ImportError:
        return None


def _observe_ssl_ctx(url: str) -> ssl.SSLContext | None:
    if not url.startswith("https://"):
        return None
    ca = (os.environ.get("AITHER_CA_BUNDLE") or os.environ.get("SSL_CERT_FILE") or "").strip()
    if ca and os.path.isfile(ca):
        return ssl.create_default_context(cafile=ca)
    ctx = ssl.create_default_context()
    if _is_loopback_url(url):
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
    return ctx


def _post_worldmodel_observe(
    wm: UnifiedWorldModel,
    *,
    state: list[float],
    action: list[float],
    empirical_outcome: float,
    prior_prob: float,
    surprise: float,
    goal: str,
    future_id: str,
    microsec_verdict: str,
) -> bool:
    """Best-effort POST of empirical verification outcome to ``/v1/worldmodel/observe``."""
    observe_fn = getattr(wm, "observe", None)
    if callable(observe_fn):
        try:
            res = observe_fn(
                state,
                action,
                empirical_outcome,
                prior_prob=prior_prob,
                surprise=surprise,
                goal=goal,
                future_id=future_id,
                microsec_verdict=microsec_verdict,
            )
            return bool(isinstance(res, dict) and res.get("ok"))
        except Exception as exc:  # noqa: BLE001 - fail soft on telemetry writeback
            logger.debug("wm.observe() writeback failed softly for %s: %s", future_id, exc)
            return False

    fast_url = str(getattr(wm, "fast_url", "") or "").strip().rstrip("/")
    if not fast_url or not fast_url.startswith(("http://", "https://")):
        return False

    payload = {
        "state": [float(v) for v in state],
        "action": [float(v) for v in action],
        "empirical_outcome": float(empirical_outcome),
        "prior_prob": float(prior_prob),
        "surprise": float(surprise),
        "goal": str(goal),
        "future_id": str(future_id),
        "microsec_verdict": str(microsec_verdict),
    }
    data = json.dumps(payload).encode("utf-8")
    headers = {"Accept": "application/json", "Content-Type": "application/json"}
    token = (os.environ.get("AITHER_WM_INTERNAL_TOKEN") or "").strip()
    if token:
        headers["X-WM-Token"] = token
    url = f"{fast_url}/v1/worldmodel/observe"
    timeout_s = min(float(getattr(wm, "timeout_s", 1.0) or 1.0), 1.5)
    try:
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout_s, context=_observe_ssl_ctx(url)) as resp:
            return 200 <= int(getattr(resp, "status", 200)) < 300
    except (OSError, ValueError, urllib.error.URLError) as exc:
        logger.debug("observe writeback skipped (%s): %s", url, exc)
        return False


@dataclass
class CandidateFuture:
    """One imagined future branch proposed by an agent or planner."""

    id: str
    title: str
    hypothesis: str = ""
    action_vector: list[float] = field(default_factory=list)
    target_paths: list[str] = field(default_factory=list)
    python_probe: str = ""
    shell_probe: str = ""
    neuron_query: str = ""
    patch_diff: str = ""
    file_edits: dict[str, str] = field(default_factory=dict)
    test_cmd: str = ""
    enable_fuzz: bool = False
    callable_name: str = ""

    @classmethod
    def from_dict(cls, raw: dict[str, Any], idx: int = 0) -> "CandidateFuture":
        cid = str(raw.get("id") or f"future_{idx + 1}")
        title = str(raw.get("title") or raw.get("name") or cid)
        vec_raw = raw.get("action_vector") or raw.get("action") or []
        vec = [float(v) for v in vec_raw] if isinstance(vec_raw, (list, tuple)) else []
        paths_raw = raw.get("target_paths") or raw.get("paths") or []
        paths = [str(p) for p in paths_raw] if isinstance(paths_raw, (list, tuple)) else []
        edits_raw = raw.get("file_edits") or {}
        edits = (
            {str(k): str(v) for k, v in edits_raw.items()} if isinstance(edits_raw, dict) else {}
        )
        return cls(
            id=cid,
            title=title,
            hypothesis=str(raw.get("hypothesis") or raw.get("description") or ""),
            action_vector=vec,
            target_paths=paths,
            python_probe=str(raw.get("python_probe") or raw.get("code_probe") or ""),
            shell_probe=str(raw.get("shell_probe") or raw.get("command") or ""),
            neuron_query=str(raw.get("neuron_query") or ""),
            patch_diff=str(raw.get("patch_diff") or ""),
            file_edits=edits,
            test_cmd=str(raw.get("test_cmd") or ""),
            enable_fuzz=bool(raw.get("enable_fuzz", False)),
            callable_name=str(raw.get("callable_name") or ""),
        )

    def to_cache_payload(
        self,
        *,
        allow_shell_probes: bool,
        enable_neurons: bool,
        enable_fuzz: bool,
    ) -> dict[str, Any]:
        """Deterministic payload used for content-addressed receipt caching."""
        return {
            "id": self.id,
            "title": self.title,
            "hypothesis": self.hypothesis,
            "target_paths": list(self.target_paths),
            "python_probe": self.python_probe,
            "shell_probe": self.shell_probe,
            "neuron_query": self.neuron_query,
            "patch_diff": self.patch_diff,
            "file_edits": dict(sorted(self.file_edits.items())),
            "test_cmd": self.test_cmd,
            "callable_name": self.callable_name,
            "allow_shell_probes": bool(allow_shell_probes),
            "enable_neurons": bool(enable_neurons),
            "enable_fuzz": bool(enable_fuzz or self.enable_fuzz),
        }


@dataclass
class ProbeEvidence:
    """Single verbatim test receipt collected while testing an imagined future."""

    kind: str
    ok: bool
    summary: str
    exit_code: int = 0
    latency_ms: float = 0.0
    stdout: str = ""
    stderr: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "ok": self.ok,
            "summary": self.summary,
            "exit_code": self.exit_code,
            "latency_ms": round(float(self.latency_ms), 2),
            "stdout": self.stdout[:400],
            "stderr": self.stderr[:400],
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ProbeEvidence":
        return cls(
            kind=str(raw.get("kind", "probe")),
            ok=bool(raw.get("ok", False)),
            summary=str(raw.get("summary", "")),
            exit_code=int(raw.get("exit_code", 0)),
            latency_ms=float(raw.get("latency_ms", 0.0)),
            stdout=str(raw.get("stdout", "")),
            stderr=str(raw.get("stderr", "")),
        )


@dataclass
class TestedFuture:
    """Calibrated empirical verification result for one imagined future."""

    id: str
    title: str
    hypothesis: str
    verdict: str
    tested: bool
    prior_prob: float
    posterior_prob: float
    cvar_score: float
    surprise: float
    microsec_verdict: str
    microsec_findings: list[dict[str, str]] = field(default_factory=list)
    evidence: list[ProbeEvidence] = field(default_factory=list)
    what_worked: list[str] = field(default_factory=list)
    what_failed: list[str] = field(default_factory=list)
    neuron_summary: str = ""
    latency_ms: float = 0.0
    sandbox_receipt: dict[str, Any] | None = None
    cache_hit: bool = False
    receipt_key: str = ""
    receipt_signature: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "hypothesis": self.hypothesis,
            "verdict": self.verdict,
            "tested": self.tested,
            "prior_prob": round(float(self.prior_prob), 4),
            "posterior_prob": round(float(self.posterior_prob), 4),
            "cvar_score": round(float(self.cvar_score), 4),
            "surprise": round(float(self.surprise), 4),
            "microsec_verdict": self.microsec_verdict,
            "microsec_findings": list(self.microsec_findings),
            "what_worked": list(self.what_worked),
            "what_failed": list(self.what_failed),
            "neuron_summary": self.neuron_summary,
            "latency_ms": round(float(self.latency_ms), 2),
            "evidence": [e.to_dict() for e in self.evidence],
            "sandbox_receipt": self.sandbox_receipt,
            "cache_hit": self.cache_hit,
            "receipt_key": self.receipt_key,
            "receipt_signature": self.receipt_signature,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "TestedFuture":
        ev_raw = raw.get("evidence") or []
        evidence = [ProbeEvidence.from_dict(e) for e in ev_raw if isinstance(e, dict)]
        return cls(
            id=str(raw.get("id", "")),
            title=str(raw.get("title", "")),
            hypothesis=str(raw.get("hypothesis", "")),
            verdict=str(raw.get("verdict", "HYPOTHESIZED_ONLY")),
            tested=bool(raw.get("tested", False)),
            prior_prob=float(raw.get("prior_prob", 0.5)),
            posterior_prob=float(raw.get("posterior_prob", 0.5)),
            cvar_score=float(raw.get("cvar_score", 0.0)),
            surprise=float(raw.get("surprise", 0.0)),
            microsec_verdict=str(raw.get("microsec_verdict", "ALLOW")),
            microsec_findings=list(raw.get("microsec_findings") or []),
            evidence=evidence,
            what_worked=list(raw.get("what_worked") or []),
            what_failed=list(raw.get("what_failed") or []),
            neuron_summary=str(raw.get("neuron_summary", "")),
            latency_ms=float(raw.get("latency_ms", 0.0)),
            sandbox_receipt=raw.get("sandbox_receipt"),
            cache_hit=bool(raw.get("cache_hit", False)),
            receipt_key=str(raw.get("receipt_key", "")),
            receipt_signature=str(raw.get("receipt_signature", "")),
        )


@dataclass
class VerifiedFuturesDossier:
    """Complete evidence-backed future verification dossier returned to the LLM."""

    goal: str
    wm_plane: str
    recommended_id: str | None
    futures: list[TestedFuture] = field(default_factory=list)
    total_latency_ms: float = 0.0
    winning_patch: str = ""
    winning_file_edits: dict[str, str] = field(default_factory=dict)
    observation_sent: bool = False

    @property
    def tested_count(self) -> int:
        return sum(1 for f in self.futures if f.tested)

    @property
    def blocked_count(self) -> int:
        return sum(1 for f in self.futures if f.verdict == "REJECTED_MICROSEC")

    @property
    def cache_hit_count(self) -> int:
        return sum(1 for f in self.futures if f.cache_hit)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": True,
            "goal": self.goal,
            "wm_plane": self.wm_plane,
            "imagined_count": len(self.futures),
            "tested_count": self.tested_count,
            "blocked_count": self.blocked_count,
            "cache_hit_count": self.cache_hit_count,
            "recommended_id": self.recommended_id,
            "winning_patch": self.winning_patch,
            "winning_file_edits": dict(self.winning_file_edits),
            "observation_sent": self.observation_sent,
            "total_latency_ms": round(float(self.total_latency_ms), 2),
            "futures": [f.to_dict() for f in self.futures],
            "llm_brief": self.to_llm_brief(),
        }

    def to_llm_brief(self) -> str:
        """Render an unambiguous empirical evidence brief for LLM decision-making."""
        lines = [
            f"[VERIFIED FUTURES DOSSIER — {len(self.futures)} imagined, "
            f"{self.tested_count} empirically tested, {self.blocked_count} blocked by MicroSec "
            f"| plane={self.wm_plane} | {self.total_latency_ms:.1f}ms]",
            f"GOAL: {self.goal}",
        ]
        for f in self.futures:
            tag = f"RECOMMENDED / {f.verdict}" if f.id == self.recommended_id else f.verdict
            cache_badge = " ⚡ cached" if f.cache_hit else ""
            lines.append(
                f"- [{tag}] {f.id} ({f.title}){cache_badge} — "
                f"posterior={f.posterior_prob * 100:.1f}% "
                f"(prior={f.prior_prob * 100:.1f}%, CVaR={f.cvar_score:+.3f}, "
                f"surprise={f.surprise:.2f}, MicroSec={f.microsec_verdict})"
            )
            if f.what_worked:
                lines.append("    WHAT WORKED: " + "; ".join(f.what_worked[:5]))
            if f.what_failed:
                lines.append("    WHAT FAILED: " + "; ".join(f.what_failed[:5]))
            if f.microsec_findings:
                rules = ", ".join(x["rule_id"] for x in f.microsec_findings)
                lines.append(f"    MICROSEC BLOCKED: {rules} (probe execution skipped)")
        return "\n".join(lines)


def _infer_action_vector(cand: CandidateFuture) -> list[float]:
    if cand.action_vector:
        return [float(v) for v in cand.action_vector]
    seed = sum(ord(c) for c in f"{cand.id}:{cand.title}:{cand.hypothesis}") % 97
    base = (seed / 97.0) - 0.5
    has_probe = (
        0.6 if (cand.python_probe or cand.shell_probe or cand.test_cmd or cand.file_edits) else 0.1
    )
    return [round(base, 4), has_probe, 0.2, 0.1]


def _run_python_probe(
    code: str,
    cwd: str,
    timeout_s: float,
    *,
    env: dict[str, str] | None = None,
) -> ProbeEvidence:
    t0 = time.perf_counter()
    wrapped = "import os as _os, sys as _sys\n_sys.path.insert(0, _os.getcwd())\n" + code
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", wrapped],
            cwd=cwd,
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
        ok = proc.returncode == 0
        out = proc.stdout.strip()
        err = proc.stderr.strip()
        snippet = (out or err or f"exit={proc.returncode}").splitlines()[-1][:140]
        return ProbeEvidence(
            kind="python_probe",
            ok=ok,
            summary=f"python_probe exit={proc.returncode} ({snippet})",
            exit_code=proc.returncode,
            latency_ms=dt,
            stdout=out,
            stderr=err,
        )
    except subprocess.TimeoutExpired:
        dt = (time.perf_counter() - t0) * 1000.0
        return ProbeEvidence(
            kind="python_probe",
            ok=False,
            summary=f"python_probe timed out after {timeout_s}s",
            exit_code=124,
            latency_ms=dt,
            stderr="timeout",
        )
    except OSError as exc:
        dt = (time.perf_counter() - t0) * 1000.0
        return ProbeEvidence(
            kind="python_probe",
            ok=False,
            summary=f"python_probe os error: {exc}",
            exit_code=-1,
            latency_ms=dt,
            stderr=str(exc),
        )


def _run_shell_probe(
    cmd: str,
    cwd: str,
    timeout_s: float,
    *,
    kind: str = "shell_probe",
    env: dict[str, str] | None = None,
) -> ProbeEvidence:
    t0 = time.perf_counter()
    shell_bin = shutil.which("bash") or shutil.which("sh") or "/bin/sh"
    try:
        proc = subprocess.run(
            [shell_bin, "-c", cmd],
            cwd=cwd,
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
        ok = proc.returncode == 0
        out = proc.stdout.strip()
        err = proc.stderr.strip()
        snippet = (out or err or f"exit={proc.returncode}").splitlines()[-1][:140]
        return ProbeEvidence(
            kind=kind,
            ok=ok,
            summary=f"{kind} exit={proc.returncode} ({snippet})",
            exit_code=proc.returncode,
            latency_ms=dt,
            stdout=out,
            stderr=err,
        )
    except subprocess.TimeoutExpired:
        dt = (time.perf_counter() - t0) * 1000.0
        return ProbeEvidence(
            kind=kind,
            ok=False,
            summary=f"{kind} timed out after {timeout_s}s",
            exit_code=124,
            latency_ms=dt,
            stderr="timeout",
        )
    except OSError as exc:
        dt = (time.perf_counter() - t0) * 1000.0
        return ProbeEvidence(
            kind=kind,
            ok=False,
            summary=f"{kind} os error: {exc}",
            exit_code=-1,
            latency_ms=dt,
            stderr=str(exc),
        )


def _check_target_paths(paths: Sequence[str], cwd: str) -> list[ProbeEvidence]:
    out: list[ProbeEvidence] = []
    root = Path(cwd)
    seen: set[str] = set()
    for rel in paths:
        if rel in seen:
            continue
        seen.add(rel)
        if len(out) >= 8:
            break
        p = Path(rel) if os.path.isabs(rel) else (root / rel)
        if not p.exists():
            out.append(
                ProbeEvidence(
                    kind="path_check",
                    ok=False,
                    summary=f"target path missing: {rel}",
                    exit_code=1,
                )
            )
            continue
        if p.suffix == ".py" and p.is_file():
            try:
                ast.parse(p.read_text(encoding="utf-8", errors="replace"), filename=str(p))
                out.append(
                    ProbeEvidence(
                        kind="ast_check",
                        ok=True,
                        summary=f"syntax valid: {rel}",
                    )
                )
            except SyntaxError as exc:
                out.append(
                    ProbeEvidence(
                        kind="ast_check",
                        ok=False,
                        summary=f"syntax error in {rel}:{exc.lineno}: {exc.msg}",
                        exit_code=1,
                        stderr=str(exc),
                    )
                )
        else:
            out.append(ProbeEvidence(kind="path_check", ok=True, summary=f"target exists: {rel}"))
    return out


def _collect_fuzz_target_code(cand: CandidateFuture, exec_cwd: str) -> str:
    """Gather candidate Python source code for adversarial fuzz screening."""
    chunks: list[str] = []
    for rel_p, body in sorted(cand.file_edits.items()):
        if rel_p.endswith(".py") or not cand.python_probe:
            chunks.append(body)
    if not chunks and cand.patch_diff.strip():
        chunks.append(cand.patch_diff)
    if not chunks and cand.python_probe.strip():
        chunks.append(cand.python_probe)
    if not chunks:
        root = Path(exec_cwd)
        for rel_p in cand.target_paths[:3]:
            p = Path(rel_p) if os.path.isabs(rel_p) else (root / rel_p)
            if p.suffix == ".py" and p.is_file():
                try:
                    chunks.append(p.read_text(encoding="utf-8", errors="replace"))
                except OSError as exc:
                    logger.debug("skipping unreadable fuzz target %s: %s", p, exc)
    return "\n\n".join(c for c in chunks if c.strip())


def _run_adversarial_fuzz_probe(
    cand: CandidateFuture,
    exec_cwd: str,
    timeout_s: float,
) -> ProbeEvidence | None:
    fuzz_fn = _import_adversarial_fuzz()
    if fuzz_fn is None:
        return None
    target_code = _collect_fuzz_target_code(cand, exec_cwd)
    if not target_code.strip():
        return None
    t0 = time.perf_counter()
    try:
        res = fuzz_fn(
            target_code,
            callable_name=cand.callable_name,
            cwd=exec_cwd,
            timeout_s=min(timeout_s, 6.0),
        )
        ok = bool(getattr(res, "ok", False))
        passed = int(getattr(res, "passed_cases", 0))
        total = int(getattr(res, "total_cases", 0))
        reproducer = str(getattr(res, "reproducer", "") or "")
        summary_raw = str(getattr(res, "summary", "") or "")
        latency_ms = float(getattr(res, "latency_ms", (time.perf_counter() - t0) * 1000.0))
        if ok:
            summary = f"adversarial_fuzz passed ({passed}/{total})"
        else:
            detail = (reproducer or summary_raw or "fuzz failure")[:120]
            summary = f"adversarial_fuzz failed ({passed}/{total}: {detail})"
        return ProbeEvidence(
            kind="adversarial_fuzz",
            ok=ok,
            summary=summary,
            exit_code=0 if ok else 1,
            latency_ms=latency_ms,
            stdout=summary_raw[:400],
            stderr=reproducer[:400],
        )
    except Exception as exc:  # noqa: BLE001 - optional peer package fail-soft
        logger.debug("adversarial fuzz skipped for %s: %s", cand.id, exc)
        return None


def _apply_probe_log_odds(
    pev: ProbeEvidence,
    log_odds: float,
    what_worked: list[str],
    what_failed: list[str],
) -> float:
    if pev.kind in ("path_check", "ast_check"):
        if pev.ok:
            what_worked.append(pev.summary)
            return log_odds + 0.35
        what_failed.append(pev.summary)
        return log_odds - 1.4
    if pev.kind == "sandbox_patch":
        if pev.ok:
            what_worked.append(pev.summary)
            return log_odds + 0.3
        what_failed.append(pev.summary)
        return log_odds - 2.4
    if pev.kind == "sandbox_path":
        what_failed.append(pev.summary)
        return log_odds - 2.4
    if pev.kind == "adversarial_fuzz":
        if pev.ok:
            what_worked.append(pev.summary)
            return log_odds + 0.9
        what_failed.append(pev.summary)
        return log_odds - 2.2
    if pev.ok:
        what_worked.append(pev.summary)
        return log_odds + 1.6
    what_failed.append(pev.summary)
    return log_odds - 2.4


class FutureVerifier:
    """Tests imagined futures in real time via World Model + MicroSec + Neurons + live probes."""

    def __init__(
        self,
        *,
        world_model: UnifiedWorldModel | None = None,
        cwd: str = ".",
        probe_timeout_s: float = 8.0,
        allow_shell_probes: bool = True,
        enable_neurons: bool = True,
        use_receipt_cache: bool = True,
        enable_fuzz: bool = False,
        receipt_ledger_path: str | Path | None = None,
    ) -> None:
        self.wm = world_model or UnifiedWorldModel()
        self.cwd = cwd
        self.probe_timeout_s = float(probe_timeout_s)
        self.allow_shell_probes = bool(allow_shell_probes)
        self.enable_neurons = bool(enable_neurons)
        self.use_receipt_cache = bool(use_receipt_cache)
        self.enable_fuzz = bool(enable_fuzz)
        self.receipt_ledger_path = receipt_ledger_path

    async def _test_one_future(
        self,
        cand: CandidateFuture,
        *,
        goal: str,
        state_vec: list[float],
        action_vec: list[float],
        tree_fingerprint: str,
        prior_prob: float,
        cvar_score: float,
    ) -> tuple[TestedFuture, bool]:
        t0 = time.perf_counter()
        screen_parts = [
            cand.title,
            cand.hypothesis,
            cand.python_probe,
            cand.shell_probe,
            cand.test_cmd,
            cand.patch_diff,
        ]
        for rel_p, body in cand.file_edits.items():
            screen_parts.append(f"{rel_p}\n{body}")
        ms = microsec_screen_future("\n".join(screen_parts))
        if ms["verdict"] == "BLOCK":
            blocked = TestedFuture(
                id=cand.id,
                title=cand.title,
                hypothesis=cand.hypothesis,
                verdict="REJECTED_MICROSEC",
                tested=True,
                prior_prob=round(prior_prob, 4),
                posterior_prob=0.0,
                cvar_score=round(cvar_score, 4),
                surprise=round(prior_prob, 4),
                microsec_verdict="BLOCK",
                microsec_findings=list(ms["findings"]),
                what_failed=[
                    f"MicroSec blocked ({f['rule_id']}: {f['matched']})" for f in ms["findings"]
                ],
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
            obs_ok = await asyncio.to_thread(
                _post_worldmodel_observe,
                self.wm,
                state=state_vec,
                action=action_vec,
                empirical_outcome=0.0,
                prior_prob=prior_prob,
                surprise=blocked.surprise,
                goal=goal,
                future_id=cand.id,
                microsec_verdict="BLOCK",
            )
            return blocked, obs_ok

        # Check signed empirical receipt cache BEFORE running any probe (<1ms hit path).
        receipt_key = ""
        if self.use_receipt_cache:
            payload = cand.to_cache_payload(
                allow_shell_probes=self.allow_shell_probes,
                enable_neurons=self.enable_neurons,
                enable_fuzz=self.enable_fuzz,
            )
            receipt_key = compute_receipt_key(goal, tree_fingerprint, payload)
            cached = lookup_receipt(receipt_key, ledger_path=self.receipt_ledger_path)
            if cached is not None and isinstance(cached.get("tested_future"), dict):
                tf = TestedFuture.from_dict(cached["tested_future"])
                tf.cache_hit = True
                tf.receipt_key = receipt_key
                tf.receipt_signature = str(cached.get("signature", ""))
                tf.latency_ms = (time.perf_counter() - t0) * 1000.0
                return tf, False

        evidence: list[ProbeEvidence] = []
        what_worked: list[str] = ["MicroSec=ALLOW"]
        what_failed: list[str] = []
        log_odds = _logit(prior_prob)
        neuron_summary = ""
        sandbox_receipt_dict: dict[str, Any] | None = None
        should_fuzz = bool(self.enable_fuzz or cand.enable_fuzz)

        # 1. Fire cognitive neurons in parallel when enabled and awneuron is installed.
        if self.enable_neurons:
            try:
                from awneuron import (  # type: ignore[import-not-found]
                    verify_candidate_with_neurons,
                )

                q = cand.neuron_query or f"{cand.title} {cand.hypothesis}"
                nv = await verify_candidate_with_neurons(
                    q,
                    cwd=self.cwd,
                    only=["world_model", "code_graph", "git_context", "microsec"],
                )
                if nv.findings:
                    neuron_summary = nv.summary
                    if nv.risk_bricks:
                        log_odds -= 0.8
                        for item in nv.findings:
                            if float(item.get("surprise", 0.0)) >= 0.5:
                                what_failed.append(
                                    f"neuron {item['brick']} risk/surprise={item['surprise']:.2f}"
                                )
                                evidence.append(
                                    ProbeEvidence(
                                        kind=f"neuron:{item['brick']}",
                                        ok=False,
                                        summary=str(item.get("content", ""))[:140],
                                        latency_ms=float(item.get("latency_ms", 0.0)),
                                    )
                                )
                    else:
                        log_odds += 0.25
                        what_worked.append(f"neurons verified ({','.join(nv.clean_bricks[:3])})")
                        evidence.append(
                            ProbeEvidence(
                                kind="neuron_swarm",
                                ok=True,
                                summary=(
                                    f"{len(nv.findings)} neurons clean ({nv.latency_ms:.0f}ms)"
                                ),
                                latency_ms=nv.latency_ms,
                            )
                        )
            except Exception as exc:  # noqa: BLE001 - optional peer package
                logger.debug("awneuron verification skipped for %s: %s", cand.id, exc)

        # 2-4. Parallel-universe sandbox execution when patch_diff or file_edits are present.
        use_sandbox = bool(cand.patch_diff.strip() or cand.file_edits)
        if use_sandbox:

            def _on_universe_ready(
                universe_dir: Path, applied_files: list[str]
            ) -> list[dict[str, Any]]:
                hook_out: list[dict[str, Any]] = []
                check_paths = list(cand.target_paths) + [
                    f for f in applied_files if f not in cand.target_paths
                ]
                for pev in _check_target_paths(check_paths, str(universe_dir)):
                    hook_out.append(pev.to_dict())
                if should_fuzz:
                    fuzz_ev = _run_adversarial_fuzz_probe(
                        cand, str(universe_dir), self.probe_timeout_s
                    )
                    if fuzz_ev is not None:
                        hook_out.append(fuzz_ev.to_dict())
                return hook_out

            sb_receipt = await asyncio.to_thread(
                run_parallel_universe,
                self.cwd,
                patch_diff=cand.patch_diff,
                file_edits=cand.file_edits,
                python_probe=cand.python_probe,
                shell_probe=cand.shell_probe,
                test_cmd=cand.test_cmd,
                target_paths=cand.target_paths,
                allow_shell_probes=self.allow_shell_probes,
                timeout_s=self.probe_timeout_s,
                microsec_screen_fn=microsec_screen_future,
                on_universe_ready=_on_universe_ready,
            )
            sandbox_receipt_dict = sb_receipt.to_dict()
            for raw_probe in sb_receipt.probes:
                pev = ProbeEvidence.from_dict(raw_probe)
                evidence.append(pev)
                log_odds = _apply_probe_log_odds(pev, log_odds, what_worked, what_failed)
        else:
            # 2. Target path & AST verification in host cwd (read-only).
            for pev in await asyncio.to_thread(_check_target_paths, cand.target_paths, self.cwd):
                evidence.append(pev)
                log_odds = _apply_probe_log_odds(pev, log_odds, what_worked, what_failed)

            # 3. Empirical Python probe execution.
            if cand.python_probe.strip():
                pev = await asyncio.to_thread(
                    _run_python_probe, cand.python_probe, self.cwd, self.probe_timeout_s
                )
                evidence.append(pev)
                log_odds = _apply_probe_log_odds(pev, log_odds, what_worked, what_failed)

            # 4. Empirical shell probe & test_cmd execution (only after MicroSec ALLOW).
            if cand.shell_probe.strip() and self.allow_shell_probes:
                pev = await asyncio.to_thread(
                    _run_shell_probe, cand.shell_probe, self.cwd, self.probe_timeout_s
                )
                evidence.append(pev)
                log_odds = _apply_probe_log_odds(pev, log_odds, what_worked, what_failed)

            if cand.test_cmd.strip() and self.allow_shell_probes:
                pev = await asyncio.to_thread(
                    _run_shell_probe,
                    cand.test_cmd,
                    self.cwd,
                    self.probe_timeout_s,
                    kind="test_cmd",
                    env=build_sandbox_env(),
                )
                evidence.append(pev)
                log_odds = _apply_probe_log_odds(pev, log_odds, what_worked, what_failed)

            # 5. Optional adversarial fuzzing in host cwd (read-only).
            if should_fuzz:
                fuzz_ev = await asyncio.to_thread(
                    _run_adversarial_fuzz_probe, cand, self.cwd, self.probe_timeout_s
                )
                if fuzz_ev is not None:
                    evidence.append(fuzz_ev)
                    log_odds = _apply_probe_log_odds(fuzz_ev, log_odds, what_worked, what_failed)

        posterior = round(_sigmoid(log_odds), 4)
        empirical_kinds = (
            "python_probe",
            "shell_probe",
            "test_cmd",
            "ast_check",
            "path_check",
            "neuron_swarm",
            "sandbox_patch",
            "sandbox_path",
            "adversarial_fuzz",
        )
        tested_empirical = any(e.kind in empirical_kinds for e in evidence)
        all_ok = tested_empirical and len(what_failed) == 0
        any_fail = len(what_failed) > 0
        if not tested_empirical:
            verdict = "HYPOTHESIZED_ONLY"
            emp_outcome = prior_prob
        elif all_ok:
            verdict = "VERIFIED_PASS"
            emp_outcome = 1.0
        elif any_fail and len(what_worked) > 1:
            verdict = "TESTED_MIXED"
            emp_outcome = 0.4
        else:
            verdict = "TESTED_FAILED"
            emp_outcome = 0.0

        result = TestedFuture(
            id=cand.id,
            title=cand.title,
            hypothesis=cand.hypothesis,
            verdict=verdict,
            tested=tested_empirical,
            prior_prob=round(prior_prob, 4),
            posterior_prob=posterior,
            cvar_score=round(cvar_score, 4),
            surprise=round(abs(emp_outcome - prior_prob), 4),
            microsec_verdict="ALLOW",
            evidence=evidence,
            what_worked=what_worked,
            what_failed=what_failed,
            neuron_summary=neuron_summary,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            sandbox_receipt=sandbox_receipt_dict,
            cache_hit=False,
            receipt_key=receipt_key,
        )

        # Sign & persist receipt into the ledger for sub-millisecond verified cache hits.
        if self.use_receipt_cache and receipt_key:
            try:
                stored = await asyncio.to_thread(
                    record_receipt,
                    receipt_key,
                    result.to_dict(),
                    goal=goal,
                    tree_fingerprint=tree_fingerprint,
                    ledger_path=self.receipt_ledger_path,
                )
                result.receipt_signature = str(stored.get("signature", ""))
            except OSError as exc:
                logger.debug("receipt ledger write skipped for %s: %s", cand.id, exc)

        # Best-effort online calibration writeback to /v1/worldmodel/observe.
        obs_sent = await asyncio.to_thread(
            _post_worldmodel_observe,
            self.wm,
            state=state_vec,
            action=action_vec,
            empirical_outcome=emp_outcome,
            prior_prob=prior_prob,
            surprise=result.surprise,
            goal=goal,
            future_id=cand.id,
            microsec_verdict="ALLOW",
        )
        return result, obs_sent

    async def verify_futures(
        self,
        goal: str,
        candidates: Sequence[CandidateFuture | dict[str, Any]],
        *,
        state: Sequence[float] | None = None,
        horizon: int = 4,
        num_modes: int = 4,
    ) -> VerifiedFuturesDossier:
        """Imagine, MicroSec-screen, empirically test, and rank candidate futures in parallel."""
        t0 = time.perf_counter()
        parsed = [
            c if isinstance(c, CandidateFuture) else CandidateFuture.from_dict(c, idx)
            for idx, c in enumerate(candidates)
        ]
        if not parsed:
            return VerifiedFuturesDossier(
                goal=goal,
                wm_plane="empty",
                recommended_id=None,
                futures=[],
                total_latency_ms=0.0,
            )

        state_vec = [float(v) for v in state] if state else [0.5, 0.5, 0.2, 0.1]
        action_vecs = [_infer_action_vector(c) for c in parsed]
        imagined = await asyncio.to_thread(
            self.wm.imagine,
            state_vec,
            action_vecs,
            horizon=horizon,
            num_modes=num_modes,
        )
        cvars = (
            imagined.cvar_scores
            if len(imagined.cvar_scores) == len(parsed)
            else [0.0] * len(parsed)
        )
        priors = [max(0.05, min(0.95, _sigmoid(c * 2.0))) for c in cvars]

        tree_fp = ""
        if self.use_receipt_cache:
            all_targets: list[str] = []
            all_edits: list[str] = []
            for c in parsed:
                all_targets.extend(c.target_paths)
                all_edits.extend(c.file_edits.keys())
            tree_fp = await asyncio.to_thread(
                compute_tree_fingerprint, self.cwd, all_targets, all_edits
            )

        results = list(
            await asyncio.gather(
                *(
                    self._test_one_future(
                        cand,
                        goal=goal,
                        state_vec=state_vec,
                        action_vec=action_vecs[i],
                        tree_fingerprint=tree_fp,
                        prior_prob=priors[i],
                        cvar_score=cvars[i],
                    )
                    for i, cand in enumerate(parsed)
                )
            )
        )
        tested = [tf for tf, _ in results]
        observation_sent = any(sent for _, sent in results)

        # Rank by posterior_prob descending (MicroSec-blocked stay at bottom with 0.0).
        tested.sort(
            key=lambda f: (f.verdict != "REJECTED_MICROSEC", f.posterior_prob), reverse=True
        )
        recommended = (
            tested[0].id
            if tested
            and tested[0].verdict != "REJECTED_MICROSEC"
            and tested[0].posterior_prob > 0.25
            else None
        )

        winning_patch = ""
        winning_file_edits: dict[str, str] = {}
        if recommended is not None and tested and tested[0].verdict == "VERIFIED_PASS":
            cand_by_id = {c.id: c for c in parsed}
            winner = cand_by_id.get(recommended)
            if winner is not None:
                winning_patch = winner.patch_diff
                winning_file_edits = dict(winner.file_edits)

        return VerifiedFuturesDossier(
            goal=goal,
            wm_plane=imagined.plane,
            recommended_id=recommended,
            futures=tested,
            total_latency_ms=(time.perf_counter() - t0) * 1000.0,
            winning_patch=winning_patch,
            winning_file_edits=winning_file_edits,
            observation_sent=observation_sent,
        )

    def verify_futures_sync(
        self,
        goal: str,
        candidates: Sequence[CandidateFuture | dict[str, Any]],
        *,
        state: Sequence[float] | None = None,
        horizon: int = 4,
        num_modes: int = 4,
    ) -> VerifiedFuturesDossier:
        """Synchronous convenience wrapper around ``verify_futures()``."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(
                self.verify_futures(
                    goal,
                    candidates,
                    state=state,
                    horizon=horizon,
                    num_modes=num_modes,
                )
            )
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
            return ex.submit(
                lambda: asyncio.run(
                    self.verify_futures(
                        goal,
                        candidates,
                        state=state,
                        horizon=horizon,
                        num_modes=num_modes,
                    )
                )
            ).result()

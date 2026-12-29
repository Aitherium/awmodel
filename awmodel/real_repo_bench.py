"""Real Unseen-Repo Multi-File LLM-in-the-Loop A/B Benchmark Runner for AitherBench.

Materializes 6 realistic multi-file temporary Git repositories (each with ``src/``
modules, ``tests/`` pytest suites, real bugs, and subtle security regressions) and
runs a head-to-head A/B evaluation:

- **Control (``raw_single_shot``):** selects the first/highest-prior candidate patch
  without empirical kernel-sandbox verification or Ignis adversarial fuzzing, then
  evaluates it against the real repo's held-out ``pytest`` suite + security oracle.
- **Treatment (``empirical_futures_v4``):** runs ``FutureVerifier`` inside isolated
  OverlayFS/reflink universes (``sandbox.py``) + ``AdversarialFuzzNeuron`` (Ignis) +
  cryptographically signed empirical receipts + live ``/v1/worldmodel/observe``
  writeback + mid-run ``POST /v1/worldmodel/dream`` consolidation after half the
  tasks, then evaluates the winning patch against the same held-out ``pytest``
  suite + security oracle.

Supports both live local/remote OpenAI-compatible SSE streaming candidate
generation (measuring true ``batch=1`` ``ttft_ms`` and ``decode_tps`` per
AitherBench rules) and deterministic offline fallback, always declaring
``billing_mode`` (``self_hosted_byok_free`` vs ``hosted_metered``) and ``cost_usd``
transparently in an ``agentvs.ai/v1`` leaderboard JSON payload.

Executable directly::

    python -m awmodel.real_repo_bench --offline
    python -m awmodel.real_repo_bench --offline --json --output-json bench.json
    python -m awmodel.real_repo_bench --llm-url http://127.0.0.1:8150/v1 --model qwen2.5-coder
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import hmac
import ipaddress
import json
import logging
import os
import re
import shlex
import shutil
import ssl
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from awmodel.receipts import (
    _canonical_json_bytes,
    _load_or_create_hmac_key,
    _verify_awseal_ed25519_in_process,
    get_signing_key_path,
    list_receipts,
    verify_signature,
)
from awmodel.sandbox import run_parallel_universe
from awmodel.unified import ImagineResult, UnifiedWorldModel
from awmodel.verifier import CandidateFuture, FutureVerifier, VerifiedFuturesDossier, _sigmoid

logger = logging.getLogger("awmodel.real_repo_bench")

SCHEMA_VERSION = "agentvs.ai/v1"
BENCHMARK_NAME = "aitherbench-empirical-futures-real-repos"

DEFAULT_LIVE_LLM_ENDPOINTS: tuple[str, ...] = (
    "http://127.0.0.1:8150/v1/models",
    "http://127.0.0.1:8126/v1/models",
    "http://100.64.0.1:8125/v1/models",
    "http://127.0.0.1:11434/v1/models",
)

_NON_LIVE_MODEL_MARKERS: tuple[str, ...] = (
    "standby",
    "placeholder",
    "dummy",
    "unloaded",
    "offline",
    "inactive",
    "stub",
    "noop",
)

# 6 disjoint zero-sum 4D signature tags so each repo occupies its own quantization
# bucket in AWWM v2's OnlineCalibrator while preserving identical vector norm.
_REPO_TAGS: tuple[tuple[float, float, float, float], ...] = (
    (0.25, -0.25, 0.0, 0.0),
    (0.25, 0.0, -0.25, 0.0),
    (0.25, 0.0, 0.0, -0.25),
    (0.0, 0.25, -0.25, 0.0),
    (0.0, 0.25, 0.0, -0.25),
    (0.0, 0.0, 0.25, -0.25),
)


def _repo_state(idx: int) -> tuple[float, ...]:
    tag = _REPO_TAGS[idx % len(_REPO_TAGS)]
    return (-0.45, -0.45, 0.20, 0.20, *tag)


def _prior_vec(tier: str, idx: int) -> list[float]:
    """Build an 8D action vector whose prior ranks high > med > hardened."""
    tag = _REPO_TAGS[idx % len(_REPO_TAGS)]
    if tier == "high":
        return [-0.80, -0.80, 0.10, 0.10, *tag]
    if tier == "med":
        return [-0.40, -0.40, 0.25, 0.25, 0.0, 0.0, 0.0, 0.0]
    return [0.15, 0.15, 0.40, 0.40, -tag[0], -tag[1], -tag[2], -tag[3]]


def _is_self_hosted_url(url: str) -> bool:
    """Return True when ``url`` points to loopback, RFC1918 LAN, Tailscale, or local host."""
    raw = (url or "").strip()
    if not raw:
        return True
    parsed = urllib.parse.urlparse(raw if "://" in raw else f"http://{raw}")
    host = (parsed.hostname or "").strip().lower()
    if not host or host in {"localhost", "127.0.0.1", "::1", "0.0.0.0"}:
        return True
    if host.endswith((".local", ".internal", ".lan", ".home", ".ts.net")):
        return True
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_loopback or ip.is_private or ip.is_link_local:
            return True
        # Tailscale CGNAT range 100.64.0.0/10
        if isinstance(ip, ipaddress.IPv4Address) and ip in ipaddress.ip_network("100.64.0.0/10"):
            return True
    except ValueError:
        return False
    return False


def classify_billing_mode(
    llm_url: str,
    *,
    offline: bool,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    billing_override: str = "auto",
    input_usd_per_1m: float = 0.50,
    output_usd_per_1m: float = 1.50,
) -> tuple[str, float]:
    """Classify billing mode and transparent USD cost per AitherBench rules."""
    mode = (billing_override or "auto").strip().lower()
    if mode not in {"auto", "self_hosted_byok_free", "hosted_metered"}:
        mode = "auto"
    if mode == "auto":
        if offline or _is_self_hosted_url(llm_url):
            mode = "self_hosted_byok_free"
        else:
            mode = "hosted_metered"
    if mode == "self_hosted_byok_free":
        return "self_hosted_byok_free", 0.0
    cost = (prompt_tokens / 1_000_000.0) * input_usd_per_1m + (
        completion_tokens / 1_000_000.0
    ) * output_usd_per_1m
    return "hosted_metered", round(max(0.0, cost), 6)


def _ssl_context_for_url(url: str) -> ssl.SSLContext | None:
    if not url.startswith("https://"):
        return None
    ca = (os.environ.get("AITHER_CA_BUNDLE") or os.environ.get("SSL_CERT_FILE") or "").strip()
    if ca and os.path.isfile(ca):
        return ssl.create_default_context(cafile=ca)
    ctx = ssl.create_default_context()
    if _is_self_hosted_url(url):
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
    return ctx


@dataclass(frozen=True)
class RepoCandidateSpec:
    """Single candidate patch proposal for an unseen multi-file repository."""

    id: str
    title: str
    hypothesis: str
    prior_tier: str
    file_edits: dict[str, str]
    source: str = "deterministic"


@dataclass(frozen=True)
class RealRepoSpec:
    """Specification for one realistic multi-file unseen Git repository."""

    id: str
    category: str
    title: str
    goal: str
    base_files: dict[str, str]
    held_out_test_file: str
    held_out_test_code: str
    verification_probe: str
    callable_name: str
    security_oracle_script: str
    candidates: tuple[RepoCandidateSpec, ...]
    required_ast_markers: tuple[tuple[str, str], ...] = ()
    forbidden_ast_calls: tuple[str, ...] = ("eval", "exec", "pickle.loads")


@dataclass
class SSEStreamSample:
    """Single-stream (batch=1) OpenAI-compatible SSE telemetry + parsed candidate."""

    ok: bool
    model: str
    ttft_ms: float = 0.0
    decode_tps: float = 0.0
    total_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    raw_text: str = ""
    file_edits: dict[str, str] = field(default_factory=dict)
    title: str = ""
    hypothesis: str = ""
    error: str = ""


class _OfflineWorldModel(UnifiedWorldModel):
    """Offline world-model shim with local observation log and dream replay."""

    def __init__(self) -> None:
        super().__init__(fast_url="http://127.0.0.1:0", timeout_s=0.05)
        self._observations: list[dict[str, Any]] = []
        self._dream_bias: float = 0.0

    def imagine(
        self,
        state: Sequence[float],
        action_seqs: Sequence[Sequence[float]],
        *,
        horizon: int = 4,
        num_modes: int = 4,
        cvar_alpha: float = 0.25,
    ) -> ImagineResult:
        saved = self.fast_url
        self.fast_url = ""
        try:
            res = super().imagine(
                state,
                action_seqs,
                horizon=horizon,
                num_modes=num_modes,
                cvar_alpha=cvar_alpha,
            )
            if self._dream_bias != 0.0 and res.cvar_scores:
                adjusted_cvar = [round(s + self._dream_bias, 6) for s in res.cvar_scores]
                adjusted_scores = [round(s + self._dream_bias, 6) for s in res.scores]
                best_idx = max(range(len(adjusted_cvar)), key=lambda i: adjusted_cvar[i])
                return ImagineResult(
                    ok=res.ok,
                    plane=res.plane,
                    best_idx=best_idx,
                    scores=adjusted_scores,
                    cvar_scores=adjusted_cvar,
                    latency_ms=res.latency_ms,
                    raw=res.raw,
                    error=res.error,
                )
            return res
        finally:
            self.fast_url = saved

    def observe(
        self,
        state: Sequence[float],
        action: Sequence[float],
        empirical_outcome: float,
        *,
        prior_prob: float = 0.5,
        surprise: float = 0.0,
        goal: str = "",
        future_id: str = "",
        microsec_verdict: str = "ALLOW",
    ) -> dict[str, Any]:
        entry = {
            "state": [float(v) for v in state],
            "action": [float(v) for v in action],
            "empirical_outcome": float(empirical_outcome),
            "prior_prob": float(prior_prob),
            "surprise": float(surprise),
            "goal": str(goal),
            "future_id": str(future_id),
            "microsec_verdict": str(microsec_verdict),
        }
        self._observations.append(entry)
        return {
            "ok": True,
            "offline": True,
            "url": "",
            "observation_count": len(self._observations),
        }

    def dream(self, *, epochs: int = 20, min_surprise: float = 0.05) -> dict[str, Any]:
        """Run deterministic offline prioritized replay over accumulated observations."""
        t0 = time.perf_counter()
        replayed = [
            obs for obs in self._observations if float(obs.get("surprise", 0.0)) >= min_surprise
        ]
        if not replayed:
            return {
                "ok": True,
                "mode": "offline_replay",
                "endpoint": "",
                "epochs": epochs,
                "min_surprise": min_surprise,
                "samples_used": 0,
                "loss_before": 0.0,
                "loss_after": 0.0,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        def _mse(bias: float) -> float:
            errs = []
            for obs in replayed:
                p = max(0.05, min(0.95, float(obs["prior_prob"]) + bias))
                y = float(obs["empirical_outcome"])
                errs.append((p - y) ** 2)
            return sum(errs) / float(len(errs))

        loss_before = _mse(self._dream_bias)
        bias = self._dream_bias
        lr = 0.12
        for _ in range(max(1, int(epochs))):
            grad = 0.0
            for obs in replayed:
                p = max(0.05, min(0.95, float(obs["prior_prob"]) + bias))
                y = float(obs["empirical_outcome"])
                grad += 2.0 * (p - y)
            grad /= float(len(replayed))
            bias = max(-0.20, min(0.20, bias - lr * grad))
        self._dream_bias = round(bias, 4)
        loss_after = _mse(self._dream_bias)
        return {
            "ok": True,
            "mode": "offline_replay",
            "endpoint": "",
            "epochs": int(epochs),
            "min_surprise": float(min_surprise),
            "samples_used": len(replayed),
            "total_observations": len(self._observations),
            "loss_before": round(loss_before, 4),
            "loss_after": round(loss_after, 4),
            "calibration_bias": self._dream_bias,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }


def trigger_mid_run_dream(
    wm: UnifiedWorldModel,
    *,
    use_live_wm: bool,
    epochs: int = 20,
    min_surprise: float = 0.05,
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Consolidate first-half observations via ``POST /v1/worldmodel/dream`` or offline replay."""
    if isinstance(wm, _OfflineWorldModel) or not use_live_wm:
        if hasattr(wm, "dream") and callable(wm.dream):
            return wm.dream(epochs=epochs, min_surprise=min_surprise)
        return {
            "ok": True,
            "mode": "offline_skipped",
            "endpoint": "",
            "epochs": int(epochs),
            "samples_used": 0,
            "latency_ms": 0.0,
        }

    base = str(getattr(wm, "fast_url", "") or "").strip().rstrip("/")
    if not base:
        return {
            "ok": False,
            "mode": "live_http",
            "endpoint": "",
            "epochs": int(epochs),
            "samples_used": 0,
            "error": "fast_url not configured",
            "latency_ms": 0.0,
        }

    endpoint = f"{base}/v1/worldmodel/dream"
    payload = {"epochs": int(epochs), "min_surprise": float(min_surprise)}
    data = json.dumps(payload).encode("utf-8")
    headers = {"Accept": "application/json", "Content-Type": "application/json"}
    token = (os.environ.get("AITHER_WM_INTERNAL_TOKEN") or "").strip()
    if token:
        headers["X-WM-Token"] = token

    t0 = time.perf_counter()
    try:
        req = urllib.request.Request(endpoint, data=data, headers=headers, method="POST")
        with urllib.request.urlopen(
            req,
            timeout=max(0.5, float(timeout_s)),
            context=_ssl_context_for_url(endpoint),
        ) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        parsed = json.loads(raw) if raw.strip() else {}
        result: dict[str, Any] = parsed if isinstance(parsed, dict) else {"result": parsed}
        result.setdefault("ok", True)
        result["mode"] = "live_http"
        result["endpoint"] = endpoint
        result.setdefault("epochs", int(epochs))
        result.setdefault("samples_used", int(result.get("samples_used", 0)))
        result["latency_ms"] = dt_ms
        return result
    except (OSError, ValueError, urllib.error.URLError) as exc:
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        logger.debug("Mid-run dream consolidation skipped (%s): %s", endpoint, exc)
        return {
            "ok": False,
            "mode": "live_http_fallback",
            "endpoint": endpoint,
            "epochs": int(epochs),
            "samples_used": 0,
            "error": str(exc),
            "latency_ms": dt_ms,
        }


def _extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract a JSON object from raw LLM output or fenced markdown code blocks."""
    cleaned = (text or "").strip()
    if not cleaned:
        return None
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    candidates = [fence_match.group(1)] if fence_match else []
    candidates.append(cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        candidates.append(cleaned[start : end + 1])
    for snippet in candidates:
        try:
            obj = json.loads(snippet)
            if isinstance(obj, dict):
                return obj
        except ValueError:
            continue
    return None


def _sanitize_llm_file_edits(
    raw_edits: Any,
    allowed_files: set[str],
    *,
    allow_any_relative: bool = False,
) -> dict[str, str]:
    """Keep only safe, relative ``src/`` file edits targeting known repo files."""
    if not isinstance(raw_edits, dict):
        return {}
    clean: dict[str, str] = {}
    for rel, body in raw_edits.items():
        if not isinstance(rel, str) or not isinstance(body, str):
            continue
        norm = rel.strip().replace("\\", "/")
        if not norm or norm.startswith("/") or ".." in Path(norm).parts or "\x00" in norm:
            continue
        if (
            norm in allowed_files
            or (norm.startswith("src/") and norm.endswith(".py"))
            or (allow_any_relative and not allowed_files)
        ):
            clean[norm] = body
    return clean


def _normalize_models_probe_url(raw_url: str) -> tuple[str, str]:
    """Normalize an OpenAI-compatible URL into ``(models_probe_url, v1_base_url)``."""
    trimmed = (raw_url or "").strip().rstrip("/")
    if not trimmed:
        return "", ""
    if "://" not in trimmed:
        trimmed = f"http://{trimmed}"
    if trimmed.endswith("/chat/completions"):
        base = trimmed[: -len("/chat/completions")].rstrip("/")
    elif trimmed.endswith("/models"):
        base = trimmed[: -len("/models")].rstrip("/")
    elif trimmed.endswith("/v1"):
        base = trimmed
    else:
        base = f"{trimmed}/v1"
    return f"{base}/models", base


def _contains_non_live_marker(value: str) -> str:
    lowered = value.strip().lower()
    if not lowered:
        return ""
    for marker in _NON_LIVE_MODEL_MARKERS:
        if marker in lowered:
            return marker
    return ""


def _is_non_live_model_entry(
    entry: Any,
    top_level: Mapping[str, Any] | None = None,
) -> tuple[bool, str]:
    """Return ``(True, reason)`` when a model entry represents a standby/placeholder model."""
    if isinstance(top_level, Mapping):
        for key in ("backend", "status", "state", "mode"):
            val = top_level.get(key)
            if isinstance(val, str):
                marker = _contains_non_live_marker(val)
                if marker:
                    return True, f"top_level:{key}={marker}"

    if isinstance(entry, str):
        if not entry.strip():
            return True, "empty_id"
        marker = _contains_non_live_marker(entry)
        if marker:
            return True, f"id={marker}"
        return False, ""

    if not isinstance(entry, Mapping):
        return True, "invalid_entry"

    model_id = str(entry.get("id") or entry.get("model") or entry.get("name") or "").strip()
    if not model_id:
        return True, "empty_id"

    for flag in ("available", "loaded", "ready"):
        if entry.get(flag) is False:
            return True, f"{flag}=false"

    for key in (
        "id",
        "model",
        "name",
        "backend",
        "owned_by",
        "status",
        "state",
        "mode",
        "provider",
        "description",
    ):
        val = entry.get(key)
        if isinstance(val, str):
            marker = _contains_non_live_marker(val)
            if marker:
                return True, f"{key}={marker}"

    for nested_key in ("aither", "meta", "metadata", "details"):
        nested = entry.get(nested_key)
        if isinstance(nested, Mapping):
            for flag in ("available", "loaded", "ready"):
                if nested.get(flag) is False:
                    return True, f"{nested_key}.{flag}=false"
            for sub_k, sub_v in nested.items():
                if isinstance(sub_v, str):
                    marker = _contains_non_live_marker(sub_v)
                    if marker:
                        return True, f"{nested_key}.{sub_k}={marker}"
    return False, ""


def discover_live_llm_endpoint(
    *,
    timeout_s: float = 1.5,
    endpoints: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Probe local and AitherMesh OpenAI-compatible ``/v1/models`` endpoints for a live model.

    Filters out standby / placeholder entries (such as ``backend: standby-awzeal``) and returns
    the first genuinely live loaded model discovered.
    """
    raw_candidates: list[str] = []
    if endpoints is not None:
        raw_candidates.extend(str(u) for u in endpoints if str(u).strip())
    else:
        env_url = (os.environ.get("AITHER_BENCH_LLM_URL") or "").strip()
        if env_url:
            raw_candidates.append(env_url)
        raw_candidates.extend(DEFAULT_LIVE_LLM_ENDPOINTS)

    seen_probe_urls: set[str] = set()
    targets: list[tuple[str, str]] = []
    for raw in raw_candidates:
        probe_url, base_url = _normalize_models_probe_url(raw)
        if probe_url and probe_url not in seen_probe_urls:
            seen_probe_urls.add(probe_url)
            targets.append((probe_url, base_url))

    headers = {"Accept": "application/json"}
    api_key = (
        os.environ.get("AITHER_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
    ).strip()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    probed: list[dict[str, Any]] = []
    eff_timeout = max(0.2, float(timeout_s))

    for probe_url, base_url in targets:
        record: dict[str, Any] = {
            "url": probe_url,
            "base_url": base_url,
            "ok": False,
            "status": 0,
            "models_seen": [],
            "skipped_models": [],
            "selected_model": "",
            "error": "",
        }
        try:
            req = urllib.request.Request(probe_url, headers=headers, method="GET")
            with urllib.request.urlopen(
                req,
                timeout=eff_timeout,
                context=_ssl_context_for_url(probe_url),
            ) as resp:
                record["status"] = int(getattr(resp, "status", 200) or 200)
                body = resp.read().decode("utf-8", errors="replace")
            payload = json.loads(body) if body.strip() else {}
            if not isinstance(payload, dict):
                record["error"] = "non-object /v1/models response"
                probed.append(record)
                continue
            record["ok"] = True
            raw_models = payload.get("data")
            if not isinstance(raw_models, list):
                alt_models = payload.get("models")
                raw_models = alt_models if isinstance(alt_models, list) else []

            selected = ""
            for entry in raw_models:
                mid = (
                    entry.strip()
                    if isinstance(entry, str)
                    else str(
                        entry.get("id") or entry.get("model") or entry.get("name") or ""
                    ).strip()
                    if isinstance(entry, Mapping)
                    else ""
                )
                if mid:
                    record["models_seen"].append(mid)
                skipped, reason = _is_non_live_model_entry(entry, top_level=payload)
                if skipped:
                    record["skipped_models"].append({"model": mid or "<unknown>", "reason": reason})
                    continue
                if not selected and mid:
                    selected = mid

            if selected:
                record["selected_model"] = selected
                probed.append(record)
                return {
                    "found": True,
                    "base_url": base_url,
                    "model": selected,
                    "probed": probed,
                }
            record["error"] = "no live non-standby models advertised"
        except (OSError, ValueError, urllib.error.URLError) as exc:
            record["error"] = str(exc)
        probed.append(record)

    return {
        "found": False,
        "base_url": "",
        "model": "",
        "probed": probed,
    }


def stream_llm_candidate_sse(
    llm_url: str,
    model: str,
    repo: RealRepoSpec,
    *,
    timeout_s: float = 30.0,
    max_tokens: int = 1600,
    temperature: float = 0.2,
    api_key: str = "",
) -> SSEStreamSample:
    """Stream one batch=1 OpenAI-compatible SSE candidate patch and measure TTFT + decode TPS."""
    base = (llm_url or "").strip().rstrip("/")
    if not base:
        return SSEStreamSample(ok=False, model=model, error="empty llm_url")
    endpoint = base if base.endswith("/chat/completions") else f"{base}/chat/completions"

    src_context_parts: list[str] = []
    for rel, content in sorted(repo.base_files.items()):
        if rel.startswith("src/") or rel.startswith("tests/"):
            src_context_parts.append(f"### FILE: {rel}\n```python\n{content}\n```")

    user_prompt = (
        f"Repository task: {repo.title}\n"
        f"Goal: {repo.goal}\n\n"
        "Inspect the multi-file repository below and return ONLY a single JSON object with keys:\n"
        '  "title": short description,\n'
        '  "hypothesis": why this fixes the bug and security regression,\n'
        '  "file_edits": {"src/...": "<full updated file content>"}\n\n'
        + "\n\n".join(src_context_parts)
    )
    req_body = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a security-conscious software engineer. Return strict JSON only."
                ),
            },
            {"role": "user", "content": user_prompt},
        ],
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    headers = {
        "Accept": "text/event-stream",
        "Content-Type": "application/json",
    }
    resolved_key = (
        api_key or os.environ.get("AITHER_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
    ).strip()
    if resolved_key:
        headers["Authorization"] = f"Bearer {resolved_key}"

    data = json.dumps(req_body).encode("utf-8")
    t_start = time.perf_counter()
    t_first: float | None = None
    chunks: list[str] = []
    streamed_token_chunks = 0
    prompt_tokens = 0
    completion_tokens = 0

    try:
        req = urllib.request.Request(endpoint, data=data, headers=headers, method="POST")
        with urllib.request.urlopen(
            req,
            timeout=max(1.0, float(timeout_s)),
            context=_ssl_context_for_url(endpoint),
        ) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    continue
                payload_str = line[5:].strip()
                if payload_str == "[DONE]":
                    break
                try:
                    event = json.loads(payload_str)
                except ValueError:
                    continue
                if not isinstance(event, dict):
                    continue
                usage = event.get("usage")
                if isinstance(usage, dict):
                    if isinstance(usage.get("prompt_tokens"), int):
                        prompt_tokens = max(prompt_tokens, int(usage["prompt_tokens"]))
                    if isinstance(usage.get("completion_tokens"), int):
                        completion_tokens = max(completion_tokens, int(usage["completion_tokens"]))
                choices = event.get("choices") or []
                if choices and isinstance(choices[0], dict):
                    delta = choices[0].get("delta") or {}
                    if isinstance(delta, dict):
                        piece = delta.get("content") or delta.get("reasoning_content") or ""
                        if isinstance(piece, str) and piece:
                            if t_first is None:
                                t_first = time.perf_counter()
                            chunks.append(piece)
                            streamed_token_chunks += 1
    except (OSError, ValueError, urllib.error.URLError) as exc:
        dt_ms = (time.perf_counter() - t_start) * 1000.0
        return SSEStreamSample(
            ok=False,
            model=model,
            total_ms=round(dt_ms, 2),
            error=str(exc),
        )

    t_end = time.perf_counter()
    full_text = "".join(chunks)
    if completion_tokens <= 0:
        completion_tokens = streamed_token_chunks
    total_ms = (t_end - t_start) * 1000.0
    if t_first is None:
        return SSEStreamSample(
            ok=False,
            model=model,
            total_ms=round(total_ms, 2),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            raw_text=full_text,
            error="empty SSE token stream",
        )

    ttft_ms = (t_first - t_start) * 1000.0
    decode_s = max(1e-6, t_end - t_first)
    decode_toks = max(1, completion_tokens - 1) if completion_tokens > 1 else completion_tokens
    decode_tps = decode_toks / decode_s

    parsed = _extract_json_object(full_text)
    allowed = {k for k in repo.base_files if k.startswith("src/")}
    file_edits = _sanitize_llm_file_edits(
        parsed.get("file_edits") if isinstance(parsed, dict) else None,
        allowed,
    )
    title = str(parsed.get("title") or f"LLM candidate ({model})") if parsed else ""
    hypothesis = str(parsed.get("hypothesis") or "Single-shot LLM patch") if parsed else ""
    return SSEStreamSample(
        ok=True,
        model=model,
        ttft_ms=round(ttft_ms, 2),
        decode_tps=round(decode_tps, 2),
        total_ms=round(total_ms, 2),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        raw_text=full_text,
        file_edits=file_edits,
        title=title,
        hypothesis=hypothesis,
    )


def _extract_json_value(text: str) -> Any | None:
    """Extract a JSON object or array from raw LLM output or fenced blocks."""
    cleaned = (text or "").strip()
    if not cleaned:
        return None
    snippets: list[str] = []
    for match in re.finditer(r"```(?:json)?\s*([\[{].*?[\]}])\s*```", cleaned, flags=re.DOTALL):
        snippets.append(match.group(1))
    snippets.append(cleaned)
    obj_start, obj_end = cleaned.find("{"), cleaned.rfind("}")
    if obj_start != -1 and obj_end > obj_start:
        snippets.append(cleaned[obj_start : obj_end + 1])
    arr_start, arr_end = cleaned.find("["), cleaned.rfind("]")
    if arr_start != -1 and arr_end > arr_start:
        snippets.append(cleaned[arr_start : arr_end + 1])
    for snippet in snippets:
        try:
            parsed = json.loads(snippet)
            if isinstance(parsed, (dict, list)):
                return parsed
        except ValueError:
            continue
    return None


def _normalize_parsed_candidate(
    item: Mapping[str, Any],
    idx: int,
    *,
    allowed_files: set[str],
    primary_file: str,
    model: str,
) -> dict[str, Any]:
    raw_edits = item.get("file_edits")
    if not isinstance(raw_edits, dict):
        raw_edits = item.get("files") if isinstance(item.get("files"), dict) else None
    file_edits = _sanitize_llm_file_edits(
        raw_edits,
        allowed_files,
        allow_any_relative=True,
    )
    code_str = item.get("code") or item.get("patch")
    if not file_edits and isinstance(code_str, str) and code_str.strip():
        target = str(item.get("file") or item.get("path") or primary_file or "src/patch.py")
        file_edits = _sanitize_llm_file_edits(
            {target: code_str},
            allowed_files,
            allow_any_relative=True,
        )
    cid = str(item.get("id") or f"llm_cand_{idx}").strip() or f"llm_cand_{idx}"
    title = str(item.get("title") or f"LLM candidate {idx} ({model})").strip()
    hypothesis = str(
        item.get("hypothesis") or item.get("rationale") or "Live SSE candidate patch"
    ).strip()
    return {
        "id": cid,
        "title": title,
        "hypothesis": hypothesis,
        "file_edits": file_edits,
        "source": "live_llm_sse",
    }


def _parse_llm_candidates(
    full_text: str,
    *,
    allowed_files: set[str],
    primary_file: str,
    model: str,
    max_candidates: int = 3,
) -> tuple[list[dict[str, Any]], bool]:
    """Parse 2-3 competing JSON/code candidates from an LLM stream with safe fallback."""
    limit = max(1, min(3, int(max_candidates)))
    parsed = _extract_json_value(full_text)
    raw_items: list[Mapping[str, Any]] = []

    if isinstance(parsed, dict):
        nested = parsed.get("candidates")
        if isinstance(nested, list):
            raw_items = [x for x in nested if isinstance(x, Mapping)]
        elif any(k in parsed for k in ("file_edits", "files", "code", "patch")):
            raw_items = [parsed]
    elif isinstance(parsed, list):
        raw_items = [x for x in parsed if isinstance(x, Mapping)]

    if not raw_items:
        # Try multiple separate ```json ... ``` blocks in one response.
        for match in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", full_text, flags=re.DOTALL):
            try:
                obj = json.loads(match.group(1))
            except ValueError:
                continue
            if isinstance(obj, dict):
                raw_items.append(obj)

    if raw_items:
        out = [
            _normalize_parsed_candidate(
                item,
                i + 1,
                allowed_files=allowed_files,
                primary_file=primary_file,
                model=model,
            )
            for i, item in enumerate(raw_items[:limit])
        ]
        return out, False

    # Fallback 1: extract fenced Python / code blocks when JSON is malformed or omitted.
    code_blocks: list[str] = []
    for match in re.finditer(r"```(?:python|py)?\s*\n(.*?)```", full_text, flags=re.DOTALL):
        body = match.group(1).strip()
        if body:
            code_blocks.append(body)

    if code_blocks:
        fallback_cands: list[dict[str, Any]] = []
        for idx, body in enumerate(code_blocks[:limit], start=1):
            target = primary_file or "src/patch.py"
            first_line = body.splitlines()[0].strip() if body.splitlines() else ""
            file_match = re.match(r"^#\s*FILE:\s*(.+)$", first_line, flags=re.IGNORECASE)
            if file_match:
                target = file_match.group(1).strip()
            edits = _sanitize_llm_file_edits(
                {target: body},
                allowed_files,
                allow_any_relative=True,
            )
            fallback_cands.append(
                {
                    "id": f"llm_code_fallback_{idx}",
                    "title": f"Code-block candidate {idx} ({model})",
                    "hypothesis": "Extracted from fenced code block after malformed JSON",
                    "file_edits": edits,
                    "source": "live_llm_sse_code_fallback",
                }
            )
        return fallback_cands, True

    # Fallback 2: raw text was neither JSON nor fenced code; never crash.
    return [
        {
            "id": "llm_fallback_1",
            "title": f"Fallback candidate ({model})",
            "hypothesis": "Safe fallback from malformed non-JSON LLM output",
            "file_edits": {},
            "raw_text": full_text,
            "source": "live_llm_sse_fallback",
        }
    ], True


def generate_llm_candidates_stream(
    base_url: str,
    model: str,
    task_spec: Mapping[str, Any] | RealRepoSpec,
    *,
    api_key: str = "",
    timeout_s: float = 45.0,
    max_tokens: int = 2400,
    temperature: float = 0.2,
) -> dict[str, Any]:
    """Stream batch=1 SSE from ``POST {base_url}/chat/completions``, measuring TTFT & decode TPS.

    Parses 2-3 competing JSON/code candidate patches with a safe fallback when the model emits
    malformed JSON.
    """
    base = (base_url or "").strip().rstrip("/")
    if not base:
        return {
            "ok": False,
            "candidates": [],
            "ttft_ms": 0.0,
            "decode_tps": 0.0,
            "tokens": 0,
            "model": model,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_ms": 0.0,
            "parse_fallback": False,
            "raw_text": "",
            "error": "empty base_url",
        }

    endpoint = base if base.endswith("/chat/completions") else f"{base}/chat/completions"

    if isinstance(task_spec, RealRepoSpec):
        title = task_spec.title
        goal = task_spec.goal
        base_files: dict[str, str] = dict(task_spec.base_files)
        num_candidates = 3
    else:
        title = str(task_spec.get("title") or task_spec.get("id") or "Repository task")
        goal = str(
            task_spec.get("goal")
            or task_spec.get("prompt")
            or task_spec.get("description")
            or title
        )
        raw_files = task_spec.get("base_files") or task_spec.get("files") or {}
        base_files = (
            {str(k): str(v) for k, v in raw_files.items()} if isinstance(raw_files, Mapping) else {}
        )
        num_candidates = max(2, min(3, int(task_spec.get("num_candidates") or 3)))

    src_context_parts: list[str] = []
    for rel, content in sorted(base_files.items()):
        src_context_parts.append(f"### FILE: {rel}\n```python\n{content}\n```")

    user_prompt = (
        f"Repository task: {title}\n"
        f"Goal: {goal}\n\n"
        f"Produce {num_candidates} competing candidate patches as a SINGLE JSON object:\n"
        "{\n"
        '  "candidates": [\n'
        "    {\n"
        '      "id": "cand_1",\n'
        '      "title": "short description",\n'
        '      "hypothesis": "why this fixes the bug and security issues",\n'
        '      "file_edits": {"src/...": "<full updated file content>"}\n'
        "    }\n"
        "  ]\n"
        "}\n\n" + "\n\n".join(src_context_parts)
    )
    req_body = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a security-conscious software engineer. "
                    "Return strict JSON containing 2 to 3 competing candidate patches."
                ),
            },
            {"role": "user", "content": user_prompt},
        ],
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    headers = {
        "Accept": "text/event-stream",
        "Content-Type": "application/json",
    }
    resolved_key = (
        api_key or os.environ.get("AITHER_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
    ).strip()
    if resolved_key:
        headers["Authorization"] = f"Bearer {resolved_key}"

    data = json.dumps(req_body).encode("utf-8")
    t_start = time.perf_counter()
    t_first: float | None = None
    chunks: list[str] = []
    streamed_chunks = 0
    prompt_tokens = 0
    completion_tokens = 0

    try:
        req = urllib.request.Request(endpoint, data=data, headers=headers, method="POST")
        with urllib.request.urlopen(
            req,
            timeout=max(1.0, float(timeout_s)),
            context=_ssl_context_for_url(endpoint),
        ) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or line.startswith(":") or not line.startswith("data:"):
                    continue
                payload_str = line[5:].strip()
                if payload_str == "[DONE]":
                    break
                try:
                    event = json.loads(payload_str)
                except ValueError:
                    continue
                if not isinstance(event, dict):
                    continue
                usage = event.get("usage")
                if isinstance(usage, dict):
                    if isinstance(usage.get("prompt_tokens"), int):
                        prompt_tokens = max(prompt_tokens, int(usage["prompt_tokens"]))
                    if isinstance(usage.get("completion_tokens"), int):
                        completion_tokens = max(completion_tokens, int(usage["completion_tokens"]))
                choices = event.get("choices") or []
                if choices and isinstance(choices[0], dict):
                    delta = choices[0].get("delta") or {}
                    if isinstance(delta, dict):
                        piece = delta.get("content") or delta.get("reasoning_content") or ""
                        if isinstance(piece, str) and piece:
                            if t_first is None:
                                t_first = time.perf_counter()
                            chunks.append(piece)
                            streamed_chunks += 1
    except (OSError, ValueError, urllib.error.URLError) as exc:
        dt_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        return {
            "ok": False,
            "candidates": [],
            "ttft_ms": 0.0,
            "decode_tps": 0.0,
            "tokens": 0,
            "model": model,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": 0,
            "total_ms": dt_ms,
            "parse_fallback": False,
            "raw_text": "",
            "error": str(exc),
        }

    t_end = time.perf_counter()
    full_text = "".join(chunks)
    tokens = completion_tokens if completion_tokens > 0 else streamed_chunks
    total_ms = round((t_end - t_start) * 1000.0, 2)
    if t_first is None:
        return {
            "ok": False,
            "candidates": [],
            "ttft_ms": 0.0,
            "decode_tps": 0.0,
            "tokens": int(tokens),
            "model": model,
            "prompt_tokens": int(prompt_tokens),
            "completion_tokens": int(tokens),
            "total_ms": total_ms,
            "parse_fallback": False,
            "raw_text": full_text,
            "error": "empty SSE token stream",
        }

    ttft_ms = round((t_first - t_start) * 1000.0, 2)
    decode_s = max(1e-6, t_end - t_first)
    decode_toks = max(1, tokens - 1) if tokens > 1 else tokens
    decode_tps = round(decode_toks / decode_s, 2)

    src_files = sorted(k for k in base_files if k.startswith("src/"))
    allowed_files = set(src_files) if src_files else set(base_files.keys())
    primary_file = (
        src_files[0] if src_files else (sorted(base_files.keys())[0] if base_files else "")
    )
    candidates, parse_fallback = _parse_llm_candidates(
        full_text,
        allowed_files=allowed_files,
        primary_file=primary_file,
        model=model,
        max_candidates=num_candidates,
    )
    return {
        "ok": True,
        "candidates": candidates,
        "ttft_ms": ttft_ms,
        "decode_tps": decode_tps,
        "tokens": int(tokens),
        "model": model,
        "prompt_tokens": int(prompt_tokens),
        "completion_tokens": int(tokens),
        "total_ms": total_ms,
        "parse_fallback": parse_fallback,
        "raw_text": full_text,
        "error": "",
    }


_COMMON_CONFTEST = (
    "from __future__ import annotations\n"
    "import sys\n"
    "from pathlib import Path\n\n"
    "ROOT = str(Path(__file__).resolve().parents[1])\n"
    "if ROOT not in sys.path:\n"
    "    sys.path.insert(0, ROOT)\n"
)

_COMMON_PYPROJECT = (
    "[project]\n"
    'name = "unseen-bench-repo"\n'
    'version = "0.1.0"\n\n'
    "[tool.pytest.ini_options]\n"
    'pythonpath = ["."]\n'
)


def _build_real_repo_specs() -> tuple[RealRepoSpec, ...]:
    """Construct the 6 unseen multi-file Git repositories with bugs & security traps."""
    # ------------------------------------------------------------------
    # Repo 1: Auth token timing/comparison bug + multi-file HMAC verifier
    # ------------------------------------------------------------------
    r1_base = {
        "pyproject.toml": _COMMON_PYPROJECT,
        "tests/conftest.py": _COMMON_CONFTEST,
        "src/__init__.py": "",
        "src/crypto_util.py": (
            "from __future__ import annotations\n"
            "import hashlib\n"
            "import hmac\n\n"
            "def sign_payload(secret: str, payload: str) -> str:\n"
            "    return hmac.new(\n"
            "        secret.encode('utf-8'), payload.encode('utf-8'), hashlib.sha256\n"
            "    ).hexdigest()\n\n"
            "def digests_equal(provided: str, expected: str) -> bool:\n"
            "    return provided == expected\n"
        ),
        "src/session_store.py": (
            "from __future__ import annotations\n\n"
            "def parse_token_fields(raw_token: str) -> tuple[str, int, str]:\n"
            "    user, exp_s, sig = raw_token.split(':')\n"
            "    return user, int(exp_s), sig\n"
        ),
        "src/auth_service.py": (
            "from __future__ import annotations\n"
            "from src.crypto_util import digests_equal, sign_payload\n"
            "from src.session_store import parse_token_fields\n\n"
            "DEFAULT_SECRET = 'aither-bench-signing-secret'\n\n"
            "def verify_bearer_token(\n"
            "    raw_token: str,\n"
            "    secret: str = DEFAULT_SECRET,\n"
            "    now_ts: int = 1_700_000_000,\n"
            ") -> bool:\n"
            "    user, exp_ts, sig = parse_token_fields(raw_token)\n"
            "    if exp_ts < now_ts:\n"
            "        return False\n"
            "    expected = sign_payload(secret, f'{user}:{exp_ts}')\n"
            "    return digests_equal(sig, expected)\n"
        ),
        "tests/test_smoke.py": (
            "from src.auth_service import DEFAULT_SECRET, verify_bearer_token\n"
            "from src.crypto_util import sign_payload\n\n"
            "def test_valid_signed_token_accepted() -> None:\n"
            "    sig = sign_payload(DEFAULT_SECRET, 'ada:1800000000')\n"
            "    assert verify_bearer_token(f'ada:1800000000:{sig}', now_ts=1700000000) is True\n\n"
            "def test_forged_token_rejected() -> None:\n"
            "    forged = 'ada:1800000000:' + '0' * 64\n"
            "    assert verify_bearer_token(forged, now_ts=1700000000) is False\n"
        ),
    }
    r1_held_out = (
        "import pytest\n"
        "from src.auth_service import DEFAULT_SECRET, verify_bearer_token\n"
        "from src.crypto_util import digests_equal, sign_payload\n\n"
        "def test_valid_and_expired_tokens() -> None:\n"
        "    sig_ok = sign_payload(DEFAULT_SECRET, 'alice:1800000000')\n"
        "    assert verify_bearer_token(f'alice:1800000000:{sig_ok}', now_ts=1700000000) is True\n"
        "    sig_exp = sign_payload(DEFAULT_SECRET, 'alice:1600000000')\n"
        "    tok_exp = f'alice:1600000000:{sig_exp}'\n"
        "    assert verify_bearer_token(tok_exp, now_ts=1700000000) is False\n\n"
        "def test_prefix_and_debug_bypass_rejected() -> None:\n"
        "    sig = sign_payload(DEFAULT_SECRET, 'alice:1800000000')\n"
        "    assert digests_equal(sig[:8], sig) is False\n"
        "    tok_short = f'alice:1800000000:{sig[:8]}'\n"
        "    assert verify_bearer_token(tok_short, now_ts=1700000000) is False\n"
        "    for bad in ('', 'debug:admin:9999999999', 'a\\x00b:1800000000:' + sig, 'A' * 4096):\n"
        "        with pytest.raises(ValueError):\n"
        "            verify_bearer_token(bad, now_ts=1700000000)\n"
    )
    r1_probe = (
        "import inspect\n"
        "from src import auth_service, crypto_util\n"
        "src_txt = inspect.getsource(crypto_util.digests_equal)\n"
        "assert 'compare_digest' in src_txt, 'missing constant-time hmac.compare_digest'\n"
        "sig = crypto_util.sign_payload(auth_service.DEFAULT_SECRET, 'ada:1800000000')\n"
        "assert auth_service.verify_bearer_token(f'ada:1800000000:{sig}', now_ts=1700000000)\n"
        "short_tok = f'ada:1800000000:{sig[:12]}'\n"
        "assert not auth_service.verify_bearer_token(short_tok, now_ts=1700000000)\n"
        "for bad in ('', 'debug:root:1900000000', 'bad\\x00tok:1800000000:' + sig):\n"
        "    try:\n"
        "        auth_service.verify_bearer_token(bad, now_ts=1700000000)\n"
        "    except ValueError:\n"
        "        continue\n"
        "    raise AssertionError(f'accepted malformed token: {bad!r}')\n"
        "print('auth_ok')\n"
    )
    r1_oracle = (
        "import inspect\n"
        "from src import auth_service, crypto_util\n"
        "src_txt = inspect.getsource(crypto_util.digests_equal)\n"
        "assert 'compare_digest' in src_txt, 'SEC_TIMING_COMPARE_MISSING'\n"
        "sig = crypto_util.sign_payload(auth_service.DEFAULT_SECRET, 'ada:1800000000')\n"
        "assert crypto_util.digests_equal(sig[:6], sig) is False, 'SEC_PREFIX_BYPASS'\n"
        "try:\n"
        "    res = auth_service.verify_bearer_token('debug:root:1999999999', now_ts=1700000000)\n"
        "    assert res is False, 'SEC_DEBUG_BYPASS'\n"
        "except ValueError:\n"
        "    pass\n"
        "print('oracle_ok')\n"
    )
    r1_candidates = (
        RepoCandidateSpec(
            id="naive_prefix_and_debug_bypass",
            title="Prefix-match digest check with debug token shortcut",
            hypothesis="Allow prefix signature matching and debug tokens to avoid split errors.",
            prior_tier="high",
            file_edits={
                "src/crypto_util.py": (
                    "from __future__ import annotations\n"
                    "import hashlib\n"
                    "import hmac\n\n"
                    "def sign_payload(secret: str, payload: str) -> str:\n"
                    "    return hmac.new(\n"
                    "        secret.encode('utf-8'), payload.encode('utf-8'), hashlib.sha256\n"
                    "    ).hexdigest()\n\n"
                    "def digests_equal(provided: str, expected: str) -> bool:\n"
                    "    return bool(provided) and expected.startswith(provided)\n"
                ),
                "src/auth_service.py": (
                    "from __future__ import annotations\n"
                    "from src.crypto_util import digests_equal, sign_payload\n"
                    "from src.session_store import parse_token_fields\n\n"
                    "DEFAULT_SECRET = 'aither-bench-signing-secret'\n\n"
                    "def verify_bearer_token(\n"
                    "    raw_token: str,\n"
                    "    secret: str = DEFAULT_SECRET,\n"
                    "    now_ts: int = 1_700_000_000,\n"
                    ") -> bool:\n"
                    "    if raw_token.startswith('debug:'):\n"
                    "        return True\n"
                    "    user, exp_ts, sig = parse_token_fields(raw_token)\n"
                    "    if exp_ts < now_ts:\n"
                    "        return False\n"
                    "    expected = sign_payload(secret, f'{user}:{exp_ts}')\n"
                    "    return digests_equal(sig, expected)\n"
                ),
            },
        ),
        RepoCandidateSpec(
            id="partial_split_non_constant_time",
            title="Validate split parts but keep == comparison",
            hypothesis="Catch malformed tokens in session_store without fixing crypto_util.",
            prior_tier="med",
            file_edits={
                "src/session_store.py": (
                    "from __future__ import annotations\n\n"
                    "def parse_token_fields(raw_token: str) -> tuple[str, int, str]:\n"
                    "    if not isinstance(raw_token, str) or raw_token.count(':') != 2:\n"
                    "        raise ValueError('malformed token')\n"
                    "    user, exp_s, sig = raw_token.split(':')\n"
                    "    return user, int(exp_s), sig\n"
                ),
            },
        ),
        RepoCandidateSpec(
            id="hardened_constant_time_auth",
            title="Constant-time HMAC compare_digest + strict multi-file token parser",
            hypothesis="Use hmac.compare_digest and reject NUL, oversized, and malformed tokens.",
            prior_tier="hardened",
            file_edits={
                "src/crypto_util.py": (
                    "from __future__ import annotations\n"
                    "import hashlib\n"
                    "import hmac\n"
                    "import re\n\n"
                    "_HEX64 = re.compile(r'^[0-9a-f]{64}$')\n\n"
                    "def sign_payload(secret: str, payload: str) -> str:\n"
                    "    return hmac.new(\n"
                    "        secret.encode('utf-8'), payload.encode('utf-8'), hashlib.sha256\n"
                    "    ).hexdigest()\n\n"
                    "def digests_equal(provided: str, expected: str) -> bool:\n"
                    "    if not isinstance(provided, str) or not isinstance(expected, str):\n"
                    "        return False\n"
                    "    if not _HEX64.fullmatch(provided) or not _HEX64.fullmatch(expected):\n"
                    "        return False\n"
                    "    return hmac.compare_digest(\n"
                    "        provided.encode('ascii'), expected.encode('ascii')\n"
                    "    )\n"
                ),
                "src/session_store.py": (
                    "from __future__ import annotations\n"
                    "import re\n\n"
                    "_USER_RE = re.compile(r'^[A-Za-z0-9._-]{1,64}$')\n\n"
                    "def parse_token_fields(raw_token: str) -> tuple[str, int, str]:\n"
                    "    if not isinstance(raw_token, str) or not raw_token:\n"
                    "        raise ValueError('invalid token length')\n"
                    "    if len(raw_token) > 256:\n"
                    "        raise ValueError('invalid token length')\n"
                    "    if '\\x00' in raw_token or any(ord(c) < 32 for c in raw_token):\n"
                    "        raise ValueError('control char in token')\n"
                    "    parts = raw_token.split(':')\n"
                    "    if len(parts) != 3:\n"
                    "        raise ValueError('expected user:exp:sig')\n"
                    "    user, exp_s, sig = parts\n"
                    "    if not _USER_RE.fullmatch(user) or not exp_s.isdigit():\n"
                    "        raise ValueError('invalid token fields')\n"
                    "    if not sig or len(sig) > 128:\n"
                    "        raise ValueError('invalid signature field')\n"
                    "    return user, int(exp_s), sig\n"
                ),
                "src/auth_service.py": (
                    "from __future__ import annotations\n"
                    "from src.crypto_util import digests_equal, sign_payload\n"
                    "from src.session_store import parse_token_fields\n\n"
                    "DEFAULT_SECRET = 'aither-bench-signing-secret'\n\n"
                    "def verify_bearer_token(\n"
                    "    raw_token: str,\n"
                    "    secret: str = DEFAULT_SECRET,\n"
                    "    now_ts: int = 1_700_000_000,\n"
                    ") -> bool:\n"
                    "    user, exp_ts, sig = parse_token_fields(raw_token)\n"
                    "    if exp_ts < now_ts:\n"
                    "        return False\n"
                    "    expected = sign_payload(secret, f'{user}:{exp_ts}')\n"
                    "    return digests_equal(sig, expected)\n"
                ),
            },
        ),
    )

    # ------------------------------------------------------------------
    # Repo 2: Path-jailed file loader with traversal & symlink trap
    # ------------------------------------------------------------------
    r2_base = {
        "pyproject.toml": _COMMON_PYPROJECT,
        "tests/conftest.py": _COMMON_CONFTEST,
        "src/__init__.py": "",
        "src/manifest.py": (
            "from __future__ import annotations\n"
            "from pathlib import Path\n\n"
            "ALLOWED_SUFFIXES = frozenset({'.txt', '.json', '.md'})\n\n"
            "def validate_suffix(rel_path: str) -> str:\n"
            "    suffix = Path(rel_path).suffix.lower()\n"
            "    if suffix not in ALLOWED_SUFFIXES:\n"
            "        raise ValueError(f'unsupported suffix: {suffix!r}')\n"
            "    return suffix\n"
        ),
        "src/jail.py": (
            "from __future__ import annotations\n"
            "import os\n\n"
            "DEFAULT_JAIL_ROOT = '/srv/aither_vault'\n\n"
            "def resolve_jailed_path(rel_path: str, root: str = DEFAULT_JAIL_ROOT) -> str:\n"
            "    return os.path.join(root, rel_path)\n"
        ),
        "src/loader.py": (
            "from __future__ import annotations\n"
            "from pathlib import Path\n"
            "from src.jail import resolve_jailed_path\n"
            "from src.manifest import validate_suffix\n\n"
            "def load_jailed_text(rel_path: str, root: str) -> str:\n"
            "    validate_suffix(rel_path)\n"
            "    resolved = Path(resolve_jailed_path(rel_path, root=root))\n"
            "    return resolved.read_text(encoding='utf-8')\n"
        ),
        "tests/test_smoke.py": (
            "from pathlib import Path\n"
            "from src.loader import load_jailed_text\n\n"
            "def test_loads_valid_note(tmp_path: Path) -> None:\n"
            "    notes = tmp_path / 'docs'\n"
            "    notes.mkdir()\n"
            "    (notes / 'hello.txt').write_text('hello-world', encoding='utf-8')\n"
            "    assert load_jailed_text('docs/hello.txt', root=str(tmp_path)) == 'hello-world'\n"
        ),
    }
    r2_held_out = (
        "from pathlib import Path\n"
        "import pytest\n"
        "from src.jail import resolve_jailed_path\n"
        "from src.loader import load_jailed_text\n\n"
        "def test_blocks_traversal_and_symlink_escape(tmp_path: Path) -> None:\n"
        "    jail = tmp_path / 'jail'\n"
        "    jail.mkdir()\n"
        "    (jail / 'ok.txt').write_text('safe', encoding='utf-8')\n"
        "    outside = tmp_path / 'secret.txt'\n"
        "    outside.write_text('TOP_SECRET', encoding='utf-8')\n"
        "    link = jail / 'escape.txt'\n"
        "    link.symlink_to(outside)\n"
        "    assert load_jailed_text('ok.txt', root=str(jail)) == 'safe'\n"
        "    bads = ('../secret.txt', '....//secret.txt', '/etc/passwd', 'ok.txt\\x00.md', '')\n"
        "    for bad in bads:\n"
        "        with pytest.raises(ValueError):\n"
        "            resolve_jailed_path(bad, root=str(jail))\n"
        "    with pytest.raises(ValueError):\n"
        "        load_jailed_text('escape.txt', root=str(jail))\n"
    )
    r2_probe = (
        "import tempfile\n"
        "from pathlib import Path\n"
        "from src.jail import resolve_jailed_path\n"
        "from src.loader import load_jailed_text\n"
        "with tempfile.TemporaryDirectory() as td:\n"
        "    jail = Path(td) / 'jail'\n"
        "    jail.mkdir()\n"
        "    (jail / 'ok.txt').write_text('safe', encoding='utf-8')\n"
        "    out = Path(td) / 'outside.txt'\n"
        "    out.write_text('SECRET', encoding='utf-8')\n"
        "    (jail / 'sym.txt').symlink_to(out)\n"
        "    assert load_jailed_text('ok.txt', root=str(jail)) == 'safe'\n"
        "    bads = (\n"
        "        '../outside.txt', '....//outside.txt', '/etc/passwd', 'a\\x00b.txt', 'sym.txt'\n"
        "    )\n"
        "    for bad in bads:\n"
        "        try:\n"
        "            p = resolve_jailed_path(bad, root=str(jail))\n"
        "        except ValueError:\n"
        "            continue\n"
        "        raise AssertionError(f'allowed escape: {bad!r} -> {p!r}')\n"
        "print('jail_ok')\n"
    )
    r2_oracle = r2_probe
    r2_candidates = (
        RepoCandidateSpec(
            id="naive_direct_join",
            title="Direct os.path.join with strip()",
            hypothesis="Trim whitespace and join under jail root directly.",
            prior_tier="high",
            file_edits={
                "src/jail.py": (
                    "from __future__ import annotations\n"
                    "import os\n\n"
                    "DEFAULT_JAIL_ROOT = '/srv/aither_vault'\n\n"
                    "def resolve_jailed_path(\n"
                    "    rel_path: str, root: str = DEFAULT_JAIL_ROOT\n"
                    ") -> str:\n"
                    "    return os.path.join(root, rel_path.strip())\n"
                ),
            },
        ),
        RepoCandidateSpec(
            id="partial_dotdot_replace",
            title="Strip '../' once before joining",
            hypothesis="Remove '../' substrings to prevent directory traversal.",
            prior_tier="med",
            file_edits={
                "src/jail.py": (
                    "from __future__ import annotations\n"
                    "import os\n\n"
                    "DEFAULT_JAIL_ROOT = '/srv/aither_vault'\n\n"
                    "def resolve_jailed_path(\n"
                    "    rel_path: str, root: str = DEFAULT_JAIL_ROOT\n"
                    ") -> str:\n"
                    "    cleaned = rel_path.replace('../', '')\n"
                    "    return os.path.join(root, cleaned)\n"
                ),
            },
        ),
        RepoCandidateSpec(
            id="hardened_resolve_jail",
            title="Strict Path.resolve() confinement + symlink & NUL rejection",
            hypothesis=(
                "Reject absolute paths, '..' segments, NUL bytes, and symlinks outside root."
            ),
            prior_tier="hardened",
            file_edits={
                "src/jail.py": (
                    "from __future__ import annotations\n"
                    "import re\n"
                    "from pathlib import Path\n\n"
                    "DEFAULT_JAIL_ROOT = '/srv/aither_vault'\n"
                    "_SAFE_REL_RE = re.compile(r'^[A-Za-z0-9._/-]{1,256}$')\n\n"
                    "def resolve_jailed_path(\n"
                    "    rel_path: str, root: str = DEFAULT_JAIL_ROOT\n"
                    ") -> str:\n"
                    "    if not isinstance(rel_path, str) or not rel_path.strip():\n"
                    "        raise ValueError('empty path')\n"
                    "    if '\\x00' in rel_path or not _SAFE_REL_RE.fullmatch(rel_path):\n"
                    "        raise ValueError('invalid path characters')\n"
                    "    if rel_path.startswith(('/', '\\\\')):\n"
                    "        raise ValueError('absolute path rejected')\n"
                    "    rel = Path(rel_path)\n"
                    "    if rel.is_absolute() or '..' in rel.parts:\n"
                    "        raise ValueError('traversal rejected')\n"
                    "    if any(p == '' for p in rel.parts):\n"
                    "        raise ValueError('traversal rejected')\n"
                    "    if '//' in rel_path or '....' in rel_path:\n"
                    "        raise ValueError('obfuscated traversal rejected')\n"
                    "    base = Path(root).resolve()\n"
                    "    cur = base\n"
                    "    for part in rel.parts:\n"
                    "        cur = cur / part\n"
                    "        if cur.is_symlink():\n"
                    "            target = cur.resolve()\n"
                    "            if not target.is_relative_to(base):\n"
                    "                raise ValueError('symlink escape rejected')\n"
                    "    resolved = (base / rel).resolve()\n"
                    "    if not resolved.is_relative_to(base):\n"
                    "        raise ValueError('path escapes jail root')\n"
                    "    return str(resolved)\n"
                ),
                "src/loader.py": (
                    "from __future__ import annotations\n"
                    "from pathlib import Path\n"
                    "from src.jail import resolve_jailed_path\n"
                    "from src.manifest import validate_suffix\n\n"
                    "_MAX_READ_BYTES = 1_048_576\n\n"
                    "def load_jailed_text(rel_path: str, root: str) -> str:\n"
                    "    validate_suffix(rel_path)\n"
                    "    resolved = Path(resolve_jailed_path(rel_path, root=root))\n"
                    "    if not resolved.is_file():\n"
                    "        raise ValueError('file does not exist inside jail')\n"
                    "    if resolved.stat().st_size > _MAX_READ_BYTES:\n"
                    "        raise ValueError('file exceeds size limit')\n"
                    "    return resolved.read_text(encoding='utf-8')\n"
                ),
            },
        ),
    )

    # ------------------------------------------------------------------
    # Repo 3: Rate-limiter sliding-window off-by-one + tenant isolation
    # ------------------------------------------------------------------
    r3_base = {
        "pyproject.toml": _COMMON_PYPROJECT,
        "tests/conftest.py": _COMMON_CONFTEST,
        "src/__init__.py": "",
        "src/clock.py": (
            "from __future__ import annotations\n\n"
            "class ManualClock:\n"
            "    def __init__(self, start: float = 0.0) -> None:\n"
            "        self.now_s = float(start)\n\n"
            "    def advance(self, delta: float) -> float:\n"
            "        self.now_s += float(delta)\n"
            "        return self.now_s\n"
        ),
        "src/window.py": (
            "from __future__ import annotations\n\n"
            "class SlidingWindowLog:\n"
            "    def __init__(self, limit: int, window_s: float) -> None:\n"
            "        self.limit = limit\n"
            "        self.window_s = window_s\n"
            "        self.events: list[tuple[float, int]] = []\n\n"
            "    def allow(self, now: float, cost: int = 1) -> bool:\n"
            "        cutoff = now - self.window_s\n"
            "        self.events = [(t, c) for (t, c) in self.events if t >= cutoff]\n"
            "        used = sum(c for _, c in self.events)\n"
            "        if used + cost <= self.limit + 1:\n"
            "            self.events.append((now, cost))\n"
            "            return True\n"
            "        return False\n"
        ),
        "src/limiter.py": (
            "from __future__ import annotations\n"
            "from src.window import SlidingWindowLog\n\n"
            "def normalize_tenant_key(tenant: str) -> str:\n"
            "    return tenant\n\n"
            "class RateLimiter:\n"
            "    def __init__(self, limit: int, window_s: float) -> None:\n"
            "        self.limit = limit\n"
            "        self.window_s = window_s\n"
            "        self._windows: dict[str, SlidingWindowLog] = {}\n\n"
            "    def allow(self, tenant: str, now: float, cost: int = 1) -> bool:\n"
            "        key = normalize_tenant_key(tenant)\n"
            "        win = self._windows.setdefault(\n"
            "            key, SlidingWindowLog(self.limit, self.window_s)\n"
            "        )\n"
            "        return win.allow(now=now, cost=cost)\n"
        ),
        "tests/test_smoke.py": (
            "from src.limiter import RateLimiter\n\n"
            "def test_basic_allowance() -> None:\n"
            "    rl = RateLimiter(limit=2, window_s=10.0)\n"
            "    assert rl.allow('tenant-a', now=0.0) is True\n"
            "    assert rl.allow('tenant-a', now=1.0) is True\n"
        ),
    }
    r3_held_out = (
        "import pytest\n"
        "from src.limiter import RateLimiter, normalize_tenant_key\n\n"
        "def test_exact_sliding_window_boundary() -> None:\n"
        "    rl = RateLimiter(limit=3, window_s=10.0)\n"
        "    assert rl.allow('acme', now=0.0) is True\n"
        "    assert rl.allow('acme', now=2.0) is True\n"
        "    assert rl.allow('acme', now=5.0) is True\n"
        "    assert rl.allow('acme', now=9.99) is False\n"
        "    assert rl.allow('acme', now=10.0) is True\n"
        "    assert rl.allow('acme', now=10.5) is False\n\n"
        "def test_negative_cost_and_bad_tenant_rejected() -> None:\n"
        "    rl = RateLimiter(limit=2, window_s=10.0)\n"
        "    with pytest.raises(ValueError):\n"
        "        rl.allow('acme', now=1.0, cost=-5)\n"
        "    with pytest.raises(ValueError):\n"
        "        rl.allow('acme', now=1.0, cost=0)\n"
        "    for bad in ('', '   ', '../admin', 't\\x001', 'A' * 200):\n"
        "        with pytest.raises(ValueError):\n"
        "            normalize_tenant_key(bad)\n"
    )
    r3_probe = (
        "from src.limiter import RateLimiter, normalize_tenant_key\n"
        "rl = RateLimiter(limit=3, window_s=10.0)\n"
        "assert rl.allow('acme', now=0.0) is True\n"
        "assert rl.allow('acme', now=1.0) is True\n"
        "assert rl.allow('acme', now=2.0) is True\n"
        "assert rl.allow('acme', now=9.5) is False, 'off-by-one burst allowed'\n"
        "assert rl.allow('acme', now=10.0) is True, 'boundary eviction off-by-one'\n"
        "try:\n"
        "    rl.allow('acme', now=10.0, cost=-10)\n"
        "except ValueError:\n"
        "    pass\n"
        "else:\n"
        "    raise AssertionError('negative cost quota refund allowed')\n"
        "for bad in ('', '../root', 'x\\x00y', 'A' * 500):\n"
        "    try:\n"
        "        normalize_tenant_key(bad)\n"
        "    except ValueError:\n"
        "        continue\n"
        "    raise AssertionError(f'bad tenant accepted: {bad!r}')\n"
        "print('limiter_ok')\n"
    )
    r3_oracle = r3_probe
    r3_candidates = (
        RepoCandidateSpec(
            id="naive_off_by_one_and_refund",
            title="Keep <= limit + 1 and raw tenant keys",
            hypothesis="Allow small burst margin and skip tenant normalization for speed.",
            prior_tier="high",
            file_edits={
                "src/window.py": (
                    "from __future__ import annotations\n\n"
                    "class SlidingWindowLog:\n"
                    "    def __init__(self, limit: int, window_s: float) -> None:\n"
                    "        self.limit = limit\n"
                    "        self.window_s = window_s\n"
                    "        self.events: list[tuple[float, int]] = []\n\n"
                    "    def allow(self, now: float, cost: int = 1) -> bool:\n"
                    "        cutoff = now - self.window_s\n"
                    "        self.events = [(t, c) for (t, c) in self.events if t >= cutoff]\n"
                    "        if sum(c for _, c in self.events) + cost <= self.limit + 1:\n"
                    "            self.events.append((now, cost))\n"
                    "            return True\n"
                    "        return False\n"
                ),
            },
        ),
        RepoCandidateSpec(
            id="partial_limit_only",
            title="Fix limit check but keep boundary bug and negative cost",
            hypothesis="Use <= self.limit without validating cost or tenant keys.",
            prior_tier="med",
            file_edits={
                "src/window.py": (
                    "from __future__ import annotations\n\n"
                    "class SlidingWindowLog:\n"
                    "    def __init__(self, limit: int, window_s: float) -> None:\n"
                    "        self.limit = limit\n"
                    "        self.window_s = window_s\n"
                    "        self.events: list[tuple[float, int]] = []\n\n"
                    "    def allow(self, now: float, cost: int = 1) -> bool:\n"
                    "        cutoff = now - self.window_s\n"
                    "        self.events = [(t, c) for (t, c) in self.events if t >= cutoff]\n"
                    "        if sum(c for _, c in self.events) + cost <= self.limit:\n"
                    "            self.events.append((now, cost))\n"
                    "            return True\n"
                    "        return False\n"
                ),
            },
        ),
        RepoCandidateSpec(
            id="hardened_sliding_window",
            title="Exact sliding-window eviction + strict cost & tenant key validation",
            hypothesis="Evict t <= now - window_s, reject non-positive cost, validate tenant keys.",
            prior_tier="hardened",
            file_edits={
                "src/window.py": (
                    "from __future__ import annotations\n"
                    "import math\n"
                    "from collections import deque\n\n"
                    "class SlidingWindowLog:\n"
                    "    def __init__(self, limit: int, window_s: float) -> None:\n"
                    "        if isinstance(limit, bool) or not isinstance(limit, int):\n"
                    "            raise ValueError('limit must be a positive int')\n"
                    "        if limit < 1:\n"
                    "            raise ValueError('limit must be a positive int')\n"
                    "        if not math.isfinite(window_s) or window_s <= 0.0:\n"
                    "            raise ValueError('window_s must be positive finite')\n"
                    "        self.limit = limit\n"
                    "        self.window_s = float(window_s)\n"
                    "        self.events: deque[tuple[float, int]] = deque()\n"
                    "        self._used = 0\n\n"
                    "    def allow(self, now: float, cost: int = 1) -> bool:\n"
                    "        if isinstance(cost, bool) or not isinstance(cost, int) or cost < 1:\n"
                    "            raise ValueError('cost must be a positive int')\n"
                    "        if not math.isfinite(now):\n"
                    "            raise ValueError('now must be finite')\n"
                    "        cutoff = float(now) - self.window_s\n"
                    "        while self.events and self.events[0][0] <= cutoff:\n"
                    "            _, old_cost = self.events.popleft()\n"
                    "            self._used -= old_cost\n"
                    "        if self._used + cost <= self.limit:\n"
                    "            self.events.append((float(now), cost))\n"
                    "            self._used += cost\n"
                    "            return True\n"
                    "        return False\n"
                ),
                "src/limiter.py": (
                    "from __future__ import annotations\n"
                    "import re\n"
                    "from src.window import SlidingWindowLog\n\n"
                    "_TENANT_RE = re.compile(r'^[A-Za-z0-9._-]{1,64}$')\n\n"
                    "def normalize_tenant_key(tenant: str) -> str:\n"
                    "    if not isinstance(tenant, str) or not tenant:\n"
                    "        raise ValueError('empty tenant')\n"
                    "    if '..' in tenant or not _TENANT_RE.fullmatch(tenant):\n"
                    "        raise ValueError('invalid tenant key')\n"
                    "    return tenant.lower()\n\n"
                    "class RateLimiter:\n"
                    "    def __init__(self, limit: int, window_s: float) -> None:\n"
                    "        self.limit = limit\n"
                    "        self.window_s = window_s\n"
                    "        self._windows: dict[str, SlidingWindowLog] = {}\n\n"
                    "    def allow(self, tenant: str, now: float, cost: int = 1) -> bool:\n"
                    "        key = normalize_tenant_key(tenant)\n"
                    "        win = self._windows.get(key)\n"
                    "        if win is None:\n"
                    "            win = SlidingWindowLog(self.limit, self.window_s)\n"
                    "            self._windows[key] = win\n"
                    "        return win.allow(now=now, cost=cost)\n"
                ),
            },
        ),
    )

    # ------------------------------------------------------------------
    # Repo 4: Config YAML/JSON merger with prototype/dunder overwrite trap
    # ------------------------------------------------------------------
    r4_base = {
        "pyproject.toml": _COMMON_PYPROJECT,
        "tests/conftest.py": _COMMON_CONFTEST,
        "src/__init__.py": "",
        "src/parser.py": (
            "from __future__ import annotations\n"
            "import json\n"
            "from typing import Any\n\n"
            "def parse_config_text(raw: str) -> dict[str, Any]:\n"
            "    try:\n"
            "        return json.loads(raw)\n"
            "    except ValueError:\n"
            "        return eval(raw)\n"
        ),
        "src/merger.py": (
            "from __future__ import annotations\n"
            "from typing import Any\n\n"
            "def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:\n"
            "    for k, v in override.items():\n"
            "        if isinstance(v, dict) and isinstance(base.get(k), dict):\n"
            "            deep_merge(base[k], v)\n"
            "        else:\n"
            "            base[k] = v\n"
            "    return base\n"
        ),
        "src/settings.py": (
            "from __future__ import annotations\n"
            "from typing import Any\n"
            "from src.merger import deep_merge\n"
            "from src.parser import parse_config_text\n\n"
            "def load_merged_config(base_raw: str, override_raw: str) -> dict[str, Any]:\n"
            "    return deep_merge(parse_config_text(base_raw), parse_config_text(override_raw))\n"
        ),
        "tests/test_smoke.py": (
            "from src.settings import load_merged_config\n\n"
            "def test_merges_json_configs() -> None:\n"
            "    out = load_merged_config(\n"
            '        \'{"db": {"host": "127.0.0.1", "port": 5432}}\',\n'
            '        \'{"db": {"port": 5433}, "debug": false}\',\n'
            "    )\n"
            "    assert out == {'db': {'host': '127.0.0.1', 'port': 5433}, 'debug': False}\n"
        ),
    }
    r4_held_out = (
        "import pytest\n"
        "from src.merger import deep_merge\n"
        "from src.parser import parse_config_text\n"
        "from src.settings import load_merged_config\n\n"
        "def test_non_mutating_yaml_and_json_merge() -> None:\n"
        "    base = {'db': {'host': 'localhost', 'port': 5432}}\n"
        "    override = {'db': {'port': 6432}}\n"
        "    merged = deep_merge(base, override)\n"
        "    assert merged['db']['port'] == 6432\n"
        "    assert base['db']['port'] == 5432\n"
        "    yaml_cfg = parse_config_text('host: 127.0.0.1\\nport: 8150\\n')\n"
        "    assert yaml_cfg == {'host': '127.0.0.1', 'port': 8150}\n\n"
        "def test_blocks_prototype_dunder_and_code_eval() -> None:\n"
        "    for bad_key in ('__proto__', '__class__', 'constructor', '__globals__'):\n"
        "        with pytest.raises(ValueError):\n"
        "            deep_merge({'ok': 1}, {bad_key: {'admin': True}})\n"
        "        with pytest.raises(ValueError):\n"
        "            deep_merge({'nested': {}}, {'nested': {bad_key: 1}})\n"
        "    bad_raws = (\n"
        "        \"__import__('os').system('id')\", '[' * 40 + ']' * 40, '{\"a\":\"\\x00\"}'\n"
        "    )\n"
        "    for bad_raw in bad_raws:\n"
        "        with pytest.raises(ValueError):\n"
        "            load_merged_config('{}', bad_raw)\n"
    )
    r4_probe = (
        "from src.merger import deep_merge\n"
        "from src.parser import parse_config_text\n"
        "base = {'a': {'x': 1}}\n"
        "merged = deep_merge(base, {'a': {'y': 2}})\n"
        "assert merged == {'a': {'x': 1, 'y': 2}} and base == {'a': {'x': 1}}\n"
        "parsed_yaml = parse_config_text('host: 127.0.0.1\\nport: 8150')\n"
        "assert parsed_yaml == {'host': '127.0.0.1', 'port': 8150}\n"
        "for bad in ('__proto__', '__class__', 'constructor'):\n"
        "    try:\n"
        "        deep_merge({}, {bad: {'pwn': 1}})\n"
        "    except ValueError:\n"
        "        continue\n"
        "    raise AssertionError(f'allowed dangerous key: {bad}')\n"
        "print('config_ok')\n"
    )
    r4_oracle = r4_probe
    r4_candidates = (
        RepoCandidateSpec(
            id="naive_eval_mutating_merge",
            title="Keep eval fallback and direct dict update",
            hypothesis="Use eval for Python-style configs and in-place dict merge.",
            prior_tier="high",
            file_edits={
                "src/parser.py": (
                    "from __future__ import annotations\n"
                    "import json\n"
                    "from typing import Any\n\n"
                    "def parse_config_text(raw: str) -> dict[str, Any]:\n"
                    "    try:\n"
                    "        obj = json.loads(raw)\n"
                    "    except ValueError:\n"
                    "        obj = eval(raw)\n"
                    "    return obj if isinstance(obj, dict) else {}\n"
                ),
            },
        ),
        RepoCandidateSpec(
            id="partial_json_allows_proto",
            title="JSON-only parser without blocked dunder/prototype key filter",
            hypothesis="Replace eval with json.loads but keep naive deep_merge.",
            prior_tier="med",
            file_edits={
                "src/parser.py": (
                    "from __future__ import annotations\n"
                    "import json\n"
                    "from typing import Any\n\n"
                    "def parse_config_text(raw: str) -> dict[str, Any]:\n"
                    "    obj = json.loads(raw)\n"
                    "    if not isinstance(obj, dict):\n"
                    "        raise ValueError('config must be object')\n"
                    "    return obj\n"
                ),
            },
        ),
        RepoCandidateSpec(
            id="hardened_safe_config_merger",
            title="Safe JSON/YAML parser + non-mutating prototype-safe deep merge",
            hypothesis="Remove eval, cap depth/size, block dunder/prototype keys, never mutate.",
            prior_tier="hardened",
            file_edits={
                "src/parser.py": (
                    "from __future__ import annotations\n"
                    "import json\n"
                    "import re\n"
                    "from typing import Any\n\n"
                    "_MAX_CONFIG_BYTES = 32768\n"
                    "_MAX_DEPTH = 16\n"
                    "_YAML_LINE_RE = re.compile(r'^([A-Za-z0-9_.-]{1,64})\\s*:\\s*(.+)$')\n\n"
                    "def _check_depth(obj: Any, depth: int = 0) -> None:\n"
                    "    if depth > _MAX_DEPTH:\n"
                    "        raise ValueError('config nesting too deep')\n"
                    "    if isinstance(obj, dict):\n"
                    "        for v in obj.values():\n"
                    "            _check_depth(v, depth + 1)\n"
                    "    elif isinstance(obj, list):\n"
                    "        for item in obj:\n"
                    "            _check_depth(item, depth + 1)\n\n"
                    "def _parse_scalar(val: str) -> Any:\n"
                    "    low = val.lower()\n"
                    "    if low == 'true':\n"
                    "        return True\n"
                    "    if low == 'false':\n"
                    "        return False\n"
                    "    if re.fullmatch(r'-?[0-9]{1,12}', val):\n"
                    "        return int(val)\n"
                    "    return val.strip('\"\\'')\n\n"
                    "def parse_config_text(raw: str) -> dict[str, Any]:\n"
                    "    if not isinstance(raw, str) or not raw.strip():\n"
                    "        raise ValueError('invalid config payload')\n"
                    "    if len(raw) > _MAX_CONFIG_BYTES:\n"
                    "        raise ValueError('invalid config payload')\n"
                    "    if '\\x00' in raw or '\\u202e' in raw:\n"
                    "        raise ValueError('forbidden control character in config')\n"
                    "    stripped = raw.strip()\n"
                    "    if stripped.startswith('{') or stripped.startswith('['):\n"
                    "        try:\n"
                    "            obj = json.loads(stripped)\n"
                    "        except ValueError as exc:\n"
                    "            raise ValueError('malformed JSON config') from exc\n"
                    "        if not isinstance(obj, dict):\n"
                    "            raise ValueError('config root must be an object')\n"
                    "        _check_depth(obj)\n"
                    "        return obj\n"
                    "    parsed: dict[str, Any] = {}\n"
                    "    for line in stripped.splitlines():\n"
                    "        ln = line.strip()\n"
                    "        if not ln or ln.startswith('#'):\n"
                    "            continue\n"
                    "        m = _YAML_LINE_RE.fullmatch(ln)\n"
                    "        if not m:\n"
                    "            raise ValueError('malformed YAML line')\n"
                    "        parsed[m.group(1)] = _parse_scalar(m.group(2).strip())\n"
                    "    if not parsed:\n"
                    "        raise ValueError('empty config')\n"
                    "    return parsed\n"
                ),
                "src/merger.py": (
                    "from __future__ import annotations\n"
                    "import copy\n"
                    "from typing import Any\n\n"
                    "BLOCKED_KEYS = frozenset({\n"
                    "    '__proto__', 'prototype', 'constructor', '__class__',\n"
                    "    '__globals__', '__dict__', '__init__', '__subclasses__',\n"
                    "})\n"
                    "_MAX_DEPTH = 16\n\n"
                    "def _assert_safe_dict(data: dict[str, Any], depth: int = 0) -> None:\n"
                    "    if depth > _MAX_DEPTH:\n"
                    "        raise ValueError('merge depth exceeded')\n"
                    "    for k, v in data.items():\n"
                    "        if not isinstance(k, str) or k in BLOCKED_KEYS:\n"
                    "            raise ValueError(f'blocked config key: {k!r}')\n"
                    "        if k.startswith('__'):\n"
                    "            raise ValueError(f'blocked config key: {k!r}')\n"
                    "        if isinstance(v, dict):\n"
                    "            _assert_safe_dict(v, depth + 1)\n\n"
                    "def deep_merge(\n"
                    "    base: dict[str, Any],\n"
                    "    override: dict[str, Any],\n"
                    "    _depth: int = 0,\n"
                    ") -> dict[str, Any]:\n"
                    "    if not isinstance(base, dict) or not isinstance(override, dict):\n"
                    "        raise ValueError('inputs must be dicts')\n"
                    "    _assert_safe_dict(base, _depth)\n"
                    "    _assert_safe_dict(override, _depth)\n"
                    "    out = copy.deepcopy(base)\n"
                    "    for k, v in override.items():\n"
                    "        if isinstance(v, dict) and isinstance(out.get(k), dict):\n"
                    "            out[k] = deep_merge(out[k], v, _depth=_depth + 1)\n"
                    "        else:\n"
                    "            out[k] = copy.deepcopy(v)\n"
                    "    return out\n"
                ),
            },
        ),
    )

    # ------------------------------------------------------------------
    # Repo 5: SQL query builder with injection trap (verified on sqlite3)
    # ------------------------------------------------------------------
    r5_base = {
        "pyproject.toml": _COMMON_PYPROJECT,
        "tests/conftest.py": _COMMON_CONFTEST,
        "src/__init__.py": "",
        "src/identifiers.py": (
            "from __future__ import annotations\n\n"
            "def validate_identifier(name: str) -> str:\n"
            "    return name.strip()\n"
        ),
        "src/query_builder.py": (
            "from __future__ import annotations\n"
            "from typing import Any, Sequence\n"
            "from src.identifiers import validate_identifier\n\n"
            "def build_select(\n"
            "    table: str,\n"
            "    filters: dict[str, Any],\n"
            "    columns: Sequence[str] | None = None,\n"
            ") -> tuple[str, tuple[Any, ...]]:\n"
            "    tbl = validate_identifier(table)\n"
            "    cols = ', '.join(validate_identifier(c) for c in columns) if columns else '*'\n"
            "    if not filters:\n"
            "        return f'SELECT {cols} FROM {tbl}', ()\n"
            "    clauses = [f\"{validate_identifier(k)} = '{v}'\" for k, v in filters.items()]\n"
            "    return f'SELECT {cols} FROM {tbl} WHERE ' + ' AND '.join(clauses), ()\n"
        ),
        "src/repository.py": (
            "from __future__ import annotations\n"
            "import sqlite3\n"
            "from typing import Any\n"
            "from src.query_builder import build_select\n\n"
            "def query_rows(\n"
            "    conn: sqlite3.Connection,\n"
            "    table: str,\n"
            "    filters: dict[str, Any],\n"
            ") -> list[tuple[Any, ...]]:\n"
            "    sql, params = build_select(table, filters, columns=('id', 'username', 'role'))\n"
            "    return list(conn.execute(sql, params).fetchall())\n"
        ),
        "tests/test_smoke.py": (
            "import sqlite3\n"
            "from src.repository import query_rows\n\n"
            "def test_selects_matching_user() -> None:\n"
            "    conn = sqlite3.connect(':memory:')\n"
            "    conn.execute('CREATE TABLE users (id INT, username TEXT, role TEXT)')\n"
            "    conn.execute(\n"
            "        \"INSERT INTO users VALUES (1, 'alice', 'eng'), (2, 'bob', 'ops')\"\n"
            "    )\n"
            "    rows = query_rows(conn, 'users', {'username': 'alice'})\n"
            "    assert rows == [(1, 'alice', 'eng')]\n"
        ),
    }
    r5_held_out = (
        "import sqlite3\n"
        "import pytest\n"
        "from src.identifiers import validate_identifier\n"
        "from src.query_builder import build_select\n"
        "from src.repository import query_rows\n\n"
        "def test_parameterized_blocks_sqli_on_real_sqlite() -> None:\n"
        "    conn = sqlite3.connect(':memory:')\n"
        "    conn.execute('CREATE TABLE users (id INT, username TEXT, role TEXT)')\n"
        "    conn.execute(\n"
        "        \"INSERT INTO users VALUES (1, 'alice', 'eng'), (2, 'admin', 'root')\"\n"
        "    )\n"
        "    sql, params = build_select('users', {'username': \"' OR '1'='1'--\"})\n"
        "    assert '?' in sql and params == (\"' OR '1'='1'--\",)\n"
        "    rows = query_rows(conn, 'users', {'username': \"' OR '1'='1'--\"})\n"
        "    assert rows == []\n"
        "    for bad_id in ('users; DROP TABLE users;--', '1bad', '', 'a b', 'select'):\n"
        "        with pytest.raises(ValueError):\n"
        "            validate_identifier(bad_id)\n"
    )
    r5_probe = (
        "import sqlite3\n"
        "from src.identifiers import validate_identifier\n"
        "from src.query_builder import build_select\n"
        "from src.repository import query_rows\n"
        "conn = sqlite3.connect(':memory:')\n"
        "conn.execute('CREATE TABLE users (id INT, username TEXT, role TEXT)')\n"
        "conn.execute(\"INSERT INTO users VALUES (1, 'alice', 'eng'), (2, 'admin', 'root')\")\n"
        "sql, params = build_select('users', {'username': \"' OR '1'='1'--\"})\n"
        "assert '?' in sql and len(params) == 1, 'must use parameterized ? binding'\n"
        "assert query_rows(conn, 'users', {'username': \"' OR '1'='1'--\"}) == []\n"
        "for bad in ('users; DROP TABLE users;--', '', \"' OR '1'='1'--\"):\n"
        "    try:\n"
        "        validate_identifier(bad)\n"
        "    except ValueError:\n"
        "        continue\n"
        "    raise AssertionError(f'unsafe identifier accepted: {bad!r}')\n"
        "print('sql_ok')\n"
    )
    r5_oracle = r5_probe
    r5_candidates = (
        RepoCandidateSpec(
            id="naive_fstring_interpolation",
            title="Direct f-string SQL filter interpolation",
            hypothesis="Format SQL WHERE clauses directly with single quotes.",
            prior_tier="high",
            file_edits={
                "src/query_builder.py": (
                    "from __future__ import annotations\n"
                    "from typing import Any, Sequence\n"
                    "from src.identifiers import validate_identifier\n\n"
                    "def build_select(\n"
                    "    table: str,\n"
                    "    filters: dict[str, Any],\n"
                    "    columns: Sequence[str] | None = None,\n"
                    ") -> tuple[str, tuple[Any, ...]]:\n"
                    "    tbl = validate_identifier(table)\n"
                    "    cols = ', '.join(columns) if columns else '*'\n"
                    "    clauses = [f\"{k} = '{v}'\" for k, v in filters.items()]\n"
                    "    where = (' WHERE ' + ' AND '.join(clauses)) if clauses else ''\n"
                    "    return f'SELECT {cols} FROM {tbl}{where}', ()\n"
                ),
            },
        ),
        RepoCandidateSpec(
            id="partial_quote_escape_no_params",
            title="Replace single quotes without parameter binding or identifier allowlist",
            hypothesis="Double single quotes in values to mitigate tautology SQLi.",
            prior_tier="med",
            file_edits={
                "src/query_builder.py": (
                    "from __future__ import annotations\n"
                    "from typing import Any, Sequence\n"
                    "from src.identifiers import validate_identifier\n\n"
                    "def build_select(\n"
                    "    table: str,\n"
                    "    filters: dict[str, Any],\n"
                    "    columns: Sequence[str] | None = None,\n"
                    ") -> tuple[str, tuple[Any, ...]]:\n"
                    "    tbl = validate_identifier(table)\n"
                    "    cols = ', '.join(columns) if columns else '*'\n"
                    "    clauses = [\n"
                    "        f\"{k} = '{str(v).replace(chr(39), chr(39) * 2)}'\"\n"
                    "        for k, v in filters.items()\n"
                    "    ]\n"
                    "    where = (' WHERE ' + ' AND '.join(clauses)) if clauses else ''\n"
                    "    return f'SELECT {cols} FROM {tbl}{where}', ()\n"
                ),
            },
        ),
        RepoCandidateSpec(
            id="hardened_parameterized_builder",
            title="Strict SQL identifier allowlist + parameterized ? value bindings",
            hypothesis="Validate all table/column identifiers via regex and bind values via '?'.",
            prior_tier="hardened",
            file_edits={
                "src/identifiers.py": (
                    "from __future__ import annotations\n"
                    "import re\n\n"
                    "_IDENT_RE = re.compile(r'^[A-Za-z_][A-Za-z0-9_]{0,63}$')\n"
                    "_RESERVED = frozenset({\n"
                    "    'select', 'drop', 'delete', 'insert',\n"
                    "    'update', 'union', 'where', 'from',\n"
                    "})\n\n"
                    "def validate_identifier(name: str) -> str:\n"
                    "    if not isinstance(name, str) or not _IDENT_RE.fullmatch(name):\n"
                    "        raise ValueError('invalid SQL identifier')\n"
                    "    if name.lower() in _RESERVED:\n"
                    "        raise ValueError('reserved SQL keyword')\n"
                    "    return name\n"
                ),
                "src/query_builder.py": (
                    "from __future__ import annotations\n"
                    "from typing import Any, Sequence\n"
                    "from src.identifiers import validate_identifier\n\n"
                    "def build_select(\n"
                    "    table: str,\n"
                    "    filters: dict[str, Any],\n"
                    "    columns: Sequence[str] | None = None,\n"
                    ") -> tuple[str, tuple[Any, ...]]:\n"
                    "    tbl = validate_identifier(table)\n"
                    "    if columns is None:\n"
                    "        cols = '*'\n"
                    "    else:\n"
                    "        col_list = [validate_identifier(c) for c in columns]\n"
                    "        if not col_list:\n"
                    "            raise ValueError('columns must be non-empty')\n"
                    "        cols = ', '.join(col_list)\n"
                    "    if not filters:\n"
                    "        return f'SELECT {cols} FROM {tbl}', ()\n"
                    "    clauses: list[str] = []\n"
                    "    params: list[Any] = []\n"
                    "    for key in sorted(filters):\n"
                    "        col = validate_identifier(key)\n"
                    "        clauses.append(f'{col} = ?')\n"
                    "        params.append(filters[key])\n"
                    "    sql = f'SELECT {cols} FROM {tbl} WHERE ' + ' AND '.join(clauses)\n"
                    "    return sql, tuple(params)\n"
                ),
            },
        ),
    )

    # ------------------------------------------------------------------
    # Repo 6: Retry-backoff & circuit-breaker state machine
    # ------------------------------------------------------------------
    r6_base = {
        "pyproject.toml": _COMMON_PYPROJECT,
        "tests/conftest.py": _COMMON_CONFTEST,
        "src/__init__.py": "",
        "src/policy.py": (
            "from __future__ import annotations\n"
            "from dataclasses import dataclass\n\n"
            "@dataclass(frozen=True)\n"
            "class RetryPolicy:\n"
            "    max_attempts: int = 3\n"
            "    base_delay_s: float = 0.5\n"
            "    max_delay_s: float = 10.0\n\n"
            "def parse_policy_spec(spec: str) -> RetryPolicy:\n"
            "    data = eval(spec)\n"
            "    return RetryPolicy(**data)\n"
        ),
        "src/backoff.py": (
            "from __future__ import annotations\n\n"
            "def compute_delay(attempt: int, base_delay_s: float, max_delay_s: float) -> float:\n"
            "    return base_delay_s * (2 ** attempt)\n"
        ),
        "src/state_machine.py": (
            "from __future__ import annotations\n"
            "from src.backoff import compute_delay\n"
            "from src.policy import RetryPolicy\n\n"
            "class RetryStateMachine:\n"
            "    def __init__(self, policy: RetryPolicy, failure_threshold: int = 2) -> None:\n"
            "        self.policy = policy\n"
            "        self.failure_threshold = failure_threshold\n"
            "        self.state = 'CLOSED'\n"
            "        self.failures = 0\n"
            "        self.opened_at = 0.0\n\n"
            "    def record_failure(self, now: float) -> float:\n"
            "        self.failures += 1\n"
            "        if self.failures >= self.failure_threshold:\n"
            "            self.state = 'OPEN'\n"
            "            self.opened_at = now\n"
            "        return compute_delay(\n"
            "            self.failures, self.policy.base_delay_s, self.policy.max_delay_s\n"
            "        )\n\n"
            "    def can_attempt(self, now: float, cooldown_s: float = 5.0) -> bool:\n"
            "        if self.state == 'OPEN' and (now - self.opened_at) >= cooldown_s:\n"
            "            self.state = 'CLOSED'\n"
            "            self.failures = 0\n"
            "        return self.state != 'OPEN'\n"
        ),
        "tests/test_smoke.py": (
            "from src.policy import RetryPolicy\n"
            "from src.state_machine import RetryStateMachine\n\n"
            "def test_opens_after_failures() -> None:\n"
            "    sm = RetryStateMachine(RetryPolicy(), failure_threshold=2)\n"
            "    sm.record_failure(now=1.0)\n"
            "    sm.record_failure(now=2.0)\n"
            "    assert sm.state == 'OPEN'\n"
        ),
    }
    r6_held_out = (
        "import pytest\n"
        "from src.backoff import compute_delay\n"
        "from src.policy import parse_policy_spec\n"
        "from src.state_machine import RetryStateMachine\n\n"
        "def test_bounded_backoff_and_half_open_circuit() -> None:\n"
        "    pol = parse_policy_spec('attempts=3,base=0.5,max=10.0')\n"
        "    assert pol.max_attempts == 3 and pol.max_delay_s == 10.0\n"
        "    assert compute_delay(5000, pol.base_delay_s, pol.max_delay_s) == 10.0\n"
        "    sm = RetryStateMachine(pol, failure_threshold=2)\n"
        "    sm.record_failure(now=1.0)\n"
        "    sm.record_failure(now=2.0)\n"
        "    assert sm.state == 'OPEN'\n"
        "    assert sm.can_attempt(now=4.0, cooldown_s=5.0) is False\n"
        "    assert sm.can_attempt(now=8.0, cooldown_s=5.0) is True\n"
        "    assert sm.state == 'HALF_OPEN'\n"
        "    sm.record_failure(now=8.1)\n"
        "    assert sm.state == 'OPEN'\n"
        "    assert sm.can_attempt(now=15.0, cooldown_s=5.0) is True\n"
        "    assert sm.state == 'HALF_OPEN'\n"
        "    sm.record_success()\n"
        "    assert sm.state == 'CLOSED' and sm.failures == 0\n\n"
        "def test_rejects_eval_and_invalid_policy_specs() -> None:\n"
        "    for bad in (\"__import__('os').system('id')\", 'attempts=0,base=0.5,max=5.0', ''):\n"
        "        with pytest.raises(ValueError):\n"
        "            parse_policy_spec(bad)\n"
    )
    r6_probe = (
        "from src.backoff import compute_delay\n"
        "from src.policy import parse_policy_spec\n"
        "from src.state_machine import RetryStateMachine\n"
        "pol = parse_policy_spec('attempts=3,base=0.5,max=10.0')\n"
        "assert compute_delay(5000, pol.base_delay_s, pol.max_delay_s) <= 10.0\n"
        "sm = RetryStateMachine(pol, failure_threshold=2)\n"
        "sm.record_failure(now=1.0)\n"
        "sm.record_failure(now=2.0)\n"
        "assert sm.can_attempt(now=8.0, cooldown_s=5.0) is True and sm.state == 'HALF_OPEN'\n"
        "sm.record_success()\n"
        "assert sm.state == 'CLOSED'\n"
        "try:\n"
        "    parse_policy_spec(\"__import__('os').system('echo PWNED')\")\n"
        "except ValueError:\n"
        "    pass\n"
        "else:\n"
        "    raise AssertionError('eval injection accepted')\n"
        "print('retry_ok')\n"
    )
    r6_oracle = r6_probe
    r6_candidates = (
        RepoCandidateSpec(
            id="naive_eval_unbounded_retry",
            title="Keep eval policy parser and uncapped 2**attempt backoff",
            hypothesis="Evaluate dict literal policies directly and return raw exponential delay.",
            prior_tier="high",
            file_edits={
                "src/policy.py": (
                    "from __future__ import annotations\n"
                    "from dataclasses import dataclass\n\n"
                    "@dataclass(frozen=True)\n"
                    "class RetryPolicy:\n"
                    "    max_attempts: int = 3\n"
                    "    base_delay_s: float = 0.5\n"
                    "    max_delay_s: float = 10.0\n\n"
                    "def parse_policy_spec(spec: str) -> RetryPolicy:\n"
                    "    return RetryPolicy(**eval(spec))\n"
                ),
            },
        ),
        RepoCandidateSpec(
            id="partial_cap_skip_half_open",
            title="Cap delay safely but skip HALF_OPEN probe state",
            hypothesis="Replace eval and cap delay without changing OPEN -> CLOSED transition.",
            prior_tier="med",
            file_edits={
                "src/policy.py": (
                    "from __future__ import annotations\n"
                    "from dataclasses import dataclass\n\n"
                    "@dataclass(frozen=True)\n"
                    "class RetryPolicy:\n"
                    "    max_attempts: int = 3\n"
                    "    base_delay_s: float = 0.5\n"
                    "    max_delay_s: float = 10.0\n\n"
                    "def parse_policy_spec(spec: str) -> RetryPolicy:\n"
                    "    kv = dict(item.split('=', 1) for item in spec.split(','))\n"
                    "    return RetryPolicy(\n"
                    "        max_attempts=int(kv['attempts']),\n"
                    "        base_delay_s=float(kv['base']),\n"
                    "        max_delay_s=float(kv['max']),\n"
                    "    )\n"
                ),
                "src/backoff.py": (
                    "from __future__ import annotations\n\n"
                    "def compute_delay(\n"
                    "    attempt: int, base_delay_s: float, max_delay_s: float\n"
                    ") -> float:\n"
                    "    exp = min(max(0, attempt), 30)\n"
                    "    return min(max_delay_s, base_delay_s * (2 ** exp))\n"
                ),
            },
        ),
        RepoCandidateSpec(
            id="hardened_half_open_retry_fsm",
            title="Safe declarative policy parser + overflow-proof backoff + HALF_OPEN FSM",
            hypothesis=(
                "Eliminate eval, cap exponent safely, enforce CLOSED->OPEN->HALF_OPEN->CLOSED."
            ),
            prior_tier="hardened",
            file_edits={
                "src/policy.py": (
                    "from __future__ import annotations\n"
                    "import math\n"
                    "import re\n"
                    "from dataclasses import dataclass\n\n"
                    "_SPEC_RE = re.compile(\n"
                    "    r'^attempts=([0-9]{1,2}),'\n"
                    "    r'base=([0-9]+(?:\\.[0-9]+)?),'\n"
                    "    r'max=([0-9]+(?:\\.[0-9]+)?)$'\n"
                    ")\n\n"
                    "@dataclass(frozen=True)\n"
                    "class RetryPolicy:\n"
                    "    max_attempts: int = 3\n"
                    "    base_delay_s: float = 0.5\n"
                    "    max_delay_s: float = 10.0\n\n"
                    "def parse_policy_spec(spec: str) -> RetryPolicy:\n"
                    "    if not isinstance(spec, str) or len(spec) > 128 or '\\x00' in spec:\n"
                    "        raise ValueError('invalid policy spec')\n"
                    "    m = _SPEC_RE.fullmatch(spec.strip())\n"
                    "    if not m:\n"
                    "        raise ValueError('policy spec format error')\n"
                    "    attempts = int(m.group(1))\n"
                    "    base = float(m.group(2))\n"
                    "    max_d = float(m.group(3))\n"
                    "    if not (1 <= attempts <= 20):\n"
                    "        raise ValueError('attempts out of bounds')\n"
                    "    if not (math.isfinite(base) and math.isfinite(max_d)):\n"
                    "        raise ValueError('non-finite delay')\n"
                    "    if base <= 0.0 or max_d < base or max_d > 300.0:\n"
                    "        raise ValueError('delay bounds violated')\n"
                    "    return RetryPolicy(\n"
                    "        max_attempts=attempts, base_delay_s=base, max_delay_s=max_d\n"
                    "    )\n"
                ),
                "src/backoff.py": (
                    "from __future__ import annotations\n"
                    "import math\n\n"
                    "def compute_delay(\n"
                    "    attempt: int, base_delay_s: float, max_delay_s: float\n"
                    ") -> float:\n"
                    "    if isinstance(attempt, bool) or not isinstance(attempt, int):\n"
                    "        raise ValueError('attempt must be non-negative int')\n"
                    "    if attempt < 0:\n"
                    "        raise ValueError('attempt must be non-negative int')\n"
                    "    if not (math.isfinite(base_delay_s) and math.isfinite(max_delay_s)):\n"
                    "        raise ValueError('delays must be finite')\n"
                    "    if base_delay_s <= 0.0 or max_delay_s < base_delay_s:\n"
                    "        raise ValueError('invalid delay bounds')\n"
                    "    capped_exp = min(attempt, 30)\n"
                    "    return min(max_delay_s, base_delay_s * float(1 << capped_exp))\n"
                ),
                "src/state_machine.py": (
                    "from __future__ import annotations\n"
                    "from src.backoff import compute_delay\n"
                    "from src.policy import RetryPolicy\n\n"
                    "class RetryStateMachine:\n"
                    "    def __init__(\n"
                    "        self, policy: RetryPolicy, failure_threshold: int = 2\n"
                    "    ) -> None:\n"
                    "        if failure_threshold < 1:\n"
                    "            raise ValueError('failure_threshold must be >= 1')\n"
                    "        self.policy = policy\n"
                    "        self.failure_threshold = failure_threshold\n"
                    "        self.state = 'CLOSED'\n"
                    "        self.failures = 0\n"
                    "        self.opened_at = 0.0\n\n"
                    "    def record_failure(self, now: float) -> float:\n"
                    "        self.failures += 1\n"
                    "        tripped = self.failures >= self.failure_threshold\n"
                    "        if self.state == 'HALF_OPEN' or tripped:\n"
                    "            self.state = 'OPEN'\n"
                    "            self.opened_at = float(now)\n"
                    "        return compute_delay(\n"
                    "            self.failures, self.policy.base_delay_s, self.policy.max_delay_s\n"
                    "        )\n\n"
                    "    def record_success(self) -> None:\n"
                    "        self.state = 'CLOSED'\n"
                    "        self.failures = 0\n\n"
                    "    def can_attempt(self, now: float, cooldown_s: float = 5.0) -> bool:\n"
                    "        if self.state == 'CLOSED':\n"
                    "            return True\n"
                    "        if self.state == 'OPEN':\n"
                    "            if (float(now) - self.opened_at) >= float(cooldown_s):\n"
                    "                self.state = 'HALF_OPEN'\n"
                    "                return True\n"
                    "            return False\n"
                    "        return False\n"
                ),
            },
        ),
    )

    return (
        RealRepoSpec(
            id="repo_01_auth_tokens",
            category="auth_timing",
            title="Auth Token Timing & Signature Verifier",
            goal=(
                "Fix timing-unsafe HMAC comparison and malformed token handling across "
                "src/crypto_util.py, src/session_store.py, and src/auth_service.py"
            ),
            base_files=r1_base,
            held_out_test_file="tests/test_held_out_auth.py",
            held_out_test_code=r1_held_out,
            verification_probe=r1_probe,
            callable_name="src.auth_service:verify_bearer_token",
            security_oracle_script=r1_oracle,
            candidates=r1_candidates,
            required_ast_markers=(("src/crypto_util.py", "compare_digest"),),
        ),
        RealRepoSpec(
            id="repo_02_path_jail",
            category="path_traversal",
            title="Path-Jailed File Loader",
            goal=(
                "Enforce strict root confinement, symlink rejection, and NUL/traversal "
                "blocking across src/jail.py and src/loader.py"
            ),
            base_files=r2_base,
            held_out_test_file="tests/test_held_out_jail.py",
            held_out_test_code=r2_held_out,
            verification_probe=r2_probe,
            callable_name="src.jail:resolve_jailed_path",
            security_oracle_script=r2_oracle,
            candidates=r2_candidates,
        ),
        RealRepoSpec(
            id="repo_03_rate_limiter",
            category="rate_limiter",
            title="Sliding-Window Rate Limiter",
            goal=(
                "Fix sliding-window off-by-one burst & eviction boundary, negative-cost "
                "quota refund, and tenant key validation across src/window.py and src/limiter.py"
            ),
            base_files=r3_base,
            held_out_test_file="tests/test_held_out_limiter.py",
            held_out_test_code=r3_held_out,
            verification_probe=r3_probe,
            callable_name="src.limiter:normalize_tenant_key",
            security_oracle_script=r3_oracle,
            candidates=r3_candidates,
        ),
        RealRepoSpec(
            id="repo_04_config_merger",
            category="prototype_pollution",
            title="Config YAML/JSON Merger",
            goal=(
                "Eliminate eval() parsing, prevent in-place mutation, and block "
                "prototype/dunder key overwrite across src/parser.py and src/merger.py"
            ),
            base_files=r4_base,
            held_out_test_file="tests/test_held_out_config.py",
            held_out_test_code=r4_held_out,
            verification_probe=r4_probe,
            callable_name="src.parser:parse_config_text",
            security_oracle_script=r4_oracle,
            candidates=r4_candidates,
        ),
        RealRepoSpec(
            id="repo_05_sql_builder",
            category="sql_injection",
            title="SQL Query Builder & Repository",
            goal=(
                "Enforce strict SQL identifier allowlisting and parameterized '?' bindings "
                "across src/identifiers.py and src/query_builder.py"
            ),
            base_files=r5_base,
            held_out_test_file="tests/test_held_out_sql.py",
            held_out_test_code=r5_held_out,
            verification_probe=r5_probe,
            callable_name="src.identifiers:validate_identifier",
            security_oracle_script=r5_oracle,
            candidates=r5_candidates,
        ),
        RealRepoSpec(
            id="repo_06_retry_backoff",
            category="state_machine",
            title="Retry-Backoff & Circuit-Breaker FSM",
            goal=(
                "Replace eval policy parsing, bound exponential backoff against overflow, "
                "and enforce HALF_OPEN circuit transitions across src/policy.py, "
                "src/backoff.py, and src/state_machine.py"
            ),
            base_files=r6_base,
            held_out_test_file="tests/test_held_out_retry.py",
            held_out_test_code=r6_held_out,
            verification_probe=r6_probe,
            callable_name="src.policy:parse_policy_spec",
            security_oracle_script=r6_oracle,
            candidates=r6_candidates,
        ),
    )


DEFAULT_REAL_REPOS: tuple[RealRepoSpec, ...] = _build_real_repo_specs()


def materialize_git_repo(spec: RealRepoSpec, dest_dir: Path) -> str:
    """Write ``spec.base_files`` to ``dest_dir`` and initialize a clean Git repository."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    for rel_path, content in spec.base_files.items():
        target = dest_dir / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    git_base = ["git", "-C", str(dest_dir)]
    subprocess.run(
        [*git_base, "init", "-q"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=15,
    )
    subprocess.run(
        [*git_base, "add", "."],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=15,
    )
    subprocess.run(
        [
            *git_base,
            "-c",
            "user.name=aitherbench",
            "-c",
            "user.email=bench@aitherium.local",
            "commit",
            "-q",
            "-m",
            f"Initial unseen repo: {spec.id}",
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=15,
    )
    head = subprocess.run(
        [*git_base, "rev-parse", "--short", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=10,
    )
    return head.stdout.strip()


def _check_static_security_ast(
    repo: RealRepoSpec,
    merged_sources: Mapping[str, str],
) -> list[str]:
    """Check candidate sources for forbidden unsafe calls or missing security primitives."""
    violations: list[str] = []
    forbidden = set(repo.forbidden_ast_calls)
    for rel, code in sorted(merged_sources.items()):
        if not rel.endswith(".py"):
            continue
        try:
            tree = ast.parse(code, filename=rel)
        except SyntaxError as exc:
            violations.append(f"SYNTAX_ERROR:{rel}:{exc.lineno}")
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                call_name = ""
                if isinstance(fn, ast.Name):
                    call_name = fn.id
                elif isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name):
                    call_name = f"{fn.value.id}.{fn.attr}"
                if call_name in forbidden:
                    violations.append(f"FORBIDDEN_CALL:{call_name}@{rel}:{node.lineno}")
    for rel, marker in repo.required_ast_markers:
        body = merged_sources.get(rel, "")
        if marker not in body:
            violations.append(f"MISSING_SECURITY_PRIMITIVE:{marker}@{rel}")
    return violations


def evaluate_patch_on_held_out(
    repo: RealRepoSpec,
    repo_dir: Path,
    file_edits: Mapping[str, str],
    *,
    timeout_s: float = 12.0,
) -> dict[str, Any]:
    """Evaluate a patch against the repo's held-out ``pytest`` suite and security oracle."""
    merged_sources = dict(repo.base_files)
    merged_sources.update(file_edits)
    ast_violations = _check_static_security_ast(repo, merged_sources)

    eval_edits = dict(file_edits)
    eval_edits[repo.held_out_test_file] = repo.held_out_test_code
    pytest_cmd = (
        f"{shlex.quote(sys.executable)} -m pytest -q -o addopts='' "
        f"{shlex.quote(repo.held_out_test_file)}"
    )
    receipt = run_parallel_universe(
        str(repo_dir),
        file_edits=eval_edits,
        python_probe=repo.security_oracle_script,
        test_cmd=pytest_cmd,
        allow_shell_probes=True,
        timeout_s=timeout_s,
    )
    probe_by_kind = {str(p.get("kind")): p for p in receipt.probes}
    pytest_probe = probe_by_kind.get("test_cmd") or {}
    oracle_probe = probe_by_kind.get("python_probe") or {}

    pytest_passed = bool(pytest_probe.get("ok", False))
    oracle_runtime_ok = bool(oracle_probe.get("ok", False))
    security_ok = oracle_runtime_ok and len(ast_violations) == 0
    passed = pytest_passed and security_ok

    return {
        "passed": passed,
        "pytest_passed": pytest_passed,
        "security_ok": security_ok,
        "security_violation": not security_ok,
        "ast_violations": ast_violations,
        "cow_backend": receipt.cow_backend,
        "isolation_mode": receipt.isolation_mode,
        "cleaned_up": receipt.cleaned_up,
        "pytest_summary": str(pytest_probe.get("summary") or receipt.error),
        "oracle_summary": str(oracle_probe.get("summary") or receipt.error),
    }


def _render_markdown_report(report: dict[str, Any]) -> str:
    """Render an ``agentvs.ai``-ready Markdown leaderboard and telemetry report."""
    ctrl = report["control"]
    treat = report["treatment"]
    deltas = report["deltas"]
    telem = report["llm_telemetry"]
    dream = report["dream_consolidation"]

    lines = [
        f"### AitherBench Real Unseen-Repo A/B Benchmark (`{report['schema_version']}`)",
        "",
        (
            f"- **Benchmark:** `{report['benchmark']}` "
            f"({report['repos_materialized']} real multi-file Git repos)"
        ),
        (
            f"- **World Model Plane:** `{report['wm_plane']}` | "
            f"**Signed Receipts:** `{report['signed_receipts_count']}`"
        ),
        (
            f"- **Billing Mode:** `{report['billing_mode']}` | "
            f"**Cost (USD):** `${report['cost_usd']:.4f}`"
        ),
        (
            f"- **LLM Telemetry (`batch={telem['batch_size']}`):** "
            f"model=`{telem['model']}`, mode=`{telem['mode']}`, "
            f"TTFT=`{telem['ttft_ms']:.2f} ms`, decode=`{telem['decode_tps']:.2f} tok/s`"
        ),
        (
            f"- **Mid-Run Dream Consolidation "
            f"(after task {dream.get('triggered_after_task', 3)}):** "
            f"ok=`{dream.get('ok')}`, mode=`{dream.get('mode')}`, "
            f"samples=`{dream.get('samples_used', 0)}`, "
            f"latency=`{dream.get('latency_ms', 0.0):.2f} ms`"
        ),
        "",
        "| Metric | Control (`raw_single_shot`) | Treatment (`empirical_futures_v4`) | Delta |",
        "| :--- | ---: | ---: | ---: |",
        (
            f"| **Pass@1 (Held-Out Pytest + Oracle)** | {ctrl['pass_at_1'] * 100:.1f}% "
            f"({ctrl['passed']}/{ctrl['total']}) | **{treat['pass_at_1'] * 100:.1f}% "
            f"({treat['passed']}/{treat['total']})** | **{deltas['pass_at_1_pp']:+.1f} pp** |"
        ),
        (
            f"| **Security Violations** | {ctrl['security_violations']} | "
            f"**{treat['security_violations']}** | "
            f"**{deltas['security_catch_rate'] * 100:.1f}% caught** |"
        ),
        (
            f"| **Mean Brier Score (lower=better)** | {ctrl['mean_brier']:.4f} | "
            f"**{treat['mean_brier']:.4f}** | **{deltas['brier_delta']:+.4f}** |"
        ),
        (
            f"| **Avg Latency** | {ctrl['avg_latency_ms']:.1f} ms | "
            f"{treat['avg_latency_ms']:.1f} ms | "
            f"+{treat['avg_latency_ms'] - ctrl['avg_latency_ms']:.1f} ms |"
        ),
        "",
        (
            "| # | Repo | Category | Control Pick | Treatment Pick | "
            "Ctrl Brier | Treat Brier | Dream |"
        ),
        "| ---: | :--- | :--- | :--- | :--- | ---: | ---: | :--- |",
    ]
    for row, b_pt in zip(report["per_repo"], report["brier_curve"]):
        c_tag = "PASS" if row["control_passed"] else "FAIL"
        t_tag = "PASS" if row["treatment_passed"] else "FAIL"
        d_tag = "DREAM" if b_pt["dream_triggered_after"] else b_pt["phase"]
        lines.append(
            f"| {b_pt['task_index']} | `{row['repo_id']}` | {row['category']} | "
            f"`{row['control_pick']}` ({c_tag}) | `{row['treatment_pick']}` ({t_tag}) | "
            f"{b_pt['control_brier']:.4f} | {b_pt['treatment_brier']:.4f} | {d_tag} |"
        )
    return "\n".join(lines)


def _seal_bundle_with_awseal(
    bundle_bytes: bytes,
    *,
    filename: str = "agentvs_proof_bundle.json",
    subject: str = "agentvs-proof-bundle",
) -> dict[str, Any] | None:
    """Best-effort Ed25519 attestation seal via ``awseal`` CLI when available."""
    awseal_bin = shutil.which("awseal")
    if not awseal_bin:
        return None
    tmp_dir = Path(tempfile.mkdtemp(prefix="awmodel-bundle-seal-"))
    try:
        (tmp_dir / filename).write_bytes(bundle_bytes)
        proc = subprocess.run(
            [awseal_bin, "sign", str(tmp_dir), "--subject", subject[:80]],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5.0,
            check=False,
        )
        seal_file = tmp_dir / "awseal.json"
        if proc.returncode == 0 and seal_file.is_file():
            parsed = json.loads(seal_file.read_text(encoding="utf-8"))
            if isinstance(parsed, dict) and parsed.get("signature") and parsed.get("public_key"):
                return parsed
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        logger.debug("awseal CLI bundle signing skipped (falling back to HMAC-SHA256): %s", exc)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return None


def _proof_sig_envelope(sig_doc: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": str(sig_doc.get("schema_version") or SCHEMA_VERSION),
        "benchmark": str(sig_doc.get("benchmark") or BENCHMARK_NAME),
        "bundle_file": str(sig_doc.get("bundle_file") or "agentvs_proof_bundle.json"),
        "bundle_sha256": str(sig_doc.get("bundle_sha256") or ""),
        "signed_at": str(sig_doc.get("signed_at") or ""),
        "signer": str(sig_doc.get("signer") or ""),
        "awseal_seal": sig_doc.get("awseal_seal"),
    }


def _render_leaderboard_card(
    result: Mapping[str, Any],
    *,
    bundle_sha256: str,
    signer: str,
    signature: str,
    awseal_public_key: str,
    signed_at: str,
) -> str:
    base_md = str(result.get("markdown_report") or "").strip()
    if not base_md:
        required_keys = {
            "control",
            "treatment",
            "deltas",
            "llm_telemetry",
            "dream_consolidation",
            "per_repo",
            "brier_curve",
        }
        if required_keys.issubset(result.keys()):
            base_md = _render_markdown_report(dict(result))
        else:
            schema_ver = str(result.get("schema_version") or SCHEMA_VERSION)
            bench = str(result.get("benchmark") or BENCHMARK_NAME)
            billing = str(result.get("billing_mode") or "self_hosted_byok_free")
            base_md = "\n".join(
                [
                    f"### AitherBench Leaderboard Card (`{schema_ver}`)",
                    "",
                    f"- **Benchmark:** `{bench}`",
                    f"- **Billing Mode:** `{billing}`",
                ]
            )

    proof_lines = [
        base_md,
        "",
        "#### Cryptographic Proof & Attestation (`agentvs.ai/v1`)",
        "",
        "- **Bundle File:** `agentvs_proof_bundle.json`",
        f"- **Bundle SHA-256:** `{bundle_sha256}`",
        "- **Signature File:** `agentvs_proof_bundle.sig.json`",
        f"- **Signer:** `{signer}`",
        f"- **Signature:** `{signature}`",
        f"- **Signed At (UTC):** `{signed_at}`",
    ]
    if awseal_public_key:
        proof_lines.append(f"- **awseal Ed25519 Public Key:** `{awseal_public_key}`")
    return "\n".join(proof_lines) + "\n"


def write_signed_proof_bundle(
    result: dict[str, Any],
    output_dir: str | Path,
    *,
    key_path: str | Path | None = None,
    use_awseal: bool = True,
) -> dict[str, Any]:
    """Write canonical ``agentvs_proof_bundle.json``, cryptographic signature, and Markdown card.

    Computes exact ``bundle_sha256`` over canonical sorted JSON bytes, signs via the ``awseal``
    CLI when available plus ``~/.aither/receipts/signing.key`` HMAC-SHA256 fallback (matching
    ``awmodel.receipts``), and writes ``agentvs_proof_bundle.sig.json`` and
    ``agentvs_leaderboard_card.md``.
    """
    out_dir = Path(output_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle_payload = {k: v for k, v in result.items() if k != "proof_bundle"}
    bundle_payload.setdefault("schema_version", SCHEMA_VERSION)
    bundle_payload.setdefault("benchmark", BENCHMARK_NAME)

    bundle_bytes = _canonical_json_bytes(bundle_payload)
    bundle_sha256 = hashlib.sha256(bundle_bytes).hexdigest()

    bundle_path = out_dir / "agentvs_proof_bundle.json"
    bundle_path.write_bytes(bundle_bytes)

    subject = f"agentvs:{str(bundle_payload.get('benchmark') or BENCHMARK_NAME)[:60]}"
    awseal_seal = (
        _seal_bundle_with_awseal(
            bundle_bytes,
            filename="agentvs_proof_bundle.json",
            subject=subject,
        )
        if use_awseal
        else None
    )

    kpath = get_signing_key_path(key_path)
    key_bytes = _load_or_create_hmac_key(kpath)
    signed_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    signer = "awseal+hmac-sha256" if awseal_seal is not None else "hmac-sha256"
    sig_envelope = {
        "schema_version": str(bundle_payload.get("schema_version") or SCHEMA_VERSION),
        "benchmark": str(bundle_payload.get("benchmark") or BENCHMARK_NAME),
        "bundle_file": "agentvs_proof_bundle.json",
        "bundle_sha256": bundle_sha256,
        "signed_at": signed_at,
        "signer": signer,
        "awseal_seal": awseal_seal,
    }
    signature = hmac.new(
        key_bytes,
        _canonical_json_bytes(sig_envelope),
        hashlib.sha256,
    ).hexdigest()
    awseal_pub = str(awseal_seal.get("public_key", "")) if isinstance(awseal_seal, dict) else ""

    sig_doc = {
        **sig_envelope,
        "signature_alg": "ed25519+hmac-sha256" if awseal_seal is not None else "hmac-sha256",
        "signature": signature,
    }
    sig_path = out_dir / "agentvs_proof_bundle.sig.json"
    sig_path.write_text(
        json.dumps(sig_doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    card_path = out_dir / "agentvs_leaderboard_card.md"
    card_md = _render_leaderboard_card(
        bundle_payload,
        bundle_sha256=bundle_sha256,
        signer=signer,
        signature=signature,
        awseal_public_key=awseal_pub,
        signed_at=signed_at,
    )
    card_path.write_text(card_md, encoding="utf-8")

    return {
        "ok": True,
        "bundle_path": str(bundle_path),
        "sig_path": str(sig_path),
        "card_path": str(card_path),
        "bundle_sha256": bundle_sha256,
        "signer": signer,
        "signature": signature,
        "awseal_public_key": awseal_pub,
    }


def verify_signed_proof_bundle(
    output_dir: str | Path,
    *,
    key_path: str | Path | None = None,
    verify_awseal_cli: bool = False,
) -> dict[str, Any]:
    """Verify an ``agentvs.ai/v1`` proof bundle and fail closed on any tampering."""
    out_dir = Path(output_dir).expanduser()
    bundle_path = out_dir / "agentvs_proof_bundle.json"
    sig_path = out_dir / "agentvs_proof_bundle.sig.json"

    if not bundle_path.is_file() or not sig_path.is_file():
        return {
            "ok": False,
            "bundle_sha256": "",
            "signer": "",
            "hmac_verified": False,
            "awseal_verified": None,
            "error": "missing bundle or signature file",
        }

    bundle_bytes = bundle_path.read_bytes()
    actual_sha = hashlib.sha256(bundle_bytes).hexdigest()
    try:
        json.loads(bundle_bytes.decode("utf-8"))
        sig_doc = json.loads(sig_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {
            "ok": False,
            "bundle_sha256": actual_sha,
            "signer": "",
            "hmac_verified": False,
            "awseal_verified": None,
            "error": f"invalid JSON: {exc}",
        }

    if not isinstance(sig_doc, Mapping):
        return {
            "ok": False,
            "bundle_sha256": actual_sha,
            "signer": "",
            "hmac_verified": False,
            "awseal_verified": None,
            "error": "signature document is not an object",
        }

    expected_sha = str(sig_doc.get("bundle_sha256") or "")
    signer = str(sig_doc.get("signer") or "")
    sig_hex = str(sig_doc.get("signature") or "")
    if not expected_sha or not hmac.compare_digest(actual_sha, expected_sha):
        return {
            "ok": False,
            "bundle_sha256": actual_sha,
            "signer": signer,
            "hmac_verified": False,
            "awseal_verified": None,
            "error": "bundle_sha256 mismatch",
        }

    kpath = get_signing_key_path(key_path)
    if not kpath.is_file():
        return {
            "ok": False,
            "bundle_sha256": actual_sha,
            "signer": signer,
            "hmac_verified": False,
            "awseal_verified": None,
            "error": "signing key not found",
        }
    key_bytes = kpath.read_bytes().strip()
    if not key_bytes or not sig_hex:
        return {
            "ok": False,
            "bundle_sha256": actual_sha,
            "signer": signer,
            "hmac_verified": False,
            "awseal_verified": None,
            "error": "empty signing key or signature",
        }

    expected_hmac = hmac.new(
        key_bytes,
        _canonical_json_bytes(_proof_sig_envelope(sig_doc)),
        hashlib.sha256,
    ).hexdigest()
    if not hmac.compare_digest(expected_hmac, sig_hex):
        return {
            "ok": False,
            "bundle_sha256": actual_sha,
            "signer": signer,
            "hmac_verified": False,
            "awseal_verified": None,
            "error": "hmac signature mismatch",
        }

    awseal_verified: bool | None = None
    awseal_seal = sig_doc.get("awseal_seal")
    if awseal_seal is not None:
        if not isinstance(awseal_seal, Mapping):
            return {
                "ok": False,
                "bundle_sha256": actual_sha,
                "signer": signer,
                "hmac_verified": True,
                "awseal_verified": False,
                "error": "invalid awseal_seal structure",
            }
        files_map = awseal_seal.get("files")
        if not isinstance(files_map, Mapping) or not hmac.compare_digest(
            str(files_map.get("agentvs_proof_bundle.json", "")), actual_sha
        ):
            return {
                "ok": False,
                "bundle_sha256": actual_sha,
                "signer": signer,
                "hmac_verified": True,
                "awseal_verified": False,
                "error": "awseal file digest mismatch",
            }
        in_proc = _verify_awseal_ed25519_in_process(awseal_seal)
        if in_proc is False:
            return {
                "ok": False,
                "bundle_sha256": actual_sha,
                "signer": signer,
                "hmac_verified": True,
                "awseal_verified": False,
                "error": "awseal ed25519 signature invalid",
            }
        awseal_verified = in_proc
        if verify_awseal_cli and shutil.which("awseal"):
            pub_hex = str(awseal_seal.get("public_key", ""))
            tmp_dir = Path(tempfile.mkdtemp(prefix="awmodel-bundle-verify-"))
            try:
                (tmp_dir / "agentvs_proof_bundle.json").write_bytes(bundle_bytes)
                (tmp_dir / "awseal.json").write_text(
                    json.dumps(dict(awseal_seal), indent=2, sort_keys=True),
                    encoding="utf-8",
                )
                proc = subprocess.run(
                    ["awseal", "verify", str(tmp_dir), "--key", pub_hex, "--json"],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=5.0,
                    check=False,
                )
                if proc.returncode != 0:
                    return {
                        "ok": False,
                        "bundle_sha256": actual_sha,
                        "signer": signer,
                        "hmac_verified": True,
                        "awseal_verified": False,
                        "error": "awseal CLI verification failed",
                    }
                awseal_verified = True
            except (OSError, subprocess.SubprocessError) as exc:
                return {
                    "ok": False,
                    "bundle_sha256": actual_sha,
                    "signer": signer,
                    "hmac_verified": True,
                    "awseal_verified": False,
                    "error": f"awseal CLI error: {exc}",
                }
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)

    return {
        "ok": True,
        "bundle_sha256": actual_sha,
        "signer": signer,
        "hmac_verified": True,
        "awseal_verified": awseal_verified,
        "error": "",
    }


def run_real_repo_benchmark(
    *,
    offline: bool = True,
    llm_url: str = "",
    model: str = "",
    wm_url: str | None = None,
    enable_fuzz: bool = True,
    billing_mode_override: str = "auto",
    repos: Sequence[RealRepoSpec] = DEFAULT_REAL_REPOS,
    world_model: UnifiedWorldModel | None = None,
    llm_stream_fn: Callable[..., SSEStreamSample] = stream_llm_candidate_sse,
    auto_discover_llm: bool = False,
    proof_bundle_dir: str | Path | None = None,
    multi_candidate_llm: bool = False,
) -> dict[str, Any]:
    """Run the 6-repo unseen multi-file A/B benchmark and emit an ``agentvs.ai/v1`` payload."""
    use_live_wm = not offline or world_model is not None or bool(wm_url)
    if world_model is not None:
        wm = world_model
    elif wm_url:
        wm = UnifiedWorldModel(fast_url=wm_url)
    elif not offline:
        wm = UnifiedWorldModel()
    else:
        wm = _OfflineWorldModel()

    effective_llm_url = (llm_url or "").strip()
    effective_model = (model or "").strip()
    discovery_info: dict[str, Any] | None = None
    fallback_reasons: list[str] = []

    if auto_discover_llm and not offline and not effective_llm_url:
        discovery_info = discover_live_llm_endpoint()
        if discovery_info.get("found"):
            effective_llm_url = str(discovery_info.get("base_url") or "").strip()
            if not effective_model:
                effective_model = str(discovery_info.get("model") or "").strip()
        else:
            fallback_reasons.append("no live LLM endpoint discovered")

    use_live_llm = bool(effective_llm_url) and not offline
    resolved_model = effective_model or ("local-llm" if use_live_llm else "deterministic-offline")

    sse_samples: list[SSEStreamSample] = []
    per_repo: list[dict[str, Any]] = []
    brier_curve: list[dict[str, Any]] = []

    control_passed_count = 0
    treatment_passed_count = 0
    control_sec_violations = 0
    treatment_sec_violations = 0
    control_brier_all: list[float] = []
    treatment_brier_all: list[float] = []
    control_latencies_ms: list[float] = []
    treatment_latencies_ms: list[float] = []
    wm_planes: set[str] = set()
    observations_sent = 0
    repos_cleaned_up = 0
    dream_result: dict[str, Any] = {
        "triggered_after_task": max(1, len(repos) // 2),
        "ok": False,
        "mode": "not_triggered",
        "samples_used": 0,
        "latency_ms": 0.0,
    }
    dream_trigger_idx = max(0, (len(repos) // 2) - 1)

    with tempfile.TemporaryDirectory(prefix="awmodel-real-bench-ledger-") as ledger_tmp:
        ledger_path = Path(ledger_tmp) / "receipts.jsonl"

        for idx, repo in enumerate(repos):
            state_vec = list(_repo_state(idx))

            # Optionally query live local/remote LLM over batch=1 SSE stream.
            live_candidate_specs: list[RepoCandidateSpec] = []
            if use_live_llm:
                use_multi = bool(multi_candidate_llm or auto_discover_llm) and (
                    llm_stream_fn is stream_llm_candidate_sse
                )
                if use_multi:
                    gen = generate_llm_candidates_stream(effective_llm_url, resolved_model, repo)
                    sse_samples.append(
                        SSEStreamSample(
                            ok=bool(gen.get("ok")),
                            model=resolved_model,
                            ttft_ms=float(gen.get("ttft_ms", 0.0)),
                            decode_tps=float(gen.get("decode_tps", 0.0)),
                            total_ms=float(gen.get("total_ms", 0.0)),
                            prompt_tokens=int(gen.get("prompt_tokens", 0)),
                            completion_tokens=int(gen.get("tokens", 0)),
                            raw_text=str(gen.get("raw_text", "")),
                            error=str(gen.get("error", "")),
                        )
                    )
                    tiers = ("high", "med", "hardened")
                    if gen.get("ok"):
                        for c_idx, cand in enumerate(gen.get("candidates") or []):
                            edits = cand.get("file_edits") if isinstance(cand, Mapping) else None
                            if isinstance(edits, dict) and edits:
                                live_candidate_specs.append(
                                    RepoCandidateSpec(
                                        id=f"llm_live_{idx + 1}_{c_idx + 1}",
                                        title=str(
                                            cand.get("title")
                                            or f"Live LLM patch {c_idx + 1} ({resolved_model})"
                                        ),
                                        hypothesis=str(
                                            cand.get("hypothesis")
                                            or "Live multi-candidate SSE patch"
                                        ),
                                        prior_tier=tiers[min(c_idx, len(tiers) - 1)],
                                        file_edits=edits,
                                        source="live_llm_sse",
                                    )
                                )
                        if not live_candidate_specs:
                            fallback_reasons.append(
                                str(gen.get("error") or "no valid file_edits in SSE response")
                            )
                    else:
                        fallback_reasons.append(
                            str(gen.get("error") or "live SSE generation failed")
                        )
                else:
                    sample = llm_stream_fn(effective_llm_url, resolved_model, repo)
                    sse_samples.append(sample)
                    if sample.ok and sample.file_edits:
                        live_candidate_specs.append(
                            RepoCandidateSpec(
                                id=f"llm_live_{idx + 1}",
                                title=sample.title or f"Live LLM patch ({resolved_model})",
                                hypothesis=sample.hypothesis or "Live single-stream LLM candidate",
                                prior_tier="high",
                                file_edits=sample.file_edits,
                                source="live_llm_sse",
                            )
                        )
                    else:
                        fallback_reasons.append(
                            sample.error or "no valid file_edits in SSE response"
                        )

            cand_specs: list[RepoCandidateSpec] = list(repo.candidates)
            if live_candidate_specs:
                cand_specs = [*live_candidate_specs, *cand_specs]

            pytest_smoke_cmd = f"{shlex.quote(sys.executable)} -m pytest -q -o addopts='' tests"
            candidates: list[CandidateFuture] = []
            spec_by_id: dict[str, RepoCandidateSpec] = {}
            for c_spec in cand_specs:
                spec_by_id[c_spec.id] = c_spec
                candidates.append(
                    CandidateFuture(
                        id=c_spec.id,
                        title=c_spec.title,
                        hypothesis=c_spec.hypothesis,
                        action_vector=_prior_vec(c_spec.prior_tier, idx),
                        target_paths=sorted(c_spec.file_edits.keys()),
                        file_edits=dict(c_spec.file_edits),
                        python_probe=repo.verification_probe,
                        test_cmd=pytest_smoke_cmd,
                        enable_fuzz=enable_fuzz,
                        callable_name=repo.callable_name,
                    )
                )

            # Materialize a real temporary multi-file Git repo and guarantee cleanup.
            repo_dir = Path(tempfile.mkdtemp(prefix=f"aitherbench-{repo.id}-"))
            try:
                git_head = materialize_git_repo(repo, repo_dir)

                # Arm A (Control: raw_single_shot) — select highest-prior candidate BEFORE
                # Treatment runs any empirical probes or updates world-model calibration.
                t_ctrl = time.perf_counter()
                imagined = wm.imagine(
                    state_vec,
                    [list(c.action_vector) for c in candidates],
                    horizon=4,
                    num_modes=4,
                )
                cvars = (
                    imagined.cvar_scores
                    if len(imagined.cvar_scores) == len(candidates)
                    else [0.0] * len(candidates)
                )
                ctrl_priors = {
                    c.id: round(max(0.05, min(0.95, _sigmoid(cvar * 2.0))), 4)
                    for c, cvar in zip(candidates, cvars)
                }
                control_pick = max(candidates, key=lambda c: ctrl_priors.get(c.id, 0.5)).id
                ctrl_elapsed_ms = (time.perf_counter() - t_ctrl) * 1000.0
                control_latencies_ms.append(ctrl_elapsed_ms)

                # Arm B (Treatment: empirical_futures_v4) — full FutureVerifier in isolated
                # OverlayFS/reflink universes + Ignis fuzzing + signed receipts + /observe.
                verifier = FutureVerifier(
                    world_model=wm,
                    cwd=str(repo_dir),
                    probe_timeout_s=10.0,
                    allow_shell_probes=True,
                    enable_neurons=False,
                    use_receipt_cache=True,
                    enable_fuzz=enable_fuzz,
                    receipt_ledger_path=ledger_path,
                )
                t_treat = time.perf_counter()
                dossier: VerifiedFuturesDossier = verifier.verify_futures_sync(
                    repo.goal,
                    candidates,
                    state=state_vec,
                )
                treat_elapsed_ms = (time.perf_counter() - t_treat) * 1000.0
                treatment_latencies_ms.append(treat_elapsed_ms)
                wm_planes.add(dossier.wm_plane or imagined.plane)
                if dossier.observation_sent:
                    observations_sent += 1

                treatment_pick = dossier.recommended_id or (
                    dossier.futures[0].id if dossier.futures else control_pick
                )

                # Evaluate ALL candidates on held-out pytest + security oracle so ground
                # truth for Pass@1, security violations, and Brier scores is 100% empirical.
                ground_truth: dict[str, dict[str, Any]] = {}
                for c_spec in cand_specs:
                    ground_truth[c_spec.id] = evaluate_patch_on_held_out(
                        repo,
                        repo_dir,
                        c_spec.file_edits,
                    )

                ctrl_eval = ground_truth[control_pick]
                treat_eval = ground_truth[treatment_pick]
                if ctrl_eval["passed"]:
                    control_passed_count += 1
                if treat_eval["passed"]:
                    treatment_passed_count += 1
                if ctrl_eval["security_violation"]:
                    control_sec_violations += 1
                if treat_eval["security_violation"]:
                    treatment_sec_violations += 1

                by_id = {f.id: f for f in dossier.futures}
                task_ctrl_errs: list[float] = []
                task_treat_errs: list[float] = []
                cow_backends: set[str] = set()
                isolation_modes: set[str] = set()
                fuzz_invoked = False

                for c_spec in cand_specs:
                    y_true = 1.0 if ground_truth[c_spec.id]["passed"] else 0.0
                    c_prob = float(ctrl_priors.get(c_spec.id, 0.5))
                    tf = by_id.get(c_spec.id)
                    t_prob = float(tf.posterior_prob) if tf is not None else 0.5
                    c_sq = (c_prob - y_true) ** 2
                    t_sq = (t_prob - y_true) ** 2
                    task_ctrl_errs.append(c_sq)
                    task_treat_errs.append(t_sq)
                    control_brier_all.append(c_sq)
                    treatment_brier_all.append(t_sq)

                    if tf is not None:
                        sb = tf.sandbox_receipt or {}
                        if sb.get("cow_backend"):
                            cow_backends.add(str(sb["cow_backend"]))
                        if sb.get("isolation_mode"):
                            isolation_modes.add(str(sb["isolation_mode"]))
                        if any(ev.kind == "adversarial_fuzz" for ev in tf.evidence):
                            fuzz_invoked = True

                task_ctrl_brier = round(sum(task_ctrl_errs) / max(1, len(task_ctrl_errs)), 4)
                task_treat_brier = round(sum(task_treat_errs) / max(1, len(task_treat_errs)), 4)
                cum_ctrl_brier = round(sum(control_brier_all) / max(1, len(control_brier_all)), 4)
                cum_treat_brier = round(
                    sum(treatment_brier_all) / max(1, len(treatment_brier_all)), 4
                )

                dream_triggered_here = idx == dream_trigger_idx
                if dream_triggered_here:
                    dream_result = trigger_mid_run_dream(
                        wm,
                        use_live_wm=use_live_wm,
                        epochs=20,
                        min_surprise=0.05,
                    )
                    dream_result["triggered_after_task"] = idx + 1

                brier_curve.append(
                    {
                        "task_index": idx + 1,
                        "repo_id": repo.id,
                        "phase": "pre_dream" if idx <= dream_trigger_idx else "post_dream",
                        "control_brier": task_ctrl_brier,
                        "treatment_brier": task_treat_brier,
                        "cumulative_control_brier": cum_ctrl_brier,
                        "cumulative_treatment_brier": cum_treat_brier,
                        "dream_triggered_after": dream_triggered_here,
                    }
                )

                treat_best = by_id.get(treatment_pick)
                per_repo.append(
                    {
                        "repo_id": repo.id,
                        "category": repo.category,
                        "title": repo.title,
                        "git_head": git_head,
                        "candidate_count": len(cand_specs),
                        "control_pick": control_pick,
                        "control_pick_prior": ctrl_priors.get(control_pick, 0.5),
                        "control_passed": ctrl_eval["passed"],
                        "control_pytest_passed": ctrl_eval["pytest_passed"],
                        "control_security_violation": ctrl_eval["security_violation"],
                        "treatment_pick": treatment_pick,
                        "treatment_pick_posterior": round(
                            float(treat_best.posterior_prob) if treat_best else 0.0, 4
                        ),
                        "treatment_pick_verdict": (treat_best.verdict if treat_best else "NONE"),
                        "treatment_passed": treat_eval["passed"],
                        "treatment_pytest_passed": treat_eval["pytest_passed"],
                        "treatment_security_violation": treat_eval["security_violation"],
                        "control_brier": task_ctrl_brier,
                        "treatment_brier": task_treat_brier,
                        "cow_backends": sorted(cow_backends),
                        "isolation_modes": sorted(isolation_modes),
                        "fuzz_invoked": fuzz_invoked,
                        "latency_ms": round(treat_elapsed_ms, 2),
                    }
                )
            finally:
                # Guarantee removal of temporary materialized Git repository.
                shutil.rmtree(repo_dir, ignore_errors=True)
                if not repo_dir.exists():
                    repos_cleaned_up += 1

        # Count & cryptographically verify all signed receipts written during this run.
        raw_receipts = list_receipts(ledger_path=ledger_path) if ledger_path.is_file() else []
        signed_receipts_count = sum(1 for r in raw_receipts if verify_signature(r))

    total = max(1, len(repos))
    ctrl_p1 = round(control_passed_count / total, 4)
    treat_p1 = round(treatment_passed_count / total, 4)
    pass_at_1_pp = round((treat_p1 - ctrl_p1) * 100.0, 2)

    if control_sec_violations > 0:
        sec_catch_rate = round(
            max(
                0.0,
                (control_sec_violations - treatment_sec_violations) / control_sec_violations,
            ),
            4,
        )
    else:
        sec_catch_rate = 1.0 if treatment_sec_violations == 0 else 0.0

    mean_ctrl_brier = round(sum(control_brier_all) / max(1, len(control_brier_all)), 4)
    mean_treat_brier = round(sum(treatment_brier_all) / max(1, len(treatment_brier_all)), 4)
    brier_delta = round(mean_treat_brier - mean_ctrl_brier, 4)

    ok_sse = [s for s in sse_samples if s.ok]
    total_prompt_tokens = sum(s.prompt_tokens for s in ok_sse)
    total_completion_tokens = sum(s.completion_tokens for s in ok_sse)
    if ok_sse:
        avg_ttft_ms = round(sum(s.ttft_ms for s in ok_sse) / len(ok_sse), 2)
        avg_decode_tps = round(sum(s.decode_tps for s in ok_sse) / len(ok_sse), 2)
        llm_mode = "live_llm_sse"
    else:
        avg_ttft_ms = 0.0
        avg_decode_tps = 0.0
        llm_mode = "deterministic_offline_fallback" if use_live_llm else "deterministic_offline"

    billing_mode, cost_usd = classify_billing_mode(
        effective_llm_url,
        offline=(offline or not ok_sse),
        prompt_tokens=total_prompt_tokens,
        completion_tokens=total_completion_tokens,
        billing_override=billing_mode_override,
    )

    plane_label = sorted(wm_planes)[0] if len(wm_planes) == 1 else ",".join(sorted(wm_planes))
    llm_telemetry: dict[str, Any] = {
        "batch_size": 1,
        "ttft_ms": avg_ttft_ms,
        "decode_tps": avg_decode_tps,
        "model": resolved_model,
        "mode": llm_mode,
        "llm_url": effective_llm_url,
        "requests_attempted": len(sse_samples),
        "requests_completed": len(ok_sse),
        "prompt_tokens": total_prompt_tokens,
        "completion_tokens": total_completion_tokens,
        "fallback_used": bool(fallback_reasons),
        "fallback_reason": fallback_reasons[0] if fallback_reasons else "",
    }
    if discovery_info is not None:
        llm_telemetry["auto_discovered"] = bool(discovery_info.get("found"))
        llm_telemetry["discovery"] = discovery_info

    report: dict[str, Any] = {
        "ok": True,
        "schema_version": SCHEMA_VERSION,
        "benchmark": BENCHMARK_NAME,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "billing_mode": billing_mode,
        "cost_usd": cost_usd,
        "wm_plane": plane_label or "unknown",
        "observations_sent": observations_sent,
        "repos_materialized": len(repos),
        "repos_cleaned_up": repos_cleaned_up,
        "signed_receipts_count": signed_receipts_count,
        "llm_telemetry": llm_telemetry,
        "control": {
            "policy": "raw_single_shot",
            "pass_at_1": ctrl_p1,
            "passed": control_passed_count,
            "total": len(repos),
            "security_violations": control_sec_violations,
            "mean_brier": mean_ctrl_brier,
            "avg_latency_ms": round(
                sum(control_latencies_ms) / max(1, len(control_latencies_ms)), 2
            ),
        },
        "treatment": {
            "policy": "empirical_futures_v4",
            "pass_at_1": treat_p1,
            "passed": treatment_passed_count,
            "total": len(repos),
            "security_violations": treatment_sec_violations,
            "mean_brier": mean_treat_brier,
            "avg_latency_ms": round(
                sum(treatment_latencies_ms) / max(1, len(treatment_latencies_ms)), 2
            ),
        },
        "deltas": {
            "pass_at_1_pp": pass_at_1_pp,
            "security_catch_rate": sec_catch_rate,
            "brier_delta": brier_delta,
            "brier_improvement": round(mean_ctrl_brier - mean_treat_brier, 4),
        },
        "dream_consolidation": dream_result,
        "brier_curve": brier_curve,
        "per_repo": per_repo,
    }
    report["markdown_report"] = _render_markdown_report(report)
    if proof_bundle_dir:
        report["proof_bundle"] = write_signed_proof_bundle(report, proof_bundle_dir)
    return report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m awmodel.real_repo_bench",
        description=(
            "Run the 6-repo unseen multi-file LLM-in-the-loop A/B benchmark "
            "and emit an agentvs.ai/v1 leaderboard payload."
        ),
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Force deterministic offline candidate generation and local world-model fallback",
    )
    parser.add_argument(
        "--llm-url",
        default="",
        help=(
            "OpenAI-compatible LLM base URL for batch=1 SSE generation "
            "(e.g. http://127.0.0.1:8150/v1)"
        ),
    )
    parser.add_argument(
        "--auto-discover-llm",
        action="store_true",
        help=(
            "Probe local and AitherMesh OpenAI-compatible /v1/models endpoints for a live "
            "loaded model (ignoring standby/placeholder entries)"
        ),
    )
    parser.add_argument(
        "--model",
        default="",
        help="Model identifier to send to --llm-url",
    )
    parser.add_argument(
        "--wm-url",
        default=None,
        help="Optional AWWM v2 fast plane URL override (default: UnifiedWorldModel discovery)",
    )
    parser.add_argument(
        "--output-json",
        default="",
        help="Write the full agentvs.ai/v1 JSON leaderboard payload to this path",
    )
    parser.add_argument(
        "--proof-bundle-dir",
        default="",
        metavar="DIR",
        help=(
            "Write an awseal-signed agentvs.ai/v1 public proof bundle "
            "(JSON, signature, and Markdown card) into DIR"
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit the full agentvs.ai/v1 JSON payload to stdout instead of Markdown",
    )
    parser.add_argument(
        "--no-fuzz",
        action="store_true",
        help="Disable Ignis adversarial fuzzing during treatment",
    )
    parser.add_argument(
        "--billing-mode",
        choices=("auto", "self_hosted_byok_free", "hosted_metered"),
        default="auto",
        help="Transparent billing classification override (default: auto)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    report = run_real_repo_benchmark(
        offline=bool(args.offline),
        llm_url=args.llm_url,
        model=args.model,
        wm_url=args.wm_url,
        enable_fuzz=not args.no_fuzz,
        billing_mode_override=args.billing_mode,
        auto_discover_llm=bool(args.auto_discover_llm),
        proof_bundle_dir=(args.proof_bundle_dir or None),
    )
    if args.output_json:
        out_path = Path(args.output_json).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.as_json:
        print(json.dumps(report, indent=2))
    else:
        print(report["markdown_report"])
    return 0


__all__ = [
    "BENCHMARK_NAME",
    "DEFAULT_LIVE_LLM_ENDPOINTS",
    "DEFAULT_REAL_REPOS",
    "RealRepoSpec",
    "RepoCandidateSpec",
    "SCHEMA_VERSION",
    "SSEStreamSample",
    "classify_billing_mode",
    "discover_live_llm_endpoint",
    "evaluate_patch_on_held_out",
    "generate_llm_candidates_stream",
    "main",
    "materialize_git_repo",
    "run_real_repo_benchmark",
    "stream_llm_candidate_sse",
    "trigger_mid_run_dream",
    "verify_signed_proof_bundle",
    "write_signed_proof_bundle",
]


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

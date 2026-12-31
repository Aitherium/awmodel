"""Unified World Model combining AWWM v2 fast plane, awpredict 0.3.0, awm, and journal."""

from __future__ import annotations

import importlib.util
import json
import logging
import math
import os
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger("awmodel.unified")

_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})


def _is_loopback_url(url: str) -> bool:
    """Return True iff the parsed hostname of ``url`` is strictly loopback."""
    try:
        host = (urllib.parse.urlsplit(url).hostname or "").strip().lower()
    except ValueError:
        return False
    return host in _LOOPBACK_HOSTS


def _load_settings_file() -> dict[str, Any]:
    override = (os.environ.get("AWSETTINGS_WORLD_MODEL_FILE") or "").strip()
    path = (
        Path(override).expanduser() if override else (Path.home() / ".aither" / "world-model.json")
    )
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except (OSError, ValueError) as exc:
        logger.debug("world-model settings skipped (%s): %s", path, exc)
        return {}


def _ssl_ctx(url: str) -> ssl.SSLContext | None:
    if not url.startswith("https://"):
        return None
    ca = (os.environ.get("AITHER_CA_BUNDLE") or os.environ.get("SSL_CERT_FILE") or "").strip()
    if ca and os.path.isfile(ca):
        return ssl.create_default_context(cafile=ca)
    ctx = ssl.create_default_context()
    # Allow loopback self-signed internal-CA certificates when no bundle env is set.
    if _is_loopback_url(url):
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
    return ctx


def _http_json(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 1.5,
) -> dict[str, Any]:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"unsupported URL scheme for world-model request: {url!r}")
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    token = (os.environ.get("AITHER_WM_INTERNAL_TOKEN") or "").strip()
    if token:
        headers["X-WM-Token"] = token
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout, context=_ssl_ctx(url)) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def _compute_cvar(samples: Sequence[float], alpha: float = 0.25) -> float:
    if not samples:
        return 0.0
    ordered = sorted(float(v) for v in samples)
    k = max(1, math.ceil(max(0.01, min(1.0, alpha)) * len(ordered)))
    return sum(ordered[:k]) / float(k)


@dataclass
class ModelStatus:
    """Live availability across all unified world-model planes."""

    ok: bool
    fast_plane_ok: bool
    fast_url: str
    fast_health: dict[str, Any] = field(default_factory=dict)
    journal_ok: bool = False
    journal_url: str = ""
    journal_health: dict[str, Any] = field(default_factory=dict)
    awpredict_installed: bool = False
    awpredict_version: str = ""
    awm_installed: bool = False
    awgym_installed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "fast_plane_ok": self.fast_plane_ok,
            "fast_url": self.fast_url,
            "fast_health": self.fast_health,
            "journal_ok": self.journal_ok,
            "journal_url": self.journal_url,
            "journal_health": self.journal_health,
            "awpredict_installed": self.awpredict_installed,
            "awpredict_version": self.awpredict_version,
            "awm_installed": self.awm_installed,
            "awgym_installed": self.awgym_installed,
        }


@dataclass
class ImagineResult:
    """Outcome of an imagined multi-candidate rollout."""

    ok: bool
    plane: str
    best_idx: int | None
    scores: list[float]
    cvar_scores: list[float]
    latency_ms: float
    raw: dict[str, Any] = field(default_factory=dict)
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "plane": self.plane,
            "best_idx": self.best_idx,
            "scores": [round(float(s), 6) for s in self.scores],
            "cvar_scores": [round(float(s), 6) for s in self.cvar_scores],
            "latency_ms": round(float(self.latency_ms), 3),
            "error": self.error,
        }


@dataclass
class PredictResult:
    """Single-step outcome prediction and surprise estimate."""

    ok: bool
    plane: str
    expected_reward: float
    surprise: float
    confidence: float
    latency_ms: float
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "plane": self.plane,
            "expected_reward": round(float(self.expected_reward), 6),
            "surprise": round(float(self.surprise), 6),
            "confidence": round(float(self.confidence), 6),
            "latency_ms": round(float(self.latency_ms), 3),
            "details": self.details,
        }


class UnifiedWorldModel:
    """Single front door for AWWM v2 fast rollouts, awpredict 0.3.0, awm, and journal."""

    def __init__(
        self,
        *,
        fast_url: str | None = None,
        journal_url: str | None = None,
        timeout_s: float = 1.5,
    ) -> None:
        cfg = _load_settings_file()
        raw_fast = (
            fast_url
            if fast_url is not None
            else (
                os.environ.get("AITHER_WM_FAST_URL")
                or str(cfg.get("fast_url") or "http://127.0.0.1:8129")
            )
        )
        self.fast_url = str(raw_fast).strip().rstrip("/")
        self.fast_fallback_url = (
            (
                os.environ.get("AITHER_WM_FAST_FALLBACK_URL")
                or str(cfg.get("fast_fallback_url") or "")
            )
            .strip()
            .rstrip("/")
        )
        raw_journal = (
            journal_url
            if journal_url is not None
            else (
                os.environ.get("AITHER_WORLD_MODEL_URL")
                or str(cfg.get("journal_url") or "https://127.0.0.1:8197")
            )
        )
        self.journal_url = str(raw_journal).strip().rstrip("/")
        self.timeout_s = float(timeout_s)

    def status(self) -> ModelStatus:
        """Probe fast plane, slow journal, and installed local bricks."""
        fast_ok = False
        fast_health: dict[str, Any] = {}
        for candidate in [self.fast_url, self.fast_fallback_url]:
            if not candidate:
                continue
            try:
                res = _http_json("GET", f"{candidate}/health", timeout=self.timeout_s)
                if isinstance(res, dict) and res.get("ok"):
                    fast_ok = True
                    fast_health = res
                    self.fast_url = candidate
                    break
            except (OSError, ValueError, urllib.error.URLError) as exc:
                logger.debug("Fast plane probe failed (%s): %s", candidate, exc)

        journal_ok = False
        journal_health: dict[str, Any] = {}
        if self.journal_url:
            try:
                res = _http_json("GET", f"{self.journal_url}/health", timeout=self.timeout_s)
                if isinstance(res, dict) and res.get("ok"):
                    journal_ok = True
                    journal_health = res
            except (OSError, ValueError, urllib.error.URLError) as exc:
                logger.debug("Journal plane probe failed (%s): %s", self.journal_url, exc)

        awp_installed = importlib.util.find_spec("awpredict") is not None
        awp_version = ""
        if awp_installed:
            try:
                import awpredict  # type: ignore[import-not-found]

                awp_version = str(getattr(awpredict, "__version__", ""))
            except Exception as exc:  # noqa: BLE001 - report probe failure gracefully
                logger.debug("awpredict version inspect skipped: %s", exc)

        awm_installed = importlib.util.find_spec("awm") is not None
        awgym_installed = importlib.util.find_spec("awgym") is not None

        return ModelStatus(
            ok=fast_ok or journal_ok or awp_installed or awm_installed,
            fast_plane_ok=fast_ok,
            fast_url=self.fast_url,
            fast_health=fast_health,
            journal_ok=journal_ok,
            journal_url=self.journal_url,
            journal_health=journal_health,
            awpredict_installed=awp_installed,
            awpredict_version=awp_version,
            awm_installed=awm_installed,
            awgym_installed=awgym_installed,
        )

    def imagine(
        self,
        state: Sequence[float],
        action_seqs: Sequence[Sequence[float]],
        *,
        horizon: int = 4,
        num_modes: int = 4,
        cvar_alpha: float = 0.25,
    ) -> ImagineResult:
        """Simulate candidate action sequences on the fast AWWM v2 plane with local fallback."""
        t0 = time.perf_counter()
        if not action_seqs:
            return ImagineResult(
                ok=False,
                plane="validation",
                best_idx=None,
                scores=[],
                cvar_scores=[],
                latency_ms=0.0,
                error="action_seqs must be non-empty",
            )

        payload = {
            "state": [float(v) for v in state],
            "actions": [[float(x) for x in seq] for seq in action_seqs],
            "horizon": max(1, int(horizon)),
            "num_modes": max(1, int(num_modes)),
            "risk_mode": "cvar",
            "cvar_alpha": float(cvar_alpha),
        }
        candidates = [u for u in (self.fast_url, self.fast_fallback_url) if u]
        for candidate in candidates:
            try:
                raw = _http_json(
                    "POST",
                    f"{candidate}/v1/worldmodel/rollout",
                    payload=payload,
                    timeout=self.timeout_s,
                )
                if not isinstance(raw, dict):
                    continue
                scores_raw = raw.get("scores") or raw.get("rewards") or []
                cvar_raw = raw.get("cvar_scores") or raw.get("risk_scores") or scores_raw
                if (
                    isinstance(scores_raw, list)
                    and isinstance(cvar_raw, list)
                    and len(scores_raw) == len(action_seqs)
                    and len(cvar_raw) == len(action_seqs)
                ):
                    scores = [float(s) for s in scores_raw]
                    cvars = [float(c) for c in cvar_raw]
                    if not (
                        all(math.isfinite(s) for s in scores)
                        and all(math.isfinite(c) for c in cvars)
                    ):
                        continue
                    computed_best = max(range(len(cvars)), key=lambda i: cvars[i])
                    raw_best = raw.get("best_idx")
                    if raw_best is not None:
                        try:
                            parsed_best = int(raw_best)
                            best = (
                                parsed_best
                                if 0 <= parsed_best < len(cvars)
                                else computed_best
                            )
                        except (TypeError, ValueError):
                            best = computed_best
                    else:
                        best = computed_best
                    self.fast_url = candidate
                    return ImagineResult(
                        ok=True,
                        plane="awwm_v2_fast",
                        best_idx=best,
                        scores=scores,
                        cvar_scores=cvars,
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                        raw=raw,
                    )
            except (OSError, TypeError, ValueError, urllib.error.URLError) as exc:
                logger.debug("AWWM v2 fast rollout skipped (%s): %s", candidate, exc)

        # Deterministic local fallback using state-action alignment and CVaR tail penalty.
        s_vec = [float(v) for v in state] or [0.0]
        s_norm = math.sqrt(sum(v * v for v in s_vec)) or 1.0
        scores = []
        cvars = []
        for seq in action_seqs:
            a_vec = [float(v) for v in seq] or [0.0]
            dot = sum(s_vec[i % len(s_vec)] * a_vec[i] for i in range(len(a_vec)))
            mag = math.sqrt(sum(v * v for v in a_vec)) or 1.0
            base = dot / (s_norm * mag)
            mode_samples = [
                base - 0.1 * (m / max(1, num_modes)) * abs(mag - 1.0)
                for m in range(max(1, num_modes))
            ]
            scores.append(sum(mode_samples) / len(mode_samples))
            cvars.append(_compute_cvar(mode_samples, alpha=cvar_alpha))
        best_idx = max(range(len(cvars)), key=lambda i: cvars[i])
        return ImagineResult(
            ok=True,
            plane="local_cvar_fallback",
            best_idx=best_idx,
            scores=scores,
            cvar_scores=cvars,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def predict(
        self,
        state_slots: dict[str, Any],
        action: str,
        *,
        awm_db: str | None = None,
        scope: str = "default:user:project",
    ) -> PredictResult:
        """Predict next outcome from awm tabular dynamics or fast-plane surprise proxy."""
        t0 = time.perf_counter()
        try:
            import awm  # type: ignore[import-not-found]
            from awm import world as awm_world  # type: ignore[import-not-found]

            db_p = Path(awm_db) if awm_db else (Path.home() / ".aither" / "awm.db")
            if db_p.is_file():
                store = awm.MemoryStore(str(db_p))
                try:
                    sc = awm.Scope.parse(scope)
                    str_slots = {str(k): str(v) for k, v in state_slots.items()}
                    ws = awm_world.WorldState(
                        digest=awm_world.state_digest(str_slots),
                        slots=str_slots,
                        scope=str(sc),
                        prefix=None,
                        as_of=None,
                        ts=time.time(),
                    )
                    pred = awm_world.predict_outcome(store, sc, ws, action)
                    if getattr(pred, "source", None) != getattr(awm_world, "NONE", "none"):
                        conf = float(getattr(pred, "confidence", 0.5))
                        surprise_val = float(
                            getattr(pred, "surprise", max(0.0, 1.0 - conf))
                        )
                        reward_val = float(getattr(pred, "expected_reward", conf))
                        details: dict[str, Any] = {
                            "source": str(getattr(pred, "source", "awm")),
                            "delta": dict(getattr(pred, "delta", {}) or {}),
                            "support": int(getattr(pred, "support", 0)),
                            "next_digest": getattr(pred, "next_digest", None),
                            "engine": getattr(pred, "engine", None),
                            "note": str(getattr(pred, "note", "")),
                        }
                        return PredictResult(
                            ok=True,
                            plane="awm_tabular",
                            expected_reward=reward_val,
                            surprise=surprise_val,
                            confidence=conf,
                            latency_ms=(time.perf_counter() - t0) * 1000.0,
                            details=details,
                        )
                finally:
                    store.close()
        except Exception as exc:  # noqa: BLE001 - fall back to latent proxy cleanly
            logger.debug("awm tabular predict skipped: %s", exc)

        # Fallback: hash state/action into a 4D latent and score via imagine().
        seed_val = sum(ord(ch) for ch in f"{sorted(state_slots.items())}:{action}") % 100
        state_vec = [(seed_val / 100.0) - 0.5, 0.25, -0.1, 0.4]
        img = self.imagine(state_vec, [[0.5, 0.2, 0.0, 0.1]], horizon=1, num_modes=4)
        score = img.cvar_scores[0] if img.cvar_scores else 0.0
        return PredictResult(
            ok=img.ok,
            plane=img.plane,
            expected_reward=score,
            surprise=max(0.0, -score),
            confidence=0.6 if img.plane == "awwm_v2_fast" else 0.3,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            details={"action": action},
        )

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
        """Post an empirical verification outcome to the fast plane for online calibration."""
        candidates = [u for u in (self.fast_url, self.fast_fallback_url) if u]
        if not candidates:
            return {
                "ok": False,
                "offline": True,
                "url": "",
                "error": "fast_url not configured",
            }
        payload: dict[str, Any] = {
            "state": [float(v) for v in state],
            "action": [float(v) for v in action],
            "empirical_outcome": float(empirical_outcome),
            "prior_prob": float(prior_prob),
            "surprise": float(surprise),
            "goal": str(goal),
            "future_id": str(future_id),
            "microsec_verdict": str(microsec_verdict),
        }
        last_endpoint = ""
        last_err = ""
        for candidate in candidates:
            endpoint = f"{candidate}/v1/worldmodel/observe"
            last_endpoint = endpoint
            try:
                res = _http_json("POST", endpoint, payload=payload, timeout=self.timeout_s)
                if isinstance(res, dict):
                    self.fast_url = candidate
                    return res
                return {"ok": False, "offline": False, "url": endpoint, "error": "invalid response"}
            except (OSError, ValueError, urllib.error.URLError) as exc:
                last_err = str(exc)
                logger.debug("AWWM v2 observe skipped (%s): %s", endpoint, exc)
        return {
            "ok": False,
            "offline": True,
            "url": last_endpoint,
            "error": last_err,
        }

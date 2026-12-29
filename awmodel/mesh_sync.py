"""Continuous AitherMesh world-model dream consolidation & peer sync orchestrator.

Tracks new empirical observations in ``~/.aither/wm_observations.jsonl`` against a
persisted watermark in ``~/.aither/mesh_dream_sync.json``. When enough new
observations accumulate (or ``force=True``), triggers prioritized replay dream
consolidation on the local AWWM v2 fast plane (``POST /v1/worldmodel/dream``),
exports a SHA-256 checksummed sync manifest (with best-effort ``awseal`` Ed25519
signing), probes configured AitherMesh peers in parallel without blocking on
unreachable hosts, updates the watermark, and returns a structured report.

Also exports ``awrise_routine_spec()`` so operators can register the recurring
dream-sync routine natively via ``awrise add`` with zero custom shell wrappers.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import logging
import math
import os
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from awmodel.fleet_fanout import _ssl_ctx, trigger_worldmodel_dream
from awmodel.receipts import _canonical_json_bytes, _sign_with_awseal_cli, get_ledger_path

logger = logging.getLogger("awmodel.mesh_sync")

SYNC_MANIFEST_VERSION = 1
DEFAULT_FAST_URL = "http://127.0.0.1:8129"
DEFAULT_OBS_PATH = Path.home() / ".aither" / "wm_observations.jsonl"
DEFAULT_ADAPTER_PATH = Path.home() / ".aither" / "wm_neural_adapter.npz"
DEFAULT_STATE_PATH = Path.home() / ".aither" / "mesh_dream_sync.json"


def _resolve_path(
    explicit: str | Path | None,
    env_var: str,
    default: Path,
) -> Path:
    if explicit is not None:
        return Path(explicit).expanduser()
    env_val = (os.environ.get(env_var) or "").strip()
    if env_val:
        return Path(env_val).expanduser()
    return default


def parse_dream_peers(peers: Sequence[str] | str | None = None) -> list[str]:
    """Parse AitherMesh dream peer base URLs from explicit args or env."""
    raw_items: Sequence[str]
    if peers is None:
        env_val = (os.environ.get("AITHER_MESH_DREAM_PEERS") or "").strip()
        raw_items = env_val.split(",") if env_val else []
    elif isinstance(peers, str):
        raw_items = peers.split(",")
    else:
        raw_items = list(peers)

    cleaned_peers: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        url = str(item).strip().rstrip("/")
        if url and url not in seen:
            seen.add(url)
            cleaned_peers.append(url)
    return cleaned_peers


def _sha256_file(path: Path) -> tuple[bool, str, int]:
    """Return ``(exists, sha256_hex, size_bytes)`` for ``path``."""
    if not path.is_file():
        return False, "", 0
    digest = hashlib.sha256()
    total_bytes = 0
    try:
        with path.open("rb") as fh:
            while True:
                chunk = fh.read(65536)
                if not chunk:
                    break
                digest.update(chunk)
                total_bytes += len(chunk)
    except OSError as exc:
        logger.debug("failed reading %s for sha256: %s", path, exc)
        return False, "", 0
    return True, digest.hexdigest(), total_bytes


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON to ``path`` using a temp file in the same directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(serialized)
        os.replace(tmp_path, path)
    except OSError:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError as cleanup_exc:
            logger.debug("cleanup of temp file %s failed: %s", tmp_path, cleanup_exc)
        raise


def _probe_single_peer(peer_url: str, timeout_s: float) -> dict[str, Any]:
    """Probe a single AitherMesh peer's world-model calibration/health endpoint."""
    base = peer_url.strip().rstrip("/")
    candidates = [f"{base}/v1/worldmodel/calibration", f"{base}/health"]
    headers = {"Accept": "application/json"}
    token = (os.environ.get("AITHER_WM_INTERNAL_TOKEN") or "").strip()
    if token:
        headers["X-WM-Token"] = token

    t0 = time.perf_counter()
    last_error = ""
    for idx, endpoint in enumerate(candidates):
        req = urllib.request.Request(endpoint, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(
                req,
                timeout=max(0.2, float(timeout_s)),
                context=_ssl_ctx(endpoint),
            ) as resp:
                status_code = int(getattr(resp, "status", 200))
                raw = resp.read().decode("utf-8", errors="replace")
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            parsed: Any = None
            if raw.strip():
                try:
                    parsed = json.loads(raw)
                except ValueError as exc:
                    logger.debug("non-JSON response from %s: %s", endpoint, exc)
                    parsed = {"raw": raw[:200]}
            return {
                "peer": base,
                "reachable": True,
                "status_code": status_code,
                "endpoint": endpoint,
                "latency_ms": dt_ms,
                "calibration": parsed if isinstance(parsed, dict) else None,
                "error": None,
            }
        except urllib.error.HTTPError as exc:
            last_error = f"HTTP {exc.code}: {exc.reason}"
            if exc.code in (404, 405) and idx + 1 < len(candidates):
                continue
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "peer": base,
                "reachable": False,
                "status_code": int(exc.code),
                "endpoint": endpoint,
                "latency_ms": dt_ms,
                "calibration": None,
                "error": last_error,
            }
        except (OSError, ValueError, urllib.error.URLError) as exc:
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "peer": base,
                "reachable": False,
                "status_code": None,
                "endpoint": endpoint,
                "latency_ms": dt_ms,
                "calibration": None,
                "error": str(exc),
            }

    dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "peer": base,
        "reachable": False,
        "status_code": None,
        "endpoint": candidates[-1],
        "latency_ms": dt_ms,
        "calibration": None,
        "error": last_error or "unreachable",
    }


def _wm_headers(*, json_body: bool = False) -> dict[str, str]:
    headers = {"Accept": "application/json"}
    if json_body:
        headers["Content-Type"] = "application/json"
    token = (os.environ.get("AITHER_WM_INTERNAL_TOKEN") or "").strip()
    if token:
        headers["X-WM-Token"] = token
    return headers


def _fetch_peer_weights(peer_url: str, timeout_s: float) -> dict[str, Any]:
    """Pull ``GET {peer_url}/v1/worldmodel/weights`` fail-soft without stalling."""
    base = peer_url.strip().rstrip("/")
    endpoint = f"{base}/v1/worldmodel/weights"
    req = urllib.request.Request(endpoint, headers=_wm_headers(), method="GET")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(
            req,
            timeout=max(0.2, float(timeout_s)),
            context=_ssl_ctx(endpoint),
        ) as resp:
            status_code = int(getattr(resp, "status", 200))
            raw = resp.read().decode("utf-8", errors="replace")
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        parsed = json.loads(raw) if raw.strip() else None
        if not isinstance(parsed, dict) or not parsed.get("weights_sha256"):
            return {
                "peer": base,
                "reachable": False,
                "status_code": status_code,
                "endpoint": endpoint,
                "latency_ms": dt_ms,
                "payload": None,
                "error": "invalid_weights_payload",
            }
        return {
            "peer": base,
            "reachable": True,
            "status_code": status_code,
            "endpoint": endpoint,
            "latency_ms": dt_ms,
            "payload": parsed,
            "error": None,
        }
    except urllib.error.HTTPError as exc:
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "peer": base,
            "reachable": False,
            "status_code": int(exc.code),
            "endpoint": endpoint,
            "latency_ms": dt_ms,
            "payload": None,
            "error": f"HTTP {exc.code}: {exc.reason}",
        }
    except (OSError, ValueError, urllib.error.URLError) as exc:
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "peer": base,
            "reachable": False,
            "status_code": None,
            "endpoint": endpoint,
            "latency_ms": dt_ms,
            "payload": None,
            "error": str(exc),
        }


def _post_federate(
    base_url: str,
    body: dict[str, Any],
    timeout_s: float,
) -> dict[str, Any]:
    """Post ``POST {base_url}/v1/worldmodel/federate`` fail-soft."""
    base = base_url.strip().rstrip("/")
    endpoint = f"{base}/v1/worldmodel/federate"
    encoded = json.dumps(body, separators=(",", ":")).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=encoded,
        headers=_wm_headers(json_body=True),
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(
            req,
            timeout=max(0.2, float(timeout_s)),
            context=_ssl_ctx(endpoint),
        ) as resp:
            status_code = int(getattr(resp, "status", 200))
            raw = resp.read().decode("utf-8", errors="replace")
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        parsed = json.loads(raw) if raw.strip() else {}
        if not isinstance(parsed, dict):
            parsed = {"raw": raw[:200]}
        return {
            "peer": base,
            "ok": bool(parsed.get("ok", status_code == 200)),
            "status_code": status_code,
            "endpoint": endpoint,
            "latency_ms": dt_ms,
            "result": parsed,
            "error": None if parsed.get("ok", True) else parsed.get("error"),
        }
    except urllib.error.HTTPError as exc:
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "peer": base,
            "ok": False,
            "status_code": int(exc.code),
            "endpoint": endpoint,
            "latency_ms": dt_ms,
            "result": None,
            "error": f"HTTP {exc.code}: {exc.reason}",
        }
    except (OSError, ValueError, urllib.error.URLError) as exc:
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "peer": base,
            "ok": False,
            "status_code": None,
            "endpoint": endpoint,
            "latency_ms": dt_ms,
            "result": None,
            "error": str(exc),
        }


def awrise_routine_spec(
    *,
    name: str = "worldmodel-dream-sync",
    cron: str = "*/30 * * * *",
    every: str = "30m",
    executor: str = "agent",
    report_relay: str = "#decisions",
    threshold: int = 20,
    epochs: int = 25,
) -> dict[str, Any]:
    """Return the canonical ``awrise`` registration payload for continuous dream sync."""
    run_instruction = (
        f"Call shell_exec with 'python3 -m awmodel.mesh_sync --threshold {int(threshold)} "
        f"--epochs {int(epochs)} --json' and summarize the adapter/ledger sync telemetry."
    )
    cli_args = [
        "awrise",
        "add",
        "--name",
        name,
        "--every",
        every,
        "--executor",
        executor,
        "--report-relay",
        report_relay,
        "--run",
        run_instruction,
    ]
    return {
        "name": name,
        "cron": cron,
        "every": every,
        "executor": executor,
        "report_relay": report_relay,
        "threshold": int(threshold),
        "epochs": int(epochs),
        "timeout": 120,
        "run": run_instruction,
        "cli_args": cli_args,
    }


class MeshDreamSync:
    """Orchestrates threshold-gated neural dream consolidation and AitherMesh sync."""

    def __init__(
        self,
        obs_path: str | Path | None = None,
        adapter_path: str | Path | None = None,
        ledger_path: str | Path | None = None,
        state_path: str | Path | None = None,
        fast_url: str | None = None,
        peers: Sequence[str] | str | None = None,
        *,
        manifest_path: str | Path | None = None,
        dream_timeout_s: float = 15.0,
        peer_timeout_s: float = 2.5,
        max_peer_workers: int = 8,
    ) -> None:
        self.obs_path = _resolve_path(obs_path, "AITHER_WM_OBS_PATH", DEFAULT_OBS_PATH)
        self.adapter_path = _resolve_path(
            adapter_path,
            "AITHER_WM_ADAPTER_PATH",
            DEFAULT_ADAPTER_PATH,
        )
        self.ledger_path = get_ledger_path(ledger_path)
        self.state_path = _resolve_path(state_path, "AITHER_MESH_DREAM_STATE", DEFAULT_STATE_PATH)
        self.manifest_path = (
            Path(manifest_path).expanduser()
            if manifest_path is not None
            else self.state_path.with_name("mesh_dream_manifest.json")
        )
        self.fast_url = (
            (fast_url or os.environ.get("AITHER_WM_FAST_URL") or DEFAULT_FAST_URL)
            .strip()
            .rstrip("/")
        )
        self.peers = parse_dream_peers(peers)
        self.dream_timeout_s = max(0.5, float(dream_timeout_s))
        self.peer_timeout_s = max(0.2, float(peer_timeout_s))
        self.max_peer_workers = max(1, int(max_peer_workers))

    def observation_count(self) -> int:
        """Count non-empty JSONL observation records in ``obs_path``."""
        if not self.obs_path.is_file():
            return 0
        count = 0
        try:
            with self.obs_path.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if line.strip():
                        count += 1
        except OSError as exc:
            logger.debug("failed counting observations in %s: %s", self.obs_path, exc)
            return 0
        return count

    def load_state(self) -> dict[str, Any]:
        """Load persisted watermark state from ``state_path``."""
        if not self.state_path.is_file():
            return {"version": SYNC_MANIFEST_VERSION, "last_observation_count": 0, "sync_cycles": 0}
        try:
            raw = self.state_path.read_text(encoding="utf-8")
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except (OSError, ValueError) as exc:
            logger.debug("failed reading mesh dream sync state %s: %s", self.state_path, exc)
        return {"version": SYNC_MANIFEST_VERSION, "last_observation_count": 0, "sync_cycles": 0}

    def save_state(self, state: dict[str, Any]) -> None:
        """Atomically persist watermark state to ``state_path``."""
        _write_json_atomic(self.state_path, state)

    def pending_observations(self) -> int:
        """Return number of new observations since the last persisted watermark."""
        obs_count = self.observation_count()
        state = self.load_state()
        try:
            watermark = int(state.get("last_observation_count", 0))
        except (TypeError, ValueError):
            watermark = 0
        return max(0, obs_count - max(0, watermark))

    def probe_peers(self) -> list[dict[str, Any]]:
        """Probe all configured AitherMesh peers in parallel without stalling."""
        if not self.peers:
            return []
        workers = min(self.max_peer_workers, len(self.peers))
        results_by_peer: dict[str, dict[str, Any]] = {}
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=workers,
            thread_name_prefix="awmodel-dream-peer",
        ) as pool:
            future_map = {
                pool.submit(_probe_single_peer, peer, self.peer_timeout_s): peer
                for peer in self.peers
            }
            for fut in concurrent.futures.as_completed(future_map):
                peer = future_map[fut]
                try:
                    results_by_peer[peer] = fut.result()
                except Exception as exc:
                    results_by_peer[peer] = {
                        "peer": peer,
                        "reachable": False,
                        "status_code": None,
                        "endpoint": f"{peer}/v1/worldmodel/calibration",
                        "latency_ms": 0.0,
                        "calibration": None,
                        "error": str(exc),
                    }
        return [results_by_peer[peer] for peer in self.peers if peer in results_by_peer]

    def build_sync_manifest(
        self,
        *,
        observation_count: int,
        pending_observations: int,
        dream_result: dict[str, Any],
        synced_at: str,
    ) -> dict[str, Any]:
        """Build a SHA-256 checksummed sync manifest bundle (with optional ``awseal`` seal)."""
        adapter_exists, adapter_sha256, adapter_bytes = _sha256_file(self.adapter_path)
        ledger_exists, ledger_sha256, ledger_bytes = _sha256_file(self.ledger_path)
        core: dict[str, Any] = {
            "version": SYNC_MANIFEST_VERSION,
            "synced_at": synced_at,
            "observation_count": int(observation_count),
            "pending_observations": int(pending_observations),
            "fast_url": self.fast_url,
            "dream_ok": bool(dream_result.get("ok")),
            "adapter_path": str(self.adapter_path),
            "adapter_exists": adapter_exists,
            "adapter_sha256": adapter_sha256,
            "adapter_bytes": adapter_bytes,
            "ledger_path": str(self.ledger_path),
            "ledger_exists": ledger_exists,
            "ledger_sha256": ledger_sha256,
            "ledger_bytes": ledger_bytes,
        }
        core_bytes = _canonical_json_bytes(core)
        manifest_sha256 = hashlib.sha256(core_bytes).hexdigest()
        awseal_sig = _sign_with_awseal_cli(core_bytes, subject="worldmodel-dream-sync")
        manifest: dict[str, Any] = dict(core)
        manifest["manifest_sha256"] = manifest_sha256
        manifest["awseal_signature"] = awseal_sig
        manifest["signed"] = awseal_sig is not None
        return manifest

    def federate_with_peers(
        self,
        *,
        peer_urls: list[str] | None = None,
        local_weight: float = 0.5,
        push_back: bool = True,
    ) -> dict[str, Any]:
        """Pull peer neural adapters, FedAvg-merge locally, and optionally push back.

        Fails soft on unreachable peers with parallel bounded-timeout requests so a
        downed AitherMesh node never stalls federation.
        """
        if isinstance(local_weight, bool) or not isinstance(local_weight, (int, float)):
            raise ValueError("local_weight must be a finite float in [0.0, 1.0]")
        alpha = float(local_weight)
        if not math.isfinite(alpha) or not (0.0 <= alpha <= 1.0):
            raise ValueError("local_weight must be in [0.0, 1.0]")

        raw_targets = parse_dream_peers(peer_urls) if peer_urls is not None else list(self.peers)
        targets = [url for url in raw_targets if url != self.fast_url]
        if not targets:
            return {
                "ok": True,
                "fast_url": self.fast_url,
                "local_weight": round(alpha, 6),
                "push_back": bool(push_back),
                "peers_total": 0,
                "peers_pulled": 0,
                "peers_unreachable": 0,
                "pull_results": [],
                "local_merge": None,
                "push_results": [],
                "peers_pushed": 0,
            }

        workers = min(self.max_peer_workers, len(targets))
        pulled_by_peer: dict[str, dict[str, Any]] = {}
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=workers,
            thread_name_prefix="awmodel-fed-pull",
        ) as pool:
            future_map = {
                pool.submit(_fetch_peer_weights, peer, self.peer_timeout_s): peer
                for peer in targets
            }
            for fut in concurrent.futures.as_completed(future_map):
                peer = future_map[fut]
                try:
                    pulled_by_peer[peer] = fut.result()
                except Exception as exc:
                    logger.debug("Federated pull crashed for %s: %s", peer, exc)
                    pulled_by_peer[peer] = {
                        "peer": peer,
                        "reachable": False,
                        "status_code": None,
                        "endpoint": f"{peer}/v1/worldmodel/weights",
                        "latency_ms": 0.0,
                        "payload": None,
                        "error": str(exc),
                    }

        pull_summary: list[dict[str, Any]] = []
        pulled_payloads: list[dict[str, Any]] = []
        reachable_peers: list[str] = []
        for peer in targets:
            rec = pulled_by_peer[peer]
            payload = rec.get("payload")
            is_valid = bool(rec.get("reachable")) and isinstance(payload, dict)
            pull_summary.append(
                {
                    "peer": peer,
                    "reachable": is_valid,
                    "status_code": rec.get("status_code"),
                    "latency_ms": rec.get("latency_ms", 0.0),
                    "node_id": payload.get("node_id") if isinstance(payload, dict) else None,
                    "trained_steps": (
                        payload.get("trained_steps") if isinstance(payload, dict) else None
                    ),
                    "weights_sha256": (
                        payload.get("weights_sha256") if isinstance(payload, dict) else None
                    ),
                    "error": rec.get("error"),
                }
            )
            if is_valid and isinstance(payload, dict):
                pulled_payloads.append(payload)
                reachable_peers.append(peer)

        if not pulled_payloads:
            return {
                "ok": True,
                "fast_url": self.fast_url,
                "local_weight": round(alpha, 6),
                "push_back": bool(push_back),
                "peers_total": len(targets),
                "peers_pulled": 0,
                "peers_unreachable": len(targets),
                "pull_results": pull_summary,
                "local_merge": None,
                "push_results": [],
                "peers_pushed": 0,
            }

        local_call = _post_federate(
            self.fast_url,
            {"peers": pulled_payloads, "local_weight": alpha},
            self.dream_timeout_s,
        )
        local_merge = local_call.get("result") or {
            "ok": False,
            "error": local_call.get("error") or "local_federate_failed",
        }

        push_results: list[dict[str, Any]] = []
        if push_back and local_call.get("ok") and reachable_peers:
            merged_local = _fetch_peer_weights(self.fast_url, self.dream_timeout_s)
            merged_payload = merged_local.get("payload")
            if merged_local.get("reachable") and isinstance(merged_payload, dict):
                push_workers = min(self.max_peer_workers, len(reachable_peers))
                pushed_by_peer: dict[str, dict[str, Any]] = {}
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=push_workers,
                    thread_name_prefix="awmodel-fed-push",
                ) as pool:
                    push_map = {
                        pool.submit(
                            _post_federate,
                            peer,
                            {"peers": [merged_payload], "local_weight": alpha},
                            self.peer_timeout_s,
                        ): peer
                        for peer in reachable_peers
                    }
                    for fut in concurrent.futures.as_completed(push_map):
                        peer = push_map[fut]
                        try:
                            pushed_by_peer[peer] = fut.result()
                        except Exception as exc:
                            logger.debug("Federated push crashed for %s: %s", peer, exc)
                            pushed_by_peer[peer] = {
                                "peer": peer,
                                "ok": False,
                                "status_code": None,
                                "endpoint": f"{peer}/v1/worldmodel/federate",
                                "latency_ms": 0.0,
                                "result": None,
                                "error": str(exc),
                            }
                push_results = [pushed_by_peer[p] for p in reachable_peers if p in pushed_by_peer]

        return {
            "ok": bool(local_call.get("ok")),
            "fast_url": self.fast_url,
            "local_weight": round(alpha, 6),
            "push_back": bool(push_back),
            "peers_total": len(targets),
            "peers_pulled": len(pulled_payloads),
            "peers_unreachable": len(targets) - len(reachable_peers),
            "pull_results": pull_summary,
            "local_merge": local_merge,
            "push_results": push_results,
            "peers_pushed": sum(1 for item in push_results if item.get("ok")),
        }

    def run_cycle(
        self,
        *,
        threshold: int = 20,
        force: bool = False,
        epochs: int = 25,
        min_surprise: float | None = None,
        federate: bool = False,
        local_weight: float = 0.5,
        push_back: bool = True,
    ) -> dict[str, Any]:
        """Execute a dream consolidation & AitherMesh sync cycle if threshold is met or forced."""
        state = self.load_state()
        try:
            watermark = max(0, int(state.get("last_observation_count", 0)))
        except (TypeError, ValueError):
            watermark = 0
        obs_count = self.observation_count()
        pending = max(0, obs_count - watermark)
        eff_threshold = max(0, int(threshold))

        if not force and pending < eff_threshold:
            return {
                "ok": True,
                "triggered": False,
                "skipped": True,
                "forced": False,
                "reason": "below_threshold",
                "pending_observations": pending,
                "observation_count": obs_count,
                "watermark": watermark,
                "threshold": eff_threshold,
                "fast_url": self.fast_url,
                "dream": None,
                "manifest": None,
                "peers": [],
                "peers_total": len(self.peers),
                "peers_reachable": 0,
                "peers_unreachable": 0,
            }

        dream_payload: dict[str, Any] = {"epochs": max(1, int(epochs))}
        if min_surprise is not None:
            dream_payload["min_surprise"] = float(min_surprise)
        dream_result = trigger_worldmodel_dream(
            dream_payload,
            fast_url=self.fast_url,
            timeout_s=self.dream_timeout_s,
        )

        synced_at = datetime.now(timezone.utc).isoformat()
        obs_after = self.observation_count()
        manifest = self.build_sync_manifest(
            observation_count=obs_after,
            pending_observations=pending,
            dream_result=dream_result,
            synced_at=synced_at,
        )
        _write_json_atomic(self.manifest_path, manifest)

        peer_results = self.probe_peers()
        reachable_count = sum(1 for item in peer_results if item.get("reachable"))
        unreachable_count = len(peer_results) - reachable_count

        federation_report: dict[str, Any] | None = None
        if federate:
            federation_report = self.federate_with_peers(
                local_weight=local_weight,
                push_back=push_back,
            )

        new_state = {
            "version": SYNC_MANIFEST_VERSION,
            "last_observation_count": obs_after,
            "last_synced_at": synced_at,
            "last_manifest_sha256": manifest["manifest_sha256"],
            "last_adapter_sha256": manifest["adapter_sha256"],
            "last_ledger_sha256": manifest["ledger_sha256"],
            "last_dream_ok": bool(dream_result.get("ok")),
            "sync_cycles": int(state.get("sync_cycles", 0)) + 1,
        }
        self.save_state(new_state)

        cycle_report: dict[str, Any] = {
            "ok": True,
            "triggered": True,
            "skipped": False,
            "forced": bool(force),
            "pending_observations": pending,
            "observation_count": obs_after,
            "previous_watermark": watermark,
            "watermark": obs_after,
            "threshold": eff_threshold,
            "epochs": max(1, int(epochs)),
            "fast_url": self.fast_url,
            "dream": dream_result,
            "manifest": manifest,
            "manifest_path": str(self.manifest_path),
            "state_path": str(self.state_path),
            "peers": peer_results,
            "peers_total": len(peer_results),
            "peers_reachable": reachable_count,
            "peers_unreachable": unreachable_count,
            "synced_at": synced_at,
        }
        if federation_report is not None:
            cycle_report["federation"] = federation_report
        return cycle_report

    @staticmethod
    def awrise_routine_spec(
        *,
        name: str = "worldmodel-dream-sync",
        cron: str = "*/30 * * * *",
        every: str = "30m",
        executor: str = "agent",
        report_relay: str = "#decisions",
        threshold: int = 20,
        epochs: int = 25,
    ) -> dict[str, Any]:
        """Return the canonical ``awrise`` registration payload."""
        return awrise_routine_spec(
            name=name,
            cron=cron,
            every=every,
            executor=executor,
            report_relay=report_relay,
            threshold=threshold,
            epochs=epochs,
        )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m awmodel.mesh_sync",
        description="Run continuous AitherMesh world-model dream consolidation & sync.",
    )
    parser.add_argument("--threshold", type=int, default=20)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--fast-url", default=None)
    parser.add_argument("--peers", default=None, help="Comma-separated AitherMesh peer base URLs")
    parser.add_argument("--federate", action="store_true", help="Run FedAvg sync with mesh peers")
    parser.add_argument("--local-weight", type=float, default=0.5)
    parser.add_argument("--no-push-back", action="store_true")
    parser.add_argument("--print-awrise-spec", action="store_true")
    parser.add_argument("--json", action="store_true", dest="as_json")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    if args.print_awrise_spec:
        spec = awrise_routine_spec(threshold=args.threshold, epochs=args.epochs)
        print(json.dumps(spec, indent=2))
        return 0
    sync = MeshDreamSync(fast_url=args.fast_url, peers=args.peers)
    report = sync.run_cycle(
        threshold=args.threshold,
        force=args.force,
        epochs=args.epochs,
        federate=args.federate,
        local_weight=args.local_weight,
        push_back=not args.no_push_back,
    )
    if args.as_json:
        print(json.dumps(report, indent=2))
    else:
        status = "TRIGGERED" if report["triggered"] else "SKIPPED"
        print(
            f"MeshDreamSync [{status}]: obs={report['observation_count']} "
            f"pending={report['pending_observations']} peers={report['peers_reachable']}/"
            f"{report['peers_total']}"
        )
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())

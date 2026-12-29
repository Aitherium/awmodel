"""Fleet Mesh Speculative Fan-Out & Live SSE Future Observatory for ``awmodel``.

Provides:
  - ``FutureEventBus`` + ``get_future_event_bus()``: thread-safe ring buffer and
    async subscriber fan-out emitting SSE frames for live verification & dream
    consolidation events.
  - ``MeshSpeculativeDispatcher``: parallel speculative fan-out of candidate
    futures across reachable AitherMesh peers with automatic zero-drop local
    failover via ``FutureVerifier``.
  - ``trigger_worldmodel_dream()``: proxies neural dream consolidation to the
    local AWWM v2 fast plane (``/v1/worldmodel/dream``) and broadcasts a
    ``dream_consolidated`` event onto ``FutureEventBus``.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
import os
import ssl
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Sequence

from awmodel.unified import UnifiedWorldModel
from awmodel.verifier import (
    CandidateFuture,
    FutureVerifier,
    TestedFuture,
    VerifiedFuturesDossier,
)

logger = logging.getLogger("awmodel.fleet_fanout")

FUTURE_EVENT_TYPES: tuple[str, ...] = (
    "future_imagined",
    "microsec_verdict",
    "sandbox_result",
    "posterior_calibrated",
    "dossier_complete",
    "dream_consolidated",
)

_VERDICT_RANK: dict[str, int] = {
    "VERIFIED_PASS": 4,
    "TESTED_MIXED": 3,
    "HYPOTHESIZED_ONLY": 2,
    "TESTED_FAILED": 1,
    "REJECTED_MICROSEC": 0,
}


@dataclass(frozen=True)
class FutureEvent:
    """Single monotonic event emitted by verification or dream pipelines."""

    seq: int
    ts: float
    event: str
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "ts": self.ts,
            "event": self.event,
            "payload": dict(self.payload),
        }

    def to_sse(self) -> str:
        data = json.dumps(self.to_dict(), separators=(",", ":"), default=str)
        return f"id: {self.seq}\nevent: {self.event}\ndata: {data}\n\n"


def _enqueue_nowait(queue: asyncio.Queue[FutureEvent], item: FutureEvent) -> None:
    """Push an event onto a subscriber queue, dropping the oldest entry if full."""
    if queue.full():
        try:
            queue.get_nowait()
        except asyncio.QueueEmpty:
            logger.debug("subscriber queue drained concurrently before dropping oldest event")
    try:
        queue.put_nowait(item)
    except asyncio.QueueFull:
        logger.debug("dropping future event seq=%s for saturated subscriber", item.seq)


class FutureEventBus:
    """Thread-safe ring buffer + async SSE fan-out bus for future verification events."""

    def __init__(
        self,
        *,
        max_events: int = 500,
        subscriber_queue_size: int = 256,
    ) -> None:
        self._lock = threading.Lock()
        self._ring: deque[FutureEvent] = deque(maxlen=max(1, int(max_events)))
        self._seq = 0
        self._subscriber_queue_size = max(1, int(subscriber_queue_size))
        self._subscribers: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[FutureEvent]]] = []

    @property
    def last_seq(self) -> int:
        with self._lock:
            return self._seq

    def emit(self, event: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Record an event in the ring buffer and notify all active async subscribers."""
        with self._lock:
            self._seq += 1
            item = FutureEvent(
                seq=self._seq,
                ts=round(time.time(), 4),
                event=str(event),
                payload=dict(payload or {}),
            )
            self._ring.append(item)
            subscribers = list(self._subscribers)

        stale: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[FutureEvent]]] = []
        for loop, queue in subscribers:
            if loop.is_closed():
                stale.append((loop, queue))
                continue
            try:
                loop.call_soon_threadsafe(_enqueue_nowait, queue, item)
            except RuntimeError:
                stale.append((loop, queue))

        if stale:
            with self._lock:
                for entry in stale:
                    if entry in self._subscribers:
                        self._subscribers.remove(entry)

        return item.to_dict()

    def recent(self, limit: int = 50, *, since_seq: int = 0) -> list[dict[str, Any]]:
        """Return recent events ordered oldest-to-newest with ``seq > since_seq``."""
        with self._lock:
            items = [ev for ev in self._ring if ev.seq > since_seq]
        if limit > 0:
            items = items[-limit:]
        return [ev.to_dict() for ev in items]

    def clear(self, *, reset_seq: bool = False) -> None:
        """Clear buffered events (primarily for isolated tests)."""
        with self._lock:
            self._ring.clear()
            if reset_seq:
                self._seq = 0

    async def subscribe(
        self,
        since_seq: int = 0,
        *,
        snapshot: bool = False,
        limit: int = 50,
        heartbeat_s: float = 15.0,
    ) -> AsyncIterator[str]:
        """Yield SSE-formatted frames for recent backlog and (unless snapshot) live events."""
        if snapshot:
            with self._lock:
                backlog = [ev for ev in self._ring if ev.seq > since_seq]
            if limit > 0:
                backlog = backlog[-limit:]
            for ev in backlog:
                yield ev.to_sse()
            return

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[FutureEvent] = asyncio.Queue(maxsize=self._subscriber_queue_size)
        sub = (loop, queue)
        with self._lock:
            backlog = [ev for ev in self._ring if ev.seq > since_seq]
            if limit > 0:
                backlog = backlog[-limit:]
            self._subscribers.append(sub)

        last_sent = int(since_seq)
        try:
            for ev in backlog:
                if ev.seq > last_sent:
                    last_sent = ev.seq
                    yield ev.to_sse()
            while True:
                try:
                    ev = await asyncio.wait_for(queue.get(), timeout=max(0.5, float(heartbeat_s)))
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
                    continue
                if ev.seq > last_sent:
                    last_sent = ev.seq
                    yield ev.to_sse()
        finally:
            with self._lock:
                if sub in self._subscribers:
                    self._subscribers.remove(sub)


_GLOBAL_BUS_LOCK = threading.Lock()
_GLOBAL_BUS: FutureEventBus | None = None


def get_future_event_bus() -> FutureEventBus:
    """Return the process-wide ``FutureEventBus`` singleton."""
    global _GLOBAL_BUS
    with _GLOBAL_BUS_LOCK:
        if _GLOBAL_BUS is None:
            _GLOBAL_BUS = FutureEventBus()
        return _GLOBAL_BUS


def parse_mesh_peers(peers: Sequence[str] | str | None = None) -> list[str]:
    """Parse peer base URLs from an explicit sequence/string or ``AITHER_MESH_VERIFY_PEERS``."""
    raw_items: Sequence[str]
    if peers is None:
        env_val = (os.environ.get("AITHER_MESH_VERIFY_PEERS") or "").strip()
        raw_items = env_val.split(",") if env_val else []
    elif isinstance(peers, str):
        raw_items = peers.split(",")
    else:
        raw_items = list(peers)

    out: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        cleaned = str(item).strip().rstrip("/")
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return out


def _ssl_ctx(url: str) -> ssl.SSLContext | None:
    if not url.startswith("https://"):
        return None
    ca = (os.environ.get("AITHER_CA_BUNDLE") or os.environ.get("SSL_CERT_FILE") or "").strip()
    if ca and os.path.isfile(ca):
        return ssl.create_default_context(cafile=ca)
    ctx = ssl.create_default_context()
    if "127.0.0.1" in url or "localhost" in url:
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
    return ctx


def _peer_verify_urls(peer_url: str) -> list[str]:
    """Resolve candidate verify endpoint URLs for a fleet peer base URL."""
    base = peer_url.strip().rstrip("/")
    if base.endswith("/ops/futures/verify") or base.endswith("/v1/fusion/futures/verify"):
        return [base]
    if base.endswith("/ops") or base.endswith("/v1/fusion"):
        return [f"{base}/futures/verify"]
    if ":8150" in base or "/fusion" in base:
        return [f"{base}/v1/fusion/futures/verify", f"{base}/ops/futures/verify"]
    return [f"{base}/ops/futures/verify", f"{base}/v1/fusion/futures/verify"]


def _candidate_to_payload(cand: CandidateFuture) -> dict[str, Any]:
    return {
        "id": cand.id,
        "title": cand.title,
        "hypothesis": cand.hypothesis,
        "action_vector": list(cand.action_vector),
        "target_paths": list(cand.target_paths),
        "python_probe": cand.python_probe,
        "shell_probe": cand.shell_probe,
        "neuron_query": cand.neuron_query,
        "patch_diff": cand.patch_diff,
        "file_edits": dict(cand.file_edits),
        "test_cmd": cand.test_cmd,
        "enable_fuzz": cand.enable_fuzz,
        "callable_name": cand.callable_name,
    }


def _post_peer_verify_sync(
    peer_url: str,
    body: dict[str, Any],
    timeout_s: float,
) -> list[TestedFuture]:
    """POST a candidate slice to a remote peer's futures/verify route."""
    data = json.dumps(body).encode("utf-8")
    headers = {"Accept": "application/json", "Content-Type": "application/json"}
    internal_key = (
        os.environ.get("AITHER_MESH_INTERNAL_KEY") or os.environ.get("AITHER_INTERNAL_KEY") or ""
    ).strip()
    if internal_key:
        headers["X-Internal-Key"] = internal_key

    urls = _peer_verify_urls(peer_url)
    last_err: Exception | None = None
    for idx, url in enumerate(urls):
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s, context=_ssl_ctx(url)) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            parsed = json.loads(raw)
            if not isinstance(parsed, dict) or not isinstance(parsed.get("futures"), list):
                raise RuntimeError(f"malformed futures payload from {url}")
            return [
                TestedFuture.from_dict(item) for item in parsed["futures"] if isinstance(item, dict)
            ]
        except urllib.error.HTTPError as exc:
            last_err = exc
            # Only retry alternate path prefix on 404/405 when the peer is reachable.
            if exc.code in (404, 405) and idx + 1 < len(urls):
                continue
            raise RuntimeError(f"peer {url} returned HTTP {exc.code}") from exc
        except (OSError, ValueError, urllib.error.URLError) as exc:
            # Connection refused / timeout / network failure: fail over immediately.
            raise RuntimeError(f"peer {url} unreachable: {exc}") from exc

    raise RuntimeError(f"peer {peer_url} failed: {last_err}")


def trigger_worldmodel_dream(
    payload: dict[str, Any] | None = None,
    *,
    fast_url: str | None = None,
    timeout_s: float = 10.0,
    event_bus: FutureEventBus | None = None,
) -> dict[str, Any]:
    """Proxy dream consolidation to local AWWM v2 and emit ``dream_consolidated``."""
    base = (
        (fast_url or os.environ.get("AITHER_WM_FAST_URL") or "http://127.0.0.1:8129")
        .strip()
        .rstrip("/")
    )
    endpoint = f"{base}/v1/worldmodel/dream"
    bus = event_bus or get_future_event_bus()
    body = dict(payload or {})
    data = json.dumps(body).encode("utf-8")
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
            context=_ssl_ctx(endpoint),
        ) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        parsed = json.loads(raw) if raw.strip() else {}
        result: dict[str, Any] = parsed if isinstance(parsed, dict) else {"result": parsed}
        result.setdefault("ok", True)
        result["fast_url"] = base
        result["endpoint"] = endpoint
        result["latency_ms"] = dt_ms
        bus.emit("dream_consolidated", result)
        return result
    except (OSError, ValueError, urllib.error.URLError) as exc:
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        err_result = {
            "ok": False,
            "fast_url": base,
            "endpoint": endpoint,
            "latency_ms": dt_ms,
            "error": str(exc),
        }
        bus.emit("dream_consolidated", err_result)
        return err_result


class MeshSpeculativeDispatcher:
    """Speculatively fans out candidate future verification across fleet peers + local host."""

    def __init__(
        self,
        *,
        peers: Sequence[str] | str | None = None,
        peer_timeout_s: float = 3.0,
        cwd: str = ".",
        probe_timeout_s: float = 8.0,
        allow_shell_probes: bool = True,
        enable_neurons: bool = True,
        use_receipt_cache: bool = True,
        enable_fuzz: bool = False,
        world_model: UnifiedWorldModel | None = None,
        event_bus: FutureEventBus | None = None,
        receipt_ledger_path: str | Path | None = None,
    ) -> None:
        self._explicit_peers = peers
        self.peer_timeout_s = float(peer_timeout_s)
        self.cwd = cwd
        self.probe_timeout_s = float(probe_timeout_s)
        self.allow_shell_probes = bool(allow_shell_probes)
        self.enable_neurons = bool(enable_neurons)
        self.use_receipt_cache = bool(use_receipt_cache)
        self.enable_fuzz = bool(enable_fuzz)
        self.world_model = world_model
        self.event_bus = event_bus
        self.receipt_ledger_path = receipt_ledger_path

    def _resolve_peers(self, peers: Sequence[str] | str | None) -> list[str]:
        if peers is not None:
            return parse_mesh_peers(peers)
        if self._explicit_peers is not None:
            return parse_mesh_peers(self._explicit_peers)
        return parse_mesh_peers(None)

    def _make_local_verifier(
        self,
        *,
        cwd: str,
        allow_shell_probes: bool,
        enable_neurons: bool,
        probe_timeout_s: float,
        use_receipt_cache: bool,
        enable_fuzz: bool,
    ) -> FutureVerifier:
        return FutureVerifier(
            world_model=self.world_model,
            cwd=cwd,
            probe_timeout_s=probe_timeout_s,
            allow_shell_probes=allow_shell_probes,
            enable_neurons=enable_neurons,
            use_receipt_cache=use_receipt_cache,
            enable_fuzz=enable_fuzz,
            receipt_ledger_path=self.receipt_ledger_path,
        )

    def _emit_tested_future_events(
        self,
        bus: FutureEventBus,
        *,
        goal: str,
        tf: TestedFuture,
        executed_node: str,
    ) -> None:
        bus.emit(
            "microsec_verdict",
            {
                "goal": goal,
                "future_id": tf.id,
                "verdict": tf.microsec_verdict,
                "findings_count": len(tf.microsec_findings),
                "node": executed_node,
            },
        )
        if tf.verdict != "REJECTED_MICROSEC" and (tf.tested or tf.sandbox_receipt is not None):
            bus.emit(
                "sandbox_result",
                {
                    "goal": goal,
                    "future_id": tf.id,
                    "verdict": tf.verdict,
                    "tested": tf.tested,
                    "evidence_count": len(tf.evidence),
                    "has_sandbox_receipt": tf.sandbox_receipt is not None,
                    "latency_ms": round(float(tf.latency_ms), 2),
                    "node": executed_node,
                },
            )
        bus.emit(
            "posterior_calibrated",
            {
                "goal": goal,
                "future_id": tf.id,
                "verdict": tf.verdict,
                "prior_prob": round(float(tf.prior_prob), 4),
                "posterior_prob": round(float(tf.posterior_prob), 4),
                "cvar_score": round(float(tf.cvar_score), 4),
                "surprise": round(float(tf.surprise), 4),
                "node": executed_node,
            },
        )

    async def dispatch(
        self,
        goal: str,
        candidates: Sequence[CandidateFuture | dict[str, Any]],
        peers: Sequence[str] | str | None = None,
        *,
        cwd: str | None = None,
        allow_shell_probes: bool | None = None,
        enable_neurons: bool | None = None,
        probe_timeout_s: float | None = None,
        peer_timeout_s: float | None = None,
        use_receipt_cache: bool | None = None,
        enable_fuzz: bool | None = None,
        state: Sequence[float] | None = None,
        horizon: int = 4,
        num_modes: int = 4,
    ) -> dict[str, Any]:
        """Fan out candidate verification across mesh peers with automatic local failover."""
        t0 = time.perf_counter()
        bus = self.event_bus or get_future_event_bus()
        parsed = [
            c if isinstance(c, CandidateFuture) else CandidateFuture.from_dict(c, idx)
            for idx, c in enumerate(candidates)
        ]

        if not parsed:
            empty = VerifiedFuturesDossier(
                goal=goal,
                wm_plane="empty",
                recommended_id=None,
                futures=[],
                total_latency_ms=0.0,
            ).to_dict()
            empty["dispatched_peers"] = []
            empty["failed_peers"] = []
            empty["local_fallbacks"] = 0
            empty["fallback_candidates"] = 0
            empty["peer_assignments"] = {}
            return empty

        eff_cwd = self.cwd if cwd is None else cwd
        eff_allow_shell = (
            self.allow_shell_probes if allow_shell_probes is None else bool(allow_shell_probes)
        )
        eff_enable_neurons = self.enable_neurons if enable_neurons is None else bool(enable_neurons)
        eff_probe_timeout = (
            self.probe_timeout_s if probe_timeout_s is None else float(probe_timeout_s)
        )
        eff_peer_timeout = self.peer_timeout_s if peer_timeout_s is None else float(peer_timeout_s)
        eff_use_cache = (
            self.use_receipt_cache if use_receipt_cache is None else bool(use_receipt_cache)
        )
        eff_enable_fuzz = self.enable_fuzz if enable_fuzz is None else bool(enable_fuzz)

        remote_peers = self._resolve_peers(peers)
        slots = ["local", *remote_peers]
        active_slots = slots[: len(parsed)]

        shards: dict[str, list[CandidateFuture]] = {slot: [] for slot in active_slots}
        for idx, cand in enumerate(parsed):
            target = active_slots[idx % len(active_slots)]
            shards[target].append(cand)
            bus.emit(
                "future_imagined",
                {
                    "goal": goal,
                    "future_id": cand.id,
                    "title": cand.title,
                    "target_peer": target,
                },
            )

        async def _verify_local_slice(
            slice_cands: list[CandidateFuture],
        ) -> VerifiedFuturesDossier:
            verifier = self._make_local_verifier(
                cwd=eff_cwd,
                allow_shell_probes=eff_allow_shell,
                enable_neurons=eff_enable_neurons,
                probe_timeout_s=eff_probe_timeout,
                use_receipt_cache=eff_use_cache,
                enable_fuzz=eff_enable_fuzz,
            )
            return await verifier.verify_futures(
                goal,
                slice_cands,
                state=state,
                horizon=horizon,
                num_modes=num_modes,
            )

        async def _run_shard(
            target: str,
            slice_cands: list[CandidateFuture],
        ) -> dict[str, Any]:
            if target == "local":
                dossier = await _verify_local_slice(slice_cands)
                for tf in dossier.futures:
                    self._emit_tested_future_events(bus, goal=goal, tf=tf, executed_node="local")
                return {
                    "target": "local",
                    "executed_nodes": {tf.id: "local" for tf in dossier.futures},
                    "futures": dossier.futures,
                    "fell_back": False,
                    "fallback_count": 0,
                    "wm_plane": dossier.wm_plane,
                    "observation_sent": dossier.observation_sent,
                }

            remote_body = {
                "goal": goal,
                "candidates": [_candidate_to_payload(c) for c in slice_cands],
                "cwd": eff_cwd,
                "allow_shell_probes": eff_allow_shell,
                "enable_neurons": eff_enable_neurons,
                "probe_timeout_s": eff_probe_timeout,
            }
            try:
                remote_futures = await asyncio.to_thread(
                    _post_peer_verify_sync,
                    target,
                    remote_body,
                    eff_peer_timeout,
                )
                returned_by_id = {tf.id: tf for tf in remote_futures}
                missing = [c for c in slice_cands if c.id not in returned_by_id]
                merged: list[TestedFuture] = [
                    returned_by_id[c.id] for c in slice_cands if c.id in returned_by_id
                ]
                executed_nodes = {tf.id: target for tf in merged}
                for tf in merged:
                    self._emit_tested_future_events(bus, goal=goal, tf=tf, executed_node=target)

                fell_back = False
                fallback_count = 0
                obs_sent = False
                wm_plane = "fleet_peer"
                if missing:
                    fell_back = True
                    fallback_count = len(missing)
                    fb_dossier = await _verify_local_slice(missing)
                    obs_sent = fb_dossier.observation_sent
                    wm_plane = fb_dossier.wm_plane
                    for tf in fb_dossier.futures:
                        executed_nodes[tf.id] = "local"
                        self._emit_tested_future_events(
                            bus, goal=goal, tf=tf, executed_node="local"
                        )
                    merged.extend(fb_dossier.futures)

                return {
                    "target": target,
                    "executed_nodes": executed_nodes,
                    "futures": merged,
                    "fell_back": fell_back,
                    "fallback_count": fallback_count,
                    "wm_plane": wm_plane,
                    "observation_sent": obs_sent,
                }
            except Exception as exc:  # noqa: BLE001 - fail over slice locally on any peer error
                logger.debug("fleet peer %s failed (%s); failing over locally", target, exc)
                fb_dossier = await _verify_local_slice(slice_cands)
                for tf in fb_dossier.futures:
                    self._emit_tested_future_events(bus, goal=goal, tf=tf, executed_node="local")
                return {
                    "target": target,
                    "executed_nodes": {tf.id: "local" for tf in fb_dossier.futures},
                    "futures": fb_dossier.futures,
                    "fell_back": True,
                    "fallback_count": len(slice_cands),
                    "wm_plane": fb_dossier.wm_plane,
                    "observation_sent": fb_dossier.observation_sent,
                }

        shard_results = list(
            await asyncio.gather(
                *(_run_shard(target, slice_cands) for target, slice_cands in shards.items())
            )
        )

        tested: list[TestedFuture] = []
        dispatched_peers: list[str] = []
        failed_peers: list[str] = []
        peer_assignments: dict[str, str] = {}
        local_fallbacks = 0
        fallback_candidates = 0
        observation_sent = False
        wm_planes: list[str] = []

        for res in shard_results:
            tested.extend(res["futures"])
            peer_assignments.update(res["executed_nodes"])
            observation_sent = observation_sent or bool(res["observation_sent"])
            if res["wm_plane"] and res["wm_plane"] not in wm_planes:
                wm_planes.append(str(res["wm_plane"]))
            target = str(res["target"])
            if res["fell_back"]:
                local_fallbacks += 1
                fallback_candidates += int(res["fallback_count"])
                if target != "local" and target not in failed_peers:
                    failed_peers.append(target)
                if "local" not in dispatched_peers:
                    dispatched_peers.append("local")
            else:
                if target not in dispatched_peers:
                    dispatched_peers.append(target)

        # Deterministic empirical-first ranking: verified passes outrank failed/blocked branches,
        # ranked by posterior_prob descending with original-index tie-breaking.
        orig_index = {cand.id: idx for idx, cand in enumerate(parsed)}
        tested.sort(
            key=lambda f: (
                _VERDICT_RANK.get(f.verdict, 1),
                f.posterior_prob,
                -orig_index.get(f.id, len(parsed)),
            ),
            reverse=True,
        )

        recommended = (
            tested[0].id
            if tested
            and (
                tested[0].verdict == "VERIFIED_PASS"
                or (
                    tested[0].verdict not in ("REJECTED_MICROSEC", "TESTED_FAILED")
                    and tested[0].posterior_prob > 0.25
                )
            )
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

        total_ms = (time.perf_counter() - t0) * 1000.0
        dossier = VerifiedFuturesDossier(
            goal=goal,
            wm_plane="+".join(wm_planes) if wm_planes else "local",
            recommended_id=recommended,
            futures=tested,
            total_latency_ms=total_ms,
            winning_patch=winning_patch,
            winning_file_edits=winning_file_edits,
            observation_sent=observation_sent,
        )
        out = dossier.to_dict()
        out["dispatched_peers"] = dispatched_peers
        out["failed_peers"] = failed_peers
        out["local_fallbacks"] = local_fallbacks
        out["fallback_candidates"] = fallback_candidates
        out["peer_assignments"] = peer_assignments

        bus.emit(
            "dossier_complete",
            {
                "goal": goal,
                "recommended_id": recommended,
                "imagined_count": len(tested),
                "tested_count": dossier.tested_count,
                "blocked_count": dossier.blocked_count,
                "dispatched_peers": list(dispatched_peers),
                "failed_peers": list(failed_peers),
                "local_fallbacks": local_fallbacks,
                "total_latency_ms": round(total_ms, 2),
            },
        )
        return out

    def dispatch_sync(
        self,
        goal: str,
        candidates: Sequence[CandidateFuture | dict[str, Any]],
        peers: Sequence[str] | str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Synchronous convenience wrapper around ``dispatch()``."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.dispatch(goal, candidates, peers=peers, **kwargs))

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
            return ex.submit(
                lambda: asyncio.run(self.dispatch(goal, candidates, peers=peers, **kwargs))
            ).result()


__all__ = [
    "FUTURE_EVENT_TYPES",
    "FutureEvent",
    "FutureEventBus",
    "MeshSpeculativeDispatcher",
    "get_future_event_bus",
    "parse_mesh_peers",
    "trigger_worldmodel_dream",
]

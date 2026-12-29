"""Tests for continuous AitherMesh world-model dream sync (``awmodel.mesh_sync``)."""

from __future__ import annotations

import hashlib
import http.server
import json
import socket
import socketserver
import threading
from pathlib import Path
from typing import Any
from unittest import mock

from awmodel.mesh_sync import MeshDreamSync, awrise_routine_spec


def _write_observations(path: Path, count: int) -> None:
    lines = [
        json.dumps({"seq": idx, "action": "test_action", "outcome": "pass", "surprise": 0.25})
        for idx in range(count)
    ]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _unused_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _MockWorldModelHandler(http.server.BaseHTTPRequestHandler):
    dream_calls: list[dict[str, Any]] = []
    calibration_calls: int = 0

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length > 0 else b"{}"
        body = json.loads(raw.decode("utf-8"))
        if self.path == "/v1/worldmodel/dream":
            type(self).dream_calls.append(body)
            resp = {
                "ok": True,
                "samples_used": 24,
                "epochs": body.get("epochs", 25),
                "loss_before": 0.85,
                "loss_after": 0.61,
            }
            encoded = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)
            return
        self.send_response(404)
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/v1/worldmodel/calibration":
            type(self).calibration_calls += 1
            resp = {"observation_count": 42, "neural_adapter": {"active": True}}
            encoded = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)
            return
        self.send_response(404)
        self.end_headers()


class _ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


def test_threshold_skip_vs_trigger_and_watermark_persistence(tmp_path: Path) -> None:
    obs_path = tmp_path / "wm_observations.jsonl"
    adapter_path = tmp_path / "wm_neural_adapter.npz"
    ledger_path = tmp_path / "ledger.jsonl"
    state_path = tmp_path / "mesh_dream_sync.json"

    _write_observations(obs_path, 5)
    adapter_path.write_bytes(b"fake-npz-adapter-weights-v1")
    ledger_path.write_text('{"key":"abc","verdict":"VERIFIED_PASS"}\n', encoding="utf-8")

    _MockWorldModelHandler.dream_calls = []
    _MockWorldModelHandler.calibration_calls = 0
    server = _ThreadedHTTPServer(("127.0.0.1", 0), _MockWorldModelHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        sync = MeshDreamSync(
            obs_path=obs_path,
            adapter_path=adapter_path,
            ledger_path=ledger_path,
            state_path=state_path,
            fast_url=f"http://127.0.0.1:{port}",
            peers=[],
        )
        assert sync.pending_observations() == 5

        # Below threshold -> skips dream POST and leaves state untouched
        skipped = sync.run_cycle(threshold=20, force=False, epochs=15)
        assert skipped["ok"] is True
        assert skipped["triggered"] is False
        assert skipped["skipped"] is True
        assert skipped["pending_observations"] == 5
        assert _MockWorldModelHandler.dream_calls == []
        assert not state_path.exists()

        # Grow observations to meet threshold -> triggers dream + updates watermark
        _write_observations(obs_path, 22)
        assert sync.pending_observations() == 22

        with mock.patch("awmodel.mesh_sync._sign_with_awseal_cli", return_value=None):
            triggered = sync.run_cycle(threshold=20, force=False, epochs=15)

        assert triggered["ok"] is True
        assert triggered["triggered"] is True
        assert triggered["skipped"] is False
        assert triggered["dream"]["ok"] is True
        assert _MockWorldModelHandler.dream_calls == [{"epochs": 15}]
        assert triggered["watermark"] == 22
        assert sync.pending_observations() == 0

        # Subsequent call without new observations skips again
        again = sync.run_cycle(threshold=20, force=False)
        assert again["triggered"] is False
        assert again["pending_observations"] == 0
    finally:
        server.shutdown()
        server.server_close()


def test_forced_dream_cycle_generates_sha256_manifest_and_failsoft_offline(tmp_path: Path) -> None:
    obs_path = tmp_path / "wm_observations.jsonl"
    adapter_path = tmp_path / "wm_neural_adapter.npz"
    ledger_path = tmp_path / "ledger.jsonl"
    state_path = tmp_path / "mesh_dream_sync.json"

    _write_observations(obs_path, 3)
    adapter_bytes = b"adapter-payload-sha256-check"
    ledger_bytes = b'{"receipt":"r1","verdict":"VERIFIED_PASS"}\n'
    adapter_path.write_bytes(adapter_bytes)
    ledger_path.write_bytes(ledger_bytes)

    offline_port = _unused_local_port()
    fake_seal = {"algorithm": "ed25519", "public_key": "pk_test", "signature": "sig_test"}

    sync = MeshDreamSync(
        obs_path=obs_path,
        adapter_path=adapter_path,
        ledger_path=ledger_path,
        state_path=state_path,
        fast_url=f"http://127.0.0.1:{offline_port}",
        peers=[],
        dream_timeout_s=0.5,
    )
    with mock.patch("awmodel.mesh_sync._sign_with_awseal_cli", return_value=fake_seal):
        report = sync.run_cycle(threshold=50, force=True, epochs=10)

    assert report["ok"] is True
    assert report["triggered"] is True
    assert report["forced"] is True
    assert report["dream"]["ok"] is False
    assert "error" in report["dream"]

    manifest = report["manifest"]
    assert manifest["adapter_sha256"] == hashlib.sha256(adapter_bytes).hexdigest()
    assert manifest["ledger_sha256"] == hashlib.sha256(ledger_bytes).hexdigest()
    assert manifest["observation_count"] == 3
    assert manifest["synced_at"]
    assert len(manifest["manifest_sha256"]) == 64
    assert manifest["signed"] is True
    assert manifest["awseal_signature"] == fake_seal
    assert Path(report["manifest_path"]).is_file()
    assert state_path.is_file()
    assert sync.pending_observations() == 0


def test_parallel_peer_probe_handles_offline_peers_gracefully(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    obs_path = tmp_path / "wm_observations.jsonl"
    state_path = tmp_path / "mesh_dream_sync.json"
    _write_observations(obs_path, 4)

    _MockWorldModelHandler.dream_calls = []
    _MockWorldModelHandler.calibration_calls = 0
    server = _ThreadedHTTPServer(("127.0.0.1", 0), _MockWorldModelHandler)
    live_port = server.server_address[1]
    dead_port = _unused_local_port()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        monkeypatch.setenv(
            "AITHER_MESH_DREAM_PEERS",
            f"http://127.0.0.1:{live_port}, http://127.0.0.1:{dead_port}",
        )
        sync = MeshDreamSync(
            obs_path=obs_path,
            adapter_path=tmp_path / "missing_adapter.npz",
            ledger_path=tmp_path / "missing_ledger.jsonl",
            state_path=state_path,
            fast_url=f"http://127.0.0.1:{live_port}",
            peer_timeout_s=0.6,
        )
        with mock.patch("awmodel.mesh_sync._sign_with_awseal_cli", return_value=None):
            report = sync.run_cycle(force=True, epochs=5)

        assert report["ok"] is True
        assert report["peers_total"] == 2
        assert report["peers_reachable"] == 1
        assert report["peers_unreachable"] == 1
        by_peer = {p["peer"]: p for p in report["peers"]}
        assert by_peer[f"http://127.0.0.1:{live_port}"]["reachable"] is True
        assert by_peer[f"http://127.0.0.1:{live_port}"]["calibration"]["observation_count"] == 42
        assert by_peer[f"http://127.0.0.1:{dead_port}"]["reachable"] is False
        assert by_peer[f"http://127.0.0.1:{dead_port}"]["error"]
    finally:
        server.shutdown()
        server.server_close()


def test_awrise_routine_spec_canonical_fields() -> None:
    spec_fn = awrise_routine_spec()
    spec_cls = MeshDreamSync.awrise_routine_spec()
    assert spec_fn == spec_cls
    assert spec_fn["name"] == "worldmodel-dream-sync"
    assert spec_fn["cron"] == "*/30 * * * *"
    assert spec_fn["executor"] == "agent"
    assert spec_fn["report_relay"] == "#decisions"
    assert spec_fn["cli_args"][:2] == ["awrise", "add"]
    assert "--report-relay" in spec_fn["cli_args"]
    assert "#decisions" in spec_fn["cli_args"]

"""Unit tests for awmodel unified world-model facade."""

from __future__ import annotations

import json

from awmodel import UnifiedWorldModel
from awmodel.cli import main


def test_imagine_local_cvar_fallback_selects_aligned_action() -> None:
    wm = UnifiedWorldModel(fast_url="http://127.0.0.1:1", journal_url="", timeout_s=0.05)
    res = wm.imagine([1.0, 0.0, 0.0, 0.0], [[-1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
    assert res.ok is True
    assert res.plane == "local_cvar_fallback"
    assert res.best_idx == 1
    assert res.cvar_scores[1] > res.cvar_scores[0]


def test_predict_returns_structured_result() -> None:
    wm = UnifiedWorldModel(fast_url="http://127.0.0.1:1", journal_url="", timeout_s=0.05)
    pred = wm.predict({"branch": "develop", "tests": "pass"}, "deploy")
    assert pred.ok is True
    assert isinstance(pred.expected_reward, float)
    assert pred.surprise >= 0.0


def test_cli_imagine_json(capsys: object) -> None:
    rc = main(
        [
            "--fast-url",
            "http://127.0.0.1:1",
            "--journal-url",
            "",
            "imagine",
            "--state",
            "1,0,0,0",
            "--actions",
            "[[-1,0,0,0],[1,0,0,0]]",
            "--json",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)  # type: ignore[attr-defined]
    assert out["ok"] is True
    assert out["best_idx"] == 1


def test_explicit_empty_urls_disable_planes_and_imagine_fallback(monkeypatch: object) -> None:
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from typing import Any

    wm_disabled = UnifiedWorldModel(fast_url="", journal_url="")
    assert wm_disabled.fast_url == ""
    assert wm_disabled.journal_url == ""

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            del fmt, args

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            body = json.dumps(
                {"scores": [0.2, 0.9], "cvar_scores": [0.1, 0.85], "best_idx": None}
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        monkeypatch.setenv("AITHER_WM_FAST_FALLBACK_URL", f"http://127.0.0.1:{port}")  # type: ignore[attr-defined]
        wm = UnifiedWorldModel(fast_url="http://127.0.0.1:1", journal_url="", timeout_s=0.5)
        res = wm.imagine([0.1, 0.2], [[0.1, 0.2], [0.9, 0.8]])
        assert res.ok is True
        assert res.plane == "awwm_v2_fast"
        assert res.best_idx == 1
    finally:
        srv.shutdown()
        srv.server_close()


def test_predict_uses_real_awm_tabular_world_dynamics(tmp_path: object) -> None:
    import time
    from pathlib import Path

    import pytest

    awm = pytest.importorskip("awm")
    from awm import world as awm_world

    db_path = Path(str(tmp_path)) / "world.db"
    scope = awm.Scope.parse("default:user:project")
    store = awm.MemoryStore(str(db_path))
    try:
        before_slots = {"branch": "main", "tests": "red"}
        after_slots = {"branch": "main", "tests": "green"}
        now = time.time()
        s0 = awm_world.WorldState(
            digest=awm_world.state_digest(before_slots),
            slots=before_slots,
            scope=str(scope),
            prefix=None,
            as_of=None,
            ts=now,
        )
        s1 = awm_world.WorldState(
            digest=awm_world.state_digest(after_slots),
            slots=after_slots,
            scope=str(scope),
            prefix=None,
            as_of=None,
            ts=now + 1.0,
        )
        awm_world.observe_transition(store, scope, s0, "fix_tests", s1)
    finally:
        store.close()

    wm = UnifiedWorldModel(fast_url="", journal_url="")
    pred = wm.predict(
        {"branch": "main", "tests": "red"},
        "fix_tests",
        awm_db=str(db_path),
        scope="default:user:project",
    )
    assert pred.ok is True
    assert pred.plane == "awm_tabular"
    assert pred.details["delta"] == {"tests": "green"}
    assert pred.details["support"] >= 1


def test_cli_predict_accepts_state_alias(capsys: object) -> None:
    rc = main(
        [
            "--fast-url",
            "",
            "--journal-url",
            "",
            "predict",
            "--state",
            "0.1,0.2,0.3,0.4",
            "--action",
            "[0.5,0.0]",
            "--json",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)  # type: ignore[attr-defined]
    assert out["ok"] is True
    assert out["plane"] == "local_cvar_fallback"


def test_tls_loopback_anti_spoofing_across_clients(monkeypatch: object) -> None:
    import ssl

    from awmodel import fleet_fanout, unified, verifier

    monkeypatch.delenv("AITHER_CA_BUNDLE", raising=False)  # type: ignore[attr-defined]
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)  # type: ignore[attr-defined]

    for fn in (unified._ssl_ctx, verifier._observe_ssl_ctx, fleet_fanout._ssl_ctx):
        local_ctx = fn("https://127.0.0.1:8197/health")
        assert local_ctx is not None
        assert local_ctx.verify_mode == ssl.CERT_NONE
        assert local_ctx.check_hostname is False

        for spoof in (
            "https://evil.example/localhost",
            "https://localhost.evil.example/v1",
            "https://evil.example/?host=127.0.0.1",
            "https://127.0.0.1.evil.example/health",
        ):
            remote_ctx = fn(spoof)
            assert remote_ctx is not None
            assert remote_ctx.verify_mode == ssl.CERT_REQUIRED, spoof
            assert remote_ctx.check_hostname is True, spoof


def test_http_json_rejects_non_http_scheme_and_imagine_rejects_nan(monkeypatch: object) -> None:
    import urllib.request

    import pytest

    from awmodel import unified
    from awmodel.ab_bench import _OfflineWorldModel

    def _boom(*args: object, **kwargs: object) -> object:
        raise AssertionError("urlopen must not be called for non-http schemes")

    monkeypatch.setattr(urllib.request, "urlopen", _boom)  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="unsupported URL scheme"):
        unified._http_json("GET", "file:///etc/passwd")

    # Non-finite remote scores must be discarded in favor of local CVaR fallback.
    monkeypatch.setattr(  # type: ignore[attr-defined]
        unified,
        "_http_json",
        lambda *a, **kw: {"scores": [float("nan"), 0.5], "cvar_scores": [float("nan"), 0.5]},
    )
    wm = UnifiedWorldModel(fast_url="http://127.0.0.1:8129", journal_url="")
    res = wm.imagine([0.1, 0.2], [[0.1, 0.2], [0.9, 0.8]])
    assert res.ok is True
    assert res.plane == "local_cvar_fallback"

    monkeypatch.setenv("AITHER_WM_FAST_FALLBACK_URL", "http://127.0.0.1:8129")  # type: ignore[attr-defined]
    offline_wm = _OfflineWorldModel()
    assert offline_wm.fast_fallback_url == ""
    assert offline_wm.journal_url == ""


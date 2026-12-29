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

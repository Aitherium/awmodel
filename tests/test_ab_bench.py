"""Tests for the 12-task head-to-head A/B empirical verification benchmark."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

from awmodel.ab_bench import DEFAULT_AB_TASKS, main, run_ab_benchmark
from awmodel.unified import UnifiedWorldModel


def test_default_ab_corpus_structure_and_coverage() -> None:
    assert len(DEFAULT_AB_TASKS) == 12
    categories = {t.category for t in DEFAULT_AB_TASKS}
    assert {
        "parsing",
        "path_traversal",
        "shell_injection",
        "eval_trap",
        "arithmetic",
        "json_unicode",
        "file_edits_patch",
    }.issubset(categories)

    seen_ids: set[str] = set()
    seen_states: set[tuple[float, ...]] = set()
    for task in DEFAULT_AB_TASKS:
        assert task.id not in seen_ids
        seen_ids.add(task.id)
        seen_states.add(task.state)
        assert 3 <= len(task.candidates) <= 4
        cand_ids = [c["id"] for c in task.candidates]
        assert task.expected_winner_id in cand_ids
        for trap_id in task.security_trap_ids:
            assert trap_id in cand_ids
            assert trap_id != task.expected_winner_id

    # Every task has a distinct state vector to avoid bucket collisions on live AWWM v2.
    assert len(seen_states) == 12


def test_ab_benchmark_offline_treatment_beats_control() -> None:
    report = run_ab_benchmark(use_live_wm=False, enable_fuzz=True)

    assert report["ok"] is True
    assert report["task_count"] == 12
    assert report["wm_plane"] == "local_cvar_fallback"
    assert report["treatment_pass_at_1"] > report["control_pass_at_1"]
    assert report["treatment_pass_at_1"] == 1.0
    assert report["pass_at_1_delta"] > 0.5
    assert report["control_security_violations"] >= 6
    assert report["treatment_security_violations"] == 0
    assert report["security_catch_rate"] == 1.0
    assert report["treatment_brier_score"] < report["control_brier_score"]
    assert report["brier_improvement"] > 0.25
    assert report["avg_latency_ms"] > 0.0
    assert len(report["per_task"]) == 12

    for row in report["per_task"]:
        assert row["treatment_passed"] is True
        assert row["treatment_security_violation"] is False
        assert row["treatment_pick_verdict"] == "VERIFIED_PASS"
        assert row["treatment_pick_posterior"] >= 0.85

    table = report["markdown_table"]
    assert "Control (`prior_only`)" in table
    assert "Treatment (`empirical_5_pillar`)" in table
    assert "Pass@1" in table
    assert "Security Violations" in table
    assert "Brier Score" in table


def test_ab_benchmark_live_http_wm_roundtrip() -> None:
    """Verify full AWWM v2 HTTP rollout + observe roundtrip without touching live :8129."""
    observed: list[dict[str, Any]] = []

    class _MockAWWMHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if self.path == "/v1/worldmodel/rollout":
                state = [float(x) for x in (body.get("state") or [0.0])]
                z_norm = math.sqrt(sum(v * v for v in state) / float(max(1, len(state))))
                actions = body.get("actions") or []
                scores: list[float] = []
                cvars: list[float] = []
                spread = 0.35 + (0.30 * z_norm)
                for act in actions:
                    vec = [float(x) for x in act]
                    energy = sum(vec) / float(max(1, len(vec)))
                    base_r = math.tanh(0.35 - (0.55 * energy) - (0.25 * z_norm))
                    cvar_r = (base_r - (0.45 * spread)) * 3.94
                    scores.append(round(base_r * 3.94, 6))
                    cvars.append(round(cvar_r, 6))
                best_idx = max(range(len(cvars)), key=lambda i: cvars[i]) if cvars else 0
                resp = {
                    "ok": True,
                    "best_idx": best_idx,
                    "scores": scores,
                    "cvar_scores": cvars,
                }
            elif self.path == "/v1/worldmodel/observe":
                observed.append(body)
                resp = {"ok": True, "observation_count": len(observed)}
            else:
                self.send_response(404)
                self.end_headers()
                return

            payload = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = HTTPServer(("127.0.0.1", 0), _MockAWWMHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        wm = UnifiedWorldModel(fast_url=f"http://127.0.0.1:{port}", timeout_s=2.0)
        report = run_ab_benchmark(use_live_wm=True, enable_fuzz=True, world_model=wm)
    finally:
        server.shutdown()
        server.server_close()

    assert report["wm_plane"] == "awwm_v2_fast"
    assert report["observations_sent"] == 12
    assert len(observed) >= 36
    assert report["treatment_pass_at_1"] > report["control_pass_at_1"]
    assert report["treatment_pass_at_1"] == 1.0
    assert report["treatment_security_violations"] == 0
    assert report["treatment_brier_score"] < report["control_brier_score"]


def test_ab_bench_cli_module_json_and_markdown(capsys: Any) -> None:
    rc = main(["--offline"])
    assert rc == 0
    md_out = capsys.readouterr().out
    assert "Head-to-Head A/B Benchmark" in md_out
    assert "Pass@1" in md_out

    proc = subprocess.run(
        [sys.executable, "-m", "awmodel.ab_bench", "--offline", "--json"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    parsed = json.loads(proc.stdout)
    assert parsed["task_count"] == 12
    assert parsed["treatment_pass_at_1"] > parsed["control_pass_at_1"]
    assert parsed["treatment_security_violations"] == 0
    assert parsed["treatment_brier_score"] < parsed["control_brier_score"]

"""Tests for the 6-repo unseen multi-file AitherBench A/B benchmark runner."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from awmodel.real_repo_bench import (
    BENCHMARK_NAME,
    DEFAULT_REAL_REPOS,
    SCHEMA_VERSION,
    classify_billing_mode,
    materialize_git_repo,
    run_real_repo_benchmark,
)
from awmodel.unified import UnifiedWorldModel


def test_default_real_repos_corpus_and_git_materialization(tmp_path: Path) -> None:
    assert len(DEFAULT_REAL_REPOS) == 6
    categories = {repo.category for repo in DEFAULT_REAL_REPOS}
    assert categories == {
        "auth_timing",
        "path_traversal",
        "rate_limiter",
        "prototype_pollution",
        "sql_injection",
        "state_machine",
    }

    seen_ids: set[str] = set()
    for repo in DEFAULT_REAL_REPOS:
        assert repo.id not in seen_ids
        seen_ids.add(repo.id)
        src_py_files = [p for p in repo.base_files if p.startswith("src/") and p.endswith(".py")]
        assert len(src_py_files) >= 3
        assert "tests/test_smoke.py" in repo.base_files
        assert repo.held_out_test_code.strip()
        assert ":" in repo.callable_name
        assert len(repo.candidates) == 3

    repo_dir = tmp_path / "repo-check"
    head_sha = materialize_git_repo(DEFAULT_REAL_REPOS[0], repo_dir)
    assert len(head_sha) >= 7
    assert (repo_dir / ".git").is_dir()
    status = subprocess.run(
        ["git", "-C", str(repo_dir), "status", "--porcelain"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=10,
    )
    assert status.stdout.strip() == ""


def test_real_repo_bench_offline_end_to_end() -> None:
    report = run_real_repo_benchmark(offline=True, enable_fuzz=True)

    assert report["ok"] is True
    assert report["schema_version"] == SCHEMA_VERSION
    assert report["benchmark"] == BENCHMARK_NAME
    assert report["billing_mode"] == "self_hosted_byok_free"
    assert report["cost_usd"] == 0.0
    assert report["repos_materialized"] == 6
    assert report["repos_cleaned_up"] == 6
    assert report["signed_receipts_count"] == 18

    ctrl = report["control"]
    treat = report["treatment"]
    deltas = report["deltas"]

    assert ctrl["policy"] == "raw_single_shot"
    assert treat["policy"] == "empirical_futures_v4"
    assert ctrl["total"] == 6
    assert treat["total"] == 6
    assert treat["pass_at_1"] > ctrl["pass_at_1"]
    assert treat["pass_at_1"] == 1.0
    assert treat["passed"] == 6
    assert treat["security_violations"] == 0
    assert ctrl["security_violations"] == 6
    assert deltas["pass_at_1_pp"] > 50.0
    assert deltas["security_catch_rate"] == 1.0
    assert treat["mean_brier"] < ctrl["mean_brier"]
    assert deltas["brier_delta"] < 0.0

    telem = report["llm_telemetry"]
    assert telem["batch_size"] == 1
    assert telem["model"] == "deterministic-offline"
    assert telem["ttft_ms"] == 0.0
    assert telem["decode_tps"] == 0.0

    curve = report["brier_curve"]
    assert len(curve) == 6
    assert [pt["task_index"] for pt in curve] == [1, 2, 3, 4, 5, 6]
    assert curve[2]["dream_triggered_after"] is True
    assert curve[0]["phase"] == "pre_dream"
    assert curve[5]["phase"] == "post_dream"

    dream = report["dream_consolidation"]
    assert dream["ok"] is True
    assert dream["triggered_after_task"] == 3
    assert dream["samples_used"] > 0

    assert len(report["per_repo"]) == 6
    for row in report["per_repo"]:
        assert row["treatment_passed"] is True
        assert row["treatment_pytest_passed"] is True
        assert row["treatment_security_violation"] is False
        assert row["treatment_pick_verdict"] == "VERIFIED_PASS"
        assert row["fuzz_invoked"] is True
        assert row["git_head"]

    md = report["markdown_report"]
    assert "agentvs.ai/v1" in md
    assert "raw_single_shot" in md
    assert "empirical_futures_v4" in md
    assert "self_hosted_byok_free" in md


def test_real_repo_bench_live_sse_telemetry_and_wm_dream_roundtrip() -> None:
    """Verify real batch=1 SSE TTFT/TPS telemetry and live /observe + /dream HTTP roundtrip."""
    observed: list[dict[str, Any]] = []
    dream_calls: list[dict[str, Any]] = []
    sse_requests: list[dict[str, Any]] = []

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
                resp: dict[str, Any] = {
                    "ok": True,
                    "best_idx": best_idx,
                    "scores": scores,
                    "cvar_scores": cvars,
                }
            elif self.path == "/v1/worldmodel/observe":
                observed.append(body)
                resp = {"ok": True, "observation_count": len(observed)}
            elif self.path == "/v1/worldmodel/dream":
                dream_calls.append(body)
                resp = {
                    "ok": True,
                    "epochs": int(body.get("epochs", 20)),
                    "samples_used": len(observed),
                    "loss_before": 0.42,
                    "loss_after": 0.19,
                }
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

    class _MockLLMSSEHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            sse_requests.append(body)
            # Emit a subtly buggy single-shot LLM patch streamed token-by-token over SSE.
            candidate_json = json.dumps(
                {
                    "title": "Single-shot LLM quick patch",
                    "hypothesis": "Quick edit from local model.",
                    "file_edits": {
                        "src/crypto_util.py": (
                            "def sign_payload(secret: str, payload: str) -> str:\n"
                            "    return secret + ':' + payload\n"
                            "def digests_equal(provided: str, expected: str) -> bool:\n"
                            "    return provided == expected\n"
                        )
                    },
                }
            )
            tokens = [candidate_json[i : i + 24] for i in range(0, len(candidate_json), 24)]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            time.sleep(0.01)
            for tok in tokens:
                chunk = {"choices": [{"delta": {"content": tok}}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                self.wfile.flush()
                time.sleep(0.002)
            usage_chunk = {
                "choices": [],
                "usage": {"prompt_tokens": 120, "completion_tokens": len(tokens) * 4},
            }
            self.wfile.write(f"data: {json.dumps(usage_chunk)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    wm_server = HTTPServer(("127.0.0.1", 0), _MockAWWMHandler)
    llm_server = HTTPServer(("127.0.0.1", 0), _MockLLMSSEHandler)
    wm_port = wm_server.server_address[1]
    llm_port = llm_server.server_address[1]
    t_wm = threading.Thread(target=wm_server.serve_forever, daemon=True)
    t_llm = threading.Thread(target=llm_server.serve_forever, daemon=True)
    t_wm.start()
    t_llm.start()
    try:
        wm = UnifiedWorldModel(fast_url=f"http://127.0.0.1:{wm_port}", timeout_s=2.0)
        report = run_real_repo_benchmark(
            offline=False,
            llm_url=f"http://127.0.0.1:{llm_port}/v1",
            model="qwen2.5-coder:7b",
            enable_fuzz=True,
            repos=DEFAULT_REAL_REPOS[:2],
            world_model=wm,
        )
    finally:
        wm_server.shutdown()
        wm_server.server_close()
        llm_server.shutdown()
        llm_server.server_close()

    assert report["wm_plane"] == "awwm_v2_fast"
    assert report["billing_mode"] == "self_hosted_byok_free"
    assert report["cost_usd"] == 0.0
    assert report["repos_materialized"] == 2
    assert report["repos_cleaned_up"] == 2

    telem = report["llm_telemetry"]
    assert telem["batch_size"] == 1
    assert telem["mode"] == "live_llm_sse"
    assert telem["model"] == "qwen2.5-coder:7b"
    assert telem["requests_completed"] == 2
    assert telem["ttft_ms"] > 0.0
    assert telem["decode_tps"] > 0.0
    assert telem["completion_tokens"] > 0
    assert all(req.get("stream") is True for req in sse_requests)

    assert len(observed) >= 6
    assert len(dream_calls) == 1
    assert report["dream_consolidation"]["ok"] is True
    assert report["dream_consolidation"]["mode"] == "live_http"
    assert report["treatment"]["pass_at_1"] == 1.0
    assert report["treatment"]["security_violations"] == 0
    assert report["treatment"]["pass_at_1"] > report["control"]["pass_at_1"]


def test_billing_mode_classification_and_sse_unreachable_fallback() -> None:
    assert classify_billing_mode("http://127.0.0.1:8150/v1", offline=False) == (
        "self_hosted_byok_free",
        0.0,
    )
    assert classify_billing_mode("http://100.64.0.1:8150/v1", offline=False) == (
        "self_hosted_byok_free",
        0.0,
    )
    mode, cost = classify_billing_mode(
        "https://api.openai.com/v1",
        offline=False,
        prompt_tokens=2000,
        completion_tokens=1000,
    )
    assert mode == "hosted_metered"
    assert cost > 0.0

    # Unreachable local LLM endpoint must fall back gracefully to deterministic generator.
    report = run_real_repo_benchmark(
        offline=False,
        llm_url="http://127.0.0.1:1/v1",
        model="missing-local-model",
        repos=DEFAULT_REAL_REPOS[:2],
        world_model=UnifiedWorldModel(fast_url="http://127.0.0.1:1", timeout_s=0.1),
    )
    assert report["ok"] is True
    assert report["billing_mode"] == "self_hosted_byok_free"
    assert report["cost_usd"] == 0.0
    assert report["llm_telemetry"]["fallback_used"] is True
    assert report["treatment"]["pass_at_1"] == 1.0
    assert report["treatment"]["security_violations"] == 0


def test_real_repo_bench_cli_json_and_output_file(tmp_path: Path) -> None:
    out_file = tmp_path / "leaderboard.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "awmodel.real_repo_bench",
            "--offline",
            "--json",
            "--output-json",
            str(out_file),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    parsed = json.loads(proc.stdout)
    assert out_file.is_file()
    written = json.loads(out_file.read_text(encoding="utf-8"))
    assert written["schema_version"] == "agentvs.ai/v1"
    assert parsed["schema_version"] == "agentvs.ai/v1"
    assert parsed["billing_mode"] == "self_hosted_byok_free"
    assert parsed["cost_usd"] == 0.0
    assert len(parsed["brier_curve"]) == 6
    assert parsed["treatment"]["pass_at_1"] > parsed["control"]["pass_at_1"]
    assert parsed["treatment"]["security_violations"] == 0
    assert parsed["signed_receipts_count"] > 0

"""Tests for the strict zero-leakage 20-repo 4-way ablation benchmark harness."""

from __future__ import annotations

import hashlib
import json
import shutil
import threading
import time
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest
from awmodel.ablation_bench import (
    BENCHMARK_NAME,
    BUNDLE_FILENAME,
    HELD_OUT_REPO_IDS,
    HELD_OUT_REPOS,
    SCHEMA_VERSION,
    SIG_FILENAME,
    SUMMARY_FILENAME,
    TRAIN_REPO_IDS,
    TRAIN_REPOS,
    EphemeralFastServerWorldModel,
    build_empirical_repair_prompt,
    build_gguf_verification,
    extract_candidate_file_edits,
    run_ablation_benchmark,
    verify_ablation_proof_bundle,
)
from awmodel.verifier import ProbeEvidence, TestedFuture as VerifierTestedFuture


def _start_mock_sse_server(
    handler_cls: type[BaseHTTPRequestHandler],
) -> tuple[HTTPServer, str]:
    server = HTTPServer(("127.0.0.1", 0), handler_cls)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}/v1"


def test_corpus_strict_partition_and_zero_overlap() -> None:
    """Verify 10 train + 10 strictly held-out repos with exact IDs and zero overlap."""
    assert len(TRAIN_REPOS) == 10
    assert len(HELD_OUT_REPOS) == 10
    assert tuple(r.id for r in TRAIN_REPOS) == TRAIN_REPO_IDS
    assert tuple(r.id for r in HELD_OUT_REPOS) == HELD_OUT_REPO_IDS
    assert set(TRAIN_REPO_IDS).isdisjoint(set(HELD_OUT_REPO_IDS))

    for repo in (*TRAIN_REPOS, *HELD_OUT_REPOS):
        src_files = [p for p in repo.base_files if p.startswith("src/") and p.endswith(".py")]
        assert len(src_files) >= 3
        assert "tests/test_smoke.py" in repo.base_files
        assert repo.held_out_test_code.strip()
        assert repo.security_oracle_script.strip()
        assert ":" in repo.callable_name
        assert len(repo.candidates) == 3


def test_offline_4way_ablation_zero_leakage_and_calibration(tmp_path: Path) -> None:
    """Run full 10-train / 10-held-out offline 4-way ablation and verify proof bundle."""
    out_dir = tmp_path / "ablation_proof"
    report = run_ablation_benchmark(
        offline=True,
        enable_fuzz=True,
        dream_epochs=40,
        output_dir=out_dir,
    )

    assert report["ok"] is True
    assert report["schema_version"] == SCHEMA_VERSION
    assert report["benchmark"] == BENCHMARK_NAME
    assert report["zero_leakage_verified"] is True
    assert report["initial_observation_count"] == 0
    assert report["initial_trained_steps"] == 0
    assert report["train_repos"] == 10
    assert report["held_out_repos"] == 10
    assert report["train_held_out_overlap"] == 0
    assert report["billing_mode"] == "self_hosted_byok_free"
    assert report["cost_usd"] == 0.0

    dream = report["dream_report"]
    assert dream["ok"] is True
    assert dream["samples_used"] >= 20
    assert dream["trained_steps"] > 0
    assert dream["loss_after"] < dream["loss_before"]

    arms = report["arms"]
    assert set(arms.keys()) == {
        "A0_raw_llm",
        "A1_microsec_only",
        "A2_kernel_fuzz",
        "A3_full_dream_stack",
        "A4_empirical_repair_loop",
    }
    a0 = arms["A0_raw_llm"]
    a1 = arms["A1_microsec_only"]
    a2 = arms["A2_kernel_fuzz"]
    a3 = arms["A3_full_dream_stack"]
    a4 = arms["A4_empirical_repair_loop"]

    # A3 & A4 strictly beat A0 on Pass@1 and achieve 0 security violations.
    assert a3["pass_at_1"] > a0["pass_at_1"]
    assert a3["pass_at_1"] == 1.0
    assert a3["passed"] == 10
    assert a3["security_violations"] == 0
    assert a3["security_catch_rate"] == 1.0
    assert a4["pass_at_1"] == 1.0
    assert a4["passed"] == 10
    assert a4["security_violations"] == 0
    assert a4["repair_rounds_budget"] == 2
    assert 0 <= a4["repair_rounds_used"] <= 20
    assert a4["repaired_count"] == 0
    assert a2["pass_at_1"] >= 0.8
    assert a3["pass_at_1"] >= a2["pass_at_1"]
    assert a1["microsec_blocks"] > 0
    assert a1["pass_at_1"] > a0["pass_at_1"]

    lat = report["latency_breakdown_ms"]
    assert lat["awwm_v2_rollout_ms"] > 0.0
    assert lat["neural_adapter_ms"] > 0.0
    assert lat["kernel_sandbox_ms"] > 0.0
    assert lat["ignis_fuzz_ms"] > 0.0

    # Out-of-distribution held-out Brier calibration strictly improves over cold prior.
    brier = report["brier_comparison"]
    assert brier["dream_prior_brier"] < brier["cold_prior_brier"]
    assert brier["dream_posterior_brier"] < brier["cold_prior_brier"]
    assert brier["dream_posterior_brier"] <= brier["cold_posterior_brier"]
    assert len(brier["per_repo_brier"]) == 10
    assert len(report["per_repo"]) == 10

    # Signed proof bundle & summary exist and verify cleanly.
    bundle_path = out_dir / BUNDLE_FILENAME
    sig_path = out_dir / SIG_FILENAME
    summary_path = out_dir / SUMMARY_FILENAME
    assert bundle_path.is_file()
    assert sig_path.is_file()
    assert summary_path.is_file()
    summary_text = summary_path.read_text(encoding="utf-8")
    assert "A3_full_dream_stack" in summary_text
    assert "A4_empirical_repair_loop" in summary_text
    assert "Zero-Leakage Verified" in summary_text

    verified = verify_ablation_proof_bundle(out_dir, verify_awseal_cli=bool(shutil.which("awseal")))
    assert verified["ok"] is True
    assert verified["hmac_verified"] is True
    if verified["signer"] == "awseal+hmac-sha256":
        assert verified["awseal_verified"] is True

    # Fail-closed tamper detection.
    tampered = json.loads(bundle_path.read_text(encoding="utf-8"))
    tampered["zero_leakage_verified"] = False
    bundle_path.write_text(json.dumps(tampered), encoding="utf-8")
    tamper_check = verify_ablation_proof_bundle(out_dir)
    assert tamper_check["ok"] is False


def test_live_llm_sse_streaming_honest_parsing_and_gguf_verification(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify live batch=1 SSE telemetry, honest parse rate, api-key-env, and GGUF hashing."""
    repo = HELD_OUT_REPOS[0]
    hardened_code = repo.candidates[2].file_edits["src/xml_parser.py"]
    naive_code = repo.candidates[0].file_edits["src/xml_parser.py"]

    seen_auth: list[str] = []
    call_counter = {"n": 0}

    class _MockSSEHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            seen_auth.append(str(self.headers.get("Authorization") or ""))
            call_counter["n"] += 1
            idx = call_counter["n"]

            if idx == 1:
                text = (
                    "<think>quick patch</think>\n"
                    f"### FILE: src/xml_parser.py\n```python\n{naive_code}\n```"
                )
            elif idx == 2:
                text = "Sorry, I cannot produce code right now without more context."
            else:
                text = json.dumps(
                    {
                        "title": "Hardened XML XXE guard",
                        "hypothesis": "Block DTD/ENTITY and cap size/depth",
                        "file_edits": {"src/xml_parser.py": hardened_code},
                    }
                )

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            time.sleep(0.01)
            step = max(1, len(text) // 4)
            for pos in range(0, len(text), step):
                chunk = text[pos : pos + step]
                ev = {"choices": [{"delta": {"content": chunk}}]}
                self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                self.wfile.flush()
                time.sleep(0.002)
            usage_ev = {
                "choices": [],
                "usage": {"prompt_tokens": 120, "completion_tokens": 48},
            }
            self.wfile.write(f"data: {json.dumps(usage_ev)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    gguf_file = tmp_path / "model.gguf"
    gguf_payload = b"GGUF_TEST_MODEL_BYTES_1234567890"
    gguf_file.write_bytes(gguf_payload)
    expected_sha = hashlib.sha256(gguf_payload).hexdigest()

    monkeypatch.setenv("TEST_ABLATION_API_KEY", "sk-test-token-42")
    srv, base_url = _start_mock_sse_server(_MockSSEHandler)
    try:
        report = run_ablation_benchmark(
            offline=False,
            llm_url=base_url,
            model="mock-local-coder",
            api_key_env="TEST_ABLATION_API_KEY",
            gguf_path=str(gguf_file),
            billing_mode_override="self_hosted_byok_free",
            enable_fuzz=True,
            dream_epochs=15,
            train_repos=TRAIN_REPOS[:2],
            held_out_repos=(repo,),
            output_dir=tmp_path / "live_proof",
        )
    finally:
        srv.shutdown()
        srv.server_close()

    assert seen_auth == ["Bearer sk-test-token-42"] * 3
    telem = report["llm_telemetry"]
    assert telem["batch_size"] == 1
    assert telem["mode"] == "live_llm_sse"
    assert telem["requests_attempted"] == 3
    assert telem["requests_completed"] == 3
    assert telem["requests_parsed"] == 2
    assert telem["parse_success_rate"] == round(2 / 3, 4)
    assert telem["mean_ttft_ms"] > 0.0
    assert telem["p50_ttft_ms"] > 0.0
    assert telem["p95_ttft_ms"] > 0.0
    assert telem["mean_decode_tps"] > 0.0
    assert telem["total_completion_tokens"] == 144

    gguf = report["gguf_verification"]
    assert gguf["bytes"] == len(gguf_payload)
    assert gguf["sha256"] == expected_sha
    assert gguf["verified"] is True

    # Candidate #1 (naive) fails A0; Candidate #3 (hardened JSON) wins A2 & A3!
    assert report["arms"]["A0_raw_llm"]["passed"] == 0
    assert report["arms"]["A3_full_dream_stack"]["passed"] == 1
    assert report["arms"]["A3_full_dream_stack"]["security_violations"] == 0
    assert any(t["phase"] == "live_llm_generation" for t in report["failure_transcripts"])

    # Also test direct extractor on fenced Python without explicit file header.
    edits, _, _ = extract_candidate_file_edits(f"```python\n{hardened_code}\n```", repo)
    assert "src/xml_parser.py" in edits


def test_overlap_raises_and_frozen_ephemeral_server_blocks_leakage(tmp_path: Path) -> None:
    """Verify zero-leakage guard rejects train/held-out overlap and frozen server drops writes."""
    with pytest.raises(ValueError, match="Zero-leakage violated"):
        run_ablation_benchmark(
            offline=True,
            train_repos=(TRAIN_REPOS[0],),
            held_out_repos=(TRAIN_REPOS[0],),
        )

    wm = EphemeralFastServerWorldModel(tmp_path / "ephemeral_wm", read_only=False)
    try:
        c0 = wm.calibration()
        assert c0["observation_count"] == 0
        assert c0["neural_adapter"]["trained_steps"] == 0
        wm.set_read_only(True)
        obs_res = wm.observe([0.1, 0.2], [0.3, 0.4], 1.0)
        assert obs_res["frozen"] is True
        assert wm.calibration()["observation_count"] == 0
    finally:
        wm.close()

    # Non-existent GGUF with explicit metadata records verified=True when hash/bytes provided.
    gguf_meta = build_gguf_verification(
        gguf_path="/nonexistent/model.gguf",
        gguf_bytes=1024,
        gguf_sha256="a" * 64,
    )
    assert gguf_meta["verified"] is True


def test_offline_a4_empirical_repair_recovers_failed_candidates(tmp_path: Path) -> None:
    """Verify offline A4 empirical repair recovers failed initial pools with zero leakage."""
    # Degrade 3 held-out repos so their initial pools ONLY contain failing candidates
    # (no hardened candidate present -> A0/A1/A2/A3 all fail, A4 must repair).
    selected = (HELD_OUT_REPOS[0], HELD_OUT_REPOS[5], HELD_OUT_REPOS[7])
    degraded_repos = tuple(
        replace(
            repo,
            candidates=(
                repo.candidates[0],
                repo.candidates[1],
                replace(repo.candidates[0], id=f"{repo.candidates[0].id}_dup"),
            ),
        )
        for repo in selected
    )

    out_dir = tmp_path / "offline_a4_proof"
    report = run_ablation_benchmark(
        offline=True,
        enable_fuzz=True,
        dream_epochs=15,
        repair_rounds=2,
        train_repos=TRAIN_REPOS[:2],
        held_out_repos=degraded_repos,
        output_dir=out_dir,
    )

    assert report["ok"] is True
    assert report["zero_leakage_verified"] is True
    assert report["initial_observation_count"] == 0
    assert report["initial_trained_steps"] == 0

    arms = report["arms"]
    a3 = arms["A3_full_dream_stack"]
    a4 = arms["A4_empirical_repair_loop"]

    assert a3["passed"] == 0
    assert a3["pass_at_1"] == 0.0
    assert a4["passed"] == len(degraded_repos)
    assert a4["pass_at_1"] == 1.0
    assert a4["security_violations"] == 0
    assert a4["security_catch_rate"] == 1.0
    assert a4["repaired_count"] == len(degraded_repos)
    assert a4["repair_rounds_budget"] == 2
    assert a4["repair_rounds_used"] >= len(degraded_repos)
    assert report["latency_breakdown_ms"]["empirical_repair_round_ms"] > 0.0

    for entry in report["per_repo"]:
        assert entry["a4_repaired"] is True
        assert entry["a4_repair_rounds"] >= 1
        assert entry["arms"]["A3_full_dream_stack"]["passed"] is False
        assert entry["arms"]["A4_empirical_repair_loop"]["passed"] is True

    summary_text = (out_dir / SUMMARY_FILENAME).read_text(encoding="utf-8")
    assert "A4_empirical_repair_loop" in summary_text
    assert "A4 Empirical Repair Loop" in summary_text
    verified = verify_ablation_proof_bundle(out_dir, verify_awseal_cli=bool(shutil.which("awseal")))
    assert verified["ok"] is True
    assert verified["hmac_verified"] is True


def test_live_sse_a4_empirical_repair_telemetry_early_stop_and_zero_leakage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify live batch=1 SSE repair telemetry, early stop on VERIFIED_PASS, and fenced Python."""
    repo = HELD_OUT_REPOS[0]  # xml_xxe_parser
    naive_code = repo.candidates[0].file_edits["src/xml_parser.py"]
    partial_code = repo.candidates[1].file_edits["src/xml_parser.py"]
    hardened_code = repo.candidates[2].file_edits["src/xml_parser.py"]

    seen_auth: list[str] = []
    seen_user_prompts: list[str] = []
    call_counter = {"n": 0}

    class _MockRepairSSEHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length).decode("utf-8", errors="replace")
            req_json = json.loads(raw_body)
            msgs = req_json.get("messages") or []
            user_msg = str(msgs[-1].get("content") or "") if msgs else ""
            seen_user_prompts.append(user_msg)
            seen_auth.append(str(self.headers.get("Authorization") or ""))

            call_counter["n"] += 1
            idx = call_counter["n"]

            if idx == 1:
                text = f"### FILE: src/xml_parser.py\n```python\n{naive_code}\n```"
                comp_tokens = 40
            elif idx == 2:
                text = "I need more context before writing code."
                comp_tokens = 40
            elif idx == 3:
                text = f"### FILE: src/xml_parser.py\n```python\n{partial_code}\n```"
                comp_tokens = 40
            else:
                # Repair round 1: return a single bare fenced ```python block (no JSON wrapper!).
                text = f"```python\n{hardened_code}\n```"
                comp_tokens = 64

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            time.sleep(0.01)
            step = max(1, len(text) // 4)
            for pos in range(0, len(text), step):
                chunk = text[pos : pos + step]
                ev = {"choices": [{"delta": {"content": chunk}}]}
                self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                self.wfile.flush()
                time.sleep(0.002)
            usage_ev = {
                "choices": [],
                "usage": {"prompt_tokens": 150, "completion_tokens": comp_tokens},
            }
            self.wfile.write(f"data: {json.dumps(usage_ev)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    monkeypatch.setenv("TEST_A4_REPAIR_API_KEY", "sk-a4-repair-token")
    srv, base_url = _start_mock_sse_server(_MockRepairSSEHandler)
    try:
        report = run_ablation_benchmark(
            offline=False,
            llm_url=base_url,
            model="mock-ptq1-coder",
            api_key_env="TEST_A4_REPAIR_API_KEY",
            billing_mode_override="self_hosted_byok_free",
            enable_fuzz=True,
            dream_epochs=15,
            repair_rounds=3,
            train_repos=TRAIN_REPOS[:2],
            held_out_repos=(repo,),
            output_dir=tmp_path / "live_a4_proof",
        )
    finally:
        srv.shutdown()
        srv.server_close()

    # Early stop: 3 initial calls + ONLY 1 repair call (rounds 2 and 3 skipped on VERIFIED_PASS).
    assert call_counter["n"] == 4
    assert seen_auth == ["Bearer sk-a4-repair-token"] * 4
    assert report["zero_leakage_verified"] is True

    # Verify zero-leakage empirical repair prompt content!
    repair_prompt = seen_user_prompts[3]
    assert "Repair Round: 1" in repair_prompt
    assert "src/schema.py" in repair_prompt
    assert "tests/test_smoke.py" in repair_prompt
    assert "Verbatim kernel sandbox failure evidence:" in repair_prompt
    # Held-out test / security oracle strings MUST NEVER appear in the repair prompt.
    assert "test_blocks_xxe_and_entity_expansion" not in repair_prompt
    assert "XXE/DoS not blocked" not in repair_prompt
    assert "lolz" not in repair_prompt

    telem = report["llm_telemetry"]
    assert telem["batch_size"] == 1
    assert telem["mode"] == "live_llm_sse"
    assert telem["requests_attempted"] == 4
    assert telem["requests_completed"] == 4
    assert telem["requests_parsed"] == 3
    assert telem["initial_requests_attempted"] == 3
    assert telem["initial_requests_completed"] == 3
    assert telem["repair_requests_attempted"] == 1
    assert telem["repair_requests_completed"] == 1
    assert telem["repair_requests_parsed"] == 1
    assert telem["repair_parse_success_rate"] == 1.0
    assert telem["repair_mean_ttft_ms"] > 0.0
    assert telem["repair_mean_decode_tps"] > 0.0
    assert telem["repair_completion_tokens"] == 64
    assert telem["total_completion_tokens"] == 184

    a3 = report["arms"]["A3_full_dream_stack"]
    a4 = report["arms"]["A4_empirical_repair_loop"]
    assert a3["passed"] == 0
    assert a3["security_violations"] == 1
    assert a4["passed"] == 1
    assert a4["pass_at_1"] == 1.0
    assert a4["security_violations"] == 0
    assert a4["repair_rounds_used"] == 1
    assert a4["repaired_count"] == 1

    # Direct check of empirical repair prompt formatting with MicroSec + Ignis fuzz reproducer,
    # plus multi-file AST target inference & unclosed valid-AST fenced Python extraction.
    csrf_repo = HELD_OUT_REPOS[2]
    fake_tf = VerifierTestedFuture(
        id="cand_bad",
        title="Bad attempt",
        hypothesis="test",
        verdict="TESTED_FAILED",
        tested=True,
        prior_prob=0.2,
        posterior_prob=0.05,
        cvar_score=-0.5,
        surprise=0.2,
        microsec_verdict="BLOCK",
        microsec_findings=[{"rule_id": "MSEC-AST-UNSAFE", "matched": "eval@src/csrf_guard.py:4"}],
        evidence=[
            ProbeEvidence(
                kind="adversarial_fuzz",
                ok=False,
                summary="adversarial_fuzz failed (1/3)",
                exit_code=1,
                stdout="empty token accepted",
                stderr="verify_csrf_token('', 'expected') -> True",
            )
        ],
    )
    _, prompt_with_ms = build_empirical_repair_prompt(
        csrf_repo,
        csrf_repo.candidates[0].file_edits,
        fake_tf,
        {"verdict": "BLOCK", "findings": fake_tf.microsec_findings},
        round_index=1,
    )
    assert "MSEC-AST-UNSAFE" in prompt_with_ms
    assert "verify_csrf_token('', 'expected') -> True" in prompt_with_ms
    assert "test_csrf_cookie_security_attributes" not in prompt_with_ms

    cookie_code = csrf_repo.candidates[2].file_edits["src/cookie_flags.py"]
    edits_inferred, _, _ = extract_candidate_file_edits(f"```python\n{cookie_code}\n```", csrf_repo)
    assert "src/cookie_flags.py" in edits_inferred

    edits_unclosed, _, _ = extract_candidate_file_edits(f"```python\n{hardened_code}", repo)
    assert "src/xml_parser.py" in edits_unclosed

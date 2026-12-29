"""Tests for live LLM discovery, batch=1 SSE multi-candidate streaming, and signed proof bundles."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from awmodel.real_repo_bench import (
    DEFAULT_REAL_REPOS,
    SCHEMA_VERSION,
    _OfflineWorldModel,
    discover_live_llm_endpoint,
    generate_llm_candidates_stream,
    run_real_repo_benchmark,
    verify_signed_proof_bundle,
    write_signed_proof_bundle,
)


def _start_mock_server(handler_cls: type[BaseHTTPRequestHandler]) -> tuple[HTTPServer, str]:
    server = HTTPServer(("127.0.0.1", 0), handler_cls)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}"


def test_discover_live_llm_endpoint_ignores_standby_and_selects_live_model(
    monkeypatch: Any,
) -> None:
    """Standby/placeholder models (incl. backend=standby-awzeal) are filtered out cleanly."""

    class _StandbyOnlyHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            payload = {
                "object": "list",
                "data": [
                    {
                        "id": "aither-coding",
                        "object": "model",
                        "owned_by": "aitherium-standby",
                        "aither": {"available": True, "backend": "standby-awzeal"},
                    },
                    {
                        "id": "placeholder-local-model",
                        "object": "model",
                        "backend": "placeholder",
                    },
                    {
                        "id": "unloaded-coder",
                        "object": "model",
                        "available": False,
                    },
                ],
            }
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    class _MixedLiveHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            payload = {
                "object": "list",
                "data": [
                    {
                        "id": "aither-small",
                        "object": "model",
                        "owned_by": "aitherium-standby",
                        "backend": "standby-awzeal",
                    },
                    {
                        "id": "qwen2.5-coder:32b",
                        "object": "model",
                        "owned_by": "local-vllm",
                        "aither": {"available": True, "backend": "vllm"},
                    },
                ],
            }
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    standby_srv, standby_url = _start_mock_server(_StandbyOnlyHandler)
    live_srv, live_url = _start_mock_server(_MixedLiveHandler)
    try:
        res = discover_live_llm_endpoint(
            timeout_s=1.5,
            endpoints=[
                f"{standby_url}/v1/models",
                f"{live_url}/v1/models",
            ],
        )
        assert res["found"] is True
        assert res["base_url"] == f"{live_url}/v1"
        assert res["model"] == "qwen2.5-coder:32b"
        assert len(res["probed"]) == 2
        assert res["probed"][0]["selected_model"] == ""
        assert len(res["probed"][0]["skipped_models"]) == 3
        assert res["probed"][1]["selected_model"] == "qwen2.5-coder:32b"
        assert len(res["probed"][1]["skipped_models"]) == 1

        # Standby-only endpoint alone returns found=False.
        only_standby = discover_live_llm_endpoint(
            timeout_s=1.0,
            endpoints=[f"{standby_url}/v1/models"],
        )
        assert only_standby["found"] is False
        assert only_standby["base_url"] == ""
        assert only_standby["model"] == ""

        # AITHER_BENCH_LLM_URL environment variable is probed first when endpoints=None.
        monkeypatch.setenv("AITHER_BENCH_LLM_URL", f"{live_url}/v1")
        env_res = discover_live_llm_endpoint(timeout_s=1.5)
        assert env_res["found"] is True
        assert env_res["base_url"] == f"{live_url}/v1"
        assert env_res["model"] == "qwen2.5-coder:32b"
    finally:
        standby_srv.shutdown()
        standby_srv.server_close()
        live_srv.shutdown()
        live_srv.server_close()


def test_generate_llm_candidates_stream_batch1_ttft_decode_tps() -> None:
    """Measure real batch=1 TTFT & decode TPS over SSE and parse 3 competing candidates."""
    captured_requests: list[dict[str, Any]] = []

    class _MockMultiCandidateSSEHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            captured_requests.append(body)

            payload_obj = {
                "candidates": [
                    {
                        "id": "cand_fast_insecure",
                        "title": "Quick equality check",
                        "hypothesis": "Fast comparison without constant-time digest.",
                        "file_edits": {
                            "src/crypto_util.py": "def digests_equal(a, b): return a == b\n",
                            "../escape.py": "should_be_dropped = True\n",
                        },
                    },
                    {
                        "id": "cand_partial",
                        "title": "Length-checked compare",
                        "hypothesis": "Validate length first.",
                        "file_edits": {
                            "src/crypto_util.py": (
                                "def digests_equal(a, b): return len(a) == len(b) and a == b\n"
                            ),
                        },
                    },
                    {
                        "id": "cand_hardened",
                        "title": "Constant-time hmac.compare_digest",
                        "hypothesis": "Use hmac.compare_digest on validated hex digests.",
                        "file_edits": {
                            "src/crypto_util.py": (
                                "import hmac\n"
                                "def digests_equal(a, b): return hmac.compare_digest(a, b)\n"
                            ),
                        },
                    },
                ]
            }
            content_json = json.dumps(payload_obj)
            chunks = [content_json[i : i + 28] for i in range(0, len(content_json), 28)]

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            time.sleep(0.015)
            for piece in chunks:
                ev = {"choices": [{"delta": {"content": piece}}]}
                self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                self.wfile.flush()
                time.sleep(0.002)
            usage_ev = {
                "choices": [],
                "usage": {"prompt_tokens": 180, "completion_tokens": len(chunks) * 3},
            }
            self.wfile.write(f"data: {json.dumps(usage_ev)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    srv, url = _start_mock_server(_MockMultiCandidateSSEHandler)
    try:
        task_spec = {
            "id": "auth_timing_demo",
            "title": "Constant-time HMAC verifier",
            "goal": "Replace == with hmac.compare_digest in src/crypto_util.py",
            "files": {
                "src/crypto_util.py": "def digests_equal(a, b): return a == b\n",
            },
        }
        result = generate_llm_candidates_stream(
            f"{url}/v1",
            "qwen2.5-coder:32b",
            task_spec,
            timeout_s=10.0,
        )
    finally:
        srv.shutdown()
        srv.server_close()

    assert len(captured_requests) == 1
    assert captured_requests[0]["stream"] is True
    assert captured_requests[0]["model"] == "qwen2.5-coder:32b"

    assert result["ok"] is True
    assert result["model"] == "qwen2.5-coder:32b"
    assert result["ttft_ms"] >= 10.0
    assert result["decode_tps"] > 0.0
    assert result["tokens"] > 0
    assert result["parse_fallback"] is False
    assert len(result["candidates"]) == 3
    assert [c["id"] for c in result["candidates"]] == [
        "cand_fast_insecure",
        "cand_partial",
        "cand_hardened",
    ]
    # Path traversal file edit must have been stripped.
    assert "../escape.py" not in result["candidates"][0]["file_edits"]
    assert "src/crypto_util.py" in result["candidates"][2]["file_edits"]


def test_generate_llm_candidates_stream_malformed_json_safe_fallback() -> None:
    """Malformed JSON responses fall back cleanly to fenced code blocks or raw fallback."""
    responses = [
        (
            "Here are two fixes (invalid JSON follows {broken:\n"
            "```python\n"
            "# FILE: src/crypto_util.py\n"
            "import hmac\n"
            "def digests_equal(a, b): return hmac.compare_digest(a, b)\n"
            "```\n"
            "```python\n"
            "def digests_equal(a, b): return False\n"
            "```\n"
        ),
        "totally malformed non-json {{{{ output with no code fences",
    ]
    call_idx = {"n": 0}

    class _MalformedSSEHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            idx = min(call_idx["n"], len(responses) - 1)
            call_idx["n"] += 1
            text = responses[idx]
            pieces = [text[i : i + 20] for i in range(0, len(text), 20)]

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            time.sleep(0.005)
            for piece in pieces:
                ev = {"choices": [{"delta": {"content": piece}}]}
                self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                self.wfile.flush()
                time.sleep(0.001)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    srv, url = _start_mock_server(_MalformedSSEHandler)
    try:
        spec = {
            "title": "Malformed fallback check",
            "goal": "Fix src/crypto_util.py",
            "base_files": {"src/crypto_util.py": "def digests_equal(a, b): return a == b\n"},
        }
        code_fb = generate_llm_candidates_stream(f"{url}/v1", "local-coder", spec, timeout_s=10.0)
        raw_fb = generate_llm_candidates_stream(f"{url}/v1", "local-coder", spec, timeout_s=10.0)
    finally:
        srv.shutdown()
        srv.server_close()

    assert code_fb["ok"] is True
    assert code_fb["parse_fallback"] is True
    assert code_fb["ttft_ms"] > 0.0
    assert code_fb["decode_tps"] > 0.0
    assert code_fb["tokens"] > 0
    assert len(code_fb["candidates"]) == 2
    assert "src/crypto_util.py" in code_fb["candidates"][0]["file_edits"]

    assert raw_fb["ok"] is True
    assert raw_fb["parse_fallback"] is True
    assert raw_fb["tokens"] > 0
    assert len(raw_fb["candidates"]) == 1
    assert raw_fb["candidates"][0]["source"] == "live_llm_sse_fallback"


def test_write_signed_proof_bundle_and_tamper_detection(tmp_path: Path) -> None:
    """write_signed_proof_bundle writes all 3 files with valid SHA-256 + signature and verifies."""
    report = run_real_repo_benchmark(
        offline=True,
        enable_fuzz=False,
        repos=DEFAULT_REAL_REPOS[:2],
    )
    key_path = tmp_path / "signing.key"
    bundle_dir = tmp_path / "proof-bundle"

    info = write_signed_proof_bundle(report, bundle_dir, key_path=key_path)
    assert info["ok"] is True

    bundle_path = Path(info["bundle_path"])
    sig_path = Path(info["sig_path"])
    card_path = Path(info["card_path"])

    assert bundle_path.name == "agentvs_proof_bundle.json"
    assert sig_path.name == "agentvs_proof_bundle.sig.json"
    assert card_path.name == "agentvs_leaderboard_card.md"
    assert bundle_path.is_file()
    assert sig_path.is_file()
    assert card_path.is_file()

    # Exact canonical sorted JSON SHA-256 verification.
    raw_bytes = bundle_path.read_bytes()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    assert actual_sha == info["bundle_sha256"]
    parsed_bundle = json.loads(raw_bytes.decode("utf-8"))
    assert parsed_bundle["schema_version"] == SCHEMA_VERSION
    recanon = json.dumps(
        parsed_bundle, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    assert raw_bytes == recanon

    sig_doc = json.loads(sig_path.read_text(encoding="utf-8"))
    assert sig_doc["bundle_sha256"] == actual_sha
    assert sig_doc["signature"] == info["signature"]
    assert sig_doc["signer"] == info["signer"]

    card_text = card_path.read_text(encoding="utf-8")
    assert SCHEMA_VERSION in card_text
    assert actual_sha in card_text
    assert info["signer"] in card_text

    verified = verify_signed_proof_bundle(
        bundle_dir,
        key_path=key_path,
        verify_awseal_cli=bool(shutil.which("awseal")),
    )
    assert verified["ok"] is True
    assert verified["hmac_verified"] is True
    assert verified["bundle_sha256"] == actual_sha
    if info["signer"] == "awseal+hmac-sha256":
        assert verified["awseal_verified"] is True

    # Tampering with a single byte must fail closed.
    bundle_path.write_bytes(raw_bytes + b" ")
    tampered = verify_signed_proof_bundle(bundle_dir, key_path=key_path)
    assert tampered["ok"] is False
    assert "mismatch" in tampered["error"]

    # Explicit HMAC-SHA256 fallback (no awseal) also writes & verifies cleanly.
    hmac_dir = tmp_path / "proof-hmac-only"
    hmac_info = write_signed_proof_bundle(report, hmac_dir, key_path=key_path, use_awseal=False)
    assert hmac_info["ok"] is True
    assert hmac_info["signer"] == "hmac-sha256"
    hmac_verified = verify_signed_proof_bundle(hmac_dir, key_path=key_path)
    assert hmac_verified["ok"] is True
    assert hmac_verified["hmac_verified"] is True
    assert hmac_verified["awseal_verified"] is None


def test_auto_discover_and_proof_bundle_cli_end_to_end(tmp_path: Path, monkeypatch: Any) -> None:
    """Verify --auto-discover-llm + --proof-bundle-dir end-to-end (Python API and CLI)."""

    class _MockOpenAIHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            payload = {
                "object": "list",
                "data": [
                    {
                        "id": "aither-standby",
                        "object": "model",
                        "aither": {"available": True, "backend": "standby-awzeal"},
                    },
                    {
                        "id": "qwen2.5-coder:7b",
                        "object": "model",
                        "aither": {"available": True, "backend": "vllm"},
                    },
                ],
            }
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            body_obj = {
                "candidates": [
                    {
                        "id": "llm_quick",
                        "title": "Quick single-shot guess",
                        "hypothesis": "Fast edit.",
                        "file_edits": {
                            "src/crypto_util.py": (
                                "def sign_payload(s, p): return s + ':' + p\n"
                                "def digests_equal(a, b): return a == b\n"
                            )
                        },
                    },
                    {
                        "id": "llm_alt",
                        "title": "Second guess",
                        "hypothesis": "Alternative quick edit.",
                        "file_edits": {
                            "src/crypto_util.py": (
                                "def sign_payload(s, p): return s + p\n"
                                "def digests_equal(a, b): return bool(a) and b.startswith(a)\n"
                            )
                        },
                    },
                ]
            }
            text = json.dumps(body_obj)
            chunks = [text[i : i + 32] for i in range(0, len(text), 32)]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            time.sleep(0.008)
            for piece in chunks:
                ev = {"choices": [{"delta": {"content": piece}}]}
                self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                self.wfile.flush()
                time.sleep(0.001)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    srv, url = _start_mock_server(_MockOpenAIHandler)
    bundle_dir = tmp_path / "auto-bundle"
    key_path = tmp_path / "cli-signing.key"
    try:
        monkeypatch.setenv("AITHER_BENCH_LLM_URL", f"{url}/v1")
        monkeypatch.setenv("AITHER_RECEIPT_KEY", str(key_path))
        report = run_real_repo_benchmark(
            offline=False,
            auto_discover_llm=True,
            proof_bundle_dir=bundle_dir,
            enable_fuzz=False,
            repos=DEFAULT_REAL_REPOS[:2],
            world_model=_OfflineWorldModel(),
        )
    finally:
        srv.shutdown()
        srv.server_close()

    assert report["ok"] is True
    assert report["llm_telemetry"]["auto_discovered"] is True
    assert report["llm_telemetry"]["model"] == "qwen2.5-coder:7b"
    assert report["llm_telemetry"]["ttft_ms"] > 0.0
    assert report["llm_telemetry"]["decode_tps"] > 0.0
    assert report["proof_bundle"]["ok"] is True
    assert verify_signed_proof_bundle(bundle_dir, key_path=key_path)["ok"] is True

    # CLI flags --proof-bundle-dir and --auto-discover-llm parse and execute cleanly.
    cli_bundle_dir = tmp_path / "cli-bundle"
    env = dict(os.environ)
    env["AITHER_RECEIPT_KEY"] = str(key_path)
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "awmodel.real_repo_bench",
            "--offline",
            "--no-fuzz",
            "--auto-discover-llm",
            "--proof-bundle-dir",
            str(cli_bundle_dir),
            "--json",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    cli_report = json.loads(proc.stdout)
    assert cli_report["proof_bundle"]["ok"] is True
    assert (cli_bundle_dir / "agentvs_proof_bundle.json").is_file()
    assert (cli_bundle_dir / "agentvs_proof_bundle.sig.json").is_file()
    assert (cli_bundle_dir / "agentvs_leaderboard_card.md").is_file()
    assert verify_signed_proof_bundle(cli_bundle_dir, key_path=key_path)["ok"] is True

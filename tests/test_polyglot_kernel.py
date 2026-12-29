"""Tests for Tier-4 #3: Polyglot Kernel Universes & Polyglot Ignis Security Auditing."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from awmodel.polyglot import (
    default_test_commands,
    detect_project_languages,
    run_polyglot_universe_check,
    verify_sql_migration_in_sandbox,
)
from awmodel.sandbox import probe_kernel_netns_support, probe_overlayfs_support


def test_detect_code_language_by_filename_and_heuristics() -> None:
    detect_code_language = pytest.importorskip("awneuron.polyglot_fuzz").detect_code_language
    assert detect_code_language("x", filename="src/lib.rs") == "rust"
    assert detect_code_language("x", filename="cmd/main.go") == "go"
    assert detect_code_language("x", filename="web/App.tsx") == "typescript"
    assert detect_code_language("x", filename="web/util.mjs") == "javascript"
    assert detect_code_language("x", filename="db/001_init.sql") == "sql"
    assert detect_code_language("x", filename="app/main.py") == "python"

    assert detect_code_language("pub fn add(a: i32, b: i32) -> i32 { a + b }") == "rust"
    assert detect_code_language("package main\nfunc main() { x := 1; _ = x }") == "go"
    assert (
        detect_code_language("export interface User { id: string; active: boolean }")
        == "typescript"
    )
    assert detect_code_language("const sum = (a, b) => a + b;\nconsole.log(sum(1, 2));") == (
        "javascript"
    )
    assert detect_code_language("CREATE TABLE orders (id INTEGER PRIMARY KEY);") == "sql"
    assert detect_code_language("def greet(name: str) -> str:\n    return f'hi {name}'\n") == (
        "python"
    )
    assert detect_code_language("plain prose with no syntax markers") == "unknown"


def test_audit_polyglot_security_catches_rust_go_ts_sql_and_python_hazards() -> None:
    audit_polyglot_security = pytest.importorskip("awneuron.polyglot_fuzz").audit_polyglot_security
    rust_bad = (
        "use std::process::Command;\n"
        "pub fn run(user: &str) {\n"
        "    unsafe { let _p: *const u8 = std::ptr::null(); }\n"
        '    let _ = Command::new("sh").arg("-c").arg(user).status();\n'
        "    let _v: u32 = std::mem::transmute(1.0_f32);\n"
        '    let _q = format!("SELECT * FROM users WHERE name = {}", user);\n'
        "}\n"
    )
    rs_res = audit_polyglot_security(rust_bad, filename="src/lib.rs")
    assert rs_res["ok"] is False
    assert rs_res["language"] == "rust"
    rs_ids = {f["rule_id"] for f in rs_res["findings"]}
    assert {"RS-001", "RS-002", "RS-003", "RS-004"}.issubset(rs_ids)
    for finding in rs_res["findings"]:
        assert {"rule_id", "severity", "line", "snippet", "message"} <= set(finding.keys())
        assert finding["line"] >= 1

    go_bad = (
        "package main\n"
        'import ("crypto/tls"; "fmt"; "html/template"; "os/exec")\n'
        "func danger(u string) {\n"
        '    _ = exec.Command("sh", "-c", u)\n'
        '    _ = fmt.Sprintf("DELETE FROM users WHERE id = %s", u)\n'
        "    _ = template.HTML(u)\n"
        "    _ = &tls.Config{InsecureSkipVerify: true}\n"
        "}\n"
    )
    go_res = audit_polyglot_security(go_bad, filename="main.go")
    assert go_res["ok"] is False
    assert go_res["language"] == "go"
    go_ids = {f["rule_id"] for f in go_res["findings"]}
    assert {"GO-001", "GO-002", "GO-003", "GO-004"}.issubset(go_ids)

    ts_bad = (
        "import * as child_process from 'child_process';\n"
        "export function Widget(props: { html: string; cmd: string }) {\n"
        "  eval(props.cmd);\n"
        "  const fn = new Function('return ' + props.cmd);\n"
        "  child_process.execSync(props.cmd);\n"
        "  document.body.innerHTML = props.html;\n"
        "  return <div dangerouslySetInnerHTML={{ __html: props.html }} />;\n"
        "}\n"
    )
    ts_res = audit_polyglot_security(ts_bad, filename="Widget.tsx")
    assert ts_res["ok"] is False
    assert ts_res["language"] == "typescript"
    ts_ids = {f["rule_id"] for f in ts_res["findings"]}
    assert {"TS-001", "TS-002", "TS-003", "TS-004", "TS-005"}.issubset(ts_ids)

    sql_bad = (
        "DROP TABLE users;\n"
        "TRUNCATE TABLE sessions;\n"
        "DELETE FROM audit_log;\n"
        "SELECT id FROM users UNION SELECT password FROM secrets;\n"
        "GRANT ALL ON DATABASE prod TO public;\n"
    )
    sql_res = audit_polyglot_security(sql_bad, filename="999_bad.sql")
    assert sql_res["ok"] is False
    assert sql_res["language"] == "sql"
    sql_ids = {f["rule_id"] for f in sql_res["findings"]}
    assert {"SQL-001", "SQL-002", "SQL-003", "SQL-004", "SQL-005"}.issubset(sql_ids)

    py_bad = (
        "import os, pickle, subprocess\n"
        "def bad(x: str, raw: bytes):\n"
        "    eval(x)\n"
        "    os.system(x)\n"
        "    pickle.loads(raw)\n"
        "    subprocess.run(x, shell=True)\n"
    )
    py_res = audit_polyglot_security(py_bad, filename="bad.py")
    assert py_res["ok"] is False
    assert py_res["language"] == "python"
    py_ids = {f["rule_id"] for f in py_res["findings"]}
    assert {"PY-001", "PY-003", "PY-004", "PY-005"}.issubset(py_ids)


def test_audit_polyglot_security_passes_clean_snippets_and_ignores_comments() -> None:
    audit_polyglot_security = pytest.importorskip("awneuron.polyglot_fuzz").audit_polyglot_security
    clean_rust = (
        "// Do not use unsafe { } or std::mem::transmute here.\n"
        "pub fn first_token<'a>(input: &'a str) -> Option<&'a str> {\n"
        "    input.split_whitespace().next()\n"
        "}\n"
    )
    assert audit_polyglot_security(clean_rust, filename="lib.rs")["ok"] is True

    clean_go = (
        "package main\n"
        'import "os/exec"\n'
        '// Never call exec.Command("sh", "-c", input)\n'
        "func listFiles(dir string) *exec.Cmd {\n"
        '    return exec.Command("ls", "-la", dir)\n'
        "}\n"
    )
    assert audit_polyglot_security(clean_go, filename="main.go")["ok"] is True

    clean_ts = (
        "// Avoid dangerouslySetInnerHTML and eval()\n"
        "export function formatLabel(name: string): string {\n"
        "  return name.trim().toLowerCase();\n"
        "}\n"
    )
    assert audit_polyglot_security(clean_ts, filename="util.ts")["ok"] is True

    clean_sql = (
        "-- Migration: never DROP TABLE or TRUNCATE TABLE\n"
        "CREATE TABLE accounts (\n"
        "    id INTEGER PRIMARY KEY,\n"
        "    email TEXT NOT NULL UNIQUE\n"
        ");\n"
        "DELETE FROM accounts\n"
        "WHERE id = 42;\n"
    )
    assert audit_polyglot_security(clean_sql, filename="001_accounts.sql")["ok"] is True

    clean_py = "def add(a: int, b: int) -> int:\n    return a + b\n"
    assert audit_polyglot_security(clean_py, filename="calc.py")["ok"] is True


def test_detect_project_languages_and_default_test_commands(tmp_path: Path) -> None:
    repo = tmp_path / "polyglot_repo"
    repo.mkdir()
    (repo / "Cargo.toml").write_text('[package]\nname = "demo"\n', encoding="utf-8")
    (repo / "go.mod").write_text("module example.com/demo\n", encoding="utf-8")
    (repo / "pyproject.toml").write_text('[project]\nname = "demo"\n', encoding="utf-8")
    (repo / "package.json").write_text(
        json.dumps(
            {
                "name": "demo-web",
                "scripts": {"test": "vitest run"},
                "devDependencies": {"typescript": "^5.5.0", "vitest": "^2.0.0"},
            }
        ),
        encoding="utf-8",
    )
    (repo / "migrations").mkdir()
    (repo / "migrations" / "001_init.sql").write_text(
        "CREATE TABLE items (id INTEGER PRIMARY KEY);\n", encoding="utf-8"
    )

    langs = detect_project_languages(str(repo))
    assert set(langs) == {"rust", "go", "typescript", "sql", "python"}

    cmds = default_test_commands(str(repo), langs)
    by_lang = {c["language"]: c for c in cmds}

    assert by_lang["rust"]["command"] == "cargo test --offline"
    assert by_lang["rust"]["available"] is bool(shutil.which("cargo"))

    assert by_lang["go"]["command"] == "go test ./..."
    assert by_lang["go"]["available"] is bool(shutil.which("go"))

    assert "vitest" in by_lang["typescript"]["command"]
    assert by_lang["typescript"]["available"] is bool(shutil.which("node"))

    assert by_lang["sql"]["available"] is True
    assert "sqlite3" in by_lang["sql"]["command"]

    assert by_lang["python"]["command"] == "pytest -q"
    assert by_lang["python"]["available"] is True

    # Verify package.json fallback branches: npm test and node --test.
    npm_dir = tmp_path / "npm_repo"
    npm_dir.mkdir()
    (npm_dir / "package.json").write_text(
        json.dumps({"name": "js-app", "scripts": {"test": "jest"}}),
        encoding="utf-8",
    )
    assert detect_project_languages(str(npm_dir)) == ["javascript"]
    npm_cmds = default_test_commands(str(npm_dir), ["javascript"])
    assert npm_cmds[0]["command"] == "npm test"

    bare_js = tmp_path / "bare_js"
    bare_js.mkdir()
    (bare_js / "index.js").write_text("export const x = 1;\n", encoding="utf-8")
    assert detect_project_languages(str(bare_js)) == ["javascript"]
    bare_cmds = default_test_commands(str(bare_js), ["javascript"])
    assert bare_cmds[0]["command"] == "node --test"


def test_polyglot_universe_sql_valid_broken_and_destructive_migrations(tmp_path: Path) -> None:
    pytest.importorskip("awneuron.polyglot_fuzz")
    workspace = tmp_path / "sql_repo"
    workspace.mkdir()
    (workspace / "migrations").mkdir()
    base_sql = (
        "CREATE TABLE tenants (\n    id INTEGER PRIMARY KEY,\n    slug TEXT NOT NULL UNIQUE\n);\n"
    )
    (workspace / "migrations" / "001_tenants.sql").write_text(base_sql, encoding="utf-8")

    # 1. Valid SQL migration via file_edits succeeds inside kernel-isolated sandbox; host untouched.
    valid_sql = (
        "BEGIN TRANSACTION;\n"
        "CREATE TABLE projects (\n"
        "    id INTEGER PRIMARY KEY,\n"
        "    tenant_id INTEGER NOT NULL REFERENCES tenants(id),\n"
        "    title TEXT NOT NULL\n"
        ");\n"
        "INSERT INTO tenants (id, slug) VALUES (1, 'aither;core');\n"
        "INSERT INTO projects (id, tenant_id, title) VALUES (10, 1, 'Universe');\n"
        "COMMIT;\n"
    )
    ok_res = run_polyglot_universe_check(
        str(workspace),
        file_edits={"migrations/002_projects.sql": valid_sql},
    )
    assert ok_res["ok"] is True
    assert ok_res["languages"] == ["sql"]
    assert ok_res["security_findings"] == []
    assert ok_res["cow_backend"] in ("overlayfs", "reflink", "copytree")
    assert ok_res["isolation_mode"] in ("kernel_netns", "env_scrub")
    if probe_overlayfs_support():
        assert ok_res["cow_backend"] == "overlayfs"
    if probe_kernel_netns_support():
        assert ok_res["isolation_mode"] == "kernel_netns"
    sql_entry = next(r for r in ok_res["sandbox_results"] if r["language"] == "sql")
    assert sql_entry["ok"] is True
    assert sql_entry["rolled_back"] is True
    # Host workspace must remain completely untouched.
    assert not (workspace / "migrations" / "002_projects.sql").exists()
    assert (workspace / "migrations" / "001_tenants.sql").read_text(encoding="utf-8") == base_sql

    # 2. Broken SQL syntax migration is rejected inside sandbox.
    syntax_err_res = run_polyglot_universe_check(
        str(workspace),
        file_edits={"migrations/002_broken.sql": "CREAT TABL nope (id INT;\n"},
    )
    assert syntax_err_res["ok"] is False
    assert syntax_err_res["security_findings"] == []
    bad_sql_entry = next(r for r in syntax_err_res["sandbox_results"] if r["language"] == "sql")
    assert bad_sql_entry["ok"] is False
    assert "syntax error" in bad_sql_entry["error"].lower()
    assert not (workspace / "migrations" / "002_broken.sql").exists()

    # 3. Foreign-key constraint violation is caught by PRAGMA foreign_keys = ON.
    fk_err_res = verify_sql_migration_in_sandbox(
        ["migrations/001_tenants.sql", "migrations/002_fk_fail.sql"],
        str(workspace),
        file_edits={
            "migrations/002_fk_fail.sql": (
                "CREATE TABLE members ("
                "id INTEGER PRIMARY KEY, "
                "tenant_id INTEGER NOT NULL REFERENCES tenants(id)"
                ");\n"
                "INSERT INTO members (id, tenant_id) VALUES (1, 999);\n"
            )
        },
    )
    assert fk_err_res["ok"] is False
    assert "foreign key" in fk_err_res["error"].lower()

    # 4. Destructive DROP TABLE migration is rejected even when syntactically valid in SQLite.
    drop_res = run_polyglot_universe_check(
        str(workspace),
        file_edits={"migrations/003_drop.sql": "DROP TABLE IF EXISTS tenants;\n"},
    )
    assert drop_res["ok"] is False
    finding_ids = {f["rule_id"] for f in drop_res["security_findings"]}
    assert "SQL-001" in finding_ids
    assert not (workspace / "migrations" / "003_drop.sql").exists()

    # 5. Path traversal in sql_files is rejected cleanly.
    trav_res = verify_sql_migration_in_sandbox(["../escape.sql"], str(workspace))
    assert trav_res["ok"] is False
    assert trav_res["sandbox_ok"] is False


def test_polyglot_universe_python_sandbox_and_security_blocking(tmp_path: Path) -> None:
    pytest.importorskip("awneuron.polyglot_fuzz")
    workspace = tmp_path / "py_repo"
    workspace.mkdir()
    orig_mod = "def double(n: int) -> int:\n    return n + 1\n"
    (workspace / "math_util.py").write_text(orig_mod, encoding="utf-8")
    (workspace / "test_math_util.py").write_text(
        "from math_util import double\n\ndef test_double() -> None:\n    assert double(4) == 8\n",
        encoding="utf-8",
    )

    # Clean fix passes pytest inside kernel-isolated sandbox while leaving host untouched.
    pass_res = run_polyglot_universe_check(
        str(workspace),
        file_edits={"math_util.py": "def double(n: int) -> int:\n    return n * 2\n"},
    )
    assert pass_res["ok"] is True
    assert "python" in pass_res["languages"]
    assert pass_res["security_findings"] == []
    assert (workspace / "math_util.py").read_text(encoding="utf-8") == orig_mod

    # Unsafe eval() edit is rejected by Polyglot Ignis without executing native test_cmd.
    unsafe_res = run_polyglot_universe_check(
        str(workspace),
        file_edits={
            "math_util.py": "def double(n: int) -> int:\n    return int(eval(f'{n} * 2'))\n"
        },
    )
    assert unsafe_res["ok"] is False
    assert any(f["rule_id"] == "PY-001" for f in unsafe_res["security_findings"])
    py_entries = [r for r in unsafe_res["sandbox_results"] if r["language"] == "python"]
    assert any(r.get("blocked_by_security") is True for r in py_entries)
    assert (workspace / "math_util.py").read_text(encoding="utf-8") == orig_mod


def test_polyglot_universe_sql_patch_diff_audit(tmp_path: Path) -> None:
    pytest.importorskip("awneuron.polyglot_fuzz")
    workspace = tmp_path / "patch_sql_repo"
    workspace.mkdir()
    mig = workspace / "001_users.sql"
    orig_sql = "CREATE TABLE users (id INTEGER PRIMARY KEY);\n"
    mig.write_text(orig_sql, encoding="utf-8")

    safe_patch = (
        "--- a/001_users.sql\n"
        "+++ b/001_users.sql\n"
        "@@ -1 +1,2 @@\n"
        " CREATE TABLE users (id INTEGER PRIMARY KEY);\n"
        "+INSERT INTO users (id) VALUES (1);\n"
    )
    res_ok = run_polyglot_universe_check(str(workspace), patch_diff=safe_patch)
    assert res_ok["ok"] is True
    assert mig.read_text(encoding="utf-8") == orig_sql

    destructive_patch = (
        "--- a/001_users.sql\n"
        "+++ b/001_users.sql\n"
        "@@ -1 +1,2 @@\n"
        " CREATE TABLE users (id INTEGER PRIMARY KEY);\n"
        "+DROP TABLE users;\n"
    )
    res_bad = run_polyglot_universe_check(str(workspace), patch_diff=destructive_patch)
    assert res_bad["ok"] is False
    assert any(f["rule_id"] == "SQL-001" for f in res_bad["security_findings"])
    assert mig.read_text(encoding="utf-8") == orig_sql

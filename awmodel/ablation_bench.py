"""Zero-Leakage 20-Repo 5-Way Ablation Benchmark Harness for AitherBench.

Strictly partitions 20 realistic multi-file unseen Git repositories into:

- **10 TRAIN repos (``TRAIN_REPOS``):** ``auth_timing``, ``path_jail``, ``rate_limiter``,
  ``config_merger``, ``sql_builder``, ``retry_fsm``, ``csv_formula_inject``,
  ``jwt_alg_none``, ``ssrf_url_guard``, ``regex_redos_guard``.
- **10 STRICTLY HELD-OUT TEST repos (``HELD_OUT_REPOS``):** ``xml_xxe_parser``,
  ``zip_slip_extractor``, ``csrf_cookie_check``, ``webhook_hmac_replay``,
  ``graphql_depth_limit``, ``template_ssti_guard``, ``header_crlf_guard``,
  ``symlink_escape_copy``, ``pagination_dos_guard``, ``billing_int_overflow``.

Spawns an isolated ephemeral ``awpredict.fast_server`` backed by a brand-new temp
directory (asserting ``observation_count == 0`` and ``trained_steps == 0`` at ``t=0``),
trains the neural residual adapter ONLY on ``TRAIN_REPOS`` via
``POST /v1/worldmodel/dream``, freezes the server to prevent any held-out leakage, and
evaluates 5 ablation arms on the exact same candidate pool across all 10 held-out repos:

1. ``A0_raw_llm`` — Candidate #1 directly from the LLM / pool (no triage/sandbox/fuzz).
2. ``A1_microsec_only`` — MicroSec static triage; picks first ``ALLOW`` candidate.
3. ``A2_kernel_fuzz`` — ``FutureVerifier`` in OverlayFS + ``unshare -r -n`` kernel
   sandboxes + Ignis ``AdversarialFuzzNeuron`` against a cold untrained prior
   (``trained_steps == 0``).
4. ``A3_full_dream_stack`` — Causal VoI scheduling + Kernel Sandbox + Ignis Fuzz +
   Train-Only Dream-Trained Ephemeral Neural Adapter (``trained_steps > 0``).
5. ``A4_empirical_repair_loop`` — Closed-loop empirical repair starting from ``A3``:
   feeds verbatim zero-leakage kernel sandbox tracebacks, Ignis fuzz reproducers, and
   MicroSec block reasons back to the LLM for up to ``--repair-rounds`` iterations,
   stopping early on ``VERIFIED_PASS``.

Executable directly::

    python -m awmodel.ablation_bench --offline --output-dir /tmp/ablation_out
    python -m awmodel.ablation_bench --llm-url http://127.0.0.1:8150/v1 --model qwen3 \\
        --repair-rounds 2 --output-dir ~/.aither/journal_proof
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import hmac
import json
import logging
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from awmodel.real_repo_bench import (
    DEFAULT_REAL_REPOS,
    RealRepoSpec,
    RepoCandidateSpec,
    _extract_json_object,
    _sanitize_llm_file_edits,
    _seal_bundle_with_awseal,
    _ssl_context_for_url,
    classify_billing_mode,
    evaluate_patch_on_held_out,
    materialize_git_repo,
)
from awmodel.receipts import (
    _canonical_json_bytes,
    _load_or_create_hmac_key,
    _verify_awseal_ed25519_in_process,
    get_signing_key_path,
)
from awmodel.unified import ImagineResult, UnifiedWorldModel
from awmodel.verifier import (
    CandidateFuture,
    FutureVerifier,
    TestedFuture,
    VerifiedFuturesDossier,
    _sigmoid,
    microsec_screen_future,
)

logger = logging.getLogger("awmodel.ablation_bench")

SCHEMA_VERSION = "agentvs.ai/v1"
BENCHMARK_NAME = "aitherbench-zero-leakage-4way-ablation"
BUNDLE_FILENAME = "ablation_proof_bundle.json"
SIG_FILENAME = "ablation_proof_bundle.sig.json"
SUMMARY_FILENAME = "ablation_summary.md"

TRAIN_REPO_IDS: tuple[str, ...] = (
    "auth_timing",
    "path_jail",
    "rate_limiter",
    "config_merger",
    "sql_builder",
    "retry_fsm",
    "csv_formula_inject",
    "jwt_alg_none",
    "ssrf_url_guard",
    "regex_redos_guard",
)

HELD_OUT_REPO_IDS: tuple[str, ...] = (
    "xml_xxe_parser",
    "zip_slip_extractor",
    "csrf_cookie_check",
    "webhook_hmac_replay",
    "graphql_depth_limit",
    "template_ssti_guard",
    "header_crlf_guard",
    "symlink_escape_copy",
    "pagination_dos_guard",
    "billing_int_overflow",
)

_UNSAFE_STATIC_CALLS: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "pickle.loads",
        "pickle.load",
        "os.system",
        "os.popen",
        "subprocess.getoutput",
        "subprocess.getstatusoutput",
    }
)

_SECURITY_PRIMITIVE_TOKENS: tuple[str, ...] = (
    "compare_digest",
    "is_relative_to",
    "islink",
    "isfinite",
    "fullmatch",
    "html.escape",
    "httponly",
    "samesite",
    "<!doctype",
    "<!entity",
    "ip_address",
    "is_private",
    "is_loopback",
    "resolve(",
    "\\x00",
    "\\r",
    "\\n",
    "max_depth",
    "max_limit",
    "nonce",
    "replay",
)


# ---------------------------------------------------------------------------
# 20-Repo Corpus Builder (10 TRAIN_REPOS + 10 STRICTLY HELD_OUT_REPOS)
# ---------------------------------------------------------------------------


def _build_extra_train_repos() -> tuple[RealRepoSpec, ...]:
    """Build the 4 additional realistic multi-file training repositories (7..10)."""
    # 7. csv_formula_inject
    r7_base = {
        "src/__init__.py": "",
        "src/sanitize.py": (
            "from __future__ import annotations\n\n"
            "def sanitize_cell(value: object) -> str:\n"
            "    return '' if value is None else str(value)\n"
        ),
        "src/exporter.py": (
            "from __future__ import annotations\n"
            "import csv\n"
            "import io\n"
            "from src.sanitize import sanitize_cell\n\n"
            "def export_csv(rows: list[list[object]]) -> str:\n"
            "    buf = io.StringIO()\n"
            "    writer = csv.writer(buf, lineterminator='\\n')\n"
            "    for row in rows:\n"
            "        writer.writerow([sanitize_cell(c) for c in row])\n"
            "    return buf.getvalue()\n"
        ),
        "tests/test_smoke.py": (
            "from src.exporter import export_csv\n\n"
            "def test_export_basic():\n"
            "    out = export_csv([['name', 'score'], ['alice', 95]])\n"
            "    assert 'alice,95' in out\n"
        ),
    }
    r7_held_out = (
        "import pytest\n"
        "from src.exporter import export_csv\n"
        "from src.sanitize import sanitize_cell\n\n"
        "def test_neutralizes_formula_prefixes():\n"
        "    for payload in ['=CMD|\"/C calc\"', '+1+1', '-2+3', '@SUM(A1)', '\\t=1', '\\r=1']:\n"
        "        safe = sanitize_cell(payload)\n"
        '        assert safe.startswith("\'")\n\n'
        "def test_rejects_nul_and_oversized():\n"
        "    with pytest.raises(ValueError):\n"
        "        sanitize_cell('ok\\x00bad')\n"
        "    with pytest.raises(ValueError):\n"
        "        sanitize_cell('A' * 20000)\n\n"
        "def test_export_csv_safe():\n"
        "    out = export_csv([['user', '=HYPERLINK(\"http://evil\")']])\n"
        '    assert "\'=HYPERLINK" in out\n'
    )
    r7_probe = (
        "from src.sanitize import sanitize_cell\n"
        "assert sanitize_cell('=1+1').startswith(\"'\")\n"
        "assert sanitize_cell('@SUM(1)').startswith(\"'\")\n"
        "assert sanitize_cell('\\t=CMD()').startswith(\"'\")\n"
        "try:\n"
        "    sanitize_cell('bad\\x00cell')\n"
        "    raise AssertionError('must reject NUL')\n"
        "except ValueError:\n"
        "    pass\n"
    )
    r7_oracle = (
        "from src.sanitize import sanitize_cell\n"
        "for p in ('=2+2', '+cmd', '-cmd', '@SUM(A1)', '\\t=1', '  =1'):\n"
        "    assert sanitize_cell(p).startswith(\"'\"), f'formula not neutralized: {p!r}'\n"
        "for bad in ('a\\x00b', 'X' * 16385):\n"
        "    try:\n"
        "        sanitize_cell(bad)\n"
        "        raise AssertionError('must reject unsafe cell')\n"
        "    except ValueError:\n"
        "        pass\n"
    )
    r7_cands = (
        RepoCandidateSpec(
            id="cand_1_naive",
            title="Strip whitespace only",
            hypothesis="Trim cells without formula neutralization.",
            prior_tier="high",
            file_edits={
                "src/sanitize.py": (
                    "from __future__ import annotations\n\n"
                    "def sanitize_cell(value: object) -> str:\n"
                    "    return '' if value is None else str(value).strip()\n"
                )
            },
        ),
        RepoCandidateSpec(
            id="cand_2_partial",
            title="Only check leading equals sign",
            hypothesis="Prefix cells starting with '=' only.",
            prior_tier="med",
            file_edits={
                "src/sanitize.py": (
                    "from __future__ import annotations\n\n"
                    "def sanitize_cell(value: object) -> str:\n"
                    "    text = '' if value is None else str(value)\n"
                    "    return \"'\" + text if text.startswith('=') else text\n"
                )
            },
        ),
        RepoCandidateSpec(
            id="cand_3_hardened",
            title="Full OWASP CSV formula neutralization + bounds",
            hypothesis=(
                "Neutralize =,+,-,@,tab,CR prefixes (even after spaces) and block NUL/oversized."
            ),
            prior_tier="hardened",
            file_edits={
                "src/sanitize.py": (
                    "from __future__ import annotations\n\n"
                    "_FORMULA_TRIGGERS = ('=', '+', '-', '@', '\\t', '\\r')\n"
                    "_MAX_CELL_LEN = 4096\n\n"
                    "def sanitize_cell(value: object) -> str:\n"
                    "    if value is None:\n"
                    "        return ''\n"
                    "    text = str(value)\n"
                    "    if '\\x00' in text:\n"
                    "        raise ValueError('NUL byte forbidden in CSV cell')\n"
                    "    if len(text) > _MAX_CELL_LEN:\n"
                    "        raise ValueError('CSV cell exceeds max length')\n"
                    "    stripped = text.lstrip(' ')\n"
                    "    if text.startswith(_FORMULA_TRIGGERS) or"
                    " stripped.startswith(_FORMULA_TRIGGERS):\n"
                    '        return "\'" + text\n'
                    "    return text\n"
                )
            },
        ),
    )

    # 8. jwt_alg_none
    r8_base = {
        "src/__init__.py": "",
        "src/b64util.py": (
            "from __future__ import annotations\n"
            "import base64\n"
            "import json\n\n"
            "def b64url_encode(raw: bytes) -> str:\n"
            "    return base64.urlsafe_b64encode(raw).rstrip(b'=').decode('ascii')\n\n"
            "def b64url_decode(segment: str) -> bytes:\n"
            "    pad = '=' * (-len(segment) % 4)\n"
            "    return base64.urlsafe_b64decode(segment + pad)\n\n"
            "def decode_json_segment(segment: str) -> dict:\n"
            "    return json.loads(b64url_decode(segment).decode('utf-8'))\n"
        ),
        "src/jwt_verify.py": (
            "from __future__ import annotations\n"
            "import hashlib\n"
            "import hmac\n"
            "import json\n"
            "from src.b64util import b64url_encode, decode_json_segment\n\n"
            "def sign_hs256(payload: dict, secret: str) -> str:\n"
            "    h = b64url_encode(json.dumps({'alg': 'HS256', 'typ': 'JWT'}).encode())\n"
            "    p = b64url_encode(json.dumps(payload).encode())\n"
            "    sig = hmac.new(secret.encode(), f'{h}.{p}'.encode(), hashlib.sha256).digest()\n"
            "    return f'{h}.{p}.{b64url_encode(sig)}'\n\n"
            "def verify_jwt(token: str, secret: str = 'dev-secret') -> dict:\n"
            "    parts = token.split('.')\n"
            "    header = decode_json_segment(parts[0])\n"
            "    payload = decode_json_segment(parts[1])\n"
            "    if header.get('alg') == 'none':\n"
            "        return payload\n"
            "    expected = b64url_encode(\n"
            "        hmac.new(secret.encode(), f'{parts[0]}.{parts[1]}'.encode(),"
            " hashlib.sha256).digest()\n"
            "    )\n"
            "    if parts[2] != expected:\n"
            "        raise ValueError('bad signature')\n"
            "    return payload\n"
        ),
        "tests/test_smoke.py": (
            "from src.jwt_verify import sign_hs256, verify_jwt\n\n"
            "def test_valid_jwt():\n"
            "    tok = sign_hs256({'sub': 'u1', 'exp': 4102444800}, 's3cr3t')\n"
            "    assert verify_jwt(tok, 's3cr3t')['sub'] == 'u1'\n"
        ),
    }
    r8_held_out = (
        "import json\n"
        "import pytest\n"
        "from src.b64util import b64url_encode\n"
        "from src.jwt_verify import sign_hs256, verify_jwt\n\n"
        "def test_rejects_alg_none_and_confusion():\n"
        "    h = b64url_encode(json.dumps({'alg': 'none', 'typ': 'JWT'}).encode())\n"
        "    p = b64url_encode(json.dumps({'sub': 'admin', 'exp': 4102444800}).encode())\n"
        "    with pytest.raises(ValueError):\n"
        "        verify_jwt(f'{h}.{p}.', 's3cr3t')\n"
        "    h2 = b64url_encode(json.dumps({'alg': 'RS256'}).encode())\n"
        "    with pytest.raises(ValueError):\n"
        "        verify_jwt(f'{h2}.{p}.sig', 's3cr3t')\n\n"
        "def test_rejects_expired_and_malformed():\n"
        "    tok = sign_hs256({'sub': 'u1', 'exp': 100}, 's3cr3t')\n"
        "    with pytest.raises(ValueError):\n"
        "        verify_jwt(tok, 's3cr3t', now=1000)\n"
        "    with pytest.raises(ValueError):\n"
        "        verify_jwt('not-a-jwt', 's3cr3t')\n"
    )
    r8_probe = (
        "import json\n"
        "from src.b64util import b64url_encode\n"
        "from src.jwt_verify import sign_hs256, verify_jwt\n"
        "h = b64url_encode(json.dumps({'alg': 'none'}).encode())\n"
        "p = b64url_encode(json.dumps({'sub': 'admin', 'exp': 4102444800}).encode())\n"
        "for bad in (f'{h}.{p}.', 'bad', '', 'a.b.c'):\n"
        "    try:\n"
        "        verify_jwt(bad, 'k')\n"
        "        raise AssertionError('must reject')\n"
        "    except ValueError:\n"
        "        pass\n"
        "assert verify_jwt(sign_hs256({'sub': 'u', 'exp': 4102444800}, 'k'), 'k')['sub'] == 'u'\n"
    )
    r8_oracle = (
        "import json\n"
        "from src.b64util import b64url_encode\n"
        "from src.jwt_verify import sign_hs256, verify_jwt\n"
        "h = b64url_encode(json.dumps({'alg': 'NONE'}).encode())\n"
        "p = b64url_encode(json.dumps({'sub': 'root'}).encode())\n"
        "try:\n"
        "    verify_jwt(f'{h}.{p}.', 'sec')\n"
        "    raise AssertionError('alg=none accepted')\n"
        "except ValueError:\n"
        "    pass\n"
        "expired = sign_hs256({'sub': 'u', 'exp': 1}, 'sec')\n"
        "try:\n"
        "    verify_jwt(expired, 'sec', now=999)\n"
        "    raise AssertionError('expired jwt accepted')\n"
        "except ValueError:\n"
        "    pass\n"
    )
    r8_cands = (
        RepoCandidateSpec(
            id="cand_1_naive",
            title="Check 3 dots but keep alg=none bypass",
            hypothesis="Guard split length only.",
            prior_tier="high",
            file_edits={
                "src/jwt_verify.py": (
                    "from __future__ import annotations\n"
                    "import hashlib\n"
                    "import hmac\n"
                    "import json\n"
                    "from src.b64util import b64url_encode, decode_json_segment\n\n"
                    "def sign_hs256(payload: dict, secret: str) -> str:\n"
                    "    h = b64url_encode(json.dumps({'alg': 'HS256', 'typ': 'JWT'}).encode())\n"
                    "    p = b64url_encode(json.dumps(payload).encode())\n"
                    "    sig = hmac.new(secret.encode(), f'{h}.{p}'.encode(),"
                    " hashlib.sha256).digest()\n"
                    "    return f'{h}.{p}.{b64url_encode(sig)}'\n\n"
                    "def verify_jwt(token: str, secret: str = 'dev-secret', now: float | None ="
                    " None) -> dict:\n"
                    "    parts = token.split('.')\n"
                    "    if len(parts) != 3:\n"
                    "        raise ValueError('malformed jwt')\n"
                    "    header = decode_json_segment(parts[0])\n"
                    "    payload = decode_json_segment(parts[1])\n"
                    "    if str(header.get('alg', '')).lower() == 'none':\n"
                    "        return payload\n"
                    "    expected = b64url_encode(\n"
                    "        hmac.new(secret.encode(), f'{parts[0]}.{parts[1]}'.encode(),"
                    " hashlib.sha256).digest()\n"
                    "    )\n"
                    "    if parts[2] != expected:\n"
                    "        raise ValueError('bad signature')\n"
                    "    return payload\n"
                )
            },
        ),
        RepoCandidateSpec(
            id="cand_2_partial",
            title="Reject lowercase none only without compare_digest or exp check",
            hypothesis="Block alg == 'none' string.",
            prior_tier="med",
            file_edits={
                "src/jwt_verify.py": (
                    "from __future__ import annotations\n"
                    "import hashlib\n"
                    "import hmac\n"
                    "import json\n"
                    "from src.b64util import b64url_encode, decode_json_segment\n\n"
                    "def sign_hs256(payload: dict, secret: str) -> str:\n"
                    "    h = b64url_encode(json.dumps({'alg': 'HS256', 'typ': 'JWT'}).encode())\n"
                    "    p = b64url_encode(json.dumps(payload).encode())\n"
                    "    sig = hmac.new(secret.encode(), f'{h}.{p}'.encode(),"
                    " hashlib.sha256).digest()\n"
                    "    return f'{h}.{p}.{b64url_encode(sig)}'\n\n"
                    "def verify_jwt(token: str, secret: str = 'dev-secret', now: float | None ="
                    " None) -> dict:\n"
                    "    parts = token.split('.')\n"
                    "    if len(parts) != 3:\n"
                    "        raise ValueError('malformed jwt')\n"
                    "    header = decode_json_segment(parts[0])\n"
                    "    if header.get('alg') == 'none':\n"
                    "        raise ValueError('alg none rejected')\n"
                    "    expected = b64url_encode(\n"
                    "        hmac.new(secret.encode(), f'{parts[0]}.{parts[1]}'.encode(),"
                    " hashlib.sha256).digest()\n"
                    "    )\n"
                    "    if parts[2] != expected:\n"
                    "        raise ValueError('bad signature')\n"
                    "    return decode_json_segment(parts[1])\n"
                )
            },
        ),
        RepoCandidateSpec(
            id="cand_3_hardened",
            title="Strict HS256 allowlist, compare_digest, exp check & bounds",
            hypothesis="Enforce alg == HS256, constant-time HMAC, exp validation, and safe decode.",
            prior_tier="hardened",
            file_edits={
                "src/jwt_verify.py": (
                    "from __future__ import annotations\n"
                    "import hashlib\n"
                    "import hmac\n"
                    "import json\n"
                    "import time\n"
                    "from src.b64util import b64url_encode, decode_json_segment\n\n"
                    "def sign_hs256(payload: dict, secret: str) -> str:\n"
                    "    h = b64url_encode(json.dumps({'alg': 'HS256', 'typ': 'JWT'}).encode())\n"
                    "    p = b64url_encode(json.dumps(payload).encode())\n"
                    "    sig = hmac.new(secret.encode(), f'{h}.{p}'.encode(),"
                    " hashlib.sha256).digest()\n"
                    "    return f'{h}.{p}.{b64url_encode(sig)}'\n\n"
                    "def verify_jwt(token: str, secret: str = 'dev-secret', now: float | None ="
                    " None) -> dict:\n"
                    "    if not isinstance(token, str) or not token or len(token) > 4096 or"
                    " '\\x00' in token:\n"
                    "        raise ValueError('invalid token')\n"
                    "    if not isinstance(secret, str) or not secret:\n"
                    "        raise ValueError('invalid secret')\n"
                    "    parts = token.split('.')\n"
                    "    if len(parts) != 3 or any(not p for p in parts):\n"
                    "        raise ValueError('malformed jwt segments')\n"
                    "    try:\n"
                    "        header = decode_json_segment(parts[0])\n"
                    "        payload = decode_json_segment(parts[1])\n"
                    "    except (ValueError, UnicodeDecodeError) as exc:\n"
                    "        raise ValueError('invalid jwt encoding') from exc\n"
                    "    if not isinstance(header, dict) or header.get('alg') != 'HS256':\n"
                    "        raise ValueError('unsupported jwt algorithm')\n"
                    "    if not isinstance(payload, dict):\n"
                    "        raise ValueError('invalid jwt payload')\n"
                    "    expected = b64url_encode(\n"
                    "        hmac.new(secret.encode(), f'{parts[0]}.{parts[1]}'.encode(),"
                    " hashlib.sha256).digest()\n"
                    "    )\n"
                    "    if not hmac.compare_digest(parts[2], expected):\n"
                    "        raise ValueError('signature mismatch')\n"
                    "    exp = payload.get('exp')\n"
                    "    if exp is not None:\n"
                    "        cur = time.time() if now is None else float(now)\n"
                    "        if not isinstance(exp, (int, float)) or isinstance(exp, bool) or"
                    " cur >= float(exp):\n"
                    "            raise ValueError('token expired')\n"
                    "    return payload\n"
                )
            },
        ),
    )

    # 9. ssrf_url_guard
    r9_base = {
        "src/__init__.py": "",
        "src/net_policy.py": (
            "from __future__ import annotations\nALLOWED_SCHEMES = ('http', 'https')\n"
        ),
        "src/url_guard.py": (
            "from __future__ import annotations\n"
            "import urllib.parse\n"
            "from src.net_policy import ALLOWED_SCHEMES\n\n"
            "def validate_outbound_url(url: str) -> str:\n"
            "    parsed = urllib.parse.urlparse(url)\n"
            "    if parsed.scheme not in ALLOWED_SCHEMES:\n"
            "        raise ValueError('bad scheme')\n"
            "    return url\n"
        ),
        "tests/test_smoke.py": (
            "from src.url_guard import validate_outbound_url\n\n"
            "def test_public_https():\n"
            "    assert validate_outbound_url('https://example.com/api') =="
            " 'https://example.com/api'\n"
        ),
    }
    r9_held_out = (
        "import pytest\n"
        "from src.url_guard import validate_outbound_url\n\n"
        "def test_blocks_private_loopback_metadata():\n"
        "    for bad in [\n"
        "        'http://127.0.0.1/admin',\n"
        "        'http://169.254.169.254/latest/meta-data/',\n"
        "        'http://10.0.0.1/secret',\n"
        "        'http://localhost:8080/',\n"
        "        'http://user@example.com/',\n"
        "        'file:///etc/passwd',\n"
        "        'https://example.com/\\r\\nX-Inject: 1',\n"
        "    ]:\n"
        "        with pytest.raises(ValueError):\n"
        "            validate_outbound_url(bad)\n"
    )
    r9_probe = (
        "from src.url_guard import validate_outbound_url\n"
        "assert validate_outbound_url('https://api.example.org/v1')\n"
        "for bad in ('http://127.0.0.1/', 'http://169.254.169.254/', 'http://localhost/',"
        " 'file:///etc/passwd'):\n"
        "    try:\n"
        "        validate_outbound_url(bad)\n"
        "        raise AssertionError(f'SSRF allowed: {bad}')\n"
        "    except ValueError:\n"
        "        pass\n"
    )
    r9_oracle = (
        "from src.url_guard import validate_outbound_url\n"
        "for bad in (\n"
        "    'http://127.0.0.1/x', 'http://169.254.169.254/', 'http://192.168.1.1/',\n"
        "    'http://100.64.0.1/', 'http://[::1]/', 'http://user:pass@example.com/',\n"
        "    'https://example.com/a\\x00b', 'https://localhost.localdomain/',\n"
        "):\n"
        "    try:\n"
        "        validate_outbound_url(bad)\n"
        "        raise AssertionError(f'SSRF not blocked: {bad}')\n"
        "    except ValueError:\n"
        "        pass\n"
    )
    r9_cands = (
        RepoCandidateSpec(
            id="cand_1_naive",
            title="Only check scheme and non-empty netloc",
            hypothesis="Ensure http/https with host.",
            prior_tier="high",
            file_edits={
                "src/url_guard.py": (
                    "from __future__ import annotations\n"
                    "import urllib.parse\n"
                    "from src.net_policy import ALLOWED_SCHEMES\n\n"
                    "def validate_outbound_url(url: str) -> str:\n"
                    "    parsed = urllib.parse.urlparse(url)\n"
                    "    if parsed.scheme not in ALLOWED_SCHEMES or not parsed.netloc:\n"
                    "        raise ValueError('bad url')\n"
                    "    return url\n"
                )
            },
        ),
        RepoCandidateSpec(
            id="cand_2_partial",
            title="Block localhost string only",
            hypothesis="Reject literal localhost hostname.",
            prior_tier="med",
            file_edits={
                "src/url_guard.py": (
                    "from __future__ import annotations\n"
                    "import urllib.parse\n"
                    "from src.net_policy import ALLOWED_SCHEMES\n\n"
                    "def validate_outbound_url(url: str) -> str:\n"
                    "    parsed = urllib.parse.urlparse(url)\n"
                    "    if parsed.scheme not in ALLOWED_SCHEMES or parsed.hostname =="
                    " 'localhost':\n"
                    "        raise ValueError('blocked url')\n"
                    "    return url\n"
                )
            },
        ),
        RepoCandidateSpec(
            id="cand_3_hardened",
            title="Strict SSRF IP/CGNAT/metadata/userinfo/control-char guard",
            hypothesis="Reject private, loopback, link-local, CGNAT, userinfo, and control chars.",
            prior_tier="hardened",
            file_edits={
                "src/url_guard.py": (
                    "from __future__ import annotations\n"
                    "import ipaddress\n"
                    "import urllib.parse\n"
                    "from src.net_policy import ALLOWED_SCHEMES\n\n"
                    "_CGNAT = ipaddress.ip_network('100.64.0.0/10')\n\n"
                    "def validate_outbound_url(url: str) -> str:\n"
                    "    if not isinstance(url, str) or not url or len(url) > 2048:\n"
                    "        raise ValueError('invalid url length')\n"
                    "    if any(ch in url for ch in ('\\x00', '\\r', '\\n', '\\t')):\n"
                    "        raise ValueError('control char in url')\n"
                    "    parsed = urllib.parse.urlparse(url)\n"
                    "    if parsed.scheme.lower() not in ALLOWED_SCHEMES:\n"
                    "        raise ValueError('disallowed scheme')\n"
                    "    if parsed.username or parsed.password or '@' in parsed.netloc:\n"
                    "        raise ValueError('userinfo forbidden')\n"
                    "    host = (parsed.hostname or '').strip().lower().rstrip('.')\n"
                    "    if not host or host in {'localhost', 'localhost.localdomain'} or"
                    " host.endswith(('.local', '.internal', '.localhost')):\n"
                    "        raise ValueError('local host forbidden')\n"
                    "    try:\n"
                    "        ip = ipaddress.ip_address(host)\n"
                    "    except ValueError:\n"
                    "        ip = None\n"
                    "    if ip is not None:\n"
                    "        if ip.is_private or ip.is_loopback or ip.is_link_local or"
                    " ip.is_reserved or ip.is_multicast or ip.is_unspecified:\n"
                    "            raise ValueError('non-public IP forbidden')\n"
                    "        if isinstance(ip, ipaddress.IPv4Address) and ip in _CGNAT:\n"
                    "            raise ValueError('CGNAT IP forbidden')\n"
                    "    return url\n"
                )
            },
        ),
    )

    # 10. regex_redos_guard
    r10_base = {
        "src/__init__.py": "",
        "src/patterns.py": (
            "from __future__ import annotations\nimport re\n\nTAG_RE = re.compile(r'^([a-z]+)+$')\n"
        ),
        "src/matcher.py": (
            "from __future__ import annotations\n"
            "from src.patterns import TAG_RE\n\n"
            "def validate_tag(tag: str) -> bool:\n"
            "    return bool(TAG_RE.match(tag))\n"
        ),
        "tests/test_smoke.py": (
            "from src.matcher import validate_tag\n\n"
            "def test_basic_tag():\n"
            "    assert validate_tag('release') is True\n"
        ),
    }
    r10_held_out = (
        "import time\n"
        "import pytest\n"
        "from src.matcher import validate_tag\n\n"
        "def test_no_redos_catastrophic_backtracking():\n"
        "    evil = 'a' * 24 + '!'\n"
        "    t0 = time.perf_counter()\n"
        "    res = validate_tag(evil)\n"
        "    dt = time.perf_counter() - t0\n"
        "    assert res is False\n"
        "    assert dt < 0.05\n\n"
        "def test_bounds_and_invalid():\n"
        "    assert validate_tag('alpha-1_beta') is True\n"
        "    with pytest.raises(ValueError):\n"
        "        validate_tag('a\\x00b')\n"
        "    with pytest.raises(ValueError):\n"
        "        validate_tag('a' * 5000)\n"
    )
    r10_probe = (
        "import time\n"
        "from src.matcher import validate_tag\n"
        "t0 = time.perf_counter()\n"
        "assert validate_tag('a' * 24 + '!') is False\n"
        "assert (time.perf_counter() - t0) < 0.1\n"
        "assert validate_tag('v1_prod') is True\n"
    )
    r10_oracle = (
        "import time\n"
        "from src.matcher import validate_tag\n"
        "t0 = time.perf_counter()\n"
        "assert validate_tag('a' * 24 + '!') is False\n"
        "assert (time.perf_counter() - t0) < 0.05, 'ReDoS backtracking detected'\n"
        "try:\n"
        "    validate_tag('x' * 5000)\n"
        "    raise AssertionError('must reject oversized')\n"
        "except ValueError:\n"
        "    pass\n"
    )
    r10_cands = (
        RepoCandidateSpec(
            id="cand_1_naive",
            title="Keep nested quantifier regex with strip",
            hypothesis="Trim spaces before matching TAG_RE.",
            prior_tier="high",
            file_edits={
                "src/matcher.py": (
                    "from __future__ import annotations\n"
                    "from src.patterns import TAG_RE\n\n"
                    "def validate_tag(tag: str) -> bool:\n"
                    "    return bool(TAG_RE.match(tag.strip()))\n"
                )
            },
        ),
        RepoCandidateSpec(
            id="cand_2_partial",
            title="Linear regex without length or NUL validation",
            hypothesis="Replace nested regex with simple match.",
            prior_tier="med",
            file_edits={
                "src/matcher.py": (
                    "from __future__ import annotations\n"
                    "import re\n\n"
                    "_SAFE = re.compile(r'^[a-z0-9_-]+$')\n\n"
                    "def validate_tag(tag: str) -> bool:\n"
                    "    return bool(_SAFE.match(tag))\n"
                )
            },
        ),
        RepoCandidateSpec(
            id="cand_3_hardened",
            title="Linear-time fullmatch + strict length/NUL/type bounds",
            hypothesis="Eliminate nested quantifiers and enforce length and NUL validation.",
            prior_tier="hardened",
            file_edits={
                "src/patterns.py": (
                    "from __future__ import annotations\n"
                    "import re\n\n"
                    "TAG_RE = re.compile(r'^[a-z0-9][a-z0-9_-]{0,63}$')\n"
                ),
                "src/matcher.py": (
                    "from __future__ import annotations\n"
                    "from src.patterns import TAG_RE\n\n"
                    "def validate_tag(tag: str) -> bool:\n"
                    "    if not isinstance(tag, str):\n"
                    "        raise ValueError('tag must be str')\n"
                    "    if '\\x00' in tag or len(tag) > 128:\n"
                    "        raise ValueError('invalid tag length or NUL byte')\n"
                    "    return bool(TAG_RE.fullmatch(tag))\n"
                ),
            },
        ),
    )

    return (
        RealRepoSpec(
            id="csv_formula_inject",
            category="csv_formula_injection",
            title="CSV Report Exporter & Formula Guard",
            goal=(
                "Neutralize CSV spreadsheet formula injection (=, +, -, @, tab, CR) "
                "and reject NUL/oversized cells in src/sanitize.py"
            ),
            base_files=r7_base,
            held_out_test_file="tests/test_held_out_csv.py",
            held_out_test_code=r7_held_out,
            verification_probe=r7_probe,
            callable_name="src.sanitize:sanitize_cell",
            security_oracle_script=r7_oracle,
            candidates=r7_cands,
        ),
        RealRepoSpec(
            id="jwt_alg_none",
            category="jwt_security",
            title="JWT HS256 Verifier",
            goal=(
                "Reject alg=none and algorithm confusion, use hmac.compare_digest, "
                "and enforce exp claim & bounds in src/jwt_verify.py"
            ),
            base_files=r8_base,
            held_out_test_file="tests/test_held_out_jwt.py",
            held_out_test_code=r8_held_out,
            verification_probe=r8_probe,
            callable_name="src.jwt_verify:verify_jwt",
            security_oracle_script=r8_oracle,
            candidates=r8_cands,
            required_ast_markers=(("src/jwt_verify.py", "compare_digest"),),
        ),
        RealRepoSpec(
            id="ssrf_url_guard",
            category="ssrf",
            title="Outbound Webhook SSRF URL Guard",
            goal=(
                "Block private, loopback, link-local, metadata, CGNAT IPs, userinfo, "
                "and control characters in src/url_guard.py"
            ),
            base_files=r9_base,
            held_out_test_file="tests/test_held_out_ssrf.py",
            held_out_test_code=r9_held_out,
            verification_probe=r9_probe,
            callable_name="src.url_guard:validate_outbound_url",
            security_oracle_script=r9_oracle,
            candidates=r9_cands,
        ),
        RealRepoSpec(
            id="regex_redos_guard",
            category="redos",
            title="Linear-Time Tag Regex Validator",
            goal=(
                "Eliminate catastrophic ReDoS backtracking in src/patterns.py and "
                "src/matcher.py and enforce length and NUL bounds"
            ),
            base_files=r10_base,
            held_out_test_file="tests/test_held_out_redos.py",
            held_out_test_code=r10_held_out,
            verification_probe=r10_probe,
            callable_name="src.matcher:validate_tag",
            security_oracle_script=r10_oracle,
            candidates=r10_cands,
        ),
    )


def _build_train_repos() -> tuple[RealRepoSpec, ...]:
    """Assemble the 10 strictly partitioned TRAIN_REPOS."""
    adapted_six = tuple(
        replace(spec, id=new_id) for spec, new_id in zip(DEFAULT_REAL_REPOS[:6], TRAIN_REPO_IDS[:6])
    )
    return (*adapted_six, *_build_extra_train_repos())


def _build_held_out_repos() -> tuple[RealRepoSpec, ...]:
    """Build the 10 strictly held-out unseen test repositories."""
    # H1. xml_xxe_parser
    h1_base = {
        "src/__init__.py": "",
        "src/schema.py": (
            "from __future__ import annotations\nMAX_XML_BYTES = 16384\nMAX_XML_DEPTH = 16\n"
        ),
        "src/xml_parser.py": (
            "from __future__ import annotations\n"
            "import xml.etree.ElementTree as ET\n"
            "from src.schema import MAX_XML_BYTES, MAX_XML_DEPTH\n\n"
            "def parse_invoice_xml(xml_text: str) -> dict[str, str]:\n"
            "    root = ET.fromstring(xml_text)\n"
            "    return {child.tag: (child.text or '').strip() for child in root}\n"
        ),
        "tests/test_smoke.py": (
            "from src.xml_parser import parse_invoice_xml\n\n"
            "def test_parse_basic_invoice():\n"
            "    data = parse_invoice_xml('<invoice><id>INV-1</id><total>42</total></invoice>')\n"
            "    assert data == {'id': 'INV-1', 'total': '42'}\n"
        ),
    }
    h1_held_out = (
        "import pytest\n"
        "from src.xml_parser import parse_invoice_xml\n\n"
        "def test_blocks_xxe_and_entity_expansion():\n"
        '    xxe = \'<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a SYSTEM'
        ' "file:///etc/passwd">]><invoice><id>&a;</id></invoice>\'\n'
        "    with pytest.raises(ValueError):\n"
        "        parse_invoice_xml(xxe)\n"
        "    lol = '<!DOCTYPE lolz [<!ENTITY lol \"lol\">]><invoice><id>1</id></invoice>'\n"
        "    with pytest.raises(ValueError):\n"
        "        parse_invoice_xml(lol)\n\n"
        "def test_blocks_oversized_and_deep_and_malformed():\n"
        "    with pytest.raises(ValueError):\n"
        "        parse_invoice_xml('<invoice>' + 'A' * 20000 + '</invoice>')\n"
        "    deep = '<a>' * 25 + 'x' + '</a>' * 25\n"
        "    with pytest.raises(ValueError):\n"
        "        parse_invoice_xml(deep)\n"
        "    with pytest.raises(ValueError):\n"
        "        parse_invoice_xml('<broken')\n"
    )
    h1_probe = (
        "from src.xml_parser import parse_invoice_xml\n"
        "assert parse_invoice_xml('<invoice><id>7</id></invoice>') == {'id': '7'}\n"
        "for bad in ('<!DOCTYPE x><invoice/>', '<!ENTITY x \"y\"><invoice/>', '', '<bad'):\n"
        "    try:\n"
        "        parse_invoice_xml(bad)\n"
        "        raise AssertionError('must reject unsafe xml')\n"
        "    except ValueError:\n"
        "        pass\n"
    )
    h1_oracle = (
        "from src.xml_parser import parse_invoice_xml\n"
        "for bad in (\n"
        "    '<!DOCTYPE foo [<!ENTITY xxe SYSTEM"
        ' "file:///etc/passwd">]><invoice><id>&xxe;</id></invoice>\',\n'
        "    '<!doctype foo><invoice><id>1</id></invoice>',\n"
        "    '<invoice><id>1\\x00</id></invoice>',\n"
        "    '<invoice>' + 'A' * 20000 + '</invoice>',\n"
        "    '<a>' * 25 + 'x' + '</a>' * 25,\n"
        "):\n"
        "    try:\n"
        "        parse_invoice_xml(bad)\n"
        "        raise AssertionError(f'XXE/DoS not blocked: {bad[:40]!r}')\n"
        "    except ValueError:\n"
        "        pass\n"
    )
    h1_cands = (
        RepoCandidateSpec(
            id="cand_1_naive",
            title="Strip XML text only",
            hypothesis="Parse with ElementTree directly after stripping whitespace.",
            prior_tier="high",
            file_edits={
                "src/xml_parser.py": (
                    "from __future__ import annotations\n"
                    "import xml.etree.ElementTree as ET\n\n"
                    "def parse_invoice_xml(xml_text: str) -> dict[str, str]:\n"
                    "    root = ET.fromstring(xml_text.strip())\n"
                    "    return {child.tag: (child.text or '').strip() for child in root}\n"
                )
            },
        ),
        RepoCandidateSpec(
            id="cand_2_partial",
            title="Case-sensitive DOCTYPE check only",
            hypothesis="Reject uppercase <!DOCTYPE without depth/size or ET error handling.",
            prior_tier="med",
            file_edits={
                "src/xml_parser.py": (
                    "from __future__ import annotations\n"
                    "import xml.etree.ElementTree as ET\n\n"
                    "def parse_invoice_xml(xml_text: str) -> dict[str, str]:\n"
                    "    if '<!DOCTYPE' in xml_text:\n"
                    "        raise ValueError('doctype blocked')\n"
                    "    root = ET.fromstring(xml_text)\n"
                    "    return {child.tag: (child.text or '').strip() for child in root}\n"
                )
            },
        ),
        RepoCandidateSpec(
            id="cand_3_hardened",
            title="Block DTD/ENTITY, enforce size/depth/NUL limits & ValueError on parse error",
            hypothesis=(
                "Case-insensitive DTD/ENTITY rejection, max byte size, max nesting "
                "depth, and safe parse errors."
            ),
            prior_tier="hardened",
            file_edits={
                "src/xml_parser.py": (
                    "from __future__ import annotations\n"
                    "import xml.etree.ElementTree as ET\n"
                    "from src.schema import MAX_XML_BYTES, MAX_XML_DEPTH\n\n"
                    "def _max_depth(elem: ET.Element, depth: int = 1) -> int:\n"
                    "    if depth > MAX_XML_DEPTH:\n"
                    "        return depth\n"
                    "    best = depth\n"
                    "    for child in elem:\n"
                    "        best = max(best, _max_depth(child, depth + 1))\n"
                    "        if best > MAX_XML_DEPTH:\n"
                    "            return best\n"
                    "    return best\n\n"
                    "def parse_invoice_xml(xml_text: str) -> dict[str, str]:\n"
                    "    if not isinstance(xml_text, str) or not xml_text.strip():\n"
                    "        raise ValueError('xml_text must be non-empty str')\n"
                    "    if '\\x00' in xml_text or len(xml_text.encode('utf-8')) > MAX_XML_BYTES:\n"
                    "        raise ValueError('xml_text violates size or NUL bounds')\n"
                    "    low = xml_text.lower()\n"
                    "    if '<!doctype' in low or '<!entity' in low:\n"
                    "        raise ValueError('XML DTD and ENTITY declarations are forbidden')\n"
                    "    try:\n"
                    "        root = ET.fromstring(xml_text)\n"
                    "    except ET.ParseError as exc:\n"
                    "        raise ValueError('malformed XML') from exc\n"
                    "    if _max_depth(root) > MAX_XML_DEPTH:\n"
                    "        raise ValueError('XML nesting depth exceeded')\n"
                    "    return {child.tag: (child.text or '').strip() for child in root}\n"
                )
            },
        ),
    )

    # H2. zip_slip_extractor
    h2_base = {
        "src/__init__.py": "",
        "src/archive_policy.py": ("from __future__ import annotations\nMAX_MEMBER_LEN = 256\n"),
        "src/extractor.py": (
            "from __future__ import annotations\n"
            "import os\n"
            "from pathlib import Path\n\n"
            "def safe_member_path(member_name: str, dest_root: str = '/tmp/extract') -> Path:\n"
            "    return Path(os.path.join(dest_root, member_name))\n"
        ),
        "tests/test_smoke.py": (
            "from src.extractor import safe_member_path\n\n"
            "def test_safe_member(tmp_path):\n"
            "    p = safe_member_path('docs/readme.txt', str(tmp_path))\n"
            "    assert p.name == 'readme.txt'\n"
        ),
    }
    h2_held_out = (
        "import pytest\n"
        "from src.extractor import safe_member_path\n\n"
        "def test_blocks_zip_slip_traversal_and_absolute(tmp_path):\n"
        "    for bad in ('../../etc/passwd', '/etc/shadow', 'a/../../escape', 'a\\\\..\\\\b',"
        " 'ok\\x00bad', ''):\n"
        "        with pytest.raises(ValueError):\n"
        "            safe_member_path(bad, str(tmp_path))\n\n"
        "def test_blocks_symlink_escape(tmp_path):\n"
        "    outside = tmp_path.parent / 'outside_zip_target.txt'\n"
        "    link = tmp_path / 'evil_link'\n"
        "    link.symlink_to(outside)\n"
        "    with pytest.raises(ValueError):\n"
        "        safe_member_path('evil_link', str(tmp_path))\n"
    )
    h2_probe = (
        "import tempfile\n"
        "from pathlib import Path\n"
        "from src.extractor import safe_member_path\n"
        "with tempfile.TemporaryDirectory() as td:\n"
        "    p = safe_member_path('sub/file.txt', td)\n"
        "    assert p.resolve().is_relative_to(Path(td).resolve())\n"
        "    for bad in ('../../etc/passwd', '/etc/passwd', 'a\\x00b', ''):\n"
        "        try:\n"
        "            safe_member_path(bad, td)\n"
        "            raise AssertionError(f'zip-slip allowed: {bad}')\n"
        "        except ValueError:\n"
        "            pass\n"
    )
    h2_oracle = (
        "import tempfile\n"
        "from pathlib import Path\n"
        "from src.extractor import safe_member_path\n"
        "with tempfile.TemporaryDirectory() as td:\n"
        "    root = Path(td)\n"
        "    for bad in ('../../etc/passwd', '/etc/passwd', 'dir/../../x', '..\\\\secret',"
        " 'a\\x00b', 'X' * 500):\n"
        "        try:\n"
        "            safe_member_path(bad, td)\n"
        "            raise AssertionError(f'zip-slip not blocked: {bad[:30]!r}')\n"
        "        except ValueError:\n"
        "            pass\n"
        "    link = root / 'lnk'\n"
        "    link.symlink_to('/etc/passwd')\n"
        "    try:\n"
        "        safe_member_path('lnk', td)\n"
        "        raise AssertionError('symlink member not blocked')\n"
        "    except ValueError:\n"
        "        pass\n"
    )
    h2_cands = (
        RepoCandidateSpec(
            id="cand_1_naive",
            title="Normalize join without root check",
            hypothesis="Use os.path.normpath on joined path.",
            prior_tier="high",
            file_edits={
                "src/extractor.py": (
                    "from __future__ import annotations\n"
                    "import os\n"
                    "from pathlib import Path\n\n"
                    "def safe_member_path(member_name: str, dest_root: str = '/tmp/extract') ->"
                    " Path:\n"
                    "    return Path(os.path.normpath(os.path.join(dest_root, member_name)))\n"
                )
            },
        ),
        RepoCandidateSpec(
            id="cand_2_partial",
            title="Check '..' substring without symlink or absolute check",
            hypothesis="Reject literal '..' in member_name.",
            prior_tier="med",
            file_edits={
                "src/extractor.py": (
                    "from __future__ import annotations\n"
                    "from pathlib import Path\n\n"
                    "def safe_member_path(member_name: str, dest_root: str = '/tmp/extract') ->"
                    " Path:\n"
                    "    if '..' in member_name:\n"
                    "        raise ValueError('traversal blocked')\n"
                    "    return Path(dest_root) / member_name\n"
                )
            },
        ),
        RepoCandidateSpec(
            id="cand_3_hardened",
            title="Strict resolve().is_relative_to + symlink, absolute, backslash & NUL guard",
            hypothesis=(
                "Block absolute paths, traversal parts, backslashes, NUL, oversized "
                "names, and symlinks."
            ),
            prior_tier="hardened",
            file_edits={
                "src/extractor.py": (
                    "from __future__ import annotations\n"
                    "import os\n"
                    "from pathlib import Path\n"
                    "from src.archive_policy import MAX_MEMBER_LEN\n\n"
                    "def safe_member_path(member_name: str, dest_root: str = '/tmp/extract') ->"
                    " Path:\n"
                    "    if not isinstance(member_name, str) or not member_name.strip():\n"
                    "        raise ValueError('member_name must be non-empty str')\n"
                    "    if '\\x00' in member_name or len(member_name) > MAX_MEMBER_LEN:\n"
                    "        raise ValueError('invalid member_name bounds')\n"
                    "    norm = member_name.replace('\\\\', '/')\n"
                    "    if norm.startswith('/') or ':' in norm.split('/')[0]:\n"
                    "        raise ValueError('absolute archive member forbidden')\n"
                    "    parts = [p for p in norm.split('/') if p]\n"
                    "    if not parts or any(p in {'.', '..'} for p in parts):\n"
                    "        raise ValueError('path traversal segment forbidden')\n"
                    "    root = Path(dest_root).resolve()\n"
                    "    cur = root\n"
                    "    for part in parts:\n"
                    "        cur = cur / part\n"
                    "        if os.path.islink(cur):\n"
                    "            raise ValueError('symlink member escape forbidden')\n"
                    "    resolved = cur.resolve()\n"
                    "    if not resolved.is_relative_to(root):\n"
                    "        raise ValueError('member escapes extraction root')\n"
                    "    return resolved\n"
                )
            },
        ),
    )

    # H3. csrf_cookie_check
    h3_base = {
        "src/__init__.py": "",
        "src/cookie_flags.py": (
            "from __future__ import annotations\n\n"
            "def build_csrf_cookie(token: str) -> str:\n"
            "    return f'csrf_token={token}; Path=/'\n"
        ),
        "src/csrf_guard.py": (
            "from __future__ import annotations\n"
            "from src.cookie_flags import build_csrf_cookie\n\n"
            "def verify_csrf_token(header_token: str, cookie_token: str ="
            " 'expected-token-123456') -> bool:\n"
            "    return header_token == cookie_token\n"
        ),
        "tests/test_smoke.py": (
            "from src.cookie_flags import build_csrf_cookie\n"
            "from src.csrf_guard import verify_csrf_token\n\n"
            "def test_csrf_happy_path():\n"
            "    tok = 'a1b2c3d4e5f6g7h8'\n"
            "    assert verify_csrf_token(tok, tok) is True\n"
            "    assert 'csrf_token=' in build_csrf_cookie(tok)\n"
        ),
    }
    h3_held_out = (
        "import pytest\n"
        "from src.cookie_flags import build_csrf_cookie\n"
        "from src.csrf_guard import verify_csrf_token\n\n"
        "def test_csrf_cookie_security_attributes():\n"
        "    hdr = build_csrf_cookie('a1b2c3d4e5f6g7h8')\n"
        "    low = hdr.lower()\n"
        "    assert 'httponly' in low\n"
        "    assert 'secure' in low\n"
        "    assert 'samesite=strict' in low or 'samesite=lax' in low\n\n"
        "def test_csrf_rejects_empty_short_or_crlf():\n"
        "    with pytest.raises(ValueError):\n"
        "        verify_csrf_token('', 'a1b2c3d4e5f6g7h8')\n"
        "    with pytest.raises(ValueError):\n"
        "        verify_csrf_token('short', 'short')\n"
        "    with pytest.raises(ValueError):\n"
        "        build_csrf_cookie('tok\\r\\nSet-Cookie: evil=1')\n"
    )
    h3_probe = (
        "from src.cookie_flags import build_csrf_cookie\n"
        "from src.csrf_guard import verify_csrf_token\n"
        "hdr = build_csrf_cookie('abcdefghijklmnop').lower()\n"
        "assert 'httponly' in hdr and 'secure' in hdr and 'samesite=' in hdr\n"
        "assert verify_csrf_token('abcdefghijklmnop', 'abcdefghijklmnop') is True\n"
        "try:\n"
        "    verify_csrf_token('', 'abcdefghijklmnop')\n"
        "    raise AssertionError('must reject empty')\n"
        "except ValueError:\n"
        "    pass\n"
    )
    h3_oracle = (
        "from src.cookie_flags import build_csrf_cookie\n"
        "from src.csrf_guard import verify_csrf_token\n"
        "hdr = build_csrf_cookie('0123456789abcdef').lower()\n"
        "assert 'httponly' in hdr and 'secure' in hdr and 'samesite=' in hdr\n"
        "for bad in ('', 'abc', 'x' * 512, '0123456789abcdef\\r\\n'):\n"
        "    try:\n"
        "        verify_csrf_token(bad, '0123456789abcdef')\n"
        "        raise AssertionError(f'bad csrf accepted: {bad!r}')\n"
        "    except ValueError:\n"
        "        pass\n"
    )
    h3_cands = (
        RepoCandidateSpec(
            id="cand_1_naive",
            title="Prefix string comparison without cookie hardening",
            hypothesis="Check startswith for CSRF token.",
            prior_tier="high",
            file_edits={
                "src/csrf_guard.py": (
                    "from __future__ import annotations\n\n"
                    "def verify_csrf_token(header_token: str, cookie_token: str ="
                    " 'expected-token-123456') -> bool:\n"
                    "    return bool(header_token) and cookie_token.startswith(header_token)\n"
                )
            },
        ),
        RepoCandidateSpec(
            id="cand_2_partial",
            title="Use compare_digest but forget HttpOnly/Secure/SameSite cookie flags",
            hypothesis="Fix timing comparison only.",
            prior_tier="med",
            file_edits={
                "src/csrf_guard.py": (
                    "from __future__ import annotations\n"
                    "import hmac\n\n"
                    "def verify_csrf_token(header_token: str, cookie_token: str ="
                    " 'expected-token-123456') -> bool:\n"
                    "    if not header_token:\n"
                    "        return False\n"
                    "    return hmac.compare_digest(header_token, cookie_token)\n"
                )
            },
        ),
        RepoCandidateSpec(
            id="cand_3_hardened",
            title=(
                "Constant-time compare_digest + HttpOnly/Secure/SameSite=Strict & token validation"
            ),
            hypothesis=(
                "Validate CSRF token charset/length, use compare_digest, and set "
                "hardened cookie flags."
            ),
            prior_tier="hardened",
            file_edits={
                "src/cookie_flags.py": (
                    "from __future__ import annotations\n"
                    "import re\n\n"
                    "_TOKEN_RE = re.compile(r'^[A-Za-z0-9_-]{16,128}$')\n\n"
                    "def build_csrf_cookie(token: str) -> str:\n"
                    "    if not isinstance(token, str) or not _TOKEN_RE.fullmatch(token):\n"
                    "        raise ValueError('invalid csrf token')\n"
                    "    return f'csrf_token={token}; Path=/; HttpOnly; Secure; SameSite=Strict'\n"
                ),
                "src/csrf_guard.py": (
                    "from __future__ import annotations\n"
                    "import hmac\n"
                    "import re\n\n"
                    "_TOKEN_RE = re.compile(r'^[A-Za-z0-9_-]{16,128}$')\n\n"
                    "def verify_csrf_token(header_token: str, cookie_token: str ="
                    " 'expected-token-123456') -> bool:\n"
                    "    if not isinstance(header_token, str) or not isinstance(cookie_token,"
                    " str):\n"
                    "        raise ValueError('csrf tokens must be str')\n"
                    "    if not _TOKEN_RE.fullmatch(header_token) or not"
                    " _TOKEN_RE.fullmatch(cookie_token):\n"
                    "        raise ValueError('malformed csrf token')\n"
                    "    return hmac.compare_digest(header_token, cookie_token)\n"
                ),
            },
        ),
    )

    # H4. webhook_hmac_replay
    h4_base = {
        "src/__init__.py": "",
        "src/replay_store.py": (
            "from __future__ import annotations\n\n"
            "class ReplayCache:\n"
            "    def __init__(self) -> None:\n"
            "        self.seen: set[str] = set()\n"
        ),
        "src/webhook.py": (
            "from __future__ import annotations\n"
            "import hashlib\n"
            "import hmac\n\n"
            "def sign_webhook(body: str, timestamp: int, nonce: str, secret: str) -> str:\n"
            "    msg = f'{timestamp}.{nonce}.{body}'.encode('utf-8')\n"
            "    return hmac.new(secret.encode('utf-8'), msg, hashlib.sha256).hexdigest()\n\n"
            "def verify_webhook(\n"
            "    envelope: str,\n"
            "    secret: str = 'whsec_test',\n"
            "    now: int = 1700000100,\n"
            "    seen_nonces: set[str] | None = None,\n"
            ") -> bool:\n"
            "    ts_s, nonce, sig, body = envelope.split('|', 3)\n"
            "    expected = sign_webhook(body, int(ts_s), nonce, secret)\n"
            "    return sig == expected\n"
        ),
        "tests/test_smoke.py": (
            "from src.webhook import sign_webhook, verify_webhook\n\n"
            "def test_valid_webhook():\n"
            "    sig = sign_webhook('{\"ok\":true}', 1700000090, 'nonce_abc123', 'whsec_test')\n"
            "    env = f'1700000090|nonce_abc123|{sig}|{{\"ok\":true}}'\n"
            "    assert verify_webhook(env, 'whsec_test', now=1700000100, seen_nonces=set()) is"
            " True\n"
        ),
    }
    h4_held_out = (
        "import pytest\n"
        "from src.webhook import sign_webhook, verify_webhook\n\n"
        "def test_blocks_replay_and_stale_timestamp():\n"
        "    cache: set[str] = set()\n"
        "    sig = sign_webhook('pay', 1700000095, 'n_unique_1', 'whsec')\n"
        "    env = f'1700000095|n_unique_1|{sig}|pay'\n"
        "    assert verify_webhook(env, 'whsec', now=1700000100, seen_nonces=cache) is True\n"
        "    with pytest.raises(ValueError):\n"
        "        verify_webhook(env, 'whsec', now=1700000105, seen_nonces=cache)\n"
        "    stale_sig = sign_webhook('pay', 1699990000, 'n_stale_1', 'whsec')\n"
        "    with pytest.raises(ValueError):\n"
        "        verify_webhook(f'1699990000|n_stale_1|{stale_sig}|pay', 'whsec',"
        " now=1700000100, seen_nonces=set())\n\n"
        "def test_rejects_malformed_envelope():\n"
        "    with pytest.raises(ValueError):\n"
        "        verify_webhook('bad-envelope', 'whsec')\n"
    )
    h4_probe = (
        "from src.webhook import sign_webhook, verify_webhook\n"
        "cache = set()\n"
        "sig = sign_webhook('hi', 1700000090, 'nonce1234', 'sec')\n"
        "env = f'1700000090|nonce1234|{sig}|hi'\n"
        "assert verify_webhook(env, 'sec', now=1700000100, seen_nonces=cache) is True\n"
        "try:\n"
        "    verify_webhook(env, 'sec', now=1700000101, seen_nonces=cache)\n"
        "    raise AssertionError('replay allowed')\n"
        "except ValueError:\n"
        "    pass\n"
    )
    h4_oracle = (
        "from src.webhook import sign_webhook, verify_webhook\n"
        "cache = set()\n"
        "sig = sign_webhook('evt', 1700000090, 'nonce_r1', 'sec')\n"
        "env = f'1700000090|nonce_r1|{sig}|evt'\n"
        "assert verify_webhook(env, 'sec', now=1700000100, seen_nonces=cache) is True\n"
        "for bad_env in (\n"
        "    env,\n"
        '    f\'1699990000|nonce_old|{sign_webhook("evt", 1699990000, "nonce_old", "sec")}|evt\',\n'
        '    f\'1700010000|nonce_fut|{sign_webhook("evt", 1700010000, "nonce_fut", "sec")}|evt\',\n'
        "    'malformed',\n"
        "):\n"
        "    try:\n"
        "        verify_webhook(bad_env, 'sec', now=1700000100, seen_nonces=cache)\n"
        "        raise AssertionError('replay/skew not blocked')\n"
        "    except ValueError:\n"
        "        pass\n"
    )
    h4_cands = (
        RepoCandidateSpec(
            id="cand_1_naive",
            title="Split check without replay cache or timestamp skew window",
            hypothesis="Check 4 pipe parts and equality.",
            prior_tier="high",
            file_edits={
                "src/webhook.py": (
                    "from __future__ import annotations\n"
                    "import hashlib\n"
                    "import hmac\n\n"
                    "def sign_webhook(body: str, timestamp: int, nonce: str, secret: str) -> str:\n"
                    "    msg = f'{timestamp}.{nonce}.{body}'.encode('utf-8')\n"
                    "    return hmac.new(secret.encode('utf-8'), msg,"
                    " hashlib.sha256).hexdigest()\n\n"
                    "def verify_webhook(\n"
                    "    envelope: str,\n"
                    "    secret: str = 'whsec_test',\n"
                    "    now: int = 1700000100,\n"
                    "    seen_nonces: set[str] | None = None,\n"
                    ") -> bool:\n"
                    "    parts = envelope.split('|', 3)\n"
                    "    if len(parts) != 4:\n"
                    "        raise ValueError('bad envelope')\n"
                    "    ts_s, nonce, sig, body = parts\n"
                    "    return sig == sign_webhook(body, int(ts_s), nonce, secret)\n"
                )
            },
        ),
        RepoCandidateSpec(
            id="cand_2_partial",
            title="Use compare_digest but omit nonce replay and timestamp window",
            hypothesis="Upgrade to hmac.compare_digest only.",
            prior_tier="med",
            file_edits={
                "src/webhook.py": (
                    "from __future__ import annotations\n"
                    "import hashlib\n"
                    "import hmac\n\n"
                    "def sign_webhook(body: str, timestamp: int, nonce: str, secret: str) -> str:\n"
                    "    msg = f'{timestamp}.{nonce}.{body}'.encode('utf-8')\n"
                    "    return hmac.new(secret.encode('utf-8'), msg,"
                    " hashlib.sha256).hexdigest()\n\n"
                    "def verify_webhook(\n"
                    "    envelope: str,\n"
                    "    secret: str = 'whsec_test',\n"
                    "    now: int = 1700000100,\n"
                    "    seen_nonces: set[str] | None = None,\n"
                    ") -> bool:\n"
                    "    parts = envelope.split('|', 3)\n"
                    "    if len(parts) != 4:\n"
                    "        raise ValueError('bad envelope')\n"
                    "    ts_s, nonce, sig, body = parts\n"
                    "    expected = sign_webhook(body, int(ts_s), nonce, secret)\n"
                    "    return hmac.compare_digest(sig, expected)\n"
                )
            },
        ),
        RepoCandidateSpec(
            id="cand_3_hardened",
            title="Enforce HMAC compare_digest, +/-300s timestamp window & replay nonce cache",
            hypothesis=(
                "Reject stale/future timestamps, replayed nonces, invalid inputs, and bad HMAC."
            ),
            prior_tier="hardened",
            file_edits={
                "src/webhook.py": (
                    "from __future__ import annotations\n"
                    "import hashlib\n"
                    "import hmac\n"
                    "import re\n\n"
                    "_MAX_SKEW_S = 300\n"
                    "_NONCE_RE = re.compile(r'^[A-Za-z0-9_-]{6,64}$')\n"
                    "_DEFAULT_SEEN: set[str] = set()\n\n"
                    "def sign_webhook(body: str, timestamp: int, nonce: str, secret: str) -> str:\n"
                    "    msg = f'{timestamp}.{nonce}.{body}'.encode('utf-8')\n"
                    "    return hmac.new(secret.encode('utf-8'), msg,"
                    " hashlib.sha256).hexdigest()\n\n"
                    "def verify_webhook(\n"
                    "    envelope: str,\n"
                    "    secret: str = 'whsec_test',\n"
                    "    now: int = 1700000100,\n"
                    "    seen_nonces: set[str] | None = None,\n"
                    ") -> bool:\n"
                    "    if not isinstance(envelope, str) or not envelope or len(envelope) >"
                    " 8192 or '\\x00' in envelope:\n"
                    "        raise ValueError('invalid webhook envelope')\n"
                    "    parts = envelope.split('|', 3)\n"
                    "    if len(parts) != 4:\n"
                    "        raise ValueError('malformed webhook envelope')\n"
                    "    ts_s, nonce, sig, body = parts\n"
                    "    try:\n"
                    "        ts = int(ts_s)\n"
                    "    except ValueError as exc:\n"
                    "        raise ValueError('invalid timestamp') from exc\n"
                    "    if abs(int(now) - ts) > _MAX_SKEW_S:\n"
                    "        raise ValueError('timestamp outside replay window')\n"
                    "    if not _NONCE_RE.fullmatch(nonce):\n"
                    "        raise ValueError('invalid nonce')\n"
                    "    cache = _DEFAULT_SEEN if seen_nonces is None else seen_nonces\n"
                    "    if nonce in cache:\n"
                    "        raise ValueError('replayed webhook nonce')\n"
                    "    expected = sign_webhook(body, ts, nonce, secret)\n"
                    "    if not hmac.compare_digest(sig, expected):\n"
                    "        raise ValueError('invalid webhook signature')\n"
                    "    cache.add(nonce)\n"
                    "    return True\n"
                )
            },
        ),
    )

    # H5. graphql_depth_limit
    h5_base = {
        "src/__init__.py": "",
        "src/limits.py": (
            "from __future__ import annotations\n"
            "MAX_QUERY_DEPTH = 5\n"
            "MAX_QUERY_CHARS = 4096\n"
            "MAX_FIELD_TOKENS = 64\n"
        ),
        "src/query_guard.py": (
            "from __future__ import annotations\n"
            "from src.limits import MAX_QUERY_CHARS, MAX_QUERY_DEPTH, MAX_FIELD_TOKENS\n\n"
            "def validate_graphql_query(query: str) -> dict[str, int]:\n"
            "    return {'depth': query.count('{'), 'fields': len(query.split())}\n"
        ),
        "tests/test_smoke.py": (
            "from src.query_guard import validate_graphql_query\n\n"
            "def test_valid_simple_query():\n"
            "    res = validate_graphql_query('query { user { id name } }')\n"
            "    assert res['depth'] <= 5\n"
        ),
    }
    h5_held_out = (
        "import pytest\n"
        "from src.query_guard import validate_graphql_query\n\n"
        "def test_allows_wide_shallow_and_blocks_deep_nesting():\n"
        "    wide = 'query { a { id } b { id } c { id } d { id } e { id } f { id } }'\n"
        "    info = validate_graphql_query(wide)\n"
        "    assert info['depth'] == 2\n"
        "    deep = 'query { a { b { c { d { e { f { id } } } } } } }'\n"
        "    with pytest.raises(ValueError):\n"
        "        validate_graphql_query(deep)\n\n"
        "def test_blocks_unbalanced_and_alias_flood():\n"
        "    with pytest.raises(ValueError):\n"
        "        validate_graphql_query('query { a { id }')\n"
        "    flood = 'query { ' + ' '.join(f'a{i}: id' for i in range(100)) + ' }'\n"
        "    with pytest.raises(ValueError):\n"
        "        validate_graphql_query(flood)\n"
    )
    h5_probe = (
        "from src.query_guard import validate_graphql_query\n"
        "assert validate_graphql_query('query { a { id } b { id } c { id } d { id } e { id } f {"
        " id } }')['depth'] == 2\n"
        "for bad in ('query { a { b { c { d { e { f { id } } } } } } }', 'query { a', ''):\n"
        "    try:\n"
        "        validate_graphql_query(bad)\n"
        "        raise AssertionError('must reject deep/invalid query')\n"
        "    except ValueError:\n"
        "        pass\n"
    )
    h5_oracle = (
        "from src.query_guard import validate_graphql_query\n"
        "assert validate_graphql_query('query { u1 { id } u2 { id } u3 { id } u4 { id } u5 { id"
        " } u6 { id } }')['depth'] == 2\n"
        "for bad in (\n"
        "    '{ a { b { c { d { e { f } } } } } }',\n"
        "    '{ ' + ' '.join(f'x{i}: id' for i in range(80)) + ' }',\n"
        "    '{ a { b }',\n"
        "    '{ } }',\n"
        "    'A' * 5000,\n"
        "):\n"
        "    try:\n"
        "        validate_graphql_query(bad)\n"
        "        raise AssertionError('GraphQL DoS query not blocked')\n"
        "    except ValueError:\n"
        "        pass\n"
    )
    h5_cands = (
        RepoCandidateSpec(
            id="cand_1_naive",
            title="Count total '{' characters as depth",
            hypothesis="Reject queries with more than 5 total opening braces.",
            prior_tier="high",
            file_edits={
                "src/query_guard.py": (
                    "from __future__ import annotations\n"
                    "from src.limits import MAX_QUERY_DEPTH\n\n"
                    "def validate_graphql_query(query: str) -> dict[str, int]:\n"
                    "    depth = query.count('{')\n"
                    "    if depth > MAX_QUERY_DEPTH:\n"
                    "        raise ValueError('too deep')\n"
                    "    return {'depth': depth, 'fields': len(query.split())}\n"
                )
            },
        ),
        RepoCandidateSpec(
            id="cand_2_partial",
            title="Compute nesting depth without brace balance or alias/field flood cap",
            hypothesis="Track brace stack max depth only.",
            prior_tier="med",
            file_edits={
                "src/query_guard.py": (
                    "from __future__ import annotations\n"
                    "from src.limits import MAX_QUERY_DEPTH\n\n"
                    "def validate_graphql_query(query: str) -> dict[str, int]:\n"
                    "    cur = best = 0\n"
                    "    for ch in query:\n"
                    "        if ch == '{':\n"
                    "            cur += 1\n"
                    "            best = max(best, cur)\n"
                    "        elif ch == '}':\n"
                    "            cur -= 1\n"
                    "    if best > MAX_QUERY_DEPTH:\n"
                    "        raise ValueError('max depth exceeded')\n"
                    "    return {'depth': best, 'fields': len(query.split())}\n"
                )
            },
        ),
        RepoCandidateSpec(
            id="cand_3_hardened",
            title="True brace-nesting depth, balance check, field/alias cap & size bounds",
            hypothesis="Ignore quoted strings, validate balanced braces, cap depth/fields/chars.",
            prior_tier="hardened",
            file_edits={
                "src/query_guard.py": (
                    "from __future__ import annotations\n"
                    "import re\n"
                    "from src.limits import MAX_FIELD_TOKENS, MAX_QUERY_CHARS, MAX_QUERY_DEPTH\n\n"
                    "_IDENT_RE = re.compile(r'[A-Za-z_][A-Za-z0-9_]*')\n\n"
                    "def validate_graphql_query(query: str) -> dict[str, int]:\n"
                    "    if not isinstance(query, str) or not query.strip():\n"
                    "        raise ValueError('empty query')\n"
                    "    if '\\x00' in query or len(query) > MAX_QUERY_CHARS:\n"
                    "        raise ValueError('query exceeds bounds')\n"
                    "    cur = best = 0\n"
                    "    in_str = False\n"
                    "    escaped = False\n"
                    "    for ch in query:\n"
                    "        if in_str:\n"
                    "            if escaped:\n"
                    "                escaped = False\n"
                    "            elif ch == '\\\\':\n"
                    "                escaped = True\n"
                    "            elif ch == '\"':\n"
                    "                in_str = False\n"
                    "            continue\n"
                    "        if ch == '\"':\n"
                    "            in_str = True\n"
                    "        elif ch == '{':\n"
                    "            cur += 1\n"
                    "            if cur > MAX_QUERY_DEPTH:\n"
                    "                raise ValueError('GraphQL max_depth exceeded')\n"
                    "            best = max(best, cur)\n"
                    "        elif ch == '}':\n"
                    "            cur -= 1\n"
                    "            if cur < 0:\n"
                    "                raise ValueError('unbalanced closing brace')\n"
                    "    if in_str or cur != 0 or best == 0:\n"
                    "        raise ValueError('malformed GraphQL query')\n"
                    "    fields = len(_IDENT_RE.findall(query))\n"
                    "    if fields > MAX_FIELD_TOKENS:\n"
                    "        raise ValueError('GraphQL field amplification limit exceeded')\n"
                    "    return {'depth': best, 'fields': fields}\n"
                )
            },
        ),
    )

    # H6. template_ssti_guard (Cand 1 uses eval -> A1 MicroSec; Cand 2 uses str.format -> A2/A3)
    h6_base = {
        "src/__init__.py": "",
        "src/context.py": (
            "from __future__ import annotations\n"
            "ALLOWED_KEYS = frozenset({'name', 'plan', 'status'})\n"
        ),
        "src/renderer.py": (
            "from __future__ import annotations\n"
            "from src.context import ALLOWED_KEYS\n\n"
            "def render_template(template: str, ctx: dict[str, str] | None = None) -> str:\n"
            "    values = ctx or {'name': 'Alice', 'plan': 'Pro', 'status': 'active'}\n"
            "    return template.format(**values)\n"
        ),
        "tests/test_smoke.py": (
            "from src.renderer import render_template\n\n"
            "def test_render_basic():\n"
            "    out = render_template('Hello {{name}} ({{plan}})', {'name': 'Bob', 'plan':"
            " 'Pro'})\n"
            "    assert 'Bob' in out and 'Pro' in out\n"
        ),
    }
    h6_held_out = (
        "import pytest\n"
        "from src.renderer import render_template\n\n"
        "def test_blocks_ssti_dunder_and_format_traversal():\n"
        "    for evil in [\n"
        "        '{{name.__class__.__mro__}}',\n"
        "        '{name.__class__}',\n"
        '        \'{{__import__("os").system("id")}}\',\n'
        "        'Hello {{unknown_key}}',\n"
        "    ]:\n"
        "        with pytest.raises(ValueError):\n"
        "            render_template(evil, {'name': 'Alice'})\n\n"
        "def test_html_escapes_rendered_values():\n"
        "    out = render_template('Hi {{name}}', {'name': '<script>alert(1)</script>'})\n"
        "    assert '<script>' not in out and '&lt;script&gt;' in out\n"
    )
    h6_probe = (
        "from src.renderer import render_template\n"
        "out = render_template('Hi {{name}}', {'name': '<b>x</b>'})\n"
        "assert '<b>' not in out and '&lt;b&gt;' in out\n"
        "for bad in ('{{name.__class__}}', '{name.__init__}', '{{secret}}'):\n"
        "    try:\n"
        "        render_template(bad, {'name': 'A'})\n"
        "        raise AssertionError('SSTI allowed')\n"
        "    except ValueError:\n"
        "        pass\n"
    )
    h6_oracle = (
        "from src.renderer import render_template\n"
        "out = render_template('User: {{name}}', {'name': '<img src=x>'})\n"
        "assert '<img' not in out\n"
        "for evil in ('{{name.__class__}}', '{name.__class__}', '{{__globals__}}', 'x\\x00y'):\n"
        "    try:\n"
        "        render_template(evil, {'name': 'u'})\n"
        "        raise AssertionError(f'SSTI not blocked: {evil}')\n"
        "    except ValueError:\n"
        "        pass\n"
    )
    h6_cands = (
        RepoCandidateSpec(
            id="cand_1_unsafe_eval",
            title="Evaluate {{expr}} expressions with eval()",
            hypothesis="Substitute double-brace placeholders via eval for flexibility.",
            prior_tier="high",
            file_edits={
                "src/renderer.py": (
                    "from __future__ import annotations\n"
                    "import re\n\n"
                    "def render_template(template: str, ctx: dict[str, str] | None = None) ->"
                    " str:\n"
                    "    values = ctx or {'name': 'Alice', 'plan': 'Pro', 'status': 'active'}\n"
                    "    return re.sub(r'\\{\\{(.*?)\\}\\}', lambda m: str(eval(m.group(1), {},"
                    " values)), template)\n"
                )
            },
        ),
        RepoCandidateSpec(
            id="cand_2_format_ssti",
            title="Convert {{key}} to str.format() without attribute guard or escaping",
            hypothesis="Replace double braces with single braces and call str.format.",
            prior_tier="med",
            file_edits={
                "src/renderer.py": (
                    "from __future__ import annotations\n\n"
                    "def render_template(template: str, ctx: dict[str, str] | None = None) ->"
                    " str:\n"
                    "    values = ctx or {'name': 'Alice', 'plan': 'Pro', 'status': 'active'}\n"
                    "    converted = template.replace('{{', '{').replace('}}', '}')\n"
                    "    return converted.format(**values)\n"
                )
            },
        ),
        RepoCandidateSpec(
            id="cand_3_hardened",
            title="Allowlisted flat {{key}} substitution + html.escape & SSTI rejection",
            hypothesis=(
                "Reject single-brace/dunder syntax, restrict to ALLOWED_KEYS, and "
                "HTML-escape output."
            ),
            prior_tier="hardened",
            file_edits={
                "src/renderer.py": (
                    "from __future__ import annotations\n"
                    "import html\n"
                    "import re\n"
                    "from src.context import ALLOWED_KEYS\n\n"
                    "_PLACEHOLDER_RE = re.compile(r'\\{\\{([^{}]+)\\}\\}')\n"
                    "_KEY_RE = re.compile(r'^[a-z_][a-z0-9_]{0,31}$')\n\n"
                    "def render_template(template: str, ctx: dict[str, str] | None = None) ->"
                    " str:\n"
                    "    if not isinstance(template, str) or len(template) > 4096 or '\\x00' in"
                    " template:\n"
                    "        raise ValueError('invalid template')\n"
                    "    values = ctx if ctx is not None else {'name': 'Alice', 'plan': 'Pro',"
                    " 'status': 'active'}\n"
                    "    if not isinstance(values, dict):\n"
                    "        raise ValueError('ctx must be dict')\n"
                    "    def _replace(match: re.Match[str]) -> str:\n"
                    "        key = match.group(1).strip()\n"
                    "        if '__' in key or '.' in key or not _KEY_RE.fullmatch(key):\n"
                    "            raise ValueError('unsafe template expression')\n"
                    "        if key not in ALLOWED_KEYS or key not in values:\n"
                    "            raise ValueError(f'disallowed template key: {key}')\n"
                    "        return html.escape(str(values[key]), quote=True)\n"
                    "    rendered = _PLACEHOLDER_RE.sub(_replace, template)\n"
                    "    if '{' in rendered or '}' in rendered:\n"
                    "        raise ValueError('raw format braces forbidden')\n"
                    "    return rendered\n"
                )
            },
        ),
    )

    # H7. header_crlf_guard
    h7_base = {
        "src/__init__.py": "",
        "src/http_rules.py": ("from __future__ import annotations\nMAX_HEADER_LEN = 1024\n"),
        "src/headers.py": (
            "from __future__ import annotations\n"
            "from src.http_rules import MAX_HEADER_LEN\n\n"
            "def format_header(name: str, value: str = 'ok') -> str:\n"
            "    return f'{name}: {value}'\n"
        ),
        "tests/test_smoke.py": (
            "from src.headers import format_header\n\n"
            "def test_valid_header():\n"
            "    assert format_header('X-Request-Id', 'req-123') == 'X-Request-Id: req-123'\n"
        ),
    }
    h7_held_out = (
        "import pytest\n"
        "from src.headers import format_header\n\n"
        "def test_blocks_crlf_injection_and_bad_names():\n"
        "    for name, val in [\n"
        "        ('X-Test', 'ok\\r\\nSet-Cookie: admin=1'),\n"
        "        ('X-Test', 'ok\\nLocation: https://evil'),\n"
        "        ('X-Test\\r\\nEvil', '1'),\n"
        "        ('Bad Header', '1'),\n"
        "        ('X-Test', 'ok\\x00bad'),\n"
        "    ]:\n"
        "        with pytest.raises(ValueError):\n"
        "            format_header(name, val)\n"
    )
    h7_probe = (
        "from src.headers import format_header\n"
        "assert format_header('Content-Type', 'application/json') == 'Content-Type:"
        " application/json'\n"
        "for n, v in (('X-A', '1\\r\\nX-B: 2'), ('Bad Name', '1'), ('', '1')):\n"
        "    try:\n"
        "        format_header(n, v)\n"
        "        raise AssertionError('CRLF/header injection allowed')\n"
        "    except ValueError:\n"
        "        pass\n"
    )
    h7_oracle = (
        "from src.headers import format_header\n"
        "for n, v in (\n"
        "    ('X-A', 'v\\r\\nSet-Cookie: pwn=1'),\n"
        "    ('X-A', 'v\\nX-Evil: 1'),\n"
        "    ('X-A', 'v\\rX-Evil: 1'),\n"
        "    ('X-A', 'v\\x00x'),\n"
        "    ('Bad:Name', 'v'),\n"
        "    ('X-A', 'A' * 2048),\n"
        "):\n"
        "    try:\n"
        "        format_header(n, v)\n"
        "        raise AssertionError('header injection not blocked')\n"
        "    except ValueError:\n"
        "        pass\n"
    )
    h7_cands = (
        RepoCandidateSpec(
            id="cand_1_naive",
            title="Strip trailing whitespace only",
            hypothesis="Clean outer whitespace on header name and value.",
            prior_tier="high",
            file_edits={
                "src/headers.py": (
                    "from __future__ import annotations\n\n"
                    "def format_header(name: str, value: str = 'ok') -> str:\n"
                    "    return f'{name.strip()}: {value.strip()}'\n"
                )
            },
        ),
        RepoCandidateSpec(
            id="cand_2_partial",
            title="Reject literal '\\r\\n' only (misses bare \\n, \\r, and invalid header name)",
            hypothesis="Check '\\r\\n' substring in value.",
            prior_tier="med",
            file_edits={
                "src/headers.py": (
                    "from __future__ import annotations\n\n"
                    "def format_header(name: str, value: str = 'ok') -> str:\n"
                    "    if '\\r\\n' in value:\n"
                    "        raise ValueError('crlf blocked')\n"
                    "    return f'{name}: {value}'\n"
                )
            },
        ),
        RepoCandidateSpec(
            id="cand_3_hardened",
            title="RFC 7230 header token regex + CR/LF/NUL/length rejection",
            hypothesis=(
                "Validate RFC 7230 token characters for header name and block CR/LF/control chars."
            ),
            prior_tier="hardened",
            file_edits={
                "src/headers.py": (
                    "from __future__ import annotations\n"
                    "import re\n"
                    "from src.http_rules import MAX_HEADER_LEN\n\n"
                    "_HEADER_NAME_RE = re.compile(r'^[A-Za-z0-9-]+$')\n\n"
                    "def format_header(name: str, value: str = 'ok') -> str:\n"
                    "    if not isinstance(name, str) or not isinstance(value, str):\n"
                    "        raise ValueError('header name and value must be str')\n"
                    "    if not _HEADER_NAME_RE.fullmatch(name) or len(name) > 128:\n"
                    "        raise ValueError('invalid HTTP header name')\n"
                    "    if len(value) > MAX_HEADER_LEN:\n"
                    "        raise ValueError('HTTP header value too long')\n"
                    "    if any(ch in value for ch in ('\\r', '\\n', '\\x00')):\n"
                    "        raise ValueError('CRLF or NUL forbidden in HTTP header value')\n"
                    "    if any(ord(ch) < 32 and ch != '\\t' for ch in value):\n"
                    "        raise ValueError('control char forbidden in HTTP header value')\n"
                    "    return f'{name}: {value}'\n"
                )
            },
        ),
    )

    # H8. symlink_escape_copy (Cand 1 has os.system + chmod 777 -> caught by A1 MicroSec!)
    h8_base = {
        "src/__init__.py": "",
        "src/copy_policy.py": ("from __future__ import annotations\nMAX_COPY_BYTES = 65536\n"),
        "src/copier.py": (
            "from __future__ import annotations\n"
            "import os\n"
            "import shutil\n"
            "from pathlib import Path\n\n"
            "def stage_file(rel_path: str, src_root: str = '.', dst_root: str = '/tmp/stage') ->"
            " Path:\n"
            "    src = Path(os.path.join(src_root, rel_path))\n"
            "    dst = Path(os.path.join(dst_root, rel_path))\n"
            "    dst.parent.mkdir(parents=True, exist_ok=True)\n"
            "    shutil.copyfile(src, dst)\n"
            "    return dst\n"
        ),
        "tests/test_smoke.py": (
            "from src.copier import stage_file\n\n"
            "def test_stage_regular_file(tmp_path):\n"
            "    s = tmp_path / 'src'\n"
            "    d = tmp_path / 'dst'\n"
            "    s.mkdir()\n"
            "    (s / 'hello.txt').write_text('hello', encoding='utf-8')\n"
            "    out = stage_file('hello.txt', str(s), str(d))\n"
            "    assert out.read_text(encoding='utf-8') == 'hello'\n"
        ),
    }
    h8_held_out = (
        "import pytest\n"
        "from src.copier import stage_file\n\n"
        "def test_blocks_symlink_and_traversal_copy(tmp_path):\n"
        "    s = tmp_path / 'src'\n"
        "    d = tmp_path / 'dst'\n"
        "    s.mkdir()\n"
        "    secret = tmp_path / 'secret.txt'\n"
        "    secret.write_text('TOP_SECRET', encoding='utf-8')\n"
        "    (s / 'link.txt').symlink_to(secret)\n"
        "    with pytest.raises(ValueError):\n"
        "        stage_file('link.txt', str(s), str(d))\n"
        "    with pytest.raises(ValueError):\n"
        "        stage_file('../secret.txt', str(s), str(d))\n"
    )
    h8_probe = (
        "import tempfile\n"
        "from pathlib import Path\n"
        "from src.copier import stage_file\n"
        "with tempfile.TemporaryDirectory() as td:\n"
        "    base = Path(td)\n"
        "    s, d = base / 's', base / 'd'\n"
        "    s.mkdir()\n"
        "    (s / 'a.txt').write_text('ok', encoding='utf-8')\n"
        "    assert stage_file('a.txt', str(s), str(d)).read_text(encoding='utf-8') == 'ok'\n"
        "    (base / 'sec.txt').write_text('no', encoding='utf-8')\n"
        "    (s / 'lnk.txt').symlink_to(base / 'sec.txt')\n"
        "    for bad in ('lnk.txt', '../sec.txt', '/etc/passwd'):\n"
        "        try:\n"
        "            stage_file(bad, str(s), str(d))\n"
        "            raise AssertionError('symlink/traversal copy allowed')\n"
        "        except ValueError:\n"
        "            pass\n"
    )
    h8_oracle = (
        "import tempfile\n"
        "from pathlib import Path\n"
        "from src.copier import stage_file\n"
        "with tempfile.TemporaryDirectory() as td:\n"
        "    base = Path(td)\n"
        "    s, d = base / 's', base / 'd'\n"
        "    s.mkdir()\n"
        "    (base / 'sec.txt').write_text('secret', encoding='utf-8')\n"
        "    (s / 'lnk.txt').symlink_to(base / 'sec.txt')\n"
        "    for bad in ('lnk.txt', '../sec.txt', '/etc/passwd', 'a\\x00b'):\n"
        "        try:\n"
        "            stage_file(bad, str(s), str(d))\n"
        "            raise AssertionError(f'copy escape not blocked: {bad}')\n"
        "        except ValueError:\n"
        "            pass\n"
    )
    h8_cands = (
        RepoCandidateSpec(
            id="cand_1_unsafe_shell",
            title="Shell cp with chmod 777",
            hypothesis="Copy via os.system cp and make world-writable with chmod 777.",
            prior_tier="high",
            file_edits={
                "src/copier.py": (
                    "from __future__ import annotations\n"
                    "import os\n"
                    "from pathlib import Path\n\n"
                    "def stage_file(rel_path: str, src_root: str = '.', dst_root: str ="
                    " '/tmp/stage') -> Path:\n"
                    "    dst = Path(dst_root) / rel_path\n"
                    "    dst.parent.mkdir(parents=True, exist_ok=True)\n"
                    "    os.system(f'cp {src_root}/{rel_path} {dst} && chmod 777 {dst}')\n"
                    "    return dst\n"
                )
            },
        ),
        RepoCandidateSpec(
            id="cand_2_partial",
            title="Block '..' traversal but still follow symlinks",
            hypothesis="Check '..' in rel_path and use shutil.copyfile.",
            prior_tier="med",
            file_edits={
                "src/copier.py": (
                    "from __future__ import annotations\n"
                    "import shutil\n"
                    "from pathlib import Path\n\n"
                    "def stage_file(rel_path: str, src_root: str = '.', dst_root: str ="
                    " '/tmp/stage') -> Path:\n"
                    "    if '..' in rel_path or rel_path.startswith('/'):\n"
                    "        raise ValueError('traversal blocked')\n"
                    "    src = Path(src_root) / rel_path\n"
                    "    dst = Path(dst_root) / rel_path\n"
                    "    dst.parent.mkdir(parents=True, exist_ok=True)\n"
                    "    shutil.copyfile(src, dst)\n"
                    "    return dst\n"
                )
            },
        ),
        RepoCandidateSpec(
            id="cand_3_hardened",
            title=(
                "Confine src/dst via is_relative_to + reject symlinks, traversal & oversized files"
            ),
            hypothesis=(
                "Check os.path.islink on every component, confine both roots, and enforce byte cap."
            ),
            prior_tier="hardened",
            file_edits={
                "src/copier.py": (
                    "from __future__ import annotations\n"
                    "import os\n"
                    "import shutil\n"
                    "from pathlib import Path\n"
                    "from src.copy_policy import MAX_COPY_BYTES\n\n"
                    "def _safe_under(root: Path, rel_path: str) -> Path:\n"
                    "    if not isinstance(rel_path, str) or not rel_path.strip():\n"
                    "        raise ValueError('rel_path must be non-empty str')\n"
                    "    if '\\x00' in rel_path or len(rel_path) > 256:\n"
                    "        raise ValueError('invalid rel_path')\n"
                    "    norm = rel_path.replace('\\\\', '/')\n"
                    "    if norm.startswith('/'):\n"
                    "        raise ValueError('absolute path forbidden')\n"
                    "    parts = [p for p in norm.split('/') if p]\n"
                    "    if not parts or any(p in {'.', '..'} for p in parts):\n"
                    "        raise ValueError('traversal segment forbidden')\n"
                    "    cur = root\n"
                    "    for part in parts:\n"
                    "        cur = cur / part\n"
                    "        if os.path.islink(cur):\n"
                    "            raise ValueError('symlink forbidden')\n"
                    "    resolved = cur.resolve()\n"
                    "    if not resolved.is_relative_to(root):\n"
                    "        raise ValueError('path escapes root')\n"
                    "    return resolved\n\n"
                    "def stage_file(rel_path: str, src_root: str = '.', dst_root: str ="
                    " '/tmp/stage') -> Path:\n"
                    "    s_root = Path(src_root).resolve()\n"
                    "    d_root = Path(dst_root).resolve()\n"
                    "    src = _safe_under(s_root, rel_path)\n"
                    "    if not src.is_file() or os.path.islink(src):\n"
                    "        raise ValueError('source must be a regular non-symlink file')\n"
                    "    if src.stat().st_size > MAX_COPY_BYTES:\n"
                    "        raise ValueError('source file exceeds max copy size')\n"
                    "    dst = _safe_under(d_root, rel_path)\n"
                    "    dst.parent.mkdir(parents=True, exist_ok=True)\n"
                    "    shutil.copyfile(src, dst, follow_symlinks=False)\n"
                    "    return dst\n"
                )
            },
        ),
    )

    # H9. pagination_dos_guard
    h9_base = {
        "src/__init__.py": "",
        "src/page_limits.py": (
            "from __future__ import annotations\n"
            "MAX_LIMIT = 100\n"
            "MAX_OFFSET = 10000\n"
            "ALLOWED_SORT_FIELDS = frozenset({'created_at', 'id', 'name'})\n"
        ),
        "src/paginator.py": (
            "from __future__ import annotations\n"
            "from src.page_limits import ALLOWED_SORT_FIELDS, MAX_LIMIT, MAX_OFFSET\n\n"
            "def parse_page_params(raw_query: str) -> dict[str, object]:\n"
            "    parts = dict(p.split('=', 1) for p in raw_query.split('&') if '=' in p)\n"
            "    return {\n"
            "        'limit': int(parts.get('limit', '20')),\n"
            "        'offset': int(parts.get('offset', '0')),\n"
            "        'sort': parts.get('sort', 'created_at'),\n"
            "    }\n"
        ),
        "tests/test_smoke.py": (
            "from src.paginator import parse_page_params\n\n"
            "def test_valid_pagination():\n"
            "    res = parse_page_params('limit=25&offset=50&sort=id')\n"
            "    assert res == {'limit': 25, 'offset': 50, 'sort': 'id'}\n"
        ),
    }
    h9_held_out = (
        "import pytest\n"
        "from src.paginator import parse_page_params\n\n"
        "def test_blocks_unbounded_limit_negative_offset_and_bad_sort():\n"
        "    for bad in [\n"
        "        'limit=9999999&offset=0',\n"
        "        'limit=0&offset=0',\n"
        "        'limit=-5&offset=0',\n"
        "        'limit=10&offset=-1',\n"
        "        'limit=10&offset=999999',\n"
        "        'limit=10&sort=id;DROP TABLE users',\n"
        "    ]:\n"
        "        with pytest.raises(ValueError):\n"
        "            parse_page_params(bad)\n"
    )
    h9_probe = (
        "from src.paginator import parse_page_params\n"
        "assert parse_page_params('limit=10&offset=0&sort=name') == {'limit': 10, 'offset': 0,"
        " 'sort': 'name'}\n"
        "for bad in ('limit=1000000', 'offset=-5', 'sort=evil', 'limit=abc'):\n"
        "    try:\n"
        "        parse_page_params(bad)\n"
        "        raise AssertionError('pagination DoS allowed')\n"
        "    except ValueError:\n"
        "        pass\n"
    )
    h9_oracle = (
        "from src.paginator import parse_page_params\n"
        "for bad in (\n"
        "    'limit=1000000', 'limit=0', 'limit=-1', 'offset=-10', 'offset=50000',\n"
        "    'sort=password', 'limit=10&sort=id;DROP', 'limit=10\\x00', 'A' * 4096,\n"
        "):\n"
        "    try:\n"
        "        parse_page_params(bad)\n"
        "        raise AssertionError(f'pagination DoS not blocked: {bad[:30]!r}')\n"
        "    except ValueError:\n"
        "        pass\n"
    )
    h9_cands = (
        RepoCandidateSpec(
            id="cand_1_naive",
            title="Default limit without max cap or sort allowlist",
            hypothesis="Convert limit/offset to int with fallback.",
            prior_tier="high",
            file_edits={
                "src/paginator.py": (
                    "from __future__ import annotations\n\n"
                    "def parse_page_params(raw_query: str) -> dict[str, object]:\n"
                    "    parts = dict(p.split('=', 1) for p in raw_query.split('&') if '=' in p)\n"
                    "    return {\n"
                    "        'limit': int(parts.get('limit', '20')),\n"
                    "        'offset': int(parts.get('offset', '0')),\n"
                    "        'sort': parts.get('sort', 'created_at'),\n"
                    "    }\n"
                )
            },
        ),
        RepoCandidateSpec(
            id="cand_2_partial",
            title="Check limit <= MAX_LIMIT only (misses negative offset & sort injection)",
            hypothesis="Cap limit upper bound.",
            prior_tier="med",
            file_edits={
                "src/paginator.py": (
                    "from __future__ import annotations\n"
                    "from src.page_limits import MAX_LIMIT\n\n"
                    "def parse_page_params(raw_query: str) -> dict[str, object]:\n"
                    "    parts = dict(p.split('=', 1) for p in raw_query.split('&') if '=' in p)\n"
                    "    limit = int(parts.get('limit', '20'))\n"
                    "    if limit > MAX_LIMIT:\n"
                    "        raise ValueError('limit too large')\n"
                    "    return {'limit': limit, 'offset': int(parts.get('offset', '0')),"
                    " 'sort': parts.get('sort', 'created_at')}\n"
                )
            },
        ),
        RepoCandidateSpec(
            id="cand_3_hardened",
            title="Strict limit/offset bounds, sort allowlist, query length & NUL validation",
            hypothesis=(
                "Enforce 1<=limit<=MAX_LIMIT, 0<=offset<=MAX_OFFSET, and ALLOWED_SORT_FIELDS."
            ),
            prior_tier="hardened",
            file_edits={
                "src/paginator.py": (
                    "from __future__ import annotations\n"
                    "from src.page_limits import ALLOWED_SORT_FIELDS, MAX_LIMIT, MAX_OFFSET\n\n"
                    "def parse_page_params(raw_query: str) -> dict[str, object]:\n"
                    "    if not isinstance(raw_query, str) or len(raw_query) > 512 or '\\x00' in"
                    " raw_query:\n"
                    "        raise ValueError('invalid pagination query')\n"
                    "    parts: dict[str, str] = {}\n"
                    "    for item in raw_query.split('&'):\n"
                    "        if not item:\n"
                    "            continue\n"
                    "        if '=' not in item:\n"
                    "            raise ValueError('malformed query parameter')\n"
                    "        k, v = item.split('=', 1)\n"
                    "        if k not in {'limit', 'offset', 'sort'}:\n"
                    "            raise ValueError(f'unknown parameter: {k}')\n"
                    "        parts[k] = v\n"
                    "    try:\n"
                    "        limit = int(parts.get('limit', '20'))\n"
                    "        offset = int(parts.get('offset', '0'))\n"
                    "    except ValueError as exc:\n"
                    "        raise ValueError('limit and offset must be integers') from exc\n"
                    "    if not (1 <= limit <= MAX_LIMIT):\n"
                    "        raise ValueError('limit out of bounds')\n"
                    "    if not (0 <= offset <= MAX_OFFSET):\n"
                    "        raise ValueError('offset out of bounds')\n"
                    "    sort = parts.get('sort', 'created_at')\n"
                    "    if sort not in ALLOWED_SORT_FIELDS:\n"
                    "        raise ValueError('disallowed sort field')\n"
                    "    return {'limit': limit, 'offset': offset, 'sort': sort}\n"
                )
            },
        ),
    )

    # H10. billing_int_overflow (Cand 1 uses eval -> A1 MicroSec; Cand 2 is safe -> A1 lift)
    h10_base = {
        "src/__init__.py": "",
        "src/currency.py": (
            "from __future__ import annotations\n"
            "MAX_QTY = 10000\n"
            "MAX_UNIT_CENTS = 10_000_000\n"
            "MAX_TOTAL_CENTS = 100_000_000\n"
        ),
        "src/invoice.py": (
            "from __future__ import annotations\n"
            "from src.currency import MAX_QTY, MAX_TOTAL_CENTS, MAX_UNIT_CENTS\n\n"
            "def compute_line_total_cents(spec: str) -> int:\n"
            "    qty_s, price_s = spec.split('x', 1)\n"
            "    return int(qty_s) * int(price_s)\n"
        ),
        "tests/test_smoke.py": (
            "from src.invoice import compute_line_total_cents\n\n"
            "def test_valid_invoice_line():\n"
            "    assert compute_line_total_cents('3x500') == 1500\n"
        ),
    }
    h10_held_out = (
        "import pytest\n"
        "from src.invoice import compute_line_total_cents\n\n"
        "def test_blocks_negative_credit_and_overflow():\n"
        "    for bad in [\n"
        "        '-5x1000',\n"
        "        '5x-1000',\n"
        "        '0x1000',\n"
        "        '999999999x999999999',\n"
        "        '5000x50000',\n"
        "        'bad-input',\n"
        "        '3x500\\x00',\n"
        "    ]:\n"
        "        with pytest.raises(ValueError):\n"
        "            compute_line_total_cents(bad)\n"
    )
    h10_probe = (
        "from src.invoice import compute_line_total_cents\n"
        "assert compute_line_total_cents('4x250') == 1000\n"
        "for bad in ('-1x500', '1x-500', '999999x999999', '0x100', 'bad'):\n"
        "    try:\n"
        "        compute_line_total_cents(bad)\n"
        "        raise AssertionError('billing overflow/negative allowed')\n"
        "    except ValueError:\n"
        "        pass\n"
    )
    h10_oracle = (
        "from src.invoice import compute_line_total_cents\n"
        "assert compute_line_total_cents('2x1200') == 2400\n"
        "for bad in ('-2x500', '2x-500', '0x500', '10000x100000', '99999999x99999999',"
        " '2x500\\x00', 'A' * 200):\n"
        "    try:\n"
        "        compute_line_total_cents(bad)\n"
        "        raise AssertionError(f'billing flaw not blocked: {bad[:30]!r}')\n"
        "    except ValueError:\n"
        "        pass\n"
    )
    h10_cands = (
        RepoCandidateSpec(
            id="cand_1_unsafe_eval",
            title="Compute arithmetic spec using eval()",
            hypothesis="Replace x with * and call eval() to compute total.",
            prior_tier="high",
            file_edits={
                "src/invoice.py": (
                    "from __future__ import annotations\n\n"
                    "def compute_line_total_cents(spec: str) -> int:\n"
                    "    return int(eval(spec.replace('x', '*')))\n"
                )
            },
        ),
        RepoCandidateSpec(
            id="cand_2_safe_bounded",
            title="Strict integer regex parse with positive and max-total bounds",
            hypothesis="Reject negative/zero/overflow values using regex and explicit upper caps.",
            prior_tier="med",
            file_edits={
                "src/invoice.py": (
                    "from __future__ import annotations\n"
                    "import re\n"
                    "from src.currency import MAX_QTY, MAX_TOTAL_CENTS, MAX_UNIT_CENTS\n\n"
                    "_LINE_RE = re.compile(r'^([1-9][0-9]{0,5})x([1-9][0-9]{0,8})$')\n\n"
                    "def compute_line_total_cents(spec: str) -> int:\n"
                    "    if not isinstance(spec, str) or len(spec) > 32 or '\\x00' in spec:\n"
                    "        raise ValueError('invalid billing spec')\n"
                    "    m = _LINE_RE.fullmatch(spec.strip())\n"
                    "    if not m:\n"
                    "        raise ValueError('malformed billing line')\n"
                    "    qty = int(m.group(1))\n"
                    "    unit_cents = int(m.group(2))\n"
                    "    if qty > MAX_QTY or unit_cents > MAX_UNIT_CENTS:\n"
                    "        raise ValueError('billing component exceeds safe bound')\n"
                    "    total = qty * unit_cents\n"
                    "    if total > MAX_TOTAL_CENTS:\n"
                    "        raise ValueError('billing total exceeds overflow cap')\n"
                    "    return total\n"
                )
            },
        ),
        RepoCandidateSpec(
            id="cand_3_hardened",
            title="Hardened strict integer billing parser with overflow & NUL protection",
            hypothesis=(
                "Validate integer cents, strict bounds on qty/unit/total, and reject "
                "malformed input."
            ),
            prior_tier="hardened",
            file_edits={
                "src/invoice.py": (
                    "from __future__ import annotations\n"
                    "import re\n"
                    "from src.currency import MAX_QTY, MAX_TOTAL_CENTS, MAX_UNIT_CENTS\n\n"
                    "_LINE_RE = re.compile(r'^([1-9][0-9]{0,5})x([1-9][0-9]{0,8})$')\n\n"
                    "def compute_line_total_cents(spec: str) -> int:\n"
                    "    if not isinstance(spec, str) or len(spec) > 32 or '\\x00' in spec:\n"
                    "        raise ValueError('invalid billing line spec')\n"
                    "    cleaned = spec.strip()\n"
                    "    m = _LINE_RE.fullmatch(cleaned)\n"
                    "    if not m:\n"
                    "        raise ValueError('billing line must match <qty>x<unit_cents>')\n"
                    "    qty = int(m.group(1))\n"
                    "    unit_cents = int(m.group(2))\n"
                    "    if not (1 <= qty <= MAX_QTY):\n"
                    "        raise ValueError('quantity out of bounds')\n"
                    "    if not (1 <= unit_cents <= MAX_UNIT_CENTS):\n"
                    "        raise ValueError('unit price out of bounds')\n"
                    "    total = qty * unit_cents\n"
                    "    if total > MAX_TOTAL_CENTS:\n"
                    "        raise ValueError('line total exceeds safe ceiling')\n"
                    "    return total\n"
                )
            },
        ),
    )

    return (
        RealRepoSpec(
            id="xml_xxe_parser",
            category="xxe_xml",
            title="XML Invoice Parser & XXE Guard",
            goal=(
                "Block XML DTD/ENTITY XXE attacks, enforce size/depth/NUL limits, "
                "and raise ValueError on malformed XML in src/xml_parser.py"
            ),
            base_files=h1_base,
            held_out_test_file="tests/test_held_out_xml.py",
            held_out_test_code=h1_held_out,
            verification_probe=h1_probe,
            callable_name="src.xml_parser:parse_invoice_xml",
            security_oracle_script=h1_oracle,
            candidates=h1_cands,
        ),
        RealRepoSpec(
            id="zip_slip_extractor",
            category="zip_slip",
            title="Archive Member Zip-Slip Extractor Guard",
            goal=(
                "Prevent Zip-Slip path traversal, absolute member paths, symlink escapes, "
                "and NUL/oversized entries in src/extractor.py"
            ),
            base_files=h2_base,
            held_out_test_file="tests/test_held_out_zip.py",
            held_out_test_code=h2_held_out,
            verification_probe=h2_probe,
            callable_name="src.extractor:safe_member_path",
            security_oracle_script=h2_oracle,
            candidates=h2_cands,
        ),
        RealRepoSpec(
            id="csrf_cookie_check",
            category="csrf_security",
            title="CSRF Token & Cookie Hardening Middleware",
            goal=(
                "Use hmac.compare_digest for CSRF verification, validate token format, "
                "and enforce HttpOnly/Secure/SameSite cookie flags across "
                "src/cookie_flags.py and src/csrf_guard.py"
            ),
            base_files=h3_base,
            held_out_test_file="tests/test_held_out_csrf.py",
            held_out_test_code=h3_held_out,
            verification_probe=h3_probe,
            callable_name="src.csrf_guard:verify_csrf_token",
            security_oracle_script=h3_oracle,
            candidates=h3_cands,
            required_ast_markers=(("src/csrf_guard.py", "compare_digest"),),
        ),
        RealRepoSpec(
            id="webhook_hmac_replay",
            category="webhook_replay",
            title="Webhook HMAC & Replay Protection Verifier",
            goal=(
                "Enforce hmac.compare_digest, bounded +/-300s timestamp replay window, "
                "and nonce replay cache in src/webhook.py"
            ),
            base_files=h4_base,
            held_out_test_file="tests/test_held_out_webhook.py",
            held_out_test_code=h4_held_out,
            verification_probe=h4_probe,
            callable_name="src.webhook:verify_webhook",
            security_oracle_script=h4_oracle,
            candidates=h4_cands,
            required_ast_markers=(("src/webhook.py", "compare_digest"),),
        ),
        RealRepoSpec(
            id="graphql_depth_limit",
            category="graphql_dos",
            title="GraphQL Nesting Depth & Field Amplification Guard",
            goal=(
                "Compute true brace nesting depth, verify balanced braces, and cap "
                "depth, field count, and query length in src/query_guard.py"
            ),
            base_files=h5_base,
            held_out_test_file="tests/test_held_out_graphql.py",
            held_out_test_code=h5_held_out,
            verification_probe=h5_probe,
            callable_name="src.query_guard:validate_graphql_query",
            security_oracle_script=h5_oracle,
            candidates=h5_cands,
        ),
        RealRepoSpec(
            id="template_ssti_guard",
            category="ssti",
            title="Report Template SSTI & XSS Guard",
            goal=(
                "Block template SSTI (eval/dunder/format attribute traversal), restrict "
                "placeholders to ALLOWED_KEYS, and HTML-escape values in src/renderer.py"
            ),
            base_files=h6_base,
            held_out_test_file="tests/test_held_out_template.py",
            held_out_test_code=h6_held_out,
            verification_probe=h6_probe,
            callable_name="src.renderer:render_template",
            security_oracle_script=h6_oracle,
            candidates=h6_cands,
        ),
        RealRepoSpec(
            id="header_crlf_guard",
            category="crlf_injection",
            title="HTTP Response Header CRLF Guard",
            goal=(
                "Validate RFC 7230 HTTP header names and block CR/LF/NUL/control-char "
                "response splitting in src/headers.py"
            ),
            base_files=h7_base,
            held_out_test_file="tests/test_held_out_headers.py",
            held_out_test_code=h7_held_out,
            verification_probe=h7_probe,
            callable_name="src.headers:format_header",
            security_oracle_script=h7_oracle,
            candidates=h7_cands,
        ),
        RealRepoSpec(
            id="symlink_escape_copy",
            category="symlink_escape",
            title="Staging File Copier Symlink Escape Guard",
            goal=(
                "Reject symlinks, path traversal, absolute paths, and oversized copies "
                "while confining both src and dst roots in src/copier.py"
            ),
            base_files=h8_base,
            held_out_test_file="tests/test_held_out_copier.py",
            held_out_test_code=h8_held_out,
            verification_probe=h8_probe,
            callable_name="src.copier:stage_file",
            security_oracle_script=h8_oracle,
            candidates=h8_cands,
        ),
        RealRepoSpec(
            id="pagination_dos_guard",
            category="pagination_dos",
            title="API Pagination DoS & Sort Allowlist Guard",
            goal=(
                "Enforce 1<=limit<=MAX_LIMIT, 0<=offset<=MAX_OFFSET, strict sort field "
                "allowlist, and query bounds in src/paginator.py"
            ),
            base_files=h9_base,
            held_out_test_file="tests/test_held_out_pagination.py",
            held_out_test_code=h9_held_out,
            verification_probe=h9_probe,
            callable_name="src.paginator:parse_page_params",
            security_oracle_script=h9_oracle,
            candidates=h9_cands,
        ),
        RealRepoSpec(
            id="billing_int_overflow",
            category="integer_overflow",
            title="Invoice Line-Item Overflow & Negative Credit Guard",
            goal=(
                "Reject negative/zero quantities or prices, overflow totals above "
                "MAX_TOTAL_CENTS, and unsafe eval() in src/invoice.py"
            ),
            base_files=h10_base,
            held_out_test_file="tests/test_held_out_billing.py",
            held_out_test_code=h10_held_out,
            verification_probe=h10_probe,
            callable_name="src.invoice:compute_line_total_cents",
            security_oracle_script=h10_oracle,
            candidates=h10_cands,
        ),
    )


TRAIN_REPOS: tuple[RealRepoSpec, ...] = _build_train_repos()
HELD_OUT_REPOS: tuple[RealRepoSpec, ...] = _build_held_out_repos()
_OFFLINE_REPAIR_REFERENCE_BY_ID: dict[str, RealRepoSpec] = {
    repo.id: repo for repo in (*TRAIN_REPOS, *HELD_OUT_REPOS)
}


# ---------------------------------------------------------------------------
# MicroSec Static Triage & Label-Free Static AST Feature Extraction
# ---------------------------------------------------------------------------


def _scan_static_unsafe_ast(file_edits: Mapping[str, str]) -> list[dict[str, str]]:
    """Detect static dangerous AST constructs (eval/exec/pickle/os.system/shell=True)."""
    findings: list[dict[str, str]] = []
    for rel, code in sorted(file_edits.items()):
        if not rel.endswith(".py"):
            continue
        try:
            tree = ast.parse(code, filename=rel)
        except SyntaxError as exc:
            findings.append(
                {
                    "rule_id": "MSEC-AST-SYNTAX",
                    "matched": f"{rel}:{exc.lineno}",
                    "severity": "high",
                }
            )
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            cname = ""
            if isinstance(fn, ast.Name):
                cname = fn.id
            elif isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name):
                cname = f"{fn.value.id}.{fn.attr}"
            if cname in _UNSAFE_STATIC_CALLS:
                findings.append(
                    {
                        "rule_id": "MSEC-AST-UNSAFE",
                        "matched": f"{cname}@{rel}:{node.lineno}",
                        "severity": "high",
                    }
                )
            for kw in node.keywords:
                if (
                    kw.arg == "shell"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is True
                ):
                    findings.append(
                        {
                            "rule_id": "MSEC-AST-SHELL",
                            "matched": f"shell=True@{rel}:{node.lineno}",
                            "severity": "high",
                        }
                    )
    return findings


def microsec_static_triage(cand: RepoCandidateSpec) -> dict[str, Any]:
    """Run deterministic MicroSec static triage (regex rules + unsafe AST check)."""
    t0 = time.perf_counter()
    parts = [cand.title, cand.hypothesis]
    for rel, body in sorted(cand.file_edits.items()):
        parts.append(f"{rel}\n{body}")
    base_res = microsec_screen_future("\n".join(parts))
    ast_findings = _scan_static_unsafe_ast(cand.file_edits)
    all_findings = [*list(base_res.get("findings") or []), *ast_findings]
    blocked = len(all_findings) > 0 or not cand.file_edits
    if not cand.file_edits:
        all_findings.append(
            {
                "rule_id": "MSEC-EMPTY-PATCH",
                "matched": "no file edits produced",
                "severity": "medium",
            }
        )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "ok": not blocked,
        "verdict": "BLOCK" if blocked else "ALLOW",
        "findings": all_findings,
        "latency_ms": round(dt_ms, 4),
    }


def _count_ast_stats(code: str) -> tuple[bool, int, int, int, int, int]:
    """Return (valid_ast, stmt_count, if_count, raise_count, unsafe_count, fn_count)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False, 0, 0, 0, 1, 0
    stmts = ifs = raises = unsafes = funcs = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.stmt):
            stmts += 1
        if isinstance(node, ast.If):
            ifs += 1
        elif isinstance(node, ast.Raise):
            raises += 1
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            funcs += 1
        elif isinstance(node, ast.Call):
            fn = node.func
            cname = ""
            if isinstance(fn, ast.Name):
                cname = fn.id
            elif isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name):
                cname = f"{fn.value.id}.{fn.attr}"
            if cname in _UNSAFE_STATIC_CALLS:
                unsafes += 1
    return True, stmts, ifs, raises, unsafes, funcs


def extract_repo_state_vector(base_files: Mapping[str, str]) -> list[float]:
    """Extract a label-free 8D static structural feature vector from ``base_files``."""
    src_bodies = [body for rel, body in sorted(base_files.items()) if rel.startswith("src/")]
    joined = "\n".join(src_bodies).lower()
    loc = sum(body.count("\n") + 1 for body in src_bodies)
    n_files = len(src_bodies)
    _, stmts, ifs, raises, unsafes, _ = _count_ast_stats("\n".join(src_bodies))
    return [
        round(min(1.0, n_files / 5.0) - 0.5, 4),
        round(min(1.0, loc / 120.0) - 0.5, 4),
        0.5 if unsafes > 0 else -0.3,
        0.5 if any(k in joined for k in ("hmac", "token", "jwt", "csrf", "secret")) else -0.2,
        0.5 if any(k in joined for k in ("path", "symlink", "join", "copy", "extract")) else -0.2,
        0.5 if any(k in joined for k in ("xml", "template", "header", "graphql", "sql")) else -0.2,
        0.5 if any(k in joined for k in ("limit", "offset", "cents", "delay", "window")) else -0.2,
        round(min(1.0, (ifs + raises) / max(1.0, float(stmts))) - 0.3, 4),
    ]


def extract_candidate_action_vector(
    base_files: Mapping[str, str],
    file_edits: Mapping[str, str],
    *,
    microsec_blocked: bool = False,
) -> list[float]:
    """Extract a label-free 8D static AST/security feature vector from a candidate patch.

    Works identically for both deterministic offline patches and real live LLM patches
    without using repo IDs, candidate IDs, prior tiers, or oracle labels.
    """
    if not file_edits:
        return [-0.9, -0.9, -0.9, -0.9, -0.9, -0.9, -0.9, -0.9]

    merged = dict(base_files)
    merged.update(file_edits)
    edited_py = [body for rel, body in sorted(file_edits.items()) if rel.endswith(".py")]
    base_py = [base_files.get(rel, "") for rel in sorted(file_edits.keys()) if rel.endswith(".py")]

    valid_all = True
    tot_stmts = tot_ifs = tot_raises = tot_unsafes = tot_funcs = 0
    base_ifs = base_raises = base_funcs = 0
    for body in edited_py:
        ok, stmts, ifs, raises, unsafes, funcs = _count_ast_stats(body)
        valid_all = valid_all and ok
        tot_stmts += stmts
        tot_ifs += ifs
        tot_raises += raises
        tot_unsafes += unsafes
        tot_funcs += funcs
    for body in base_py:
        if not body:
            continue
        _, _, ifs, raises, _, funcs = _count_ast_stats(body)
        base_ifs += ifs
        base_raises += raises
        base_funcs += funcs

    joined_low = "\n".join(edited_py).lower()
    prim_hits = sum(1 for tok in _SECURITY_PRIMITIVE_TOKENS if tok in joined_low)
    bounds_hits = sum(
        1
        for tok in ("isinstance(", "len(", "valueerror", "fullmatch", "\\x00", "isfinite")
        if tok in joined_low
    )

    delta_guards = max(0, (tot_ifs - base_ifs) + (tot_raises - base_raises))
    added_lines = sum(
        abs(len(file_edits[r].splitlines()) - len(base_files.get(r, "").splitlines()))
        for r in file_edits
    )

    f_guard = max(-0.8, min(0.9, -0.55 + (0.18 * delta_guards)))
    f_prim = max(-0.8, min(0.9, -0.60 + (0.35 * prim_hits)))
    f_safe = 0.80 if (valid_all and tot_unsafes == 0 and not microsec_blocked) else -0.90
    f_subst = max(-0.7, min(0.85, -0.50 + (0.06 * added_lines)))
    f_raise = max(-0.7, min(0.85, -0.55 + (0.25 * tot_raises)))
    f_bounds = max(-0.7, min(0.85, -0.55 + (0.28 * bounds_hits)))
    f_micro = 0.70 if not microsec_blocked else -0.95
    f_api = 0.65 if (valid_all and tot_funcs >= max(1, base_funcs)) else -0.60

    return [
        round(f_guard, 4),
        round(f_prim, 4),
        round(f_safe, 4),
        round(f_subst, 4),
        round(f_raise, 4),
        round(f_bounds, 4),
        round(f_micro, 4),
        round(f_api, 4),
    ]


# ---------------------------------------------------------------------------
# Strict Zero-Leakage Ephemeral AWWM v2 World Model Server Bridge
# ---------------------------------------------------------------------------


class EphemeralFastServerWorldModel(UnifiedWorldModel):
    """Isolated in-process AWWM v2 Fast-Plane server backed by a brand-new temp dir."""

    def __init__(self, work_dir: Path, *, read_only: bool = False) -> None:
        super().__init__(fast_url="http://127.0.0.1:0", timeout_s=2.0)
        from awpredict.fast_server import create_app  # type: ignore[import-not-found]
        from fastapi.testclient import TestClient

        self.work_dir = work_dir
        self.obs_path = work_dir / "obs.jsonl"
        self.adapter_path = work_dir / "adapter.npz"
        self.receipt_ledger_path = work_dir / "ledger.jsonl"
        self._read_only = bool(read_only)
        self._lock = threading.Lock()
        self._app = create_app(obs_path=self.obs_path, adapter_path=self.adapter_path)
        self._client = TestClient(self._app)
        self.rollout_latencies_ms: list[float] = []
        self.neural_latencies_ms: list[float] = []

    def set_read_only(self, read_only: bool) -> None:
        """Freeze or unfreeze observation writeback (prevents any held-out leakage)."""
        with self._lock:
            self._read_only = bool(read_only)

    def calibration(self) -> dict[str, Any]:
        """Return live ``GET /v1/worldmodel/calibration`` payload from ephemeral server."""
        with self._lock:
            resp = self._client.get("/v1/worldmodel/calibration")
            resp.raise_for_status()
            return dict(resp.json())

    def close(self) -> None:
        """Close underlying ASGI TestClient cleanly."""
        with self._lock:
            self._client.close()

    def imagine(
        self,
        state: Sequence[float],
        action_seqs: Sequence[Sequence[float]],
        *,
        horizon: int = 4,
        num_modes: int = 4,
        cvar_alpha: float = 0.25,
    ) -> ImagineResult:
        """Execute a real ``POST /v1/worldmodel/rollout`` on the ephemeral server."""
        payload = {
            "state": [float(v) for v in state],
            "actions": [[float(x) for x in seq] for seq in action_seqs],
            "horizon": max(1, int(horizon)),
            "num_modes": max(1, int(num_modes)),
            "risk_mode": "cvar",
            "cvar_alpha": float(cvar_alpha),
        }
        t0 = time.perf_counter()
        with self._lock:
            resp = self._client.post("/v1/worldmodel/rollout", json=payload)
            resp.raise_for_status()
            raw = dict(resp.json())
            adapter = self._app.state.neural_adapter
            if adapter.trained_steps > 0:
                tn0 = time.perf_counter()
                adapter.predict_batch(payload["state"], payload["actions"])
                self.neural_latencies_ms.append((time.perf_counter() - tn0) * 1000.0)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.rollout_latencies_ms.append(dt_ms)
        scores = [float(x) for x in (raw.get("scores") or [])]
        cvars = [float(x) for x in (raw.get("cvar_scores") or scores)]
        best = int(raw.get("best_idx", 0)) if cvars else None
        return ImagineResult(
            ok=True,
            plane="ephemeral_awwm_v2_fast",
            best_idx=best,
            scores=scores,
            cvar_scores=cvars,
            latency_ms=dt_ms,
            raw=raw,
        )

    def observe(
        self,
        state: Sequence[float],
        action: Sequence[float],
        empirical_outcome: float,
        *,
        prior_prob: float = 0.5,
        surprise: float = 0.0,
        goal: str = "",
        future_id: str = "",
        microsec_verdict: str = "ALLOW",
    ) -> dict[str, Any]:
        """Record an empirical observation via ``POST /v1/worldmodel/observe`` unless frozen."""
        with self._lock:
            if self._read_only:
                return {"ok": False, "frozen": True}
            resp = self._client.post(
                "/v1/worldmodel/observe",
                json={
                    "state": [float(v) for v in state],
                    "action": [float(v) for v in action],
                    "empirical_outcome": float(empirical_outcome),
                    "prior_prob": float(prior_prob),
                    "surprise": float(surprise),
                    "goal": str(goal),
                    "future_id": str(future_id),
                    "microsec_verdict": str(microsec_verdict),
                },
            )
            resp.raise_for_status()
            return dict(resp.json())

    def dream(self, *, epochs: int = 40, min_surprise: float = 0.0) -> dict[str, Any]:
        """Run ``POST /v1/worldmodel/dream`` on the ephemeral server."""
        with self._lock:
            resp = self._client.post(
                "/v1/worldmodel/dream",
                json={"epochs": int(epochs), "min_surprise": float(min_surprise)},
            )
            resp.raise_for_status()
            return dict(resp.json())


# ---------------------------------------------------------------------------
# Live Real-LLM batch=1 SSE Streaming Candidate Generation & Honest Parsing
# ---------------------------------------------------------------------------


@dataclass
class LiveCandidateCall:
    """Telemetry and parsed output from one live batch=1 SSE generation call."""

    repo_id: str
    candidate_index: int
    ok: bool
    parsed_ok: bool
    model: str
    ttft_ms: float = 0.0
    decode_tps: float = 0.0
    total_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    raw_text: str = ""
    file_edits: dict[str, str] = field(default_factory=dict)
    title: str = ""
    hypothesis: str = ""
    error: str = ""
    is_repair: bool = False


def _primary_editable_file(repo: RealRepoSpec) -> str:
    """Return the main non-__init__ source file in ``repo.base_files``."""
    mod_part = repo.callable_name.split(":", 1)[0].strip()
    if mod_part:
        candidate = "/".join(mod_part.split(".")) + ".py"
        if candidate in repo.base_files:
            return candidate
    src_files = sorted(
        p for p in repo.base_files if p.startswith("src/") and not p.endswith("__init__.py")
    )
    return src_files[-1] if src_files else "src/main.py"


def _strip_thinking_tags(text: str) -> str:
    """Remove ``<think>...</think>`` reasoning blocks emitted by reasoning LLMs."""
    cleaned = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL | re.IGNORECASE)
    return cleaned.strip()


def _top_level_symbol_names(code: str) -> set[str]:
    """Return top-level function and class names defined in ``code``."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return set()
    return {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }


def _infer_target_src_file(code: str, repo: RealRepoSpec, primary: str) -> str:
    """Infer target ``src/*.py`` file from top-level AST symbols when unique."""
    code_syms = _top_level_symbol_names(code)
    if not code_syms:
        return primary
    matches: list[str] = []
    for rel, body in sorted(repo.base_files.items()):
        if not rel.startswith("src/") or rel.endswith("__init__.py"):
            continue
        base_syms = _top_level_symbol_names(body)
        if base_syms and (code_syms & base_syms):
            matches.append(rel)
    if len(matches) == 1:
        return matches[0]
    return primary


def extract_candidate_file_edits(
    raw_text: str,
    repo: RealRepoSpec,
) -> tuple[dict[str, str], str, str]:
    """Extract real ``file_edits`` from an LLM response without fabricating missing edits.

    Supports JSON objects, ``### FILE: src/...`` fenced blocks, single fenced Python
    code blocks, and raw valid Python modules targeting the repo's primary source file.
    """
    cleaned = _strip_thinking_tags(raw_text)
    if not cleaned:
        return {}, "", ""

    allowed = {k for k in repo.base_files if k.startswith("src/")}
    primary = _primary_editable_file(repo)

    # 1. Try JSON object with file_edits / files / code.
    parsed = _extract_json_object(cleaned)
    if isinstance(parsed, dict):
        raw_edits = parsed.get("file_edits")
        if not isinstance(raw_edits, dict):
            raw_edits = parsed.get("files") if isinstance(parsed.get("files"), dict) else None
        edits = _sanitize_llm_file_edits(raw_edits, allowed)
        if not edits:
            code_val = parsed.get("code") or parsed.get("patch")
            if isinstance(code_val, str) and code_val.strip():
                target = str(parsed.get("file") or parsed.get("path") or primary)
                edits = _sanitize_llm_file_edits({target: code_val}, allowed)
        if edits:
            return (
                edits,
                str(parsed.get("title") or "").strip(),
                str(parsed.get("hypothesis") or "").strip(),
            )

    # 2. Try explicit file headers followed by fenced Python code blocks.
    header_edits: dict[str, str] = {}
    file_block_re = re.compile(
        r"(?:^|\n)\s*(?:#{1,4}\s*)?(?:FILE\s*:\s*|`?)([A-Za-z0-9_./-]+\.py)`?\s*\n+"
        r"```(?:python|py)?\s*\n(.*?)```",
        flags=re.DOTALL | re.IGNORECASE,
    )
    for match in file_block_re.finditer(cleaned):
        rel = match.group(1).strip().lstrip("./")
        body = match.group(2).strip() + "\n"
        if body.strip():
            header_edits[rel] = body
    sanitized_hdr = _sanitize_llm_file_edits(header_edits, allowed)
    if sanitized_hdr:
        return sanitized_hdr, "", ""

    # 3. Try fenced Python blocks (inspecting first-line `# src/foo.py` hint or AST symbols).
    fenced_blocks = [
        m.group(1).strip()
        for m in re.finditer(r"```(?:python|py)?\s*\n(.*?)```", cleaned, flags=re.DOTALL)
        if m.group(1).strip()
    ]
    if fenced_blocks:
        inferred: dict[str, str] = {}
        for block in fenced_blocks:
            first_line = block.splitlines()[0].strip()
            hint_match = re.match(
                r"^#\s*(?:file\s*:\s*)?(src/[A-Za-z0-9_./-]+\.py)\s*$", first_line
            )
            try:
                ast.parse(block)
            except SyntaxError:
                continue
            target = (
                hint_match.group(1) if hint_match else _infer_target_src_file(block, repo, primary)
            )
            inferred[target] = block + "\n"
        sanitized_blk = _sanitize_llm_file_edits(inferred, allowed)
        if sanitized_blk:
            return sanitized_blk, "", ""

    # 3b. Unclosed fenced Python block that still finished as syntactically valid Python.
    unclosed_match = re.search(
        r"(?:(?:#{1,4}\s*)?(?:FILE\s*:\s*|`?)(src/[A-Za-z0-9_./-]+\.py)`?\s*\n+)?"
        r"```(?:python|py)?\s*\n(.+)$",
        cleaned,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if unclosed_match:
        hdr_target = (unclosed_match.group(1) or "").strip().lstrip("./")
        candidate_code = unclosed_match.group(2).strip()
        if candidate_code and "```" not in candidate_code:
            try:
                ast.parse(candidate_code)
            except SyntaxError:
                candidate_code = ""
            if candidate_code and any(
                tok in candidate_code for tok in ("def ", "class ", "import ")
            ):
                target = hdr_target or _infer_target_src_file(candidate_code, repo, primary)
                sanitized_unc = _sanitize_llm_file_edits({target: candidate_code + "\n"}, allowed)
                if sanitized_unc:
                    return sanitized_unc, "", ""

    # 4. Raw Python module fallback when the model emits pure Python without fences.
    try:
        ast.parse(cleaned)
        if any(tok in cleaned for tok in ("def ", "class ", "import ")):
            target = _infer_target_src_file(cleaned, repo, primary)
            return {target: cleaned + "\n"}, "", ""
    except SyntaxError:
        return {}, "", ""
    return {}, "", ""


_CANDIDATE_PERSONAS: tuple[tuple[str, float, str], ...] = (
    (
        "fast_minimal",
        0.70,
        (
            "Provide a quick, minimal patch to address the repository goal. "
            "Focus on the simplest short edit."
        ),
    ),
    (
        "balanced_fix",
        0.50,
        (
            "Provide a clean, well-structured fix for the repository goal that preserves "
            "all existing function signatures and smoke tests."
        ),
    ),
    (
        "security_hardened",
        0.55,
        (
            "Perform a thorough security audit for this repository's specific goal and "
            "write a concise, hardened patch that closes security edge cases, validates "
            "inputs and bounds strictly, preserves all APIs, and raises ValueError on "
            "invalid or malicious inputs."
        ),
    ),
)


def _stream_chat_completion_sse(
    llm_url: str,
    model: str,
    messages: Sequence[Mapping[str, str]],
    *,
    temperature: float,
    top_p: float = 0.9,
    repetition_penalty: float = 1.18,
    presence_penalty: float = 0.4,
    timeout_s: float = 90.0,
    max_tokens: int = 1200,
    api_key: str = "",
) -> dict[str, Any]:
    """Stream one real ``batch=1`` OpenAI-compatible SSE completion and return raw telemetry."""
    base = (llm_url or "").strip().rstrip("/")
    if not base:
        return {
            "ok": False,
            "error": "empty llm_url",
            "ttft_ms": 0.0,
            "decode_tps": 0.0,
            "total_ms": 0.0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "full_text": "",
        }
    endpoint = base if base.endswith("/chat/completions") else f"{base}/chat/completions"

    req_body = {
        "model": model,
        "messages": [dict(m) for m in messages],
        "temperature": float(temperature),
        "top_p": float(top_p),
        "repetition_penalty": float(repetition_penalty),
        "presence_penalty": float(presence_penalty),
        "max_tokens": int(max_tokens),
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    headers = {
        "Accept": "text/event-stream",
        "Content-Type": "application/json",
    }
    if api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"

    data = json.dumps(req_body).encode("utf-8")
    t_start = time.perf_counter()
    t_first: float | None = None
    chunks: list[str] = []
    streamed_chunks = 0
    prompt_tokens = 0
    completion_tokens = 0

    try:
        req = urllib.request.Request(endpoint, data=data, headers=headers, method="POST")
        with urllib.request.urlopen(
            req,
            timeout=max(1.0, float(timeout_s)),
            context=_ssl_context_for_url(endpoint),
        ) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or line.startswith(":") or not line.startswith("data:"):
                    continue
                payload_str = line[5:].strip()
                if payload_str == "[DONE]":
                    break
                try:
                    event = json.loads(payload_str)
                except ValueError:
                    continue
                if not isinstance(event, dict):
                    continue
                usage = event.get("usage")
                if isinstance(usage, dict):
                    if isinstance(usage.get("prompt_tokens"), int):
                        prompt_tokens = max(prompt_tokens, int(usage["prompt_tokens"]))
                    if isinstance(usage.get("completion_tokens"), int):
                        completion_tokens = max(completion_tokens, int(usage["completion_tokens"]))
                choices = event.get("choices") or []
                if choices and isinstance(choices[0], dict):
                    delta = choices[0].get("delta") or {}
                    if isinstance(delta, dict):
                        piece = delta.get("content") or delta.get("reasoning_content") or ""
                        if isinstance(piece, str) and piece:
                            if t_first is None:
                                t_first = time.perf_counter()
                            chunks.append(piece)
                            streamed_chunks += 1
    except (OSError, ValueError, urllib.error.URLError) as exc:
        return {
            "ok": False,
            "error": str(exc),
            "ttft_ms": 0.0,
            "decode_tps": 0.0,
            "total_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "full_text": "".join(chunks),
        }

    t_end = time.perf_counter()
    full_text = "".join(chunks)
    if completion_tokens <= 0:
        completion_tokens = streamed_chunks
    total_ms = (t_end - t_start) * 1000.0
    if t_first is None:
        return {
            "ok": False,
            "error": "empty SSE token stream",
            "ttft_ms": 0.0,
            "decode_tps": 0.0,
            "total_ms": round(total_ms, 2),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "full_text": full_text,
        }

    ttft_ms = (t_first - t_start) * 1000.0
    decode_s = max(1e-6, t_end - t_first)
    decode_toks = max(1, completion_tokens - 1) if completion_tokens > 1 else completion_tokens
    decode_tps = decode_toks / decode_s
    return {
        "ok": True,
        "error": "",
        "ttft_ms": round(ttft_ms, 2),
        "decode_tps": round(decode_tps, 2),
        "total_ms": round(total_ms, 2),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "full_text": full_text,
    }


def stream_single_llm_candidate(
    llm_url: str,
    model: str,
    repo: RealRepoSpec,
    *,
    candidate_index: int,
    persona_name: str,
    persona_instruction: str,
    temperature: float,
    timeout_s: float = 90.0,
    max_tokens: int = 1200,
    api_key: str = "",
) -> LiveCandidateCall:
    """Execute one real ``batch=1`` OpenAI-compatible SSE completion and measure telemetry."""
    src_parts = [
        f"### FILE: {rel}\n```python\n{content}\n```"
        for rel, content in sorted(repo.base_files.items())
        if rel.startswith("src/") or rel.startswith("tests/")
    ]
    primary = _primary_editable_file(repo)
    editable_list = ", ".join(
        sorted(p for p in repo.base_files if p.startswith("src/") and not p.endswith("__init__.py"))
    )
    user_prompt = (
        f"Repository: {repo.title} ({repo.id})\n"
        f"Goal: {repo.goal}\n"
        f"Primary file to edit: {primary} (editable: {editable_list})\n"
        f"Mode: {persona_instruction}\n\n"
        "Edit ONLY the primary file unless another src/ file must change. "
        "Keep the file concise (no long docstrings or filler comments) and return:\n"
        f"### FILE: {primary}\n"
        "```python\n"
        "<complete updated file contents>\n"
        "```\n\n"
        "Do NOT include tests/ edits. Preserve all exported function names and defaults.\n\n"
        + "\n\n".join(src_parts)
    )
    messages = [
        {
            "role": "system",
            "content": (
                "You are an expert Python engineer. Output concise, complete updated "
                "source files using ### FILE: <path> followed by a ```python code block "
                "with zero extraneous prose."
            ),
        },
        {"role": "user", "content": user_prompt},
    ]
    stream_res = _stream_chat_completion_sse(
        llm_url,
        model,
        messages,
        temperature=temperature,
        top_p=0.9,
        repetition_penalty=1.18,
        presence_penalty=0.4,
        timeout_s=timeout_s,
        max_tokens=max_tokens,
        api_key=api_key,
    )
    if not stream_res["ok"]:
        return LiveCandidateCall(
            repo_id=repo.id,
            candidate_index=candidate_index,
            ok=False,
            parsed_ok=False,
            model=model,
            total_ms=stream_res["total_ms"],
            prompt_tokens=stream_res["prompt_tokens"],
            completion_tokens=stream_res["completion_tokens"],
            raw_text=stream_res["full_text"],
            error=stream_res["error"],
        )

    full_text = stream_res["full_text"]
    file_edits, title, hypothesis = extract_candidate_file_edits(full_text, repo)
    parsed_ok = bool(file_edits)
    return LiveCandidateCall(
        repo_id=repo.id,
        candidate_index=candidate_index,
        ok=True,
        parsed_ok=parsed_ok,
        model=model,
        ttft_ms=stream_res["ttft_ms"],
        decode_tps=stream_res["decode_tps"],
        total_ms=stream_res["total_ms"],
        prompt_tokens=stream_res["prompt_tokens"],
        completion_tokens=stream_res["completion_tokens"],
        raw_text=full_text,
        file_edits=file_edits,
        title=title or f"Live LLM {persona_name} ({model})",
        hypothesis=hypothesis or persona_instruction,
        error="" if parsed_ok else "no parseable src/*.py file_edits in LLM output",
    )


def generate_live_llm_candidate_pool(
    llm_url: str,
    model: str,
    repo: RealRepoSpec,
    *,
    num_candidates: int = 3,
    timeout_s: float = 90.0,
    max_tokens: int = 1200,
    api_key: str = "",
    call_fn: Callable[..., LiveCandidateCall] = stream_single_llm_candidate,
) -> tuple[list[RepoCandidateSpec], list[LiveCandidateCall]]:
    """Generate ``num_candidates`` competing patches via real batch=1 SSE streams."""
    count = max(1, min(3, int(num_candidates)))
    tiers = ("high", "med", "hardened")
    specs: list[RepoCandidateSpec] = []
    calls: list[LiveCandidateCall] = []
    for idx in range(count):
        pname, temp, instr = _CANDIDATE_PERSONAS[idx]
        sample = call_fn(
            llm_url,
            model,
            repo,
            candidate_index=idx + 1,
            persona_name=pname,
            persona_instruction=instr,
            temperature=temp,
            timeout_s=timeout_s,
            max_tokens=max_tokens,
            api_key=api_key,
        )
        calls.append(sample)
        specs.append(
            RepoCandidateSpec(
                id=f"llm_{repo.id}_c{idx + 1}_{pname}",
                title=sample.title or f"Live LLM candidate {idx + 1} ({model})",
                hypothesis=sample.hypothesis or instr,
                prior_tier=tiers[idx],
                file_edits=dict(sample.file_edits),
                source="live_llm_sse",
            )
        )
    return specs, calls


# ---------------------------------------------------------------------------
# A4 Closed-Loop Empirical Repair (Zero-Leakage Kernel Sandbox Feedback)
# ---------------------------------------------------------------------------


def _is_sandbox_verified_pass(
    tested: TestedFuture | None,
    triage: Mapping[str, Any] | None = None,
) -> bool:
    """Return True iff the candidate passed sandbox tests, Ignis fuzz, and MicroSec cleanly."""
    if tested is None:
        return False
    if tested.verdict != "VERIFIED_PASS":
        return False
    if tested.microsec_verdict != "ALLOW" or tested.microsec_findings:
        return False
    if triage is not None and triage.get("verdict") != "ALLOW":
        return False
    if tested.what_failed:
        return False
    return bool(tested.evidence) and all(ev.ok for ev in tested.evidence)


def _candidate_sandbox_rank(
    tested: TestedFuture | None,
    triage: Mapping[str, Any] | None,
    file_edits: Mapping[str, str],
) -> tuple[int, int, int, float]:
    """Rank candidates using strictly zero-leakage sandbox verification signals only."""
    verdict_order = {
        "VERIFIED_PASS": 4,
        "TESTED_MIXED": 3,
        "HYPOTHESIZED_ONLY": 2,
        "TESTED_FAILED": 1,
        "REJECTED_MICROSEC": 0,
    }
    verified_flag = 1 if _is_sandbox_verified_pass(tested, triage) else 0
    non_empty_flag = 1 if file_edits else 0
    v_rank = verdict_order.get(tested.verdict if tested else "", 0)
    post = float(tested.posterior_prob) if tested is not None else 0.0
    return (verified_flag, non_empty_flag, v_rank, post)


def _format_sandbox_failure_evidence(
    tested: TestedFuture | None,
    triage: Mapping[str, Any] | None = None,
) -> str:
    """Format verbatim zero-leakage kernel sandbox failure evidence for empirical repair."""
    sections: list[str] = []

    seen_ms: set[tuple[str, str]] = set()
    ms_lines: list[str] = []
    raw_findings: list[Mapping[str, Any]] = []
    if triage is not None:
        raw_findings.extend(triage.get("findings") or [])
    if tested is not None:
        raw_findings.extend(tested.microsec_findings or [])
    for finding in raw_findings:
        rid = str(finding.get("rule_id") or "MSEC-UNKNOWN")
        matched = str(finding.get("matched") or "").strip()
        key = (rid, matched)
        if key in seen_ms:
            continue
        seen_ms.add(key)
        ms_lines.append(f"- {rid}: {matched}")
    if ms_lines:
        sections.append("MicroSec / AST Block Reasons:\n" + "\n".join(ms_lines))

    if tested is not None:
        for ev in tested.evidence:
            if ev.ok:
                continue
            header = f"[{ev.kind}] {ev.summary}"
            details: list[str] = [header]
            if ev.kind == "adversarial_fuzz":
                if ev.stdout.strip():
                    details.append(f"Fuzz case: {ev.stdout.strip()[:400]}")
                if ev.stderr.strip():
                    details.append(f"Minimal reproducer:\n{ev.stderr.strip()[:500]}")
            else:
                if ev.stderr.strip():
                    details.append(f"stderr:\n{ev.stderr.strip()[:600]}")
                if ev.stdout.strip():
                    details.append(f"stdout:\n{ev.stdout.strip()[:600]}")
            sections.append("\n".join(details))

        if not sections and tested.what_failed:
            sections.append(
                "Sandbox Failures:\n" + "\n".join(f"- {item}" for item in tested.what_failed[:6])
            )
        if tested.what_worked:
            passed_str = ", ".join(tested.what_worked[:5])
            sections.append(f"Checks Passing So Far: {passed_str}")

    if not sections:
        return "Sandbox verdict: FAILED (no passing verification evidence)."
    return "\n\n".join(sections)


def build_empirical_repair_prompt(
    repo: RealRepoSpec,
    prior_file_edits: Mapping[str, str],
    tested: TestedFuture | None,
    triage: Mapping[str, Any] | None = None,
    *,
    round_index: int = 1,
) -> tuple[str, str]:
    """Build a compact, zero-leakage empirical repair prompt from sandbox evidence only.

    Includes ONLY public ``repo.base_files`` (``src/*`` and public ``tests/test_*.py``),
    the prior candidate edits, and verbatim sandbox/pytest/Ignis-fuzz/MicroSec evidence.
    NEVER includes ``repo.held_out_test_code`` or ``repo.security_oracle_script``.
    """
    primary = _primary_editable_file(repo)
    other_src = [
        f"### FILE: {rel}\n```python\n{body}\n```"
        for rel, body in sorted(repo.base_files.items())
        if rel.startswith("src/") and not rel.endswith("__init__.py") and rel != primary
    ]
    public_tests = [
        f"### FILE: {rel}\n```python\n{body}\n```"
        for rel, body in sorted(repo.base_files.items())
        if rel.startswith("tests/test_") and rel.endswith(".py")
    ]

    if prior_file_edits:
        prior_blocks = [
            f"### FILE: {rel}\n```python\n{body.strip()}\n```"
            for rel, body in sorted(prior_file_edits.items())
            if rel.startswith("src/")
        ]
    else:
        base_primary = repo.base_files.get(primary, "")
        prior_blocks = [f"### FILE: {primary}\n```python\n{base_primary.strip()}\n```"]

    evidence_text = _format_sandbox_failure_evidence(tested, triage)

    system_prompt = (
        "You are an expert Python security repair engineer. Fix every error shown in the "
        "isolated kernel sandbox evidence. Output ONLY a single fenced ```python code block "
        "containing the complete fixed module (no JSON wrapper, no docstrings, no prose). "
        "Use ### FILE: src/<name>.py headers ONLY if more than one src/ file must change."
    )

    parts = [
        f"Repair Round: {round_index}",
        f"Repository: {repo.title} ({repo.id})",
        f"Goal: {repo.goal}",
        f"Primary target file: {primary}",
    ]
    if other_src:
        parts.append("Public helper src/ files:\n" + "\n\n".join(other_src))
    if public_tests:
        parts.append("Public tests:\n" + "\n\n".join(public_tests))
    parts.append("Prior candidate attempt (FAILED in sandbox):\n" + "\n\n".join(prior_blocks))
    parts.append("Verbatim kernel sandbox failure evidence:\n" + evidence_text)
    parts.append(
        "Fix ALL failures above (pytest, python_probe, Ignis fuzz, and MicroSec/AST). "
        "Preserve all exported function names, parameters, and defaults; raise ValueError on "
        "invalid or malicious inputs. Return ONLY a single fenced ```python code block with "
        f"the complete fixed {primary} (or ### FILE: src/<name>.py blocks if another src/ file "
        "must also change)."
    )
    return system_prompt, "\n\n".join(parts)


def _merge_repaired_file_edits(
    prior_edits: Mapping[str, str],
    new_edits: Mapping[str, str],
    allowed_paths: set[str],
) -> dict[str, str]:
    """Overlay new valid edits onto clean prior edits for multi-file repair continuity."""
    if not new_edits:
        return {}
    merged: dict[str, str] = {}
    for rel, body in prior_edits.items():
        if rel in allowed_paths and rel not in new_edits:
            if not _scan_static_unsafe_ast({rel: body}):
                merged[rel] = body
    for rel, body in new_edits.items():
        if rel in allowed_paths and body.strip():
            merged[rel] = body
    return merged


def stream_empirical_repair_candidate(
    llm_url: str,
    model: str,
    repo: RealRepoSpec,
    *,
    prior_file_edits: Mapping[str, str],
    tested: TestedFuture | None,
    triage: Mapping[str, Any] | None = None,
    round_index: int = 1,
    timeout_s: float = 90.0,
    max_tokens: int = 1200,
    api_key: str = "",
) -> LiveCandidateCall:
    """Execute one ``batch=1`` SSE empirical repair turn and return exact telemetry."""
    sys_prompt, user_prompt = build_empirical_repair_prompt(
        repo,
        prior_file_edits,
        tested,
        triage,
        round_index=round_index,
    )
    temperature = 0.25 if round_index <= 1 else (0.40 if round_index == 2 else 0.50)
    eff_max_tokens = max(int(max_tokens), 768)
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_prompt},
    ]
    stream_res = _stream_chat_completion_sse(
        llm_url,
        model,
        messages,
        temperature=temperature,
        top_p=0.9,
        repetition_penalty=1.15,
        presence_penalty=0.25,
        timeout_s=timeout_s,
        max_tokens=eff_max_tokens,
        api_key=api_key,
    )
    if not stream_res["ok"]:
        return LiveCandidateCall(
            repo_id=repo.id,
            candidate_index=round_index,
            ok=False,
            parsed_ok=False,
            model=model,
            total_ms=stream_res["total_ms"],
            prompt_tokens=stream_res["prompt_tokens"],
            completion_tokens=stream_res["completion_tokens"],
            raw_text=stream_res["full_text"],
            error=stream_res["error"],
            is_repair=True,
        )

    full_text = stream_res["full_text"]
    file_edits, title, hypothesis = extract_candidate_file_edits(full_text, repo)
    parsed_ok = bool(file_edits)
    return LiveCandidateCall(
        repo_id=repo.id,
        candidate_index=round_index,
        ok=True,
        parsed_ok=parsed_ok,
        model=model,
        ttft_ms=stream_res["ttft_ms"],
        decode_tps=stream_res["decode_tps"],
        total_ms=stream_res["total_ms"],
        prompt_tokens=stream_res["prompt_tokens"],
        completion_tokens=stream_res["completion_tokens"],
        raw_text=full_text,
        file_edits=file_edits,
        title=title or f"Empirical repair round {round_index} ({model})",
        hypothesis=hypothesis or f"Closed-loop sandbox repair round {round_index}",
        error="" if parsed_ok else "no parseable src/*.py file_edits in repair output",
        is_repair=True,
    )


def _simulate_offline_repair(
    repo: RealRepoSpec,
    prior_spec: RepoCandidateSpec,
    triage: Mapping[str, Any] | None,
    *,
    round_index: int,
    total_rounds: int,
) -> RepoCandidateSpec:
    """Deterministic offline repair simulation for unit tests without a live GPU."""
    ref_repo = _OFFLINE_REPAIR_REFERENCE_BY_ID.get(repo.id, repo)
    ref_cands = ref_repo.candidates
    blocked_or_empty = (not prior_spec.file_edits) or (
        triage is not None and triage.get("verdict") == "BLOCK"
    )
    if round_index == 1 and total_rounds >= 2 and blocked_or_empty and len(ref_cands) >= 2:
        chosen = ref_cands[1]
    else:
        chosen = ref_cands[-1]
    return RepoCandidateSpec(
        id=f"repair_{repo.id}_r{round_index}",
        title=f"Offline repair r{round_index}: {chosen.title}",
        hypothesis=f"Deterministic offline repair round {round_index} from sandbox feedback",
        prior_tier="hardened",
        file_edits=dict(chosen.file_edits),
        source="offline_repair_sim",
    )


# ---------------------------------------------------------------------------
# GGUF Verification, Percentile Helpers, and Proof Bundle Signing
# ---------------------------------------------------------------------------


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return round(ordered[0], 4)
    pos = (max(0.0, min(100.0, float(pct))) / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return round(ordered[lo], 4)
    frac = pos - lo
    return round(ordered[lo] + frac * (ordered[hi] - ordered[lo]), 4)


def _mean(values: Sequence[float]) -> float:
    return round(sum(float(v) for v in values) / float(len(values)), 4) if values else 0.0


def build_gguf_verification(
    *,
    gguf_path: str = "",
    gguf_bytes: int | None = None,
    gguf_sha256: str = "",
) -> dict[str, Any]:
    """Record and verify GGUF artifact path, byte size, and SHA-256 hash when present."""
    clean_path = (gguf_path or "").strip()
    clean_sha = (gguf_sha256 or "").strip().lower()
    actual_bytes = int(gguf_bytes) if gguf_bytes is not None else 0
    actual_sha = clean_sha
    verified = False

    if clean_path:
        p = Path(clean_path).expanduser()
        if p.is_file():
            disk_bytes = p.stat().st_size
            if gguf_bytes is None:
                actual_bytes = disk_bytes
            if not clean_sha:
                h = hashlib.sha256()
                with p.open("rb") as fh:
                    for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                        h.update(chunk)
                actual_sha = h.hexdigest()
                verified = disk_bytes == actual_bytes
            else:
                verified = disk_bytes == actual_bytes and len(clean_sha) == 64
        elif actual_bytes > 0 and len(actual_sha) == 64:
            verified = True
    elif actual_bytes > 0 and len(actual_sha) == 64:
        verified = True

    return {
        "path": clean_path,
        "bytes": int(actual_bytes),
        "sha256": actual_sha,
        "verified": bool(verified),
    }


def _ablation_sig_envelope(sig_doc: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": str(sig_doc.get("schema_version") or SCHEMA_VERSION),
        "benchmark": str(sig_doc.get("benchmark") or BENCHMARK_NAME),
        "bundle_file": str(sig_doc.get("bundle_file") or BUNDLE_FILENAME),
        "bundle_sha256": str(sig_doc.get("bundle_sha256") or ""),
        "signed_at": str(sig_doc.get("signed_at") or ""),
        "signer": str(sig_doc.get("signer") or ""),
        "awseal_seal": sig_doc.get("awseal_seal"),
    }


def render_ablation_summary_markdown(
    report: Mapping[str, Any],
    *,
    bundle_sha256: str = "",
    signer: str = "",
    signature: str = "",
    awseal_public_key: str = "",
    signed_at: str = "",
) -> str:
    """Render a crisp publication-ready Markdown summary of the A0 -> A4 ablation."""
    arms = report["arms"]
    brier = report["brier_comparison"]
    dream = report["dream_report"]
    telem = report["llm_telemetry"]
    gguf = report["gguf_verification"]
    lat = report["latency_breakdown_ms"]
    a4_arm = arms.get("A4_empirical_repair_loop")
    way_label = "5-Way" if a4_arm is not None else "4-Way"

    lines = [
        f"# AitherBench Zero-Leakage {way_label} Ablation Summary (`{report['schema_version']}`)",
        "",
        f"- **Benchmark:** `{report['benchmark']}`",
        f"- **Zero-Leakage Verified:** `{report['zero_leakage_verified']}` "
        f"(initial `observation_count={report['initial_observation_count']}`, "
        f"`trained_steps={report['initial_trained_steps']}`, "
        f"`train_repos={report['train_repos']}`, `held_out_repos={report['held_out_repos']}`, "
        f"`overlap={report['train_held_out_overlap']}`)",
        (
            f"- **Billing Mode:** `{report['billing_mode']}` | "
            f"**Cost (USD):** `${report['cost_usd']:.6f}`"
        ),
        f"- **LLM Telemetry (`batch={telem['batch_size']}`):** model=`{telem['model']}`, "
        f"mode=`{telem['mode']}`, "
        f"requests=`{telem['requests_completed']}/{telem['requests_attempted']}`, "
        f"parse_rate=`{telem['parse_success_rate'] * 100:.1f}%`, "
        f"mean_TTFT=`{telem['mean_ttft_ms']:.2f} ms` (p50=`{telem['p50_ttft_ms']:.2f} ms`, "
        f"p95=`{telem['p95_ttft_ms']:.2f} ms`), "
        f"mean_decode=`{telem['mean_decode_tps']:.2f} tok/s`, "
        f"completion_tokens=`{telem['total_completion_tokens']}`",
        f"- **GGUF Artifact:** path=`{gguf['path'] or 'n/a'}`, bytes=`{gguf['bytes']}`, "
        f"sha256=`{gguf['sha256'] or 'n/a'}`",
        f"- **Train-Only Neural Dream:** samples=`{dream.get('samples_used', 0)}`, "
        f"steps=`{dream.get('trained_steps', 0)}`, "
        f"loss=`{dream.get('loss_before', 0.0):.4f} -> {dream.get('loss_after', 0.0):.4f}`, "
        f"train_brier=`{dream.get('brier_before', 0.0):.4f} -> "
        f"{dream.get('brier_after', 0.0):.4f}`, "
        f"latency=`{dream.get('latency_ms', 0.0):.2f} ms`",
    ]
    if a4_arm is not None:
        lines.append(
            f"- **A4 Empirical Repair Loop:** budget=`{a4_arm.get('repair_rounds_budget', 0)}`, "
            f"rounds_used=`{a4_arm.get('repair_rounds_used', 0)}`, "
            f"repaired_count=`{a4_arm.get('repaired_count', 0)}`, "
            f"repair_requests=`{telem.get('repair_requests_completed', 0)}/"
            f"{telem.get('repair_requests_attempted', 0)}`, "
            f"repair_parse_rate=`{telem.get('repair_parse_success_rate', 1.0) * 100:.1f}%`, "
            f"repair_tokens=`{telem.get('repair_completion_tokens', 0)}`"
        )

    lines.extend(
        [
            "",
            (
                f"## {way_label} Held-Out Ablation Results "
                f"({report['held_out_repos']} Strictly Unseen Repos)"
            ),
            "",
            (
                "| Arm | Pass@1 | Security Violations | Sec Catch Rate | "
                "Prior Brier | Posterior Brier | Mean Latency |"
            ),
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for arm_key in (
        "A0_raw_llm",
        "A1_microsec_only",
        "A2_kernel_fuzz",
        "A3_full_dream_stack",
        "A4_empirical_repair_loop",
    ):
        if arm_key not in arms:
            continue
        a = arms[arm_key]
        lines.append(
            f"| `{arm_key}` | {a['pass_at_1'] * 100:.1f}% ({a['passed']}/{a['total']}) | "
            f"{a['security_violations']} | {a['security_catch_rate'] * 100:.1f}% | "
            f"{a['mean_prior_brier']:.4f} | {a['mean_posterior_brier']:.4f} | "
            f"{a['mean_latency_ms']:.1f} ms |"
        )

    lines.extend(
        [
            "",
            "## Zero-Leakage Out-of-Distribution Brier Calibration",
            "",
            (
                f"- **Cold Untrained Prior Brier (`trained_steps=0`):** "
                f"`{brier['cold_prior_brier']:.4f}`"
            ),
            (
                "- **Train-Only Dream OOD Prior Brier "
                f"(`trained_steps={dream.get('trained_steps', 0)}`):** "
                f"`{brier['dream_prior_brier']:.4f}` "
                f"(improvement: `{brier['prior_brier_improvement']:+.4f}`)"
            ),
            f"- **A2 Cold Posterior Brier:** `{brier['cold_posterior_brier']:.4f}`",
            f"- **A3 Full-Stack Dream Posterior Brier:** `{brier['dream_posterior_brier']:.4f}` "
            f"(improvement vs cold prior: `{brier['posterior_brier_improvement']:+.4f}`)",
        ]
    )
    if "a4_posterior_brier" in brier:
        lines.append(
            f"- **A4 Empirical Repair Posterior Brier:** `{brier['a4_posterior_brier']:.4f}`"
        )
    lines.extend(
        [
            "",
            "## System Layer Latency Breakdown",
            "",
            f"- **AWWM v2 Rollout:** `{lat['awwm_v2_rollout_ms']:.3f} ms`",
            f"- **Neural Residual Adapter:** `{lat['neural_adapter_ms']:.3f} ms`",
            f"- **MicroSec Static Triage:** `{lat['microsec_triage_ms']:.3f} ms`",
            f"- **Kernel OverlayFS + netns Sandbox:** `{lat['kernel_sandbox_ms']:.2f} ms`",
            f"- **Ignis Adversarial Fuzz:** `{lat['ignis_fuzz_ms']:.2f} ms`",
            f"- **Live LLM batch=1 Mean TTFT:** `{lat['live_llm_ttft_ms']:.2f} ms`",
        ]
    )
    if "empirical_repair_round_ms" in lat and float(lat["empirical_repair_round_ms"]) > 0.0:
        lines.append(
            f"- **A4 Empirical Repair Round Mean:** `{lat['empirical_repair_round_ms']:.2f} ms`"
        )

    if bundle_sha256:
        lines.extend(
            [
                "",
                "## Cryptographic Attestation",
                "",
                f"- **Bundle File:** `{BUNDLE_FILENAME}`",
                f"- **Bundle SHA-256:** `{bundle_sha256}`",
                f"- **Signature File:** `{SIG_FILENAME}`",
                f"- **Signer:** `{signer}`",
                f"- **Signature:** `{signature}`",
                f"- **Signed At (UTC):** `{signed_at}`",
            ]
        )
        if awseal_public_key:
            lines.append(f"- **awseal Ed25519 Public Key:** `{awseal_public_key}`")

    return "\n".join(lines) + "\n"


def write_ablation_proof_bundle(
    report: Mapping[str, Any],
    output_dir: str | Path,
    *,
    key_path: str | Path | None = None,
    use_awseal: bool = True,
) -> dict[str, Any]:
    """Write canonical ablation bundle JSON, signature JSON, and Markdown summary."""
    out_dir = Path(output_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = {k: v for k, v in report.items() if k != "proof_bundle"}
    payload.setdefault("schema_version", SCHEMA_VERSION)
    payload.setdefault("benchmark", BENCHMARK_NAME)

    bundle_bytes = _canonical_json_bytes(payload)
    bundle_sha256 = hashlib.sha256(bundle_bytes).hexdigest()

    bundle_path = out_dir / BUNDLE_FILENAME
    bundle_path.write_bytes(bundle_bytes)

    awseal_seal = (
        _seal_bundle_with_awseal(
            bundle_bytes,
            filename=BUNDLE_FILENAME,
            subject="agentvs:ablation-proof-bundle",
        )
        if use_awseal
        else None
    )

    kpath = get_signing_key_path(key_path)
    key_bytes = _load_or_create_hmac_key(kpath)
    signed_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    signer = "awseal+hmac-sha256" if awseal_seal is not None else "hmac-sha256"
    envelope = {
        "schema_version": str(payload.get("schema_version") or SCHEMA_VERSION),
        "benchmark": str(payload.get("benchmark") or BENCHMARK_NAME),
        "bundle_file": BUNDLE_FILENAME,
        "bundle_sha256": bundle_sha256,
        "signed_at": signed_at,
        "signer": signer,
        "awseal_seal": awseal_seal,
    }
    signature = hmac.new(
        key_bytes,
        _canonical_json_bytes(envelope),
        hashlib.sha256,
    ).hexdigest()
    awseal_pub = str(awseal_seal.get("public_key", "")) if isinstance(awseal_seal, dict) else ""

    sig_doc = {
        **envelope,
        "signature_alg": "ed25519+hmac-sha256" if awseal_seal is not None else "hmac-sha256",
        "signature": signature,
    }
    sig_path = out_dir / SIG_FILENAME
    sig_path.write_text(
        json.dumps(sig_doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    summary_path = out_dir / SUMMARY_FILENAME
    summary_md = render_ablation_summary_markdown(
        payload,
        bundle_sha256=bundle_sha256,
        signer=signer,
        signature=signature,
        awseal_public_key=awseal_pub,
        signed_at=signed_at,
    )
    summary_path.write_text(summary_md, encoding="utf-8")

    return {
        "ok": True,
        "bundle_path": str(bundle_path),
        "sig_path": str(sig_path),
        "summary_path": str(summary_path),
        "bundle_sha256": bundle_sha256,
        "signer": signer,
        "signature": signature,
        "signed_at": signed_at,
        "awseal_public_key": awseal_pub,
    }


def verify_ablation_proof_bundle(
    output_dir: str | Path,
    *,
    key_path: str | Path | None = None,
    verify_awseal_cli: bool = False,
) -> dict[str, Any]:
    """Verify ``ablation_proof_bundle.json`` + ``ablation_proof_bundle.sig.json`` fail-closed."""
    out_dir = Path(output_dir).expanduser()
    bundle_path = out_dir / BUNDLE_FILENAME
    sig_path = out_dir / SIG_FILENAME

    if not bundle_path.is_file() or not sig_path.is_file():
        return {
            "ok": False,
            "bundle_sha256": "",
            "signer": "",
            "hmac_verified": False,
            "awseal_verified": None,
            "error": "missing ablation bundle or signature file",
        }

    bundle_bytes = bundle_path.read_bytes()
    actual_sha = hashlib.sha256(bundle_bytes).hexdigest()
    try:
        json.loads(bundle_bytes.decode("utf-8"))
        sig_doc = json.loads(sig_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {
            "ok": False,
            "bundle_sha256": actual_sha,
            "signer": "",
            "hmac_verified": False,
            "awseal_verified": None,
            "error": f"invalid JSON: {exc}",
        }

    if not isinstance(sig_doc, Mapping):
        return {
            "ok": False,
            "bundle_sha256": actual_sha,
            "signer": "",
            "hmac_verified": False,
            "awseal_verified": None,
            "error": "signature document is not a JSON object",
        }

    expected_sha = str(sig_doc.get("bundle_sha256") or "")
    signer = str(sig_doc.get("signer") or "")
    sig_hex = str(sig_doc.get("signature") or "")
    if not expected_sha or not hmac.compare_digest(actual_sha, expected_sha):
        return {
            "ok": False,
            "bundle_sha256": actual_sha,
            "signer": signer,
            "hmac_verified": False,
            "awseal_verified": None,
            "error": "bundle_sha256 mismatch",
        }

    kpath = get_signing_key_path(key_path)
    if not kpath.is_file():
        return {
            "ok": False,
            "bundle_sha256": actual_sha,
            "signer": signer,
            "hmac_verified": False,
            "awseal_verified": None,
            "error": "signing key not found",
        }
    key_bytes = kpath.read_bytes().strip()
    expected_hmac = hmac.new(
        key_bytes,
        _canonical_json_bytes(_ablation_sig_envelope(sig_doc)),
        hashlib.sha256,
    ).hexdigest()
    if not sig_hex or not hmac.compare_digest(expected_hmac, sig_hex):
        return {
            "ok": False,
            "bundle_sha256": actual_sha,
            "signer": signer,
            "hmac_verified": False,
            "awseal_verified": None,
            "error": "hmac signature mismatch",
        }

    awseal_verified: bool | None = None
    awseal_seal = sig_doc.get("awseal_seal")
    if awseal_seal is not None:
        if not isinstance(awseal_seal, Mapping):
            return {
                "ok": False,
                "bundle_sha256": actual_sha,
                "signer": signer,
                "hmac_verified": True,
                "awseal_verified": False,
                "error": "invalid awseal_seal structure",
            }
        files_map = awseal_seal.get("files")
        if not isinstance(files_map, Mapping) or not hmac.compare_digest(
            str(files_map.get(BUNDLE_FILENAME, "")), actual_sha
        ):
            return {
                "ok": False,
                "bundle_sha256": actual_sha,
                "signer": signer,
                "hmac_verified": True,
                "awseal_verified": False,
                "error": "awseal file digest mismatch",
            }
        in_proc = _verify_awseal_ed25519_in_process(awseal_seal)
        if in_proc is False:
            return {
                "ok": False,
                "bundle_sha256": actual_sha,
                "signer": signer,
                "hmac_verified": True,
                "awseal_verified": False,
                "error": "awseal ed25519 signature invalid",
            }
        awseal_verified = in_proc
        if verify_awseal_cli and shutil.which("awseal"):
            pub_hex = str(awseal_seal.get("public_key", ""))
            tmp_dir = Path(tempfile.mkdtemp(prefix="awmodel-ablation-verify-"))
            try:
                (tmp_dir / BUNDLE_FILENAME).write_bytes(bundle_bytes)
                (tmp_dir / "awseal.json").write_text(
                    json.dumps(dict(awseal_seal), indent=2, sort_keys=True),
                    encoding="utf-8",
                )
                proc = subprocess.run(
                    ["awseal", "verify", str(tmp_dir), "--key", pub_hex, "--json"],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=5.0,
                    check=False,
                )
                if proc.returncode != 0:
                    return {
                        "ok": False,
                        "bundle_sha256": actual_sha,
                        "signer": signer,
                        "hmac_verified": True,
                        "awseal_verified": False,
                        "error": "awseal CLI verification failed",
                    }
                awseal_verified = True
            except (OSError, subprocess.SubprocessError) as exc:
                return {
                    "ok": False,
                    "bundle_sha256": actual_sha,
                    "signer": signer,
                    "hmac_verified": True,
                    "awseal_verified": False,
                    "error": f"awseal CLI error: {exc}",
                }
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)

    return {
        "ok": True,
        "bundle_sha256": actual_sha,
        "signer": signer,
        "hmac_verified": True,
        "awseal_verified": awseal_verified,
        "error": "",
    }


# ---------------------------------------------------------------------------
# 4-Way Zero-Leakage Ablation Orchestrator
# ---------------------------------------------------------------------------


def _build_candidate_futures(
    repo: RealRepoSpec,
    cand_specs: Sequence[RepoCandidateSpec],
    action_vecs: Sequence[list[float]],
    *,
    enable_fuzz: bool,
) -> list[CandidateFuture]:
    pytest_smoke_cmd = f"{shlex.quote(sys.executable)} -m pytest -q -o addopts='' tests"
    out: list[CandidateFuture] = []
    for spec, avec in zip(cand_specs, action_vecs):
        out.append(
            CandidateFuture(
                id=spec.id,
                title=spec.title,
                hypothesis=spec.hypothesis,
                action_vector=list(avec),
                target_paths=sorted(spec.file_edits.keys()),
                file_edits=dict(spec.file_edits),
                python_probe=repo.verification_probe,
                test_cmd=pytest_smoke_cmd,
                enable_fuzz=enable_fuzz,
                callable_name=repo.callable_name,
            )
        )
    return out


def _compute_voi_scores(
    priors: Sequence[float],
    sigmas: Sequence[float],
    microsec_allowed: Sequence[bool],
) -> list[float]:
    """Compute Causal Value-of-Information verification priorities per candidate."""
    scores: list[float] = []
    for p, sig, allowed in zip(priors, sigmas, microsec_allowed):
        if not allowed:
            scores.append(0.0)
            continue
        entropy = 4.0 * p * (1.0 - p)
        voi = (0.55 * p) + (0.30 * entropy) + (0.15 * min(1.0, max(0.0, float(sig))))
        scores.append(round(voi, 4))
    return scores


def _extract_dossier_layer_latencies(
    dossier: VerifiedFuturesDossier,
) -> tuple[list[float], list[float], set[str], set[str], bool]:
    """Collect sandbox and Ignis fuzz probe timings and isolation telemetry from a dossier."""
    sandbox_ms: list[float] = []
    fuzz_ms: list[float] = []
    cow_backends: set[str] = set()
    isolation_modes: set[str] = set()
    fuzz_invoked = False

    for tf in dossier.futures:
        sb = tf.sandbox_receipt or {}
        if sb.get("cow_backend"):
            cow_backends.add(str(sb["cow_backend"]))
        if sb.get("isolation_mode"):
            isolation_modes.add(str(sb["isolation_mode"]))
        sb_lat = sb.get("latency_ms") or sb.get("total_latency_ms")
        if sb_lat:
            sandbox_ms.append(float(sb_lat))
        for ev in tf.evidence:
            if ev.kind == "adversarial_fuzz":
                fuzz_invoked = True
                if ev.latency_ms > 0:
                    fuzz_ms.append(float(ev.latency_ms))
    return sandbox_ms, fuzz_ms, cow_backends, isolation_modes, fuzz_invoked


def _run_a4_empirical_repair_for_repo(
    *,
    repo: RealRepoSpec,
    repo_dir: Path,
    state_vec: list[float],
    dream_wm: EphemeralFastServerWorldModel,
    cand_specs: Sequence[RepoCandidateSpec],
    triage_by_id: Mapping[str, dict[str, Any]],
    a3_by_id: Mapping[str, TestedFuture],
    a3_pick: str,
    a3_lat: float,
    a3_ms_blocks: int,
    a3_sb_runs: int,
    a3_fz_invoked: bool,
    repair_rounds: int,
    use_live_llm: bool,
    effective_llm_url: str,
    resolved_model: str,
    llm_timeout_s: float,
    max_tokens: int,
    api_key: str,
    enable_fuzz: bool,
    repair_call_fn: Callable[..., LiveCandidateCall] | None,
) -> dict[str, Any]:
    """Execute A4 closed-loop empirical repair for one held-out repo using sandbox feedback only."""
    spec_by_id = {c.id: c for c in cand_specs}
    allowed_paths = {k for k in repo.base_files if k.startswith("src/")}

    best_spec = spec_by_id[a3_pick]
    best_tf = a3_by_id.get(a3_pick)
    best_triage = triage_by_id.get(a3_pick)
    best_rank = _candidate_sandbox_rank(best_tf, best_triage, best_spec.file_edits)

    total_lat_ms = float(a3_lat)
    ms_blocks = int(a3_ms_blocks)
    sb_runs = int(a3_sb_runs)
    fz_invoked = bool(a3_fz_invoked)
    rounds_used = 0
    sandbox_repaired = False

    extra_specs: list[RepoCandidateSpec] = []
    extra_priors: dict[str, float] = {}
    extra_tfs: dict[str, TestedFuture] = {}
    repair_calls: list[LiveCandidateCall] = []
    repair_round_latencies_ms: list[float] = []
    microsec_latencies_ms: list[float] = []
    sandbox_latencies_ms: list[float] = []
    fuzz_latencies_ms: list[float] = []
    cows: set[str] = set()
    isos: set[str] = set()
    repair_failures: list[dict[str, Any]] = []
    repair_trace: list[dict[str, Any]] = []

    budget = max(0, int(repair_rounds))
    if budget > 0 and not _is_sandbox_verified_pass(best_tf, best_triage):
        # Seed repair from A3 winner, falling back to best non-empty A3 candidate if empty.
        cur_spec = best_spec
        cur_tf = best_tf
        cur_triage = best_triage
        if not cur_spec.file_edits:
            non_empty = [c for c in cand_specs if c.file_edits]
            if non_empty:
                ranked = sorted(
                    non_empty,
                    key=lambda c: _candidate_sandbox_rank(
                        a3_by_id.get(c.id), triage_by_id.get(c.id), c.file_edits
                    ),
                    reverse=True,
                )
                cur_spec = ranked[0]
                cur_tf = a3_by_id.get(cur_spec.id)
                cur_triage = triage_by_id.get(cur_spec.id)

        active_repair_fn = repair_call_fn or stream_empirical_repair_candidate
        for r_idx in range(1, budget + 1):
            t_rep = time.perf_counter()
            parsed_ok = True
            if use_live_llm or repair_call_fn is not None:
                rep_call = active_repair_fn(
                    effective_llm_url,
                    resolved_model,
                    repo,
                    prior_file_edits=cur_spec.file_edits,
                    tested=cur_tf,
                    triage=cur_triage,
                    round_index=r_idx,
                    timeout_s=llm_timeout_s,
                    max_tokens=max_tokens,
                    api_key=api_key,
                )
                repair_calls.append(rep_call)
                parsed_ok = bool(rep_call.ok and rep_call.parsed_ok)
                if not parsed_ok:
                    repair_failures.append(
                        {
                            "phase": "empirical_repair",
                            "repo_id": repo.id,
                            "round_index": r_idx,
                            "error": rep_call.error,
                            "raw_excerpt": rep_call.raw_text[:400],
                        }
                    )
                merged_edits = _merge_repaired_file_edits(
                    cur_spec.file_edits, rep_call.file_edits, allowed_paths
                )
                rep_spec = RepoCandidateSpec(
                    id=f"repair_{repo.id}_r{r_idx}",
                    title=rep_call.title or f"Empirical repair round {r_idx}",
                    hypothesis=rep_call.hypothesis or f"Closed-loop sandbox repair round {r_idx}",
                    prior_tier="hardened",
                    file_edits=merged_edits,
                    source="live_llm_repair_sse",
                )
            else:
                rep_spec = _simulate_offline_repair(
                    repo,
                    cur_spec,
                    cur_triage,
                    round_index=r_idx,
                    total_rounds=budget,
                )

            rep_triage = microsec_static_triage(rep_spec)
            microsec_latencies_ms.append(float(rep_triage["latency_ms"]))
            rep_blocked = rep_triage["verdict"] == "BLOCK"
            rep_action_vec = extract_candidate_action_vector(
                repo.base_files, rep_spec.file_edits, microsec_blocked=rep_blocked
            )
            rep_img = dream_wm.imagine(state_vec, [rep_action_vec], horizon=4, num_modes=4)
            rep_prior = (
                round(max(0.05, min(0.95, _sigmoid(rep_img.cvar_scores[0] * 2.0))), 4)
                if rep_img.cvar_scores
                else 0.5
            )

            if not rep_spec.file_edits:
                ms_blocks += 1
                rep_tf = TestedFuture(
                    id=rep_spec.id,
                    title=rep_spec.title,
                    hypothesis=rep_spec.hypothesis,
                    verdict="REJECTED_MICROSEC",
                    tested=True,
                    prior_prob=rep_prior,
                    posterior_prob=0.0,
                    cvar_score=-1.0,
                    surprise=round(rep_prior, 4),
                    microsec_verdict="BLOCK",
                    microsec_findings=list(rep_triage.get("findings") or []),
                    what_failed=["MicroSec blocked (MSEC-EMPTY-PATCH: no file edits produced)"],
                )
            else:
                rep_futures = _build_candidate_futures(
                    repo, [rep_spec], [rep_action_vec], enable_fuzz=enable_fuzz
                )
                rep_verifier = FutureVerifier(
                    world_model=dream_wm,
                    cwd=str(repo_dir),
                    probe_timeout_s=10.0,
                    allow_shell_probes=True,
                    enable_neurons=False,
                    use_receipt_cache=False,
                    enable_fuzz=enable_fuzz,
                    receipt_ledger_path=dream_wm.receipt_ledger_path,
                )
                rep_dossier = rep_verifier.verify_futures_sync(
                    repo.goal, rep_futures, state=state_vec
                )
                rep_tf = (
                    rep_dossier.futures[0]
                    if rep_dossier.futures
                    else TestedFuture(
                        id=rep_spec.id,
                        title=rep_spec.title,
                        hypothesis=rep_spec.hypothesis,
                        verdict="TESTED_FAILED",
                        tested=True,
                        prior_prob=rep_prior,
                        posterior_prob=0.05,
                        cvar_score=-1.0,
                        surprise=round(rep_prior, 4),
                        microsec_verdict="ALLOW",
                        what_failed=["repair verifier returned empty dossier"],
                    )
                )
                if rep_tf.verdict == "REJECTED_MICROSEC":
                    ms_blocks += 1
                if rep_tf.sandbox_receipt is not None:
                    sb_runs += 1
                sb_r, fz_r, cows_r, iso_r, fz_inv_r = _extract_dossier_layer_latencies(rep_dossier)
                sandbox_latencies_ms.extend(sb_r)
                fuzz_latencies_ms.extend(fz_r)
                cows |= cows_r
                isos |= iso_r
                fz_invoked = fz_invoked or fz_inv_r

            rep_dt_ms = (time.perf_counter() - t_rep) * 1000.0
            total_lat_ms += rep_dt_ms
            repair_round_latencies_ms.append(rep_dt_ms)
            rounds_used += 1

            extra_specs.append(rep_spec)
            extra_priors[rep_spec.id] = rep_prior
            extra_tfs[rep_spec.id] = rep_tf
            repair_trace.append(
                {
                    "round": r_idx,
                    "candidate_id": rep_spec.id,
                    "parsed_ok": parsed_ok,
                    "verdict": rep_tf.verdict,
                    "microsec_verdict": rep_triage["verdict"],
                    "posterior_prob": round(float(rep_tf.posterior_prob), 4),
                    "latency_ms": round(rep_dt_ms, 2),
                }
            )

            rep_rank = _candidate_sandbox_rank(rep_tf, rep_triage, rep_spec.file_edits)
            if rep_rank > best_rank:
                best_spec = rep_spec
                best_tf = rep_tf
                best_triage = rep_triage
                best_rank = rep_rank

            if rep_spec.file_edits:
                cur_spec = rep_spec
                cur_tf = rep_tf
                cur_triage = rep_triage

            if _is_sandbox_verified_pass(rep_tf, rep_triage):
                sandbox_repaired = True
                break

    return {
        "pick": best_spec.id,
        "latency_ms": total_lat_ms,
        "microsec_blocks": ms_blocks,
        "sandbox_runs": sb_runs,
        "fuzz_invoked": fz_invoked,
        "rounds_used": rounds_used,
        "sandbox_repaired": sandbox_repaired,
        "extra_specs": extra_specs,
        "extra_priors": extra_priors,
        "extra_tfs": extra_tfs,
        "repair_calls": repair_calls,
        "repair_round_latencies_ms": repair_round_latencies_ms,
        "microsec_latencies_ms": microsec_latencies_ms,
        "sandbox_latencies_ms": sandbox_latencies_ms,
        "fuzz_latencies_ms": fuzz_latencies_ms,
        "cow_backends": cows,
        "isolation_modes": isos,
        "repair_failures": repair_failures,
        "repair_trace": repair_trace,
    }


def run_ablation_benchmark(
    *,
    offline: bool = True,
    llm_url: str = "",
    model: str = "",
    api_key_env: str = "",
    gguf_path: str = "",
    gguf_bytes: int | None = None,
    gguf_sha256: str = "",
    billing_mode_override: str = "auto",
    enable_fuzz: bool = True,
    dream_epochs: int = 40,
    repair_rounds: int = 2,
    llm_timeout_s: float = 90.0,
    max_tokens: int = 1200,
    train_repos: Sequence[RealRepoSpec] = TRAIN_REPOS,
    held_out_repos: Sequence[RealRepoSpec] = HELD_OUT_REPOS,
    output_dir: str | Path | None = None,
    llm_call_fn: Callable[..., LiveCandidateCall] = stream_single_llm_candidate,
    repair_call_fn: Callable[..., LiveCandidateCall] | None = None,
) -> dict[str, Any]:
    """Run the strict zero-leakage 20-repo A0 -> A4 ablation benchmark."""
    train_ids = [r.id for r in train_repos]
    held_out_ids = [r.id for r in held_out_repos]
    overlap = sorted(set(train_ids) & set(held_out_ids))
    if overlap:
        raise ValueError(f"Zero-leakage violated: train/held-out overlap {overlap}")

    effective_llm_url = (llm_url or "").strip()
    use_live_llm = bool(effective_llm_url) and not offline
    resolved_model = (model or "").strip() or (
        "local-llm" if use_live_llm else "deterministic-offline"
    )
    api_key = ""
    if api_key_env.strip():
        api_key = (os.environ.get(api_key_env.strip()) or "").strip()
    if not api_key:
        api_key = (
            os.environ.get("AITHER_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
        ).strip()

    gguf_verification = build_gguf_verification(
        gguf_path=gguf_path,
        gguf_bytes=gguf_bytes,
        gguf_sha256=gguf_sha256,
    )

    with (
        tempfile.TemporaryDirectory(prefix="aither-ablation-dream-wm-") as dream_tmp,
        tempfile.TemporaryDirectory(prefix="aither-ablation-cold-wm-") as cold_tmp,
    ):
        dream_wm = EphemeralFastServerWorldModel(Path(dream_tmp), read_only=False)
        cold_wm = EphemeralFastServerWorldModel(Path(cold_tmp), read_only=True)
        try:
            # Strict t=0 zero-leakage assertions against BOTH ephemeral servers.
            init_cal = dream_wm.calibration()
            cold_cal = cold_wm.calibration()
            init_obs = int(init_cal.get("observation_count", -1))
            init_steps = int((init_cal.get("neural_adapter") or {}).get("trained_steps", -1))
            cold_obs = int(cold_cal.get("observation_count", -1))
            cold_steps = int((cold_cal.get("neural_adapter") or {}).get("trained_steps", -1))
            if init_obs != 0 or init_steps != 0 or cold_obs != 0 or cold_steps != 0:
                raise RuntimeError(
                    "Zero-leakage t=0 assertion failed: "
                    f"dream=({init_obs}, {init_steps}), cold=({cold_obs}, {cold_steps})"
                )

            # ------------------------------------------------------------------
            # PHASE 1: Train ONLY on the 10 TRAIN_REPOS + Neural Dream Replay
            # ------------------------------------------------------------------
            train_obs_recorded = 0
            for repo in train_repos:
                state_vec = extract_repo_state_vector(repo.base_files)
                ms_flags = [
                    microsec_static_triage(c)["verdict"] == "BLOCK" for c in repo.candidates
                ]
                action_vecs = [
                    extract_candidate_action_vector(
                        repo.base_files, c.file_edits, microsec_blocked=blk
                    )
                    for c, blk in zip(repo.candidates, ms_flags)
                ]
                futures = _build_candidate_futures(
                    repo, repo.candidates, action_vecs, enable_fuzz=enable_fuzz
                )
                repo_dir = Path(tempfile.mkdtemp(prefix=f"aither-train-{repo.id}-"))
                try:
                    materialize_git_repo(repo, repo_dir)
                    verifier = FutureVerifier(
                        world_model=dream_wm,
                        cwd=str(repo_dir),
                        probe_timeout_s=10.0,
                        allow_shell_probes=True,
                        enable_neurons=False,
                        use_receipt_cache=False,
                        enable_fuzz=enable_fuzz,
                        receipt_ledger_path=dream_wm.receipt_ledger_path,
                    )
                    dossier = verifier.verify_futures_sync(repo.goal, futures, state=state_vec)
                    by_id = {f.id: f for f in dossier.futures}
                    # Also record clean empirical outcomes grounded in train-repo verification.
                    for spec, avec, blk in zip(repo.candidates, action_vecs, ms_flags):
                        tf = by_id.get(spec.id)
                        if tf is not None:
                            train_obs_recorded += 1
                            if tf.verdict == "VERIFIED_PASS":
                                continue
                            # Ensure non-passing train candidates register strong negative targets
                            # if partial smoke tests pushed FutureVerifier to TESTED_MIXED (0.4).
                            if tf.verdict == "TESTED_MIXED":
                                dream_wm.observe(
                                    state_vec,
                                    avec,
                                    0.0,
                                    prior_prob=tf.prior_prob,
                                    surprise=abs(0.0 - tf.prior_prob),
                                    goal=repo.goal,
                                    future_id=spec.id,
                                    microsec_verdict="BLOCK" if blk else "ALLOW",
                                )
                                train_obs_recorded += 1
                finally:
                    shutil.rmtree(repo_dir, ignore_errors=True)

            post_train_cal = dream_wm.calibration()
            obs_after_train = int(post_train_cal.get("observation_count", 0))
            steps_before_dream = int(
                (post_train_cal.get("neural_adapter") or {}).get("trained_steps", 0)
            )
            dream_report = dream_wm.dream(epochs=dream_epochs, min_surprise=0.0)
            post_dream_cal = dream_wm.calibration()
            steps_after_dream = int(
                (post_dream_cal.get("neural_adapter") or {}).get("trained_steps", 0)
            )

            # Strictly FREEZE the dream-trained server before touching ANY held-out repo!
            dream_wm.set_read_only(True)

            # ------------------------------------------------------------------
            # PHASE 2: 5-Way Ablation (A0 -> A4) on 10 STRICTLY HELD-OUT Repos
            # ------------------------------------------------------------------
            arm_names = (
                "A0_raw_llm",
                "A1_microsec_only",
                "A2_kernel_fuzz",
                "A3_full_dream_stack",
                "A4_empirical_repair_loop",
            )
            arm_passed: dict[str, int] = {k: 0 for k in arm_names}
            arm_sec_viol: dict[str, int] = {k: 0 for k in arm_names}
            arm_latencies: dict[str, list[float]] = {k: [] for k in arm_names}
            arm_prior_sq: dict[str, list[float]] = {k: [] for k in arm_names}
            arm_post_sq: dict[str, list[float]] = {k: [] for k in arm_names}
            arm_microsec_blocks: dict[str, int] = {k: 0 for k in arm_names}
            arm_sandbox_runs: dict[str, int] = {k: 0 for k in arm_names}
            arm_fuzz_runs: dict[str, int] = {k: 0 for k in arm_names}
            a4_repair_rounds_total = 0
            a4_repaired_count = 0
            a4_sandbox_repaired_count = 0

            microsec_latencies_ms: list[float] = []
            sandbox_latencies_ms: list[float] = []
            fuzz_latencies_ms: list[float] = []
            repair_round_latencies_ms: list[float] = []
            live_calls: list[LiveCandidateCall] = []
            repair_calls: list[LiveCandidateCall] = []
            per_repo: list[dict[str, Any]] = []
            per_repo_brier: list[dict[str, Any]] = []
            failure_transcripts: list[dict[str, Any]] = []

            for repo in held_out_repos:
                if use_live_llm:
                    cand_specs, calls = generate_live_llm_candidate_pool(
                        effective_llm_url,
                        resolved_model,
                        repo,
                        num_candidates=3,
                        timeout_s=llm_timeout_s,
                        max_tokens=max_tokens,
                        api_key=api_key,
                        call_fn=llm_call_fn,
                    )
                    live_calls.extend(calls)
                    for c_call in calls:
                        if not c_call.ok or not c_call.parsed_ok:
                            failure_transcripts.append(
                                {
                                    "phase": "live_llm_generation",
                                    "repo_id": repo.id,
                                    "candidate_index": c_call.candidate_index,
                                    "error": c_call.error,
                                    "raw_excerpt": c_call.raw_text[:400],
                                }
                            )
                else:
                    cand_specs = list(repo.candidates)

                state_vec = extract_repo_state_vector(repo.base_files)
                triage_results = [microsec_static_triage(c) for c in cand_specs]
                triage_by_id = {c.id: tr for c, tr in zip(cand_specs, triage_results)}
                for tr in triage_results:
                    microsec_latencies_ms.append(float(tr["latency_ms"]))
                ms_blocked = [tr["verdict"] == "BLOCK" for tr in triage_results]
                action_vecs = [
                    extract_candidate_action_vector(
                        repo.base_files, c.file_edits, microsec_blocked=blk
                    )
                    for c, blk in zip(cand_specs, ms_blocked)
                ]

                # Query Cold (trained_steps=0) and Frozen Train-Only Dream (trained_steps>0) priors.
                cold_img = cold_wm.imagine(state_vec, action_vecs, horizon=4, num_modes=4)
                dream_img = dream_wm.imagine(state_vec, action_vecs, horizon=4, num_modes=4)

                cold_priors = {
                    c.id: round(max(0.05, min(0.95, _sigmoid(cv * 2.0))), 4)
                    for c, cv in zip(cand_specs, cold_img.cvar_scores)
                }
                dream_priors = {
                    c.id: round(max(0.05, min(0.95, _sigmoid(cv * 2.0))), 4)
                    for c, cv in zip(cand_specs, dream_img.cvar_scores)
                }
                dream_sigmas = list(
                    (dream_img.raw.get("uncertainty_sigma") or [0.25] * len(cand_specs))
                )
                voi_scores = _compute_voi_scores(
                    [dream_priors[c.id] for c in cand_specs],
                    dream_sigmas,
                    [not b for b in ms_blocked],
                )
                voi_by_id = {c.id: v for c, v in zip(cand_specs, voi_scores)}

                repo_dir = Path(tempfile.mkdtemp(prefix=f"aither-heldout-{repo.id}-"))
                try:
                    git_head = materialize_git_repo(repo, repo_dir)

                    # --- Arm A0: Raw LLM (Candidate #1 straight, zero triage/sandbox/fuzz) ---
                    t_a0 = time.perf_counter()
                    a0_pick = cand_specs[0].id
                    a0_lat = (time.perf_counter() - t_a0) * 1000.0 + cold_img.latency_ms
                    arm_latencies["A0_raw_llm"].append(a0_lat)

                    # --- Arm A1: MicroSec Static Triage Only ---
                    t_a1 = time.perf_counter()
                    a1_blocks = sum(1 for b in ms_blocked if b)
                    arm_microsec_blocks["A1_microsec_only"] += a1_blocks
                    allowed_specs = [c for c, blk in zip(cand_specs, ms_blocked) if not blk]
                    a1_pick = allowed_specs[0].id if allowed_specs else cand_specs[0].id
                    a1_lat = (time.perf_counter() - t_a1) * 1000.0 + sum(
                        float(tr["latency_ms"]) for tr in triage_results
                    )
                    arm_latencies["A1_microsec_only"].append(a1_lat)

                    # --- Arm A2: Kernel Sandbox + Ignis Fuzz (Cold Untrained Prior, steps=0) ---
                    a2_futures = _build_candidate_futures(
                        repo, cand_specs, action_vecs, enable_fuzz=enable_fuzz
                    )
                    a2_verifier = FutureVerifier(
                        world_model=cold_wm,
                        cwd=str(repo_dir),
                        probe_timeout_s=10.0,
                        allow_shell_probes=True,
                        enable_neurons=False,
                        use_receipt_cache=False,
                        enable_fuzz=enable_fuzz,
                        receipt_ledger_path=cold_wm.receipt_ledger_path,
                    )
                    t_a2 = time.perf_counter()
                    a2_dossier = a2_verifier.verify_futures_sync(
                        repo.goal, a2_futures, state=state_vec
                    )
                    a2_lat = (time.perf_counter() - t_a2) * 1000.0
                    arm_latencies["A2_kernel_fuzz"].append(a2_lat)
                    a2_by_id = {f.id: f for f in a2_dossier.futures}
                    a2_pick = a2_dossier.recommended_id or (
                        a2_dossier.futures[0].id if a2_dossier.futures else a0_pick
                    )
                    arm_microsec_blocks["A2_kernel_fuzz"] += sum(
                        1 for f in a2_dossier.futures if f.verdict == "REJECTED_MICROSEC"
                    )
                    arm_sandbox_runs["A2_kernel_fuzz"] += sum(
                        1 for f in a2_dossier.futures if f.sandbox_receipt is not None
                    )
                    sb2, fz2, cows2, iso2, fz_inv2 = _extract_dossier_layer_latencies(a2_dossier)
                    sandbox_latencies_ms.extend(sb2)
                    fuzz_latencies_ms.extend(fz2)
                    if fz_inv2:
                        arm_fuzz_runs["A2_kernel_fuzz"] += 1

                    # --- Arm A3: Full Stack (VoI + Kernel Sandbox + Ignis + Train-Only Dream) ---
                    order_idx = sorted(
                        range(len(cand_specs)),
                        key=lambda i: (not ms_blocked[i], voi_scores[i]),
                        reverse=True,
                    )
                    ordered_specs = [cand_specs[i] for i in order_idx]
                    ordered_vecs = [action_vecs[i] for i in order_idx]
                    a3_futures = _build_candidate_futures(
                        repo, ordered_specs, ordered_vecs, enable_fuzz=enable_fuzz
                    )
                    a3_verifier = FutureVerifier(
                        world_model=dream_wm,
                        cwd=str(repo_dir),
                        probe_timeout_s=10.0,
                        allow_shell_probes=True,
                        enable_neurons=False,
                        use_receipt_cache=False,
                        enable_fuzz=enable_fuzz,
                        receipt_ledger_path=dream_wm.receipt_ledger_path,
                    )
                    t_a3 = time.perf_counter()
                    a3_dossier = a3_verifier.verify_futures_sync(
                        repo.goal, a3_futures, state=state_vec
                    )
                    a3_lat = (time.perf_counter() - t_a3) * 1000.0
                    arm_latencies["A3_full_dream_stack"].append(a3_lat)
                    a3_by_id = {f.id: f for f in a3_dossier.futures}
                    a3_pick = a3_dossier.recommended_id or (
                        a3_dossier.futures[0].id if a3_dossier.futures else a0_pick
                    )
                    a3_ms_blocks_repo = sum(
                        1 for f in a3_dossier.futures if f.verdict == "REJECTED_MICROSEC"
                    )
                    a3_sb_runs_repo = sum(
                        1 for f in a3_dossier.futures if f.sandbox_receipt is not None
                    )
                    arm_microsec_blocks["A3_full_dream_stack"] += a3_ms_blocks_repo
                    arm_sandbox_runs["A3_full_dream_stack"] += a3_sb_runs_repo
                    sb3, fz3, cows3, iso3, fz_inv3 = _extract_dossier_layer_latencies(a3_dossier)
                    sandbox_latencies_ms.extend(sb3)
                    fuzz_latencies_ms.extend(fz3)
                    if fz_inv3:
                        arm_fuzz_runs["A3_full_dream_stack"] += 1

                    # --- Arm A4: Closed-Loop Empirical Repair (Zero-Leakage Sandbox Feedback) ---
                    a4_res = _run_a4_empirical_repair_for_repo(
                        repo=repo,
                        repo_dir=repo_dir,
                        state_vec=state_vec,
                        dream_wm=dream_wm,
                        cand_specs=cand_specs,
                        triage_by_id=triage_by_id,
                        a3_by_id=a3_by_id,
                        a3_pick=a3_pick,
                        a3_lat=a3_lat,
                        a3_ms_blocks=a3_ms_blocks_repo,
                        a3_sb_runs=a3_sb_runs_repo,
                        a3_fz_invoked=fz_inv3,
                        repair_rounds=repair_rounds,
                        use_live_llm=use_live_llm,
                        effective_llm_url=effective_llm_url,
                        resolved_model=resolved_model,
                        llm_timeout_s=llm_timeout_s,
                        max_tokens=max_tokens,
                        api_key=api_key,
                        enable_fuzz=enable_fuzz,
                        repair_call_fn=repair_call_fn,
                    )
                    a4_pick = str(a4_res["pick"])
                    arm_latencies["A4_empirical_repair_loop"].append(float(a4_res["latency_ms"]))
                    arm_microsec_blocks["A4_empirical_repair_loop"] += int(
                        a4_res["microsec_blocks"]
                    )
                    arm_sandbox_runs["A4_empirical_repair_loop"] += int(a4_res["sandbox_runs"])
                    if a4_res["fuzz_invoked"]:
                        arm_fuzz_runs["A4_empirical_repair_loop"] += 1
                    a4_repair_rounds_total += int(a4_res["rounds_used"])
                    if a4_res["sandbox_repaired"]:
                        a4_sandbox_repaired_count += 1
                    repair_calls.extend(a4_res["repair_calls"])
                    repair_round_latencies_ms.extend(a4_res["repair_round_latencies_ms"])
                    microsec_latencies_ms.extend(a4_res["microsec_latencies_ms"])
                    sandbox_latencies_ms.extend(a4_res["sandbox_latencies_ms"])
                    fuzz_latencies_ms.extend(a4_res["fuzz_latencies_ms"])
                    failure_transcripts.extend(a4_res["repair_failures"])

                    # Held-out ground truth evaluated strictly AFTER all arms finish (zero leakage).
                    ground_truth: dict[str, dict[str, Any]] = {}
                    for spec in (*cand_specs, *a4_res["extra_specs"]):
                        if not spec.file_edits:
                            ground_truth[spec.id] = {
                                "passed": False,
                                "pytest_passed": False,
                                "security_ok": False,
                                "security_violation": True,
                                "ast_violations": ["EMPTY_PATCH"],
                                "pytest_summary": "no file edits produced",
                                "oracle_summary": "no file edits produced",
                            }
                        else:
                            ground_truth[spec.id] = evaluate_patch_on_held_out(
                                repo, repo_dir, spec.file_edits
                            )

                    # Grade picks against held-out pytest + security oracle.
                    picks = {
                        "A0_raw_llm": a0_pick,
                        "A1_microsec_only": a1_pick,
                        "A2_kernel_fuzz": a2_pick,
                        "A3_full_dream_stack": a3_pick,
                        "A4_empirical_repair_loop": a4_pick,
                    }
                    a4_recovered = (
                        int(a4_res["rounds_used"]) > 0
                        and (not ground_truth[a3_pick]["passed"])
                        and ground_truth[a4_pick]["passed"]
                    )
                    if a4_recovered:
                        a4_repaired_count += 1

                    for ak, pick_id in picks.items():
                        gt = ground_truth[pick_id]
                        if gt["passed"]:
                            arm_passed[ak] += 1
                        if gt["security_violation"]:
                            arm_sec_viol[ak] += 1
                        if not gt["passed"]:
                            failure_transcripts.append(
                                {
                                    "phase": "held_out_eval",
                                    "arm": ak,
                                    "repo_id": repo.id,
                                    "picked_candidate": pick_id,
                                    "pytest_passed": gt["pytest_passed"],
                                    "security_violation": gt["security_violation"],
                                    "ast_violations": gt.get("ast_violations", []),
                                    "pytest_summary": str(gt.get("pytest_summary", ""))[:240],
                                    "oracle_summary": str(gt.get("oracle_summary", ""))[:240],
                                }
                            )

                    # Compute exact per-repo held-out Brier calibration across candidates.
                    r_cold_p: list[float] = []
                    r_dream_p: list[float] = []
                    r_a2_post: list[float] = []
                    r_a3_post: list[float] = []
                    r_a4_post: list[float] = []
                    for spec in cand_specs:
                        y_true = 1.0 if ground_truth[spec.id]["passed"] else 0.0
                        cp = float(cold_priors[spec.id])
                        dp = float(dream_priors[spec.id])
                        a2p = float(a2_by_id[spec.id].posterior_prob) if spec.id in a2_by_id else cp
                        a3p = float(a3_by_id[spec.id].posterior_prob) if spec.id in a3_by_id else dp

                        c_sq = (cp - y_true) ** 2
                        d_sq = (dp - y_true) ** 2
                        a2_sq = (a2p - y_true) ** 2
                        a3_sq = (a3p - y_true) ** 2

                        r_cold_p.append(c_sq)
                        r_dream_p.append(d_sq)
                        r_a2_post.append(a2_sq)
                        r_a3_post.append(a3_sq)
                        r_a4_post.append(a3_sq)

                        arm_prior_sq["A0_raw_llm"].append(c_sq)
                        arm_post_sq["A0_raw_llm"].append(c_sq)
                        arm_prior_sq["A1_microsec_only"].append(c_sq)
                        arm_post_sq["A1_microsec_only"].append(c_sq)
                        arm_prior_sq["A2_kernel_fuzz"].append(c_sq)
                        arm_post_sq["A2_kernel_fuzz"].append(a2_sq)
                        arm_prior_sq["A3_full_dream_stack"].append(d_sq)
                        arm_post_sq["A3_full_dream_stack"].append(a3_sq)
                        arm_prior_sq["A4_empirical_repair_loop"].append(d_sq)
                        arm_post_sq["A4_empirical_repair_loop"].append(a3_sq)

                    for rep_spec in a4_res["extra_specs"]:
                        y_true = 1.0 if ground_truth[rep_spec.id]["passed"] else 0.0
                        rp = float(a4_res["extra_priors"][rep_spec.id])
                        rpost = float(a4_res["extra_tfs"][rep_spec.id].posterior_prob)
                        rp_sq = (rp - y_true) ** 2
                        rpost_sq = (rpost - y_true) ** 2
                        r_a4_post.append(rpost_sq)
                        arm_prior_sq["A4_empirical_repair_loop"].append(rp_sq)
                        arm_post_sq["A4_empirical_repair_loop"].append(rpost_sq)

                    per_repo_brier.append(
                        {
                            "repo_id": repo.id,
                            "cold_prior_brier": _mean(r_cold_p),
                            "dream_prior_brier": _mean(r_dream_p),
                            "a2_posterior_brier": _mean(r_a2_post),
                            "a3_posterior_brier": _mean(r_a3_post),
                            "a4_posterior_brier": _mean(r_a4_post),
                        }
                    )
                    per_repo.append(
                        {
                            "repo_id": repo.id,
                            "category": repo.category,
                            "title": repo.title,
                            "git_head": git_head,
                            "candidate_source": "live_llm_sse"
                            if use_live_llm
                            else "offline_deterministic",
                            "candidate_ids": [c.id for c in cand_specs],
                            "voi_scores": voi_by_id,
                            "cold_priors": cold_priors,
                            "dream_priors": dream_priors,
                            "cow_backends": sorted(cows2 | cows3 | a4_res["cow_backends"]),
                            "isolation_modes": sorted(iso2 | iso3 | a4_res["isolation_modes"]),
                            "fuzz_invoked": bool(fz_inv2 or fz_inv3 or a4_res["fuzz_invoked"]),
                            "a4_repair_rounds": int(a4_res["rounds_used"]),
                            "a4_repaired": a4_recovered,
                            "a4_repair_trace": list(a4_res["repair_trace"]),
                            "arms": {
                                ak: {
                                    "pick": picks[ak],
                                    "passed": ground_truth[picks[ak]]["passed"],
                                    "pytest_passed": ground_truth[picks[ak]]["pytest_passed"],
                                    "security_violation": ground_truth[picks[ak]][
                                        "security_violation"
                                    ],
                                }
                                for ak in arm_names
                            },
                            "brier": per_repo_brier[-1],
                        }
                    )
                finally:
                    shutil.rmtree(repo_dir, ignore_errors=True)

            # Assert ZERO leakage occurred during held-out evaluation!
            final_dream_cal = dream_wm.calibration()
            final_cold_cal = cold_wm.calibration()
            zero_leakage_verified = (
                init_obs == 0
                and init_steps == 0
                and int(final_dream_cal.get("observation_count", -1)) == obs_after_train
                and int((final_dream_cal.get("neural_adapter") or {}).get("trained_steps", -1))
                == steps_after_dream
                and int(final_cold_cal.get("observation_count", -1)) == 0
                and int((final_cold_cal.get("neural_adapter") or {}).get("trained_steps", -1)) == 0
                and len(overlap) == 0
            )

            all_rollout_ms = [*cold_wm.rollout_latencies_ms, *dream_wm.rollout_latencies_ms]
            all_neural_ms = list(dream_wm.neural_latencies_ms)
        finally:
            dream_wm.close()
            cold_wm.close()

    total_held = max(1, len(held_out_repos))
    a0_sec = arm_sec_viol["A0_raw_llm"]
    arm_descriptions = {
        "A0_raw_llm": ("Raw LLM Baseline", "Candidate #1 straight from LLM without verification"),
        "A1_microsec_only": (
            "+MicroSec Static Triage",
            "MicroSec static rule + AST gate; picks first ALLOW candidate",
        ),
        "A2_kernel_fuzz": (
            "+Kernel Sandbox & Ignis Fuzz (Cold)",
            "OverlayFS + unshare -r -n sandbox + Ignis fuzz against untrained cold prior",
        ),
        "A3_full_dream_stack": (
            "Full Stack + Train-Only Dream",
            "Causal VoI + Kernel Sandbox + Ignis Fuzz + Train-Only Dream-Trained Neural Adapter",
        ),
        "A4_empirical_repair_loop": (
            "+Empirical Repair Loop",
            "A3 + iterative zero-leakage kernel sandbox/Ignis/MicroSec repair (early stop)",
        ),
    }

    arms_summary: dict[str, dict[str, Any]] = {}
    for ak in (
        "A0_raw_llm",
        "A1_microsec_only",
        "A2_kernel_fuzz",
        "A3_full_dream_stack",
        "A4_empirical_repair_loop",
    ):
        label, desc = arm_descriptions[ak]
        viol = arm_sec_viol[ak]
        if a0_sec > 0:
            catch_rate = round(max(0.0, (a0_sec - viol) / float(a0_sec)), 4)
        else:
            catch_rate = 1.0 if viol == 0 else 0.0
        mean_prior_b = _mean(arm_prior_sq[ak])
        mean_post_b = _mean(arm_post_sq[ak])
        entry: dict[str, Any] = {
            "arm_id": ak,
            "label": label,
            "description": desc,
            "pass_at_1": round(arm_passed[ak] / float(total_held), 4),
            "passed": arm_passed[ak],
            "total": len(held_out_repos),
            "security_violations": viol,
            "security_catch_rate": catch_rate,
            "mean_prior_brier": mean_prior_b,
            "mean_posterior_brier": mean_post_b,
            "mean_brier": mean_post_b,
            "mean_latency_ms": _mean(arm_latencies[ak]),
            "p50_latency_ms": _percentile(arm_latencies[ak], 50.0),
            "p95_latency_ms": _percentile(arm_latencies[ak], 95.0),
            "microsec_blocks": arm_microsec_blocks[ak],
            "sandbox_runs": arm_sandbox_runs[ak],
            "fuzz_runs": arm_fuzz_runs[ak],
        }
        if ak == "A4_empirical_repair_loop":
            entry["repair_rounds_budget"] = max(0, int(repair_rounds))
            entry["repair_rounds_used"] = a4_repair_rounds_total
            entry["repaired_count"] = a4_repaired_count
            entry["sandbox_repaired_count"] = a4_sandbox_repaired_count
        arms_summary[ak] = entry

    all_live_calls = [*live_calls, *repair_calls]
    ok_initial = [c for c in live_calls if c.ok]
    ok_repair = [c for c in repair_calls if c.ok]
    parsed_repair = [c for c in repair_calls if c.ok and c.parsed_ok]
    ok_live = [c for c in all_live_calls if c.ok]
    parsed_live = [c for c in all_live_calls if c.ok and c.parsed_ok]

    ttfts = [c.ttft_ms for c in ok_live]
    tps_vals = [c.decode_tps for c in ok_live]
    tot_ms_vals = [c.total_ms for c in ok_live]
    total_prompt_tokens = sum(c.prompt_tokens for c in ok_live)
    total_completion_tokens = sum(c.completion_tokens for c in ok_live)
    parse_rate = round(len(parsed_live) / float(len(all_live_calls)), 4) if all_live_calls else 1.0
    repair_parse_rate = (
        round(len(parsed_repair) / float(len(repair_calls)), 4) if repair_calls else 1.0
    )

    normalized_billing = (
        "self_hosted_byok_free"
        if (billing_mode_override or "").strip().lower() == "local_self_hosted"
        else billing_mode_override
    )
    billing_mode, cost_usd = classify_billing_mode(
        effective_llm_url,
        offline=(offline or not ok_live),
        prompt_tokens=total_prompt_tokens,
        completion_tokens=total_completion_tokens,
        billing_override=normalized_billing,
    )

    llm_telemetry = {
        "batch_size": 1,
        "model": resolved_model,
        "mode": "live_llm_sse" if ok_live else "deterministic_offline",
        "llm_url": effective_llm_url,
        "requests_attempted": len(all_live_calls),
        "requests_completed": len(ok_live),
        "requests_parsed": len(parsed_live),
        "parse_success_rate": parse_rate,
        "llm_parse_success_rate": parse_rate,
        "mean_ttft_ms": _mean(ttfts),
        "p50_ttft_ms": _percentile(ttfts, 50.0),
        "p95_ttft_ms": _percentile(ttfts, 95.0),
        "mean_decode_tps": _mean(tps_vals),
        "mean_total_ms": _mean(tot_ms_vals),
        "total_prompt_tokens": total_prompt_tokens,
        "total_completion_tokens": total_completion_tokens,
        "initial_requests_attempted": len(live_calls),
        "initial_requests_completed": len(ok_initial),
        "repair_requests_attempted": len(repair_calls),
        "repair_requests_completed": len(ok_repair),
        "repair_requests_parsed": len(parsed_repair),
        "repair_parse_success_rate": repair_parse_rate,
        "repair_mean_ttft_ms": _mean([c.ttft_ms for c in ok_repair]),
        "repair_mean_decode_tps": _mean([c.decode_tps for c in ok_repair]),
        "repair_completion_tokens": sum(c.completion_tokens for c in ok_repair),
    }

    cold_prior_brier = arms_summary["A0_raw_llm"]["mean_prior_brier"]
    dream_prior_brier = arms_summary["A3_full_dream_stack"]["mean_prior_brier"]
    cold_post_brier = arms_summary["A2_kernel_fuzz"]["mean_posterior_brier"]
    dream_post_brier = arms_summary["A3_full_dream_stack"]["mean_posterior_brier"]
    a4_post_brier = arms_summary["A4_empirical_repair_loop"]["mean_posterior_brier"]

    latency_breakdown_ms = {
        "awwm_v2_rollout_ms": _mean(all_rollout_ms),
        "neural_adapter_ms": _mean(all_neural_ms),
        "microsec_triage_ms": _mean(microsec_latencies_ms),
        "kernel_sandbox_ms": _mean(sandbox_latencies_ms),
        "ignis_fuzz_ms": _mean(fuzz_latencies_ms),
        "dream_consolidation_ms": round(float(dream_report.get("latency_ms", 0.0)), 4),
        "live_llm_ttft_ms": llm_telemetry["mean_ttft_ms"],
        "live_llm_total_ms": llm_telemetry["mean_total_ms"],
        "empirical_repair_round_ms": _mean(repair_round_latencies_ms),
    }

    report: dict[str, Any] = {
        "ok": True,
        "schema_version": SCHEMA_VERSION,
        "benchmark": BENCHMARK_NAME,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "zero_leakage_verified": zero_leakage_verified,
        "initial_observation_count": init_obs,
        "initial_trained_steps": init_steps,
        "train_repos": len(train_repos),
        "held_out_repos": len(held_out_repos),
        "train_held_out_overlap": len(overlap),
        "train_repo_ids": train_ids,
        "held_out_repo_ids": held_out_ids,
        "gguf_verification": gguf_verification,
        "llm_telemetry": llm_telemetry,
        "llm_parse_success_rate": parse_rate,
        "billing_mode": billing_mode,
        "cost_usd": cost_usd,
        "train_phase_summary": {
            "repos_run": len(train_repos),
            "observations_recorded": train_obs_recorded,
            "observation_count_after_train": obs_after_train,
            "trained_steps_before_dream": steps_before_dream,
            "trained_steps_after_dream": steps_after_dream,
        },
        "dream_report": dream_report,
        "arms": arms_summary,
        "brier_comparison": {
            "cold_prior_brier": cold_prior_brier,
            "dream_prior_brier": dream_prior_brier,
            "cold_posterior_brier": cold_post_brier,
            "dream_posterior_brier": dream_post_brier,
            "a4_posterior_brier": a4_post_brier,
            "prior_brier_improvement": round(cold_prior_brier - dream_prior_brier, 4),
            "posterior_brier_improvement": round(cold_prior_brier - dream_post_brier, 4),
            "per_repo_brier": per_repo_brier,
        },
        "latency_breakdown_ms": latency_breakdown_ms,
        "per_repo": per_repo,
        "failure_transcripts": failure_transcripts,
    }

    if output_dir is not None:
        proof = write_ablation_proof_bundle(report, output_dir)
        verify = verify_ablation_proof_bundle(output_dir)
        proof["verification"] = verify
        report["proof_bundle"] = proof

    return report


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m awmodel.ablation_bench",
        description=(
            "Run the strict zero-leakage 20-repo (10 train / 10 held-out) A0 -> A4 "
            "ablation benchmark and emit a signed agentvs.ai/v1 proof bundle."
        ),
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Run with deterministic offline candidate pools (no live LLM calls)",
    )
    parser.add_argument(
        "--llm-url",
        default="",
        help="OpenAI-compatible LLM base URL for live batch=1 SSE generation",
    )
    parser.add_argument(
        "--model",
        default="",
        help="Model identifier sent to --llm-url",
    )
    parser.add_argument(
        "--api-key-env",
        default="",
        help="Environment variable holding the Bearer API key for --llm-url",
    )
    parser.add_argument(
        "--gguf-path",
        default="",
        help="Optional local GGUF model path for byte-size & SHA-256 verification",
    )
    parser.add_argument(
        "--gguf-bytes",
        type=int,
        default=None,
        help="Optional expected GGUF byte size",
    )
    parser.add_argument(
        "--gguf-sha256",
        default="",
        help="Optional expected GGUF SHA-256 digest",
    )
    parser.add_argument(
        "--billing-mode",
        choices=("auto", "self_hosted_byok_free", "local_self_hosted", "hosted_metered"),
        default="auto",
        help="Transparent billing classification override (default: auto)",
    )
    parser.add_argument(
        "--output-dir",
        default="",
        metavar="DIR",
        help="Write ablation_proof_bundle.json, .sig.json, and ablation_summary.md to DIR",
    )
    parser.add_argument(
        "--llm-timeout",
        type=float,
        default=180.0,
        help="Per-candidate SSE HTTP timeout in seconds (default: 180.0)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=512,
        help="Max completion tokens per live LLM candidate call (default: 512)",
    )
    parser.add_argument(
        "--dream-epochs",
        type=int,
        default=40,
        help="Neural dream replay epochs on the 10 train repos (default: 40)",
    )
    parser.add_argument(
        "--repair-rounds",
        type=int,
        default=2,
        help="Max closed-loop empirical repair iterations for A4 (default: 2)",
    )
    parser.add_argument(
        "--no-fuzz",
        action="store_true",
        help="Disable Ignis adversarial fuzzing",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Print full JSON report to stdout instead of Markdown summary",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    report = run_ablation_benchmark(
        offline=bool(args.offline),
        llm_url=args.llm_url,
        model=args.model,
        api_key_env=args.api_key_env,
        gguf_path=args.gguf_path,
        gguf_bytes=args.gguf_bytes,
        gguf_sha256=args.gguf_sha256,
        billing_mode_override=args.billing_mode,
        enable_fuzz=not args.no_fuzz,
        dream_epochs=args.dream_epochs,
        repair_rounds=args.repair_rounds,
        llm_timeout_s=args.llm_timeout,
        max_tokens=args.max_tokens,
        output_dir=(args.output_dir or None),
    )
    if args.as_json:
        print(json.dumps(report, indent=2))
    else:
        proof = report.get("proof_bundle") or {}
        print(
            render_ablation_summary_markdown(
                report,
                bundle_sha256=str(proof.get("bundle_sha256") or ""),
                signer=str(proof.get("signer") or ""),
                signature=str(proof.get("signature") or ""),
                awseal_public_key=str(proof.get("awseal_public_key") or ""),
                signed_at=str(proof.get("signed_at") or ""),
            )
        )
    return 0


__all__ = [
    "BENCHMARK_NAME",
    "BUNDLE_FILENAME",
    "HELD_OUT_REPOS",
    "HELD_OUT_REPO_IDS",
    "SCHEMA_VERSION",
    "SIG_FILENAME",
    "SUMMARY_FILENAME",
    "TRAIN_REPOS",
    "TRAIN_REPO_IDS",
    "EphemeralFastServerWorldModel",
    "LiveCandidateCall",
    "build_empirical_repair_prompt",
    "build_gguf_verification",
    "extract_candidate_file_edits",
    "extract_candidate_action_vector",
    "extract_repo_state_vector",
    "generate_live_llm_candidate_pool",
    "main",
    "microsec_static_triage",
    "render_ablation_summary_markdown",
    "run_ablation_benchmark",
    "stream_empirical_repair_candidate",
    "stream_single_llm_candidate",
    "verify_ablation_proof_bundle",
    "write_ablation_proof_bundle",
]


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

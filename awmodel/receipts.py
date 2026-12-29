"""Signed empirical receipt cache (awseal Ed25519 + HMAC-SHA256 fallback).

Content-addresses each candidate verification by::

    sha256(goal + tree_fingerprint + candidate_payload)

Receipts are stored as append-only JSONL in ``~/.aither/receipts/ledger.jsonl``
(overridable via ``AITHER_RECEIPT_LEDGER``) and signed with an auto-created
``0o600`` key at ``~/.aither/receipts/signing.key`` (plus an authentic ``awseal``
Ed25519 attestation seal whenever the ``awseal`` CLI and its signing key are
available). Cache hits verify signatures in-process in sub-millisecond time and
fail closed on any tampering.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import secrets
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

logger = logging.getLogger("awmodel.receipts")

RECEIPT_VERSION = 1

_IGNORED_FINGERPRINT_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        "node_modules",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".worktrees",
        "dist",
        "build",
    }
)
_MAX_FINGERPRINT_FILES = 150
_MAX_FINGERPRINT_FILE_BYTES = 512 * 1024


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def get_ledger_path(ledger_path: str | Path | None = None) -> Path:
    """Resolve the signed receipt ledger JSONL path."""
    if ledger_path is not None:
        return Path(ledger_path).expanduser()
    env = (os.environ.get("AITHER_RECEIPT_LEDGER") or "").strip()
    if env:
        return Path(env).expanduser()
    return Path.home() / ".aither" / "receipts" / "ledger.jsonl"


def get_signing_key_path(key_path: str | Path | None = None) -> Path:
    """Resolve the HMAC-SHA256 receipt signing key path."""
    if key_path is not None:
        return Path(key_path).expanduser()
    env = (os.environ.get("AITHER_RECEIPT_KEY") or "").strip()
    if env:
        return Path(env).expanduser()
    return Path.home() / ".aither" / "receipts" / "signing.key"


def _load_or_create_hmac_key(key_path: Path) -> bytes:
    """Load or auto-create a 0o600 signing key (never falls back to a hardcoded secret)."""
    if key_path.is_file():
        raw = key_path.read_bytes().strip()
        if raw:
            return raw
    key_path.parent.mkdir(parents=True, exist_ok=True)
    secret_bytes = secrets.token_hex(32).encode("ascii")
    fd = os.open(str(key_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, secret_bytes + b"\n")
    finally:
        os.close(fd)
    try:
        os.chmod(key_path, 0o600)
    except OSError as exc:
        logger.debug("chmod 0600 on %s skipped: %s", key_path, exc)
    return secret_bytes


def compute_tree_fingerprint(
    cwd: str,
    target_paths: Sequence[str] = (),
    extra_paths: Sequence[str] = (),
) -> str:
    """Compute a fast deterministic SHA-256 fingerprint of relevant files under ``cwd``."""
    root = Path(cwd).resolve()
    h = hashlib.sha256()
    if not root.exists():
        h.update(b"missing")
        return h.hexdigest()

    explicit: list[Path] = []
    for rel in list(target_paths) + list(extra_paths):
        if not rel or ".." in Path(rel).parts:
            continue
        p = Path(rel) if os.path.isabs(rel) else (root / rel)
        if p.is_file():
            explicit.append(p)

    # Walk bounded local workspace files for small directories (tests / packages),
    # stopping early on huge trees so lookups remain fast.
    collected: dict[str, Path] = {}
    for p in explicit:
        try:
            key = p.resolve().relative_to(root).as_posix()
        except ValueError:
            key = str(p)
        collected[key] = p

    overflow = False
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in sorted(dirnames) if d not in _IGNORED_FINGERPRINT_DIRS]
        cur = Path(dirpath)
        for fname in sorted(filenames):
            if len(collected) >= _MAX_FINGERPRINT_FILES:
                overflow = True
                break
            fp = cur / fname
            if fp.is_symlink() or not fp.is_file():
                continue
            try:
                rel_key = fp.relative_to(root).as_posix()
            except ValueError:
                continue
            collected.setdefault(rel_key, fp)
        if overflow:
            break

    for rel_key in sorted(collected):
        fp = collected[rel_key]
        h.update(rel_key.encode("utf-8"))
        h.update(b"\x00")
        try:
            st = fp.stat()
            if st.st_size <= _MAX_FINGERPRINT_FILE_BYTES:
                h.update(hashlib.sha256(fp.read_bytes()).hexdigest().encode("ascii"))
            else:
                h.update(f"size:{st.st_size}:mtime:{st.st_mtime_ns}".encode("ascii"))
        except OSError:
            h.update(b"unreadable")
        h.update(b"\n")
    return h.hexdigest()


def compute_receipt_key(
    goal: str,
    tree_fingerprint: str,
    candidate_payload: Mapping[str, Any],
) -> str:
    """Content-address a candidate verification via sha256(goal + tree_fingerprint + candidate)."""
    raw = f"{goal}\n{tree_fingerprint}\n".encode("utf-8") + _canonical_json_bytes(
        dict(candidate_payload)
    )
    return hashlib.sha256(raw).hexdigest()


def _sign_with_awseal_cli(body_bytes: bytes, subject: str) -> dict[str, Any] | None:
    """Best-effort authentic Ed25519 seal via the ``awseal`` CLI when available."""
    awseal_bin = shutil.which("awseal")
    if not awseal_bin:
        return None
    tmp_dir = Path(tempfile.mkdtemp(prefix="awmodel-seal-"))
    try:
        (tmp_dir / "receipt.json").write_bytes(body_bytes)
        proc = subprocess.run(
            [awseal_bin, "sign", str(tmp_dir), "--subject", subject[:80]],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5.0,
            check=False,
        )
        seal_file = tmp_dir / "awseal.json"
        if proc.returncode == 0 and seal_file.is_file():
            parsed = json.loads(seal_file.read_text(encoding="utf-8"))
            if isinstance(parsed, dict) and parsed.get("signature") and parsed.get("public_key"):
                return parsed
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        logger.debug("awseal CLI signing skipped (falling back to HMAC-SHA256): %s", exc)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return None


def _receipt_core_body(receipt: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "version": receipt.get("version"),
        "key": receipt.get("key"),
        "goal": receipt.get("goal", ""),
        "tree_fingerprint": receipt.get("tree_fingerprint", ""),
        "created_at": receipt.get("created_at", ""),
        "tested_future": receipt.get("tested_future"),
    }


def _sign_envelope_bytes(receipt: Mapping[str, Any]) -> bytes:
    envelope = {
        "core": _receipt_core_body(receipt),
        "payload_sha256": receipt.get("payload_sha256", ""),
        "signer": receipt.get("signer", ""),
        "awseal_seal": receipt.get("awseal_seal"),
    }
    return _canonical_json_bytes(envelope)


_ED25519_CACHE: tuple[Any, Any] | None | bool = False


def _get_ed25519_types() -> tuple[Any, Any] | None:
    global _ED25519_CACHE
    if _ED25519_CACHE is not False:
        return _ED25519_CACHE  # type: ignore[return-value]
    try:
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

        _ED25519_CACHE = (Ed25519PublicKey, InvalidSignature)
    except ImportError:
        _ED25519_CACHE = None
    return _ED25519_CACHE


def _verify_awseal_ed25519_in_process(seal: Mapping[str, Any]) -> bool | None:
    """Verify an ``awseal`` Ed25519 seal in-process if ``cryptography`` is installed."""
    loaded = _get_ed25519_types()
    if loaded is None:
        return None
    ed25519_pub_cls, invalid_sig_cls = loaded
    try:
        pub = ed25519_pub_cls.from_public_bytes(bytes.fromhex(str(seal["public_key"])))
        sig = bytes.fromhex(str(seal["signature"]))
        payload = {
            "version": seal["version"],
            "tree_digest": seal["tree_digest"],
            "files": seal["files"],
            "created": seal["created"],
            "subject": seal.get("subject", ""),
            "meta": seal.get("meta", {}),
        }
        pub.verify(sig, _canonical_json_bytes(payload))
        return True
    except (invalid_sig_cls, KeyError, ValueError, TypeError):
        return False


def verify_signature(
    receipt: Mapping[str, Any],
    *,
    key_path: str | Path | None = None,
    verify_awseal_cli: bool = False,
) -> bool:
    """Verify receipt integrity and cryptographic signature (fails closed on any tamper)."""
    if not isinstance(receipt, Mapping):
        return False
    if receipt.get("version") != RECEIPT_VERSION:
        return False
    sig = receipt.get("signature")
    payload_sha = receipt.get("payload_sha256")
    if not isinstance(sig, str) or not sig or not isinstance(payload_sha, str) or not payload_sha:
        return False
    if not isinstance(receipt.get("tested_future"), Mapping):
        return False

    body_bytes = _canonical_json_bytes(_receipt_core_body(receipt))
    actual_sha = hashlib.sha256(body_bytes).hexdigest()
    if not hmac.compare_digest(actual_sha, payload_sha):
        return False

    kpath = get_signing_key_path(key_path)
    if not kpath.is_file():
        return False
    try:
        key_bytes = kpath.read_bytes().strip()
    except OSError:
        return False
    if not key_bytes:
        return False

    expected_sig = hmac.new(key_bytes, _sign_envelope_bytes(receipt), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected_sig, sig):
        return False

    awseal_seal = receipt.get("awseal_seal")
    if awseal_seal is not None:
        if not isinstance(awseal_seal, Mapping):
            return False
        files_map = awseal_seal.get("files")
        if not isinstance(files_map, Mapping):
            return False
        if not hmac.compare_digest(str(files_map.get("receipt.json", "")), actual_sha):
            return False
        pub_hex = str(awseal_seal.get("public_key", ""))
        sig_hex = str(awseal_seal.get("signature", ""))
        if len(pub_hex) != 64 or len(sig_hex) != 128:
            return False
        in_proc = _verify_awseal_ed25519_in_process(awseal_seal)
        if in_proc is False:
            return False
        if verify_awseal_cli and shutil.which("awseal"):
            tmp_dir = Path(tempfile.mkdtemp(prefix="awmodel-verify-"))
            try:
                (tmp_dir / "receipt.json").write_bytes(body_bytes)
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
                    return False
            except (OSError, subprocess.SubprocessError):
                return False
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)

    return True


def record(
    key: str,
    tested_future_dict: Mapping[str, Any],
    *,
    goal: str = "",
    tree_fingerprint: str = "",
    ledger_path: str | Path | None = None,
    key_path: str | Path | None = None,
    use_awseal: bool = True,
) -> dict[str, Any]:
    """Sign and append one empirical verification receipt to the JSONL ledger."""
    lpath = get_ledger_path(ledger_path)
    kpath = get_signing_key_path(key_path)
    key_bytes = _load_or_create_hmac_key(kpath)

    future_copy = json.loads(json.dumps(dict(tested_future_dict)))
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    receipt: dict[str, Any] = {
        "version": RECEIPT_VERSION,
        "key": str(key),
        "goal": str(goal),
        "tree_fingerprint": str(tree_fingerprint),
        "created_at": created_at,
        "future_id": str(future_copy.get("id", "")),
        "verdict": str(future_copy.get("verdict", "")),
        "posterior_prob": float(future_copy.get("posterior_prob", 0.0)),
        "tested_future": future_copy,
    }
    body_bytes = _canonical_json_bytes(_receipt_core_body(receipt))
    receipt["payload_sha256"] = hashlib.sha256(body_bytes).hexdigest()

    awseal_seal = (
        _sign_with_awseal_cli(body_bytes, subject=f"awmodel:{receipt['future_id'] or key[:12]}")
        if use_awseal
        else None
    )
    if awseal_seal is not None:
        _get_ed25519_types()
    receipt["awseal_seal"] = awseal_seal
    receipt["signer"] = "awseal+hmac-sha256" if awseal_seal else "hmac-sha256"
    receipt["signature"] = hmac.new(
        key_bytes, _sign_envelope_bytes(receipt), hashlib.sha256
    ).hexdigest()

    lpath.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(receipt, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"
    with open(lpath, "a", encoding="utf-8") as fh:
        fh.write(line)
    return receipt


def _read_ledger_entries(lpath: Path) -> list[dict[str, Any]]:
    if not lpath.is_file():
        return []
    entries: list[dict[str, Any]] = []
    try:
        with open(lpath, encoding="utf-8", errors="replace") as fh:
            for raw in fh:
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    item = json.loads(raw)
                except ValueError:
                    continue
                if isinstance(item, dict):
                    entries.append(item)
    except OSError as exc:
        logger.debug("receipt ledger read skipped (%s): %s", lpath, exc)
    return entries


def lookup(
    key: str,
    *,
    ledger_path: str | Path | None = None,
    key_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Return the latest cryptographically verified receipt for ``key``, or ``None``."""
    lpath = get_ledger_path(ledger_path)
    entries = _read_ledger_entries(lpath)
    for entry in reversed(entries):
        if entry.get("key") != key:
            continue
        if verify_signature(entry, key_path=key_path):
            return entry
        logger.warning("Rejected tampered or invalid receipt for key=%s", key[:12])
        return None
    return None


def list_receipts(
    limit: int = 20,
    *,
    ledger_path: str | Path | None = None,
    key_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return up to ``limit`` most recent receipts annotated with ``signature_valid``."""
    lpath = get_ledger_path(ledger_path)
    entries = _read_ledger_entries(lpath)
    bounded = entries[-max(1, int(limit)) :] if limit > 0 else []
    out: list[dict[str, Any]] = []
    for entry in reversed(bounded):
        annotated = dict(entry)
        annotated["signature_valid"] = verify_signature(entry, key_path=key_path)
        out.append(annotated)
    return out


class ReceiptLedger:
    """Stateful helper bound to a specific receipt ledger and signing key path."""

    def __init__(
        self,
        *,
        ledger_path: str | Path | None = None,
        key_path: str | Path | None = None,
        use_awseal: bool = True,
    ) -> None:
        self.ledger_path = get_ledger_path(ledger_path)
        self.key_path = get_signing_key_path(key_path)
        self.use_awseal = bool(use_awseal)

    def lookup(self, key: str) -> dict[str, Any] | None:
        return lookup(key, ledger_path=self.ledger_path, key_path=self.key_path)

    def record(
        self,
        key: str,
        tested_future_dict: Mapping[str, Any],
        *,
        goal: str = "",
        tree_fingerprint: str = "",
    ) -> dict[str, Any]:
        return record(
            key,
            tested_future_dict,
            goal=goal,
            tree_fingerprint=tree_fingerprint,
            ledger_path=self.ledger_path,
            key_path=self.key_path,
            use_awseal=self.use_awseal,
        )

    def verify_signature(
        self, receipt: Mapping[str, Any], *, verify_awseal_cli: bool = False
    ) -> bool:
        return verify_signature(
            receipt, key_path=self.key_path, verify_awseal_cli=verify_awseal_cli
        )

    def list_receipts(self, limit: int = 20) -> list[dict[str, Any]]:
        return list_receipts(limit=limit, ledger_path=self.ledger_path, key_path=self.key_path)

"""awmodel — unified Aither World Model facade."""

from __future__ import annotations

from awmodel.receipts import (
    ReceiptLedger,
    compute_receipt_key,
    compute_tree_fingerprint,
    get_ledger_path,
    get_signing_key_path,
    list_receipts,
    lookup,
    record,
    verify_signature,
)
from awmodel.sandbox import (
    SandboxPathError,
    SandboxReceipt,
    apply_patch_diff,
    build_sandbox_env,
    run_parallel_universe,
    validate_relative_path,
)
from awmodel.unified import (
    ImagineResult,
    ModelStatus,
    PredictResult,
    UnifiedWorldModel,
)
from awmodel.verifier import (
    CandidateFuture,
    FutureVerifier,
    ProbeEvidence,
    TestedFuture,
    VerifiedFuturesDossier,
    microsec_screen_future,
)

__version__ = "0.3.0"

__all__ = [
    "CandidateFuture",
    "FutureVerifier",
    "ImagineResult",
    "ModelStatus",
    "PredictResult",
    "ProbeEvidence",
    "ReceiptLedger",
    "SandboxPathError",
    "SandboxReceipt",
    "TestedFuture",
    "UnifiedWorldModel",
    "VerifiedFuturesDossier",
    "__version__",
    "apply_patch_diff",
    "build_sandbox_env",
    "compute_receipt_key",
    "compute_tree_fingerprint",
    "get_ledger_path",
    "get_signing_key_path",
    "list_receipts",
    "lookup",
    "microsec_screen_future",
    "record",
    "run_parallel_universe",
    "validate_relative_path",
    "verify_signature",
]

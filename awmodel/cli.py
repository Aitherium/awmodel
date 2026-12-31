"""CLI for awmodel — the unified Aither World Model command."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from awmodel import FutureVerifier, UnifiedWorldModel, __version__, get_ledger_path, list_receipts
from awmodel.probe_synth import fetch_pr_diff, verify_diff_or_pr


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="awmodel",
        description="Unified Aither World Model CLI (AWWM v2 + awpredict + awm + journal).",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--fast-url", default=None, help="Override AWWM v2 fast plane URL")
    parser.add_argument("--journal-url", default=None, help="Override world-model journal URL")
    sub = parser.add_subparsers(dest="command", required=True)

    p_status = sub.add_parser("status", help="Inspect all live world-model planes and bricks")
    p_status.add_argument("--json", action="store_true", dest="as_json")

    p_img = sub.add_parser("imagine", help="Run a multi-candidate CVaR latent rollout")
    p_img.add_argument("--state", required=True, help="JSON list or comma-separated floats")
    p_img.add_argument("--actions", required=True, help="JSON list of candidate action vectors")
    p_img.add_argument("--horizon", type=int, default=4)
    p_img.add_argument("--modes", type=int, default=4)
    p_img.add_argument("--cvar-alpha", type=float, default=0.25)
    p_img.add_argument("--json", action="store_true", dest="as_json")

    p_pred = sub.add_parser("predict", help="Predict outcome and surprise for (state, action)")
    p_pred.add_argument("--state-json", default="{}", help="JSON dict of state slots")
    p_pred.add_argument(
        "--state",
        default=None,
        help="Alias for state input (JSON object or comma-separated float vector)",
    )
    p_pred.add_argument("--action", required=True, help="Candidate action name")
    p_pred.add_argument("--awm-db", default=None, help="Optional path to awm SQLite database")
    p_pred.add_argument("--scope", default="default:user:project", help="awm scope string")
    p_pred.add_argument("--json", action="store_true", dest="as_json")

    p_doc = sub.add_parser("doctor", help="Check readiness of unified world-model planes")
    p_doc.add_argument("--json", action="store_true", dest="as_json")

    p_ver = sub.add_parser(
        "verify",
        help="Imagine, MicroSec-screen, and empirically test futures with neurons & probes",
    )
    p_ver.add_argument("--goal", required=True, help="Goal being evaluated")
    p_ver.add_argument(
        "--candidates-json",
        required=True,
        help="JSON list of candidate futures (id, title, patch_diff, file_edits, test_cmd, probes)",
    )
    p_ver.add_argument("--cwd", default=".", help="Working directory for probes")
    p_ver.add_argument("--timeout", type=float, default=8.0, help="Per-probe timeout seconds")
    p_ver.add_argument("--no-shell", action="store_true", help="Disable shell_probe execution")
    p_ver.add_argument("--no-neurons", action="store_true", help="Disable awneuron firing")
    p_ver.add_argument(
        "--no-cache", action="store_true", help="Disable signed empirical receipt cache"
    )
    p_ver.add_argument(
        "--fuzz", action="store_true", help="Enable adversarial MicroSec fuzzing via awneuron"
    )
    p_ver.add_argument("--json", action="store_true", dest="as_json")

    p_rec = sub.add_parser(
        "receipts",
        help="List signed empirical verification receipts from the local ledger",
    )
    p_rec.add_argument("--limit", type=int, default=20, help="Maximum receipts to display")
    p_rec.add_argument("--json", action="store_true", dest="as_json")

    p_vpr = sub.add_parser(
        "verify-pr",
        help="Zero-boilerplate PR/diff verification with auto-synthesized probes",
    )
    p_vpr.add_argument(
        "target",
        help="Diff file path, git ref (HEAD or base..head), or GitHub PR number",
    )
    p_vpr.add_argument(
        "--repo",
        default="",
        help="GitHub owner/repo for numeric PR targets (passed to gh pr diff --repo)",
    )
    p_vpr.add_argument("--cwd", default=".", help="Repository working directory")
    p_vpr.add_argument("--goal", default="", help="Optional verification goal description")
    p_vpr.add_argument(
        "--fuzz",
        action="store_true",
        help="Enable adversarial MicroSec fuzzing via awneuron",
    )
    p_vpr.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable signed empirical receipt cache",
    )
    p_vpr.add_argument(
        "--attest",
        action="store_true",
        help="Emit the copy-pasteable PR attestation Markdown block",
    )
    p_vpr.add_argument("--json", action="store_true", dest="as_json")

    return parser


def _parse_floats(raw: str) -> list[float]:
    s = raw.strip()
    if s.startswith("["):
        return [float(x) for x in json.loads(s)]
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def _parse_state_slots(state_json: str, state_override: str | None) -> dict[str, object]:
    if state_override is not None:
        raw = state_override.strip()
        if raw.startswith("{"):
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {"state": parsed}
        return {"state": _parse_floats(raw)}
    parsed = json.loads(state_json)
    return parsed if isinstance(parsed, dict) else {}


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    wm = UnifiedWorldModel(fast_url=args.fast_url, journal_url=args.journal_url)

    if args.command in ("status", "doctor"):
        st = wm.status()
        if args.as_json:
            print(json.dumps(st.to_dict(), indent=2))
        else:
            print(
                f"awmodel {__version__}: ok={st.ok} fast_plane={st.fast_plane_ok} "
                f"({st.fast_url}) journal={st.journal_ok} "
                f"awpredict={st.awpredict_version or st.awpredict_installed} "
                f"awm={st.awm_installed}"
            )
        return 0 if st.ok else 1

    if args.command == "imagine":
        state = _parse_floats(args.state)
        actions = json.loads(args.actions)
        res = wm.imagine(
            state,
            actions,
            horizon=args.horizon,
            num_modes=args.modes,
            cvar_alpha=args.cvar_alpha,
        )
        if args.as_json:
            print(json.dumps(res.to_dict(), indent=2))
        else:
            print(
                f"plane={res.plane} best_idx={res.best_idx} "
                f"cvar={res.cvar_scores} ({res.latency_ms:.2f} ms)"
            )
        return 0 if res.ok else 1

    if args.command == "predict":
        slots = _parse_state_slots(args.state_json, args.state)
        res = wm.predict(slots, args.action, awm_db=args.awm_db, scope=args.scope)
        if args.as_json:
            print(json.dumps(res.to_dict(), indent=2))
        else:
            print(
                f"plane={res.plane} reward={res.expected_reward:.4f} "
                f"surprise={res.surprise:.4f} conf={res.confidence:.2f}"
            )
        return 0 if res.ok else 1

    if args.command == "verify":
        candidates = json.loads(args.candidates_json)
        verifier = FutureVerifier(
            world_model=wm,
            cwd=args.cwd,
            probe_timeout_s=args.timeout,
            allow_shell_probes=not args.no_shell,
            enable_neurons=not args.no_neurons,
            use_receipt_cache=not args.no_cache,
            enable_fuzz=bool(args.fuzz),
        )
        dossier = verifier.verify_futures_sync(args.goal, candidates)
        if args.as_json:
            print(json.dumps(dossier.to_dict(), indent=2))
        else:
            print(dossier.to_llm_brief())
        return 0

    if args.command == "receipts":
        items = list_receipts(limit=args.limit)
        ledger = get_ledger_path()
        if args.as_json:
            print(
                json.dumps(
                    {
                        "ok": True,
                        "ledger_path": str(ledger),
                        "count": len(items),
                        "receipts": items,
                    },
                    indent=2,
                )
            )
        else:
            if not items:
                print(f"No receipts recorded yet ({ledger}).")
            else:
                print(f"Signed receipts ({len(items)} shown, ledger={ledger}):")
                for item in items:
                    sig_tag = "VALID" if item.get("signature_valid") else "INVALID"
                    key_short = str(item.get("key", ""))[:12]
                    verdict = str(item.get("verdict", ""))
                    fid = str(item.get("future_id", ""))
                    prob = float(item.get("posterior_prob", 0.0)) * 100.0
                    signer = str(item.get("signer", ""))
                    goal_str = str(item.get("goal", ""))[:50]
                    print(
                        f"  [{sig_tag}] {key_short} {verdict:<17} {prob:5.1f}% "
                        f"{fid:<16} ({signer}) {goal_str}"
                    )
        return 0

    if args.command == "verify-pr":
        try:
            diff_text = fetch_pr_diff(args.target, repo=args.repo, cwd=args.cwd)
        except (OSError, RuntimeError, ValueError) as exc:
            if args.as_json:
                print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
            else:
                print(f"awmodel verify-pr: {exc}", file=sys.stderr)
            return 1
        res = verify_diff_or_pr(
            diff_text,
            goal=args.goal,
            cwd=args.cwd,
            enable_fuzz=bool(args.fuzz),
            use_cache=not args.no_cache,
            world_model=wm,
        )
        if args.as_json:
            print(json.dumps(res, indent=2))
        elif args.attest:
            print(res["pr_attestation"])
        else:
            print(res["llm_brief"])
            if res.get("git_trailers"):
                print("\n".join(res["git_trailers"]))
        return 0 if res.get("verdict") == "VERIFIED_PASS" else 1

    return 2


if __name__ == "__main__":
    sys.exit(main())

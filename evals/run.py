"""Command line: ``python -m evals.run`` (run from the DataPilot folder).

  --dry-run   build every request, send nothing, print the cost estimate
  --offline   replay canned replies through the real pipeline (no key, no cost)
  --live      paid run; needs --approval and --cap, an APPROVED row in
              evals/BUDGET.md, prices verified within 7 days, the key in
              evals/.env only, and a typed confirmation

Results go to evals/results/<run id>/ (git-ignored): manifest.json and items.jsonl.
"""

import argparse
import json
import sys
from datetime import UTC, date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

from evals import runner
from evals.benchmark import lock
from evals.budget import Budget, BudgetError, check_approval
from evals.estimate import describe, estimate
from evals.manifest import build_manifest, git_state
from evals.pricing import PricingError, load_pricing
from evals.recorder import check_live_preconditions, production_client
from evals.runner import (
    RESULTS_DIR,
    LiveRun,
    RunError,
    all_items,
    new_run_id,
    run_offline,
    select_items,
    write_results,
)
from evals.workspace import evaluation_settings
from evals.scope import validate_scope, claim_scope

LEDGER = RESULTS_DIR / "budget-ledger.jsonl"


def _decimal(text: str) -> Decimal:
    try:
        return Decimal(text)
    except InvalidOperation as exc:
        raise argparse.ArgumentTypeError(f"not an amount: {text!r}") from exc


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m evals.run", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--offline", action="store_true")
    mode.add_argument("--live", action="store_true")
    p.add_argument("--models", nargs="+", default=[], help="model ids (dry-run and live)")
    p.add_argument("--split", default="dev", choices=["dev", "holdout"])
    p.add_argument("--limit", type=int, help="first N items in the balanced order")
    p.add_argument("--items", nargs="+", help="explicit item ids")
    p.add_argument("--repetitions", type=int, default=1)
    p.add_argument("--cap", type=_decimal, help="spending cap in USD (required for --live; no default)")
    p.add_argument("--approval", help="approval id from evals/BUDGET.md (required for --live)")
    p.add_argument("--replies", default="reference", choices=["reference", "negative"], help="offline only")
    p.add_argument("--notes", default="", help="operator notes for the manifest")
    p.add_argument("--operator", default="", help="who ran it (recorded in the manifest)")
    p.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    p.add_argument("--lock", type=Path, default=lock.LOCK_PATH, help=argparse.SUPPRESS)
    return p


def main(argv: list[str] | None = None, *, confirm=input, client_factory=production_client, today=None) -> int:
    args = parser().parse_args(argv)
    today = today or date.today()
    try:
        items = select_items(all_items(), args.split, args.limit, args.items)
        if not items:
            raise RunError("no items selected")
        if args.split == "holdout":
            try:
                lock.require_valid(args.lock)  # design §3.7: hold-out never runs against a changed benchmark
            except lock.LockError as exc:
                raise RunError(str(exc)) from exc
        if args.repetitions < 1:
            raise RunError("--repetitions must be at least 1")
        run_id = new_run_id()
        run_dir = args.results_dir / run_id
        work = args.results_dir / "tmp" / run_id

        if args.offline:
            results = run_offline(items, work, replies=args.replies, repetitions=args.repetitions)
            manifest = build_manifest(run_id=run_id, mode=f"offline:{args.replies}",
                                      settings_by_model={"offline": evaluation_settings(work)},
                                      item_ids=[i.id for i in items], split=args.split,
                                      repetitions=args.repetitions, pricing=None, budget=None,
                                      operator_notes=args.notes)
            write_results(run_dir, manifest, results)
            print(f"offline run {run_id}: {len(results)} results in {run_dir}")
            return 0

        if not args.models:
            raise RunError("--models is required for --dry-run and --live")
        pricing = load_pricing()
        estimates = estimate(items, args.models, pricing, work, args.repetitions)

        if args.dry_run:
            print(describe(estimates, args.cap))
            return 0

        # ------------------------------------------------------------ live: every gate, in order
        if args.cap is None or not args.approval:
            raise RunError("--live needs both --approval and --cap")
        if args.split != "dev":
            raise RunError("paid runs on the hold-out split are not enabled; the pilot uses dev items only")
        check_approval(args.approval, args.cap)
        check_live_preconditions(pricing, args.models, today)
        git = git_state()
        if git["commit"] is None or git["dirty"] is not False:
            raise RunError("paid runs need a clean, committed working tree (design §3.5); commit or stash changes first")
        budget = Budget(args.approval, args.cap, LEDGER, run_id)
        planned = sum((e.planning_usd for e in estimates), Decimal(0))
        print(describe(estimates, args.cap))
        print(f"Already spent under {args.approval}: ${budget.prior_charged}. Remaining: ${budget.remaining}.")
        if planned > budget.remaining:
            raise RunError(f"planning estimate ${planned} exceeds the remaining cap ${budget.remaining}")
        stage = validate_scope(args.approval, args.models, args.split, args.repetitions,
                               [i.id for i in items], [i.id for i in select_items(all_items(), "dev", 30)])
        answer = confirm(f"This run makes PAID API calls. Type {args.approval} to start, anything else to cancel: ")
        if answer.strip() != args.approval:
            print("cancelled; nothing was sent")
            return 1

        claim_scope(budget, args.models, stage)
        started = datetime.now(UTC).isoformat(timespec="seconds")
        live = LiveRun(budget=budget, pricing=pricing, root=work, client_factory=client_factory,
                       env_file=runner.EVALS_ENV)
        run_dir.mkdir(parents=True, exist_ok=True)
        results = []
        try:
            with (run_dir / "items.jsonl").open("w", encoding="utf-8") as handle:
                for result in live.run(items, args.models, args.repetitions):
                    results.append(result)
                    handle.write(json.dumps(result.to_json(), sort_keys=True, default=str) + "\n")
                    handle.flush()
                    print(f"{result.model} {result.item_id}: {result.status} {result.verdict or ''}")
        finally:
            manifest = build_manifest(run_id=run_id, mode="live", settings_by_model=live.settings_by_model,
                                      item_ids=[i.id for i in items], split=args.split,
                                      repetitions=args.repetitions, pricing=pricing, budget=budget.summary(),
                                      operator_notes=args.notes, operator=args.operator, started_at_utc=started)
            manifest["estimate"] = [e.to_json() for e in estimates]
            (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True, default=str),
                                                   encoding="utf-8")
        print(f"live run {run_id}: {len(results)} results; estimated spend ${budget.charged} (not billing data)")
        return 0
    except (RunError, BudgetError, PricingError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

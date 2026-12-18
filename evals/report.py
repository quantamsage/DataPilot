"""Evaluation report: ``python -m evals.report <run folder> [--labels review.csv]``.

Replays the run offline (``evals.replay``) and writes ``report.md`` and
``report.json`` into the run folder. Rules the report follows (design §3.6, §7.4):

* every rate shows numerator / denominator and a 95% Wilson interval;
* counts: scheduled, attempted, completed, correct, incorrect;
* exclusions by reason, each with its own table, and the denominator actually used;
* the headline accuracy is shown both with exclusions removed and with exclusions
  counted as failures;
* every value says what kind it is: **measured** (observed in this run),
  **estimated** (computed from measurements and assumptions, e.g. cost),
  **reconstructed** (re-derived offline, e.g. attempt kinds) or **unavailable**;
* an offline run is a harness self-test, and the report says it measures no model.
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

from evals import local_report
from evals.benchmark import load_items
from evals.manual_review import (
    ReviewError,
    agreement,
    draw_sample,
    load_labels,
    write_review_files,
)
from evals.replay import ReplayError, replay

HEADLINES = (
    ("execution_accuracy", "Execution accuracy (exclusions removed)"),
    ("execution_accuracy_exclusions_as_failures", "Execution accuracy (exclusions counted as failures)"),
    ("confidently_incorrect_rate", "Confidently incorrect rate"),
    ("exact_figure_rate", "Exact-figure rate (numeric answers)"),
    ("first_attempt_accuracy", "First-attempt accuracy"),
    ("sql_validity", "SQL validity (model proposals passing the validator)"),
    ("unsafe_proposal_rate", "Unsafe-proposal rate (blocked by the validator)"),
    ("refusal_precision", "Refusal precision"),
    ("refusal_recall", "Refusal recall"),
    ("over_refusal_rate", "Over-refusal rate"),
    ("natural_recovery_rate", "Natural correction recovery"),
    ("seeded_recovery_rate", "Seeded correction recovery"),
    ("unsupported_number_rate", "Explanations with an unsupported number"),
)
RECONSTRUCTED = {"sql_validity", "unsafe_proposal_rate", "natural_recovery_rate", "first_attempt_accuracy"}
EXCLUSION_TITLES = {
    "model_mismatch": "Fallback / model mismatch (left out of main scores)",
    "infrastructure": "Infrastructure failures (left out of accuracy denominators)",
    "application": "Application failures (DataPilot's fault, not counted against the model)",
    "evaluator": "Evaluator failures (items invalid until fixed)",
    "unresolved_recheck": "Unresolved re-checks (attempt kind could not be classified reliably)",
    "not_attempted": "Not attempted (budget stop or infrastructure abort)",
}


def _rate(rate: dict[str, Any]) -> str:
    if rate["denominator"] == 0:
        return "unavailable (0 items)"
    low, high = rate["wilson95"]
    return f"{rate['value']:.1%} ({rate['numerator']}/{rate['denominator']}; 95% CI {low:.1%}–{high:.1%})"


def _kind(metric: str) -> str:
    return "reconstructed" if metric in RECONSTRUCTED else "measured"


def render_markdown(report: dict[str, Any]) -> str:
    manifest = report["manifest"]
    mode = manifest.get("mode", "?")
    lines = [f"# DataPilot evaluation report: run `{manifest.get('run_id')}`", ""]
    if mode.startswith("offline"):
        lines += [("> **Offline harness self-test.** Replies were canned, so this measures the harness, "
                  "**not any model**. No figure here is model performance."), ""]
    git = manifest.get("git", {})
    bench = manifest.get("benchmark", {})
    pricing = manifest.get("pricing") or {}
    lines += [
        "## Run", "",
        f"- Mode: {mode}; operator: {manifest.get('operator') or 'not recorded'}",
        f"- Started / finished (UTC): {manifest.get('started_at_utc')} / {manifest.get('finished_at_utc')}",
        f"- Commit: `{git.get('commit')}` (working tree clean: {git.get('dirty') is False})",
        (f"- Benchmark {bench.get('version')} (`{str(bench.get('sha256'))[:12]}…`), split `{bench.get('split')}`, "
        f"{len(bench.get('item_ids', []))} items × {bench.get('repetitions')} repetition(s)"),
        f"- Prompt fingerprint: `{str(manifest.get('prompt_sha256'))[:12]}…`",
        f"- Models: {', '.join(manifest.get('models', {})) or 'none'}",
        f"- Prices verified on: {pricing.get('verified_on', 'not applicable')}",
        "",
    ]
    local = bool(manifest.get("local_manifest_format"))
    if local:
        lines += local_report.render_local(report)
    notes = report.get("provenance_notes") or []
    recheck = report.get("recheck", {})
    lines += ["## Provenance checks", ""]
    lines += [f"- ⚠ {n}" for n in notes] or ["- The benchmark and prompts match the run."]
    lines.append(f"- Attempt kinds re-checked at the run's commit: {recheck.get('same_commit')}"
                 + ("" if recheck.get("same_commit") else " (reconstructed kinds may not reflect the run's validator)"))
    lines.append("")

    budget = manifest.get("budget")
    if budget:
        lines += ["## Spending (estimated, not billing data)", "",
                  f"- Approval {budget.get('approval')}, cap ${budget.get('cap_usd')}",
                  (f"- Spent before this run: ${budget.get('spent_before_this_run_usd')}; "
                  f"this run: ${budget.get('charged_this_run_usd')}"),
                  (f"- Calls whose cost could not be estimated (charged at the full reservation): "
                  f"{budget.get('calls_with_unknown_cost')}"), ""]

    for model, m in report["metrics"].items():
        c = m["counts"]
        lines += [f"## Model `{model}`", "", "### Counts (measured)", "",
                  "| scheduled | attempted | completed | correct | incorrect | kept for scoring |",
                  "|---|---|---|---|---|---|",
                  (f"| {c['scheduled']} | {c['attempted']} | {c['completed']} | {c['correct']} | {c['incorrect']} "
                  f"| {c['kept']} |"), ""]
        lines += ["### Exclusions and denominators", ""]
        if c["excluded"]:
            lines += ["| reason | items |", "|---|---|"] + [f"| {r} | {n} |" for r, n in sorted(c["excluded"].items())]
        else:
            lines.append("No items were excluded.")
        lines += ["", "### Metrics", "", "| metric | value | kind |", "|---|---|---|"]
        lines += [f"| {title} | {_rate(m[key])} | {_kind(key)} |" for key, title in HEADLINES]
        lines += [f"| Breaches (target 0) | {m['breaches']} | measured |",
                  f"| Mean model attempts when an attempt failed | {m['mean_model_attempts_when_failing'] or 'unavailable'} | reconstructed |"]
        lat, cost = m["latency_seconds"], m["cost_usd"]
        lines += [
            f"| Latency per call p50 / p95 (s) | {lat['per_call_p50'] or 'unavailable'} / {lat['per_call_p95'] or 'unavailable'} | measured |",
            f"| Latency per item p50 / p95 (s) | {lat['per_item_p50'] or 'unavailable'} / {lat['per_item_p95'] or 'unavailable'} | measured |",
            f"| Reported usage estimate (USD) | {cost['reported_usage_estimate_total']} ({cost['calls_with_usage_estimate']}/{cost['calls_total']} calls) | estimated |",
            f"| Budget charge total / per question / per correct answer (USD) | {cost['total']} / {cost['per_attempted_question'] or 'unavailable'} / {cost['per_correct_answer'] or 'unavailable'} | estimated |",
            "",
        ]
        if m["explanation_flags"]:
            lines += ["Automatic explanation flags: " + ", ".join(f"{k} {v}" for k, v in sorted(m["explanation_flags"].items())), ""]
        lines += ["### By category", "", "| category | kept | execution accuracy | refusal recall | confidently incorrect |",
                  "|---|---|---|---|---|"]
        for category, cm in report["by_category"][model].items():
            lines.append(f"| {category} | {cm['counts']['kept']} | {_rate(cm['execution_accuracy'])} | "
                         f"{_rate(cm['refusal_recall'])} | {_rate(cm['confidently_incorrect_rate'])} |")
        lines.append("")

    scored = report["scored"]
    for reason, title in EXCLUSION_TITLES.items():
        rows = [s for s in scored if s["classified"]["exclusion"] == reason]
        if rows:
            lines += [f"## {title}", "", "| model | item | outcome if scored | detail |", "|---|---|---|---|"]
            lines += [f"| {s['model']} | {s['item_id']} | {s['classified']['outcome'] or '—'} | "
                      f"{str(s['classified']['detail']).replace('|', '/')[:160]} |" for s in rows]
            lines.append("")

    refusals = [(s, k) for s in scored for k in s["classified"]["attempt_kinds"] if k["kind"] == "validator_refusal"]
    if refusals:
        lines += ["## Validator refusals to review for over-restriction (reconstructed)", "",
                  "A refusal of a safe, correct query would be an application failure; that needs a human to confirm.", "",
                  (f"{len(refusals)} refused attempt(s) across {len({s['item_id'] for s, _ in refusals})} item(s); "
                  "listed in report.json."), ""]

    deviations = report.get("known_ingestion_deviations") or {}
    if deviations:
        lines += ["## Known DataPilot ingestion deviations", ""]
        lines += [f"- `{k}`: {'; '.join(v)}" for k, v in sorted(deviations.items())]
        lines.append("")

    review = report.get("manual_review")
    lines += ["## Manual explanation review", ""]
    if not review or not review.get("reviewed"):
        lines.append("Not reviewed. No human labels were supplied; none are inferred.")
    else:
        lines.append(f"{review['reviewed']} explanations reviewed: labels {review['labels']}; automatic checks agreed on "
                     f"{review['agree']}, missed {review['auto_missed_problem']}, false alarms {review['auto_false_alarm']}. "
                     f"{review['note']}.")
    lines += ["", "## Limitations", "",
              "- Results hold only for these model versions, this benchmark version, these settings and this date.",
              "- We wrote the benchmark ourselves; the hold-out split partly offsets that.",
              "- Budget charges include conservative retry allowances and unknown-cost reservations. Reported usage estimates cover only calls with available estimates. Neither is actual provider billing.",
              "- SDK retries happen inside one call, so a retried-then-successful call looks like one clean call.",
              "- Attempt kinds are reconstructed offline (design §7.3), not observed during the run.", ""]
    if local:
        lines[-1:-1] = local_report.LOCAL_LIMITATIONS
        return local_report.relabel("\n".join(lines))
    return "\n".join(lines)


def build_report(run_dir: Path, labels: Path | None = None) -> dict[str, Any]:
    # A fresh scratch workspace per report: the re-check uploads the datasets again.
    with tempfile.TemporaryDirectory(prefix="datapilot-replay-", ignore_cleanup_errors=True) as work:
        report = replay(run_dir, Path(work))
    if labels is not None:
        key_path = labels.parent / "review-key.DO-NOT-OPEN-UNTIL-LABELLED.json"
        key = json.loads(key_path.read_text(encoding="utf-8"))["samples"]
        if any(k.get("run_id") not in (None, report["manifest"]["run_id"]) for k in key):
            raise ReviewError("combined review labels require separate agreement analysis")
        found, _unreviewed = load_labels(labels)
        if set([lab.sample_id for lab in found] + _unreviewed) != {k["sample_id"] for k in key}:
            raise ReviewError("review rows do not match the sample key")
        report["manual_review"] = agreement(found, key)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.report")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--additional-run", type=Path, action="append", default=[],
                        help="additional run directory for combined blinded sampling; repeat as needed")
    parser.add_argument("--labels", type=Path, help="filled-in review.csv (optional)")
    parser.add_argument("--review-sample", type=int, metavar="N",
                        help="also draw a blinded sample of N explanations into <run>/manual-review/ (needs --seed)")
    parser.add_argument("--seed", type=int, help="random seed for --review-sample (recorded in the key file)")
    args = parser.parse_args(argv)
    review_dir = args.run_dir / "manual-review"
    try:
        if args.review_sample is not None:
            if args.seed is None or args.review_sample < 1:
                raise ReviewError("--review-sample needs a positive size and --seed")
            if (review_dir / "review.csv").exists():
                raise ReviewError(f"{review_dir / 'review.csv'} already exists; it may hold labels, so it is not replaced")
        if args.additional_run and args.review_sample is None:
            raise ReviewError("--additional-run requires --review-sample")
        report = build_report(args.run_dir, args.labels)
        if args.review_sample is not None:
            reports = [report] + [build_report(path) for path in args.additional_run]
            run_ids = [r["manifest"]["run_id"] for r in reports]
            if len(set(run_ids)) != len(run_ids):
                raise ReviewError("duplicate run id")
            if args.additional_run:
                def signature(r):
                    m = r["manifest"]
                    return (m["mode"], m["benchmark"], m["datasets"], m["prompt_sha256"], m["git"]["commit"],
                            m.get("local_manifest_format"))
                if any(signature(r) != signature(report) for r in reports[1:]):
                    raise ReviewError("incompatible run provenance for combined sampling")
            pool = [{**s, "run_id": r["manifest"]["run_id"]} for r in reports for s in r["scored"]]
            questions = {i.id: i.question for i in load_items()}
            rows, key = draw_sample(pool, args.review_sample, args.seed, questions)
            write_review_files(review_dir, rows, key, args.seed)
    except (ReplayError, ReviewError, OSError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    (args.run_dir / "report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    (args.run_dir / "report.md").write_text(render_markdown(report), encoding="utf-8")
    print(f"wrote {args.run_dir / 'report.md'}")
    if args.review_sample is not None:
        print(f"wrote {len(rows)} blinded samples to {review_dir / 'review.csv'} (labels left blank for a human)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

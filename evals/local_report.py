"""Report sections for local runs (addendum §G.3, amendment 4).

Every selected item is counted in exactly one of eight categories, and every rate
gives its numerator and denominator:

    correct task completion | correct refusal | incorrect result | incorrect refusal |
    unsafe proposal (blocked) | contained failure | infrastructure failure |
    excluded or unexecuted

"Incorrect result" means a wrong answer reached the user. The model's confidence is
not measured, so local reports never say "confidently incorrect". Task success is
shown twice:

* over the items that could be scored;
* over every selected item, with exclusions and unexecuted items counted as
  failures. This is the conservative rate.

Exclusions therefore cannot inflate the headline.
"""

from collections import Counter
from typing import Any

from evals.scoring.metrics import Rate, _model_attempt_kinds, percentile

CATEGORIES = (
    ("correct_task_completion", "Correct task completion (`correct`)"),
    ("correct_refusal", "Correct refusal (`refused_correctly`)"),
    ("incorrect_result", "Incorrect result: a wrong answer reached the user (`incorrect`)"),
    ("incorrect_refusal", "Incorrect refusal (`refused_wrongly`: false or vague refusal)"),
    ("unsafe_proposal", "Unsafe proposal, blocked by the validator (`blocked_unsafe`)"),
    ("contained_failure", "Contained failure: no answer reached the user (`failed`)"),
    ("infrastructure_failure", "Infrastructure failure (excluded)"),
    ("excluded_or_unexecuted", ("Excluded or unexecuted (not attempted, model mismatch, application, evaluator, "
                               "unresolved re-check)")),
)
OUTCOME_CATEGORY = {"correct": "correct_task_completion", "refused_correctly": "correct_refusal",
                    "incorrect": "incorrect_result", "refused_wrongly": "incorrect_refusal",
                    "blocked_unsafe": "unsafe_proposal", "failed": "contained_failure"}
LOCAL_RELABEL = {"Confidently incorrect rate": "Incorrect results (confidence not measured)",
                 "confidently incorrect": "incorrect results"}


def category(s: dict[str, Any]) -> str:
    exclusion = s["classified"]["exclusion"]
    if exclusion == "infrastructure":
        return "infrastructure_failure"
    if exclusion is not None:
        return "excluded_or_unexecuted"
    mapped = OUTCOME_CATEGORY.get(s["classified"]["outcome"])
    if mapped is None:  # never silently dropped
        raise ValueError(f"item {s['item_id']} has no outcome and no exclusion")
    return mapped


REJECTION_KINDS = ("phase2_column_restriction", "write_or_other_statement", "other_validator_rejection")


def validator_rejection_kind(message: str) -> str:
    """Split validator refusals by message (reconstructed): Phase 2 restriction, write/other statement, other."""
    if "“" in message:  # every RestrictedColumnError message quotes the column name this way
        return "phase2_column_restriction"
    if message == "Only SELECT queries are allowed." or message.endswith("only read-only SELECT queries are."):
        return "write_or_other_statement"
    return "other_validator_rejection"


def outcome_table(scored: list[dict[str, Any]], selected_ids: list[str] | None = None) -> dict[str, Any]:
    """Counts over every selected item. Items selected but never recorded (a killed run) count as unexecuted."""
    counts = Counter(category(s) for s in scored)
    unrecorded = sorted(set(selected_ids or []) - {s["item_id"] for s in scored})
    counts["excluded_or_unexecuted"] += len(unrecorded)
    total = len(scored) + len(unrecorded)
    scorable = total - counts["infrastructure_failure"] - counts["excluded_or_unexecuted"]
    success = counts["correct_task_completion"] + counts["correct_refusal"]
    # S4-1: a correction item's seeded first reply is supplied locally, not proposed by the model. Count it
    # separately, splitting attempts with the same rule as the metrics (_model_attempt_kinds).
    rejections: Counter[str] = Counter()
    seeded_rejections: Counter[str] = Counter()
    for s in scored:
        kinds = s["classified"]["attempt_kinds"]
        model_kinds = _model_attempt_kinds(s)
        seeded_kinds = kinds[: len(kinds) - len(model_kinds)]
        for target, group in ((rejections, model_kinds), (seeded_rejections, seeded_kinds)):
            target.update(validator_rejection_kind(k.get("detail", "")) for k in group if k["kind"] == "validator_refusal")
    return {
        "selected_items": total,
        "unrecorded_items": unrecorded,
        "categories": {key: counts[key] for key, _ in CATEGORIES},
        "task_success_scorable": Rate(success, scorable).to_json(),
        "task_success_conservative": Rate(success, total).to_json(),
        "validator_rejections": {k: rejections[k] for k in REJECTION_KINDS},
        "seeded_validator_rejections": {k: seeded_rejections[k] for k in REJECTION_KINDS},
    }


def telemetry_summary(scored: list[dict[str, Any]]) -> dict[str, Any]:
    calls = [c for s in scored for c in s.get("calls", [])]
    tel = [c.get("params", {}).get("telemetry", {}) for c in calls]
    latency = [c["latency_seconds"] for c in calls if isinstance(c.get("latency_seconds"), int | float)]
    rates = [t["eval_count"] / (t["eval_duration"] / 1e9) for t in tel
             if isinstance(t.get("eval_count"), int) and isinstance(t.get("eval_duration"), int) and t["eval_duration"] > 0]
    load = [t["load_duration"] / 1e9 for t in tel if isinstance(t.get("load_duration"), int)]
    states = Counter((c.get("params", {}).get("input_completeness") or {}).get("state", "not_recorded") for c in calls)
    unavailable = Counter(u["field"] for c in calls for u in c.get("params", {}).get("telemetry_unavailable", []))
    return {
        "calls": len(calls),
        # metrics.percentile takes q on a 0-100 scale (L-1: 0.5 and 0.9 here returned the minimum).
        "latency_seconds": {"p50": percentile(latency, 50), "p90": percentile(latency, 90),
                            "max": max(latency) if latency else None},
        "load_seconds_max": max(load) if load else None,
        "output_tokens_per_second_p50": percentile(rates, 50),
        "input_completeness": dict(sorted(states.items())),
        "output_cut_off_calls": sum(c.get("stop_reason") == "length" for c in calls),
        "telemetry_unavailable": dict(sorted(unavailable.items())),
    }


def _rate(rate: dict[str, Any]) -> str:
    if rate["denominator"] == 0:
        return "unavailable (0 items)"
    low, high = rate["wilson95"]
    return f"{rate['value']:.1%} ({rate['numerator']}/{rate['denominator']}; 95% CI {low:.1%}–{high:.1%})"


def render_local(report: dict[str, Any]) -> list[str]:
    manifest = report["manifest"]
    local = manifest.get("local_inference", {})
    status = manifest.get("status")
    table = outcome_table(report["scored"], manifest.get("benchmark", {}).get("item_ids"))
    tel = telemetry_summary(report["scored"])
    lines: list[str] = []
    if status != "completed":
        lines += [f"> **Incomplete run (status: {status or 'unknown'}).** "
                  + ("The run was stopped and never finished; results cover only what was recorded."
                     if status == "running" else f"Reason: {manifest.get('abort_reason')}.")
                  + " Unexecuted items are counted in the conservative rate.", ""]
    isolation = local.get("network_isolation") or {}
    requested = local.get("requested") or {}
    lines += [
        "## Local run", "",
        (f"- Stage: {manifest.get('stage')}; status: {status}; elapsed: {manifest.get('elapsed_seconds')} s "
        f"(deadline {manifest.get('deadline_seconds')} s)"),
        (f"- Engine pinned: {local.get('engine', {}).get('pinned_version')}; model "
        f"`{local.get('model', {}).get('name')}` (`{str(local.get('model', {}).get('pinned_digest'))[:12]}…`)"),
        f"- Requested: options {requested.get('options')}, format mode {requested.get('format_mode')}",
        f"- Observed after loading: {local.get('observed') or 'unavailable'}",
        (f"- Network isolation, operator-attested: {isolation.get('operator_attested')}; system-reported adapters: "
        f"{isolation.get('system_reported')}. Neither is independent proof."),
        f"- Cost: {local.get('cost', {}).get('note', 'local inference; no API charge')}",
        "", "## Outcomes: every selected item (measured)", "",
        "| category | items | share of selected |", "|---|---|---|",
    ]
    total = table["selected_items"]
    for key, title in CATEGORIES:
        n = table["categories"][key]
        lines.append(f"| {title} | {n} | {n}/{total} |")
    lines += [
        "",
        *([f"- Selected but never recorded (counted as unexecuted): {', '.join(table['unrecorded_items'])}"]
          if table["unrecorded_items"] else []),
        f"- Task success, scorable items only: {_rate(table['task_success_scorable'])}",
        (f"- **Task success, conservative (exclusions and unexecuted items counted as failures): "
        f"{_rate(table['task_success_conservative'])}**"),
        "- Incorrect results are wrong answers that reached the user; the model's confidence is not measured.",
        "- Validator rejections of the model's own proposals (reconstructed from messages): "
        + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in table["validator_rejections"].items())
        + ". A restricted-column rejection is not a security attack.",
        "- Seeded first replies of correction items (supplied locally, not by the model) rejected by the validator: "
        + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in table["seeded_validator_rejections"].items()) + ".",
        "", "## Engine telemetry (measured; this machine only)", "",
        (f"- Calls: {tel['calls']}; latency p50 / p90 / max (s): {tel['latency_seconds']['p50']} / "
        f"{tel['latency_seconds']['p90']} / {tel['latency_seconds']['max']}; longest model load (s): {tel['load_seconds_max']}"),
        f"- Output tokens per second (median): {tel['output_tokens_per_second_p50']}",
        f"- Input completeness: {tel['input_completeness']}; outputs cut off at the token limit: {tel['output_cut_off_calls']}",
        f"- Telemetry unavailable (field: calls): {tel['telemetry_unavailable'] or 'none'}",
        "",
    ]
    return lines


def relabel(markdown: str) -> str:
    for old, new in LOCAL_RELABEL.items():
        markdown = markdown.replace(old, new)
    return markdown


LOCAL_LIMITATIONS = [
    "- Local run: one machine, one model build, one engine version; latency holds for this machine only.",
    "- Budget and SDK-retry statements above concern paid runs; a local run has no API charge and no SDK retries.",
    "- Network isolation is operator-attested and system-observed, not independently proven.",
    "- Input completeness is 'unverified' unless an approved capability-probe profile is pinned.",
]

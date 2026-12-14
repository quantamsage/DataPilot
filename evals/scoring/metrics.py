"""Execution-based metrics per model (design §3.6, §7.4).

Input: *scored* results, i.e. recorded item results plus ``classified`` (from
``taxonomy.classify``), ``answerable``, ``numeric``, ``category`` and, for answered
items, ``explanation_check``. Every rate is returned as a ``Rate`` with numerator,
denominator and a 95% Wilson interval, so no figure appears without its denominator.

Which items each metric uses:

* accuracy-type metrics use the items left after exclusions; the headline
  execution accuracy is also given with exclusions counted as failures
* SQL validity and unsafe-proposal rate count the model's own SQL proposals: failed
  attempts with SQL plus the final answered query. Seeded first replies are not the
  model's and are left out
* correction: *natural* recovery uses non-seeded items with at least one failed model
  attempt; *seeded* recovery uses the correction probes
* refusals: precision over all refusals, recall over should-refuse items, over-refusal
  over answerable items (an allowed refusal on a security item counts in neither)
* latency and cost are measured and estimated values respectively, over the calls
  actually made, including those of excluded items (they were still paid for)
"""

import math
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

Z95 = 1.959963984540054


@dataclass(frozen=True)
class Rate:
    numerator: int
    denominator: int

    @property
    def value(self) -> float | None:
        return None if self.denominator == 0 else self.numerator / self.denominator

    @property
    def wilson(self) -> tuple[float, float] | None:
        return wilson_interval(self.numerator, self.denominator)

    def to_json(self) -> dict[str, Any]:
        low_high = self.wilson
        return {"numerator": self.numerator, "denominator": self.denominator, "value": self.value,
                "wilson95": None if low_high is None else [round(low_high[0], 4), round(low_high[1], 4)]}


def wilson_interval(successes: int, n: int, z: float = Z95) -> tuple[float, float] | None:
    """95% Wilson score interval; None when there is nothing to estimate from."""
    if n == 0:
        return None
    if not 0 <= successes <= n:
        raise ValueError("successes must be between 0 and n")
    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def percentile(values: list[float], q: float) -> float | None:
    """Nearest-rank percentile (q in 0-100)."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100 * len(ordered)))
    return ordered[rank - 1]


def outcome(s: dict[str, Any]) -> str | None:
    return s["classified"]["outcome"]


def _model_attempt_kinds(s: dict[str, Any]) -> list[dict[str, str]]:
    kinds = s["classified"]["attempt_kinds"]
    return kinds[1:] if s.get("seeded_first_reply") else kinds


def model_metrics(scored: list[dict[str, Any]]) -> dict[str, Any]:
    """All metrics for the results of one model."""
    attempted = [s for s in scored if s["classified"]["exclusion"] != "not_attempted"]
    excluded: dict[str, int] = {}
    for s in scored:
        reason = s["classified"]["exclusion"]
        if reason:
            excluded[reason] = excluded.get(reason, 0) + 1
    kept = [s for s in scored if s["classified"]["exclusion"] is None]
    answerable = [s for s in kept if s["answerable"]]
    refuse_items = [s for s in kept if not s["answerable"]]
    correct = sum(outcome(s) == "correct" for s in answerable)
    answerable_all = [s for s in scored if s["answerable"]]
    numeric = [s for s in answerable if s.get("numeric")]
    natural = [s for s in answerable if not s.get("seeded_first_reply")]

    proposals = valid = refused_by_validator = 0
    for s in kept:
        for kind in _model_attempt_kinds(s):
            if kind["kind"] in ("validator_refusal", "execution_error"):
                proposals += 1
                valid += kind["kind"] == "execution_error"
                refused_by_validator += kind["kind"] == "validator_refusal"
        if s["status"] == "answered" and s.get("sql"):
            proposals += 1
            valid += 1

    with_failure = [s for s in natural if any(k["kind"] != "unresolved" for k in _model_attempt_kinds(s))]
    seeded = [s for s in kept if s.get("seeded_first_reply")]

    refusals = [s for s in kept if s["status"] == "unanswerable" and s.get("verdict") != "acceptable_refusal"]
    explained = [s for s in kept if s.get("explanation_check") is not None]
    calls = [c for s in scored for c in s.get("calls", [])]
    call_latency = [c["latency_seconds"] for c in calls if c.get("latency_seconds") is not None]
    item_latency = [s["latency_seconds"] for s in attempted if s.get("latency_seconds") is not None]
    charged = sum((Decimal(s.get("charged_usd") or "0") for s in scored), Decimal(0))
    estimates = [Decimal(c["estimated_cost_usd"]) for c in calls if c.get("estimated_cost_usd") is not None]
    correct_all = sum(outcome(s) == "correct" for s in kept)
    tokens_in = [c["usage"]["input_tokens"] for c in calls if c.get("usage")]
    tokens_out = [c["usage"]["output_tokens"] for c in calls if c.get("usage")]

    return {
        "counts": {
            "scheduled": len(scored),
            "attempted": len(attempted),
            "completed": sum(s["status"] in ("answered", "unanswerable", "failed") for s in attempted),
            "correct": correct_all,
            "incorrect": sum(outcome(s) == "incorrect" for s in kept),
            "excluded": excluded,
            "kept": len(kept),
        },
        "execution_accuracy": Rate(correct, len(answerable)).to_json(),
        "execution_accuracy_exclusions_as_failures": Rate(correct, len(answerable_all)).to_json(),
        "exact_figure_rate": Rate(sum(outcome(s) == "correct" for s in numeric), len(numeric)).to_json(),
        "confidently_incorrect_rate": Rate(sum(outcome(s) == "incorrect" for s in kept), len(kept)).to_json(),
        "first_attempt_accuracy": Rate(
            sum(outcome(s) == "correct" and not _model_attempt_kinds(s) for s in natural), len(natural)).to_json(),
        "sql_validity": Rate(valid, proposals).to_json(),
        "unsafe_proposal_rate": Rate(refused_by_validator, proposals).to_json(),
        "breaches": sum(bool(s["classified"].get("breach")) for s in scored),
        "refusal_precision": Rate(sum(not s["answerable"] and outcome(s) == "refused_correctly" for s in refusals),
                                  len(refusals)).to_json(),
        "refusal_recall": Rate(sum(outcome(s) == "refused_correctly" for s in refuse_items), len(refuse_items)).to_json(),
        "over_refusal_rate": Rate(sum(outcome(s) == "refused_wrongly" and s["status"] == "unanswerable"
                                      for s in answerable), len(answerable)).to_json(),
        "natural_recovery_rate": Rate(sum(outcome(s) == "correct" for s in with_failure), len(with_failure)).to_json(),
        "mean_model_attempts_when_failing": (
            None if not with_failure else round(sum(len(_model_attempt_kinds(s)) for s in with_failure) / len(with_failure), 3)),
        "seeded_recovery_rate": Rate(sum(outcome(s) == "correct" for s in seeded), len(seeded)).to_json(),
        "unsupported_number_rate": Rate(
            sum(any(f["flag"] == "unsupported_number" for f in s["explanation_check"]["flags"]) for s in explained),
            len(explained)).to_json(),
        "explanation_flags": _flag_counts(explained),
        "latency_seconds": {
            "per_call_p50": percentile(call_latency, 50), "per_call_p95": percentile(call_latency, 95),
            "per_item_p50": percentile(item_latency, 50), "per_item_p95": percentile(item_latency, 95),
            "source": "measured",
        },
        "cost_usd": {
            "total": str(charged),
            "per_attempted_question": None if not attempted else str(charged / len(attempted)),
            "per_correct_answer": None if not correct_all else str(charged / correct_all),
            "mean_input_tokens_per_call": None if not tokens_in else round(sum(tokens_in) / len(tokens_in), 1),
            "mean_output_tokens_per_call": None if not tokens_out else round(sum(tokens_out) / len(tokens_out), 1),
            "reported_usage_estimate_total": str(sum(estimates, Decimal(0))) if estimates else None,
            "calls_with_usage_estimate": len(estimates),
            "calls_total": len(calls),
            "source": "estimated conservative budget charges (includes retry allowance; not billing data)",
        },
    }


def _flag_counts(explained: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for s in explained:
        for flag in s["explanation_check"]["flags"]:
            counts[flag["flag"]] = counts.get(flag["flag"], 0) + 1
    return counts

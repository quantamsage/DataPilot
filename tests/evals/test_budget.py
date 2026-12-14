"""Pricing and the budget guard: conservative reservations, fail-closed settlement, approvals."""

import json
from datetime import date
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest

from evals.budget import (
    Budget,
    BudgetError,
    BudgetExceeded,
    check_approval,
    read_approvals,
)
from evals.pricing import (
    FORMATTING_ALLOWANCE_TOKENS,
    PricingError,
    estimate_cost,
    input_token_bound,
    load_pricing,
    reservation,
)

PRICING = load_pricing()


def _usage(**fields):
    base = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
    base.update(fields)
    return SimpleNamespace(**base)


def _request(model="claude-opus-5-5", text="x" * 1000, max_tokens=16000, fallbacks=None):
    request = {"model": model, "max_tokens": max_tokens, "system": "s",
               "messages": [{"role": "user", "content": text}], "output_config": {"effort": "low"}}
    if fallbacks:
        request["fallbacks"] = fallbacks
    return request


# --------------------------------------------------------------------------- pricing


def test_pricing_file_lists_the_pilot_models_with_verified_prices() -> None:
    assert set(PRICING.models) >= {"claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"}
    opus = PRICING.require("claude-opus-5-5")
    assert (opus.input, opus.output) == (Decimal(4), Decimal(20))
    haiku = PRICING.require("claude-haiku-5-5")
    assert haiku.for_input(100_000) == (Decimal("0.10"), Decimal("0.50"))
    assert haiku.for_input(100_001) == (Decimal("0.50"), Decimal("2.50"))


def test_unlisted_model_is_refused() -> None:
    with pytest.raises(PricingError, match="no verified price"):
        PRICING.require("claude-opus-4-8")


def test_stale_or_future_prices_are_refused() -> None:
    PRICING.check_fresh(PRICING.verified_on)
    with pytest.raises(PricingError, match="re-check"):
        PRICING.check_fresh(date(2027, 1, 30))
    with pytest.raises(PricingError):
        PRICING.check_fresh(date(2026, 1, 1))


@pytest.mark.parametrize("bad", ['{"verified_on": "2026-12-13"}', '{"verified_on": "x", "max_age_days_for_live_runs": 7, "models": {}}',
                                 '{"verified_on": "2026-12-13", "max_age_days_for_live_runs": 7, "models": {"m": {"input": 1, "output": "2"}}}',
                                 '{"verified_on": "2026-12-13", "max_age_days_for_live_runs": 7, "models": {}}'])
def test_malformed_pricing_fails_closed(tmp_path: Path, bad: str) -> None:
    path = tmp_path / "pricing.json"
    path.write_text(bad, encoding="utf-8")
    with pytest.raises(PricingError):
        load_pricing(path)


def test_input_bound_is_at_least_the_bytes_sent() -> None:
    request = _request(text="é" * 500)  # 2 bytes each in UTF-8
    assert input_token_bound(request) >= 1000 + FORMATTING_ALLOWANCE_TOKENS


def test_reservation_covers_max_output_and_every_retry() -> None:
    request = _request()
    one = reservation(PRICING, request, retries=0)
    assert one >= Decimal(16000) * 20 / 1_000_000
    assert reservation(PRICING, request, retries=2) == one * 3
    with_fallback = reservation(PRICING, _request(fallbacks="default"), retries=0)
    assert with_fallback >= one + Decimal(16000) * 40 / 1_000_000  # priced at the dearest listed model


def test_estimated_cost_from_usage() -> None:
    cost = estimate_cost(PRICING, "claude-opus-5-5", "claude-opus-5-5", _usage(input_tokens=1_000_000, output_tokens=100_000))
    assert cost.usd == Decimal(4) + Decimal(2)


def test_long_context_tier_applies_above_the_threshold() -> None:
    cost = estimate_cost(PRICING, "claude-haiku-5-5", "claude-haiku-5-5", _usage(input_tokens=200_000, output_tokens=0))
    assert cost.usd == Decimal("0.10")  # 200k at $0.50/M


def test_fallback_iterations_are_each_priced_at_their_own_model() -> None:
    usage = _usage(input_tokens=10, output_tokens=10, iterations=[
        SimpleNamespace(type="message", model="claude-opus-5-5", input_tokens=1_000_000, output_tokens=0,
                        cache_read_input_tokens=0, cache_creation_input_tokens=0),
        SimpleNamespace(type="fallback_message", model="claude-sonnet-5-5", input_tokens=1_000_000, output_tokens=0,
                        cache_read_input_tokens=0, cache_creation_input_tokens=0),
    ])
    assert estimate_cost(PRICING, "claude-opus-5-5", "claude-sonnet-5-5", usage).usd == Decimal(6)


@pytest.mark.parametrize(
    ("served", "usage", "why"),
    [
        ("claude-opus-4-8", _usage(input_tokens=1), "no verified price"),
        ("claude-opus-5-5", None, "no usage"),
        ("claude-opus-5-5", _usage(input_tokens=1, cache_creation_input_tokens=5), "cache-write"),
        ("claude-haiku-5-5", _usage(input_tokens=1, cache_read_input_tokens=5), "cache-read"),
        ("claude-opus-5-5", _usage(iterations=[SimpleNamespace(type="compaction")]), "cannot be priced"),
    ],
)
def test_unpriceable_usage_gives_unknown_cost(served, usage, why) -> None:
    cost = estimate_cost(PRICING, "claude-opus-5-5", served, usage)
    assert cost.usd is None and why in cost.reason


# --------------------------------------------------------------------------- approvals


def _budget_md(tmp_path: Path, rows: str) -> Path:
    path = tmp_path / "BUDGET.md"
    path.write_text("| Approval | Cap (USD) | Status | Scope | By |\n|---|---|---|---|---|\n" + rows, encoding="utf-8")
    return path


def test_the_committed_pilot_approval_is_awaiting() -> None:
    pilot = read_approvals()["PILOT-1"]
    assert (pilot.cap, pilot.status) == (Decimal("5.00"), "AWAITING")
    with pytest.raises(BudgetError, match="not APPROVED"):
        check_approval("PILOT-1", Decimal(5))


def test_approval_rules(tmp_path: Path) -> None:
    path = _budget_md(tmp_path, "| RUN-1 | 5.00 | APPROVED | x | Judy |\n| RUN-2 | 3 | REJECTED | x | |\n")
    assert check_approval("RUN-1", Decimal("4.5"), path).cap == Decimal(5)
    for approval_id, cap, message in [("RUN-1", Decimal("5.01"), "exceeds"), ("RUN-2", Decimal(1), "not APPROVED"),
                                      ("RUN-9", Decimal(1), "no approval"), ("RUN-1", Decimal(0), "positive")]:
        with pytest.raises(BudgetError, match=message):
            check_approval(approval_id, cap, path)


def test_ambiguous_approval_log_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(BudgetError, match="twice"):
        read_approvals(_budget_md(tmp_path, "| RUN-1 | 5 | APPROVED | | |\n| RUN-1 | 50 | APPROVED | | |\n"))
    with pytest.raises(BudgetError, match="unreadable cap"):
        read_approvals(_budget_md(tmp_path, "| RUN-1 | five | APPROVED | | |\n"))


# --------------------------------------------------------------------------- the guard


def test_reserve_refuses_before_the_cap_would_be_crossed(tmp_path: Path) -> None:
    budget = Budget("RUN-1", Decimal(1), tmp_path / "ledger.jsonl", "r1")
    held = budget.reserve(Decimal("0.60"), "a")
    with pytest.raises(BudgetExceeded):
        budget.reserve(Decimal("0.50"), "b")  # 0.60 outstanding + 0.50 > 1
    budget.settle(held, SimpleNamespace(usd=Decimal("0.10"), reason="measured"))
    budget.reserve(Decimal("0.50"), "b")  # 0.10 + 0.50 fits
    assert budget.total_committed == Decimal("0.60")


def test_unknown_cost_keeps_the_whole_reservation(tmp_path: Path) -> None:
    budget = Budget("RUN-1", Decimal(1), tmp_path / "ledger.jsonl", "r1")
    held = budget.reserve(Decimal("0.40"), "a")
    assert budget.settle(held, SimpleNamespace(usd=None, reason="unknown")) == Decimal("0.40")
    assert budget.unknown_cost_calls == 1


def test_spend_accumulates_across_runs_and_crashes_count_in_full(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    first = Budget("RUN-1", Decimal(1), ledger, "r1")
    first.settle(first.reserve(Decimal("0.30"), "a"), SimpleNamespace(usd=Decimal("0.05"), reason=""))
    first.reserve(Decimal("0.20"), "b")  # never settled: the process "crashed"
    other = Budget("RUN-2", Decimal(1), ledger, "x")
    other.reserve(Decimal("0.90"), "c")  # a different approval does not count
    second = Budget("RUN-1", Decimal(1), ledger, "r2")
    assert second.prior_charged == Decimal("0.25")
    with pytest.raises(BudgetExceeded):
        second.reserve(Decimal("0.80"), "d")


def test_corrupt_ledger_fails_closed(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text(json.dumps({"type": "reserve", "approval": "RUN-1", "id": "a"}) + "\n", encoding="utf-8")
    with pytest.raises(BudgetError, match="unreadable"):
        Budget("RUN-1", Decimal(1), ledger, "r")


def test_ledger_never_contains_prompts_or_keys(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    budget = Budget("RUN-1", Decimal(1), ledger, "r1")
    budget.settle(budget.reserve(Decimal("0.1"), "core-001/sql"), SimpleNamespace(usd=Decimal("0.01"), reason="ok"))
    keys = {k for line in ledger.read_text(encoding="utf-8").splitlines() for k in json.loads(line)}
    assert keys <= {"type", "id", "approval", "run_id", "amount", "label", "at", "charged", "estimated", "reason"}


def test_stale_budget_instances_cannot_overspend(tmp_path):
    ledger = tmp_path / 'ledger.jsonl'
    first = Budget('RUN-1', Decimal(5), ledger, 'first')
    second = Budget('RUN-1', Decimal(5), ledger, 'second')
    first.reserve(Decimal(3), 'first')
    with pytest.raises(BudgetExceeded):
        second.reserve(Decimal(3), 'second')


def test_locked_ledger_refuses_second_writer(tmp_path):
    ledger = tmp_path / 'ledger.jsonl'
    first = Budget('RUN-1', Decimal(5), ledger, 'first')
    second = Budget('RUN-1', Decimal(5), ledger, 'second')
    with first._locked(), pytest.raises(BudgetError, match='locked'):
        second.reserve(Decimal(1), 'second')


@pytest.mark.parametrize('bad', ['duplicate', 'orphan', 'negative', 'nan', 'wrong_run', 'duplicate_settle'])
def test_inconsistent_ledger_refused(tmp_path, bad):
    ledger = tmp_path / 'ledger.jsonl'
    reserve = dict(type='reserve', id='a', approval='RUN-1', run_id='r', amount='1')
    settle = dict(type='settle', id='a', approval='RUN-1', run_id='r', charged='0.5')
    entries = {
        'duplicate': [reserve, reserve], 'orphan': [settle],
        'negative': [dict(reserve, amount='-1')], 'nan': [dict(reserve, amount='NaN')],
        'wrong_run': [reserve, dict(settle, run_id='other')],
        'duplicate_settle': [reserve, settle, settle],
    }[bad]
    ledger.write_text('\n'.join(map(json.dumps, entries)) + '\n', encoding='utf-8')
    with pytest.raises(BudgetError):
        Budget('RUN-2', Decimal(5), ledger, 'new')


@pytest.mark.parametrize("retries,expected", [(0, "0.1"), (1, "1.6"), (2, "2.1")])
def test_retry_allowance_retained(retries, expected):
    from evals.pricing import CostEstimate, retry_adjusted_cost
    assert retry_adjusted_cost(CostEstimate(Decimal("0.1"), "usage"), Decimal(3), retries).usd == Decimal(expected)


@pytest.mark.parametrize("value", [None, Decimal("NaN"), Decimal("-1")])
def test_retry_unknown_cost_retains_full_reservation(tmp_path, value):
    from evals.pricing import CostEstimate, retry_adjusted_cost
    budget = Budget("RUN-1", Decimal(5), tmp_path / "ledger", "run")
    held = budget.reserve(Decimal(3), "call")
    assert budget.settle(held, retry_adjusted_cost(CostEstimate(value, "usage"), held.amount, 2)) == Decimal(3)

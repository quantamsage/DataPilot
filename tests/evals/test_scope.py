from decimal import Decimal

import pytest

from evals.budget import Budget, BudgetError
from evals.scope import claim_scope, validate_scope

MODEL = "claude-haiku-5-5"
IDS = [f"item-{i}" for i in range(30)]


@pytest.mark.parametrize("ids,stage", [(IDS[:1], "smoke"), (IDS, "pilot")])
def test_valid_scope(ids, stage):
    assert validate_scope("PILOT-1", [MODEL], "dev", 1, ids, IDS) == stage


@pytest.mark.parametrize("approval,models,split,reps,ids", [
    ("OTHER", [MODEL], "dev", 1, IDS),
    ("PILOT-1", ["other"], "dev", 1, IDS),
    ("PILOT-1", [MODEL, MODEL], "dev", 1, IDS),
    ("PILOT-1", [MODEL], "holdout", 1, IDS),
    ("PILOT-1", [MODEL], "dev", 2, IDS),
    ("PILOT-1", [MODEL], "dev", 1, IDS[1:]),
    ("PILOT-1", [MODEL], "dev", 1, IDS[::-1]),
])
def test_invalid_scope(approval, models, split, reps, ids):
    with pytest.raises(BudgetError):
        validate_scope(approval, models, split, reps, ids, IDS)


def test_persistent_claims(tmp_path):
    path = tmp_path / "ledger.jsonl"
    def budget(run):
        return Budget("PILOT-1", Decimal(5), path, run)
    with pytest.raises(BudgetError):
        claim_scope(budget("early"), [MODEL], "pilot")
    first, second = budget("first"), budget("second")
    claim_scope(first, [MODEL], "smoke")
    with pytest.raises(BudgetError):
        claim_scope(second, [MODEL], "smoke")
    claim_scope(second, [MODEL], "pilot")
    with pytest.raises(BudgetError):
        claim_scope(budget("third"), [MODEL], "pilot")


def test_corrupt_scope_fails_closed(tmp_path):
    path = tmp_path / "ledger.jsonl"
    path.with_name(path.name + ".scope.jsonl").write_text("broken\n")
    with pytest.raises(BudgetError):
        claim_scope(Budget("PILOT-1", Decimal(5), path, "run"), [MODEL], "smoke")


def test_shared_lock_refuses_concurrent_claim(tmp_path):
    path = tmp_path / "ledger.jsonl"
    first = Budget("PILOT-1", Decimal(5), path, "first")
    second = Budget("PILOT-1", Decimal(5), path, "second")
    with first._locked():
        with pytest.raises(BudgetError):
            claim_scope(second, [MODEL], "smoke")

"""Fail-closed live-run scope. Claims consume the entire schedule before execution.

A cancelled confirmation consumes nothing; a crash or partial run consumes its
claim. No automatic retry or refund is authorized by PILOT-1.
"""
import json
import os

from evals.budget import Budget, BudgetError

PILOT_MODELS = frozenset({"claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"})
SCOPES = {"PILOT-1": PILOT_MODELS}


def validate_scope(approval: str, models: list[str], split: str, repetitions: int,
                   ids: list[str], canonical: list[str]) -> str:
    allowed = SCOPES.get(approval)
    if allowed is None:
        raise BudgetError("no machine-readable execution scope for approval")
    if not models or len(set(models)) != len(models) or not set(models) <= allowed:
        raise BudgetError("models outside approved execution scope or duplicated")
    if split != "dev" or repetitions != 1:
        raise BudgetError("scope requires dev split and one repetition")
    if len(canonical) != 30 or len(set(canonical)) != 30:
        raise BudgetError("canonical pilot schedule must contain 30 distinct items")
    if ids == canonical[:1]:
        return "smoke"
    if ids == canonical:
        return "pilot"
    raise BudgetError("scope requires the canonical 1-item smoke or 30-item pilot schedule")


def claim_scope(budget: Budget, models: list[str], stage: str) -> None:
    """Atomically claim stages under the shared budget lock, before any API call."""
    allowed = SCOPES.get(budget.approval_id)
    if (allowed is None or not models or len(set(models)) != len(models)
            or not set(models) <= allowed or stage not in {"smoke", "pilot"}):
        raise BudgetError("invalid scope claim")
    path = budget.ledger_path.with_name(budget.ledger_path.name + ".scope.jsonl")
    with budget._locked():
        budget._load_prior()
        seen = set()
        runs = set()
        try:
            lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
            for line in lines:
                row = json.loads(line)
                approval, run, prior_stage, prior_models = (row[k] for k in ("approval", "run_id", "stage", "models"))
                if (not isinstance(run, str) or not run or run in runs or approval not in SCOPES
                        or prior_stage not in {"smoke", "pilot"} or not isinstance(prior_models, list)
                        or not prior_models or len(set(prior_models)) != len(prior_models)
                        or not set(prior_models) <= SCOPES[approval]):
                    raise ValueError("invalid scope record")
                for model in prior_models:
                    key = (approval, model, prior_stage)
                    if key in seen or (prior_stage == "pilot" and (approval, model, "smoke") not in seen):
                        raise ValueError("inconsistent scope history")
                    seen.add(key)
                runs.add(run)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            raise BudgetError("scope ledger unreadable or inconsistent") from exc
        if budget.run_id in runs:
            raise BudgetError("run already claimed")
        for model in models:
            if (budget.approval_id, model, stage) in seen:
                raise BudgetError(f"{model} {stage} allowance already consumed")
            if stage == "pilot" and (budget.approval_id, model, "smoke") not in seen:
                raise BudgetError(f"{model} requires a smoke claim first")
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"approval": budget.approval_id, "run_id": budget.run_id,
                                     "stage": stage, "models": models}, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

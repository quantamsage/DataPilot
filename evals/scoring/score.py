"""Score a recorded run: re-check attempts, classify, check explanations, compute metrics.

Re-checks need the dataset metadata of the run. The datasets are uploaded again into
a fresh, local workspace through the real ``create_dataset``; the restrictions come
out the same because the files, the ingestion code and the commit are the same. If
the current commit differs from the run's, every reconstructed label is marked as
re-checked at a different commit and the report says so.
"""

from decimal import Decimal
from pathlib import Path
from typing import Any

from evals import datasets
from evals.benchmark import Item, assign_splits, load_items
from evals.gold import gold_for
from evals.gold.crosscheck import disagreements
from evals.manifest import git_state
from evals.scoring.explanation import check_explanation
from evals.scoring.metrics import model_metrics
from evals.scoring.recheck import classify_attempts
from evals.scoring.taxonomy import classify
from evals.workspace import UploadFailed, Workspace, evaluation_settings


def _numeric(item: Item) -> bool:
    if not item.answerable:
        return False
    answer = gold_for(item.dataset, item.gold_spec)
    return any(isinstance(v, int | Decimal) and not isinstance(v, bool) for row in answer.rows for v in row)


def score_results(results: list[dict[str, Any]], work: Path, run_commit: str | None = None) -> dict[str, Any]:
    items = {i.id: i for i in load_items()}
    splits = assign_splits(list(items.values()))
    current = git_state()["commit"]
    same_commit = run_commit is not None and current == run_commit
    evaluator_cache: dict[str, str | None] = {}
    workspace = Workspace(evaluation_settings(work))
    scored: list[dict[str, Any]] = []
    try:
        for result in results:
            item = items.get(result["item_id"])
            s = dict(result)
            if item is None:
                s.update(answerable=False, numeric=False, split=None, explanation_check=None,
                         classified=classify(result, [], f"unknown item {result['item_id']}").to_json())
                scored.append(s)
                continue
            if item.id not in evaluator_cache:
                problems = disagreements(item.dataset, item.gold_spec) if item.answerable else []
                evaluator_cache[item.id] = f"gold cross-check disagrees: {problems}" if problems else None
            try:
                prepared = workspace.prepare(item.dataset)
                kinds = classify_attempts(result.get("attempts", []), prepared.table_name, prepared.restricted)
                # A replay that cannot reproduce the recorded verdict is an evaluator problem too.
                problem = result.get("replay_problem") or evaluator_cache[item.id]
            except UploadFailed as exc:
                prepared, kinds, problem = None, [], f"re-check upload failed: {exc}"
            classified = classify(result, kinds, problem)
            check = None
            if result["status"] == "answered" and result.get("explanation") and prepared is not None:
                check = check_explanation(
                    result["explanation"], question=item.question, result_rows=result.get("result_rows") or [],
                    row_count=result.get("result_row_count"), truncated=bool(result.get("result_truncated")),
                    data_text=str(prepared.schema_context), expect=item.expect.get("explanation"),
                ).to_json()
            s.update(answerable=item.answerable, numeric=_numeric(item), split=splits[item.id],
                     explanation_check=check, classified=classified.to_json(),
                     recheck_same_commit=same_commit)
            scored.append(s)
    finally:
        workspace.close()

    by_model: dict[str, list[dict[str, Any]]] = {}
    for s in scored:
        by_model.setdefault(s["model"], []).append(s)
    return {
        "scored": scored,
        "metrics": {model: model_metrics(rows) for model, rows in by_model.items()},
        "by_category": {model: {c: model_metrics([r for r in rows if r["category"] == c])
                                for c in sorted({r["category"] for r in rows})}
                        for model, rows in by_model.items()},
        "recheck": {"run_commit": run_commit, "current_commit": current, "same_commit": same_commit},
        "known_ingestion_deviations": {k: list(d.known_deviations) for k, d in datasets.DATASETS.items()
                                       if d.known_deviations},
    }

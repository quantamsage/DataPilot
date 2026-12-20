"""Manual review for local runs (addendum §G.4, decision C10).

The scope is 27 reviews: all 12 acceptance item-runs (6 items × 2 runs), plus 15
dev items from the full run.

The 15 are chosen by item, before any outcome exists:

* the pool is the 100 dev items outside the acceptance set;
* the allocation is fixed by largest remainders (core 5, integrity 3, refuse 2,
  second_domain 2, correction 2, security 1);
* one ``random.Random(20261218)`` draws ``rng.sample(sorted ids, quota)`` for each
  category in alphabetical order.

The result is written to a pre-registration file before the dev run, and the dev
run refuses to start unless that file matches this computation exactly.

Review rows use the existing review columns (``evals.manual_review.COLUMNS``), so
``load_labels`` reads them unchanged. Unlike the Anthropic sample, every selected
item is included whatever its outcome. A refusal or failure is shown in the
explanation column as a bracketed status, because the review covers the whole
item, not only the explanation's wording.
"""

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

from evals.benchmark import Item, assign_splits, load_items
from evals.local import ACCEPTANCE_IDS
from evals.manual_review import COLUMNS, write_review_files

SEED = 20261218
ALLOCATION = {"core": 5, "integrity": 3, "refuse": 2, "second_domain": 2, "correction": 2, "security": 1}
METHOD = ("Stratified by category over the 100 dev items not in the acceptance set; allocation by largest "
          "remainders (core 5, integrity 3, refuse 2, second_domain 2, correction 2, security 1; the "
          "correction/security tie broken alphabetically); one random.Random(20261218) draws "
          "rng.sample(sorted item ids, quota) per category in alphabetical category order. Selected by item, "
          "before any outcome exists.")


class PreregistrationError(ValueError):
    pass


def pool(items: list[Item] | None = None) -> dict[str, list[str]]:
    items = items if items is not None else load_items()
    splits = assign_splits(items)
    by_category: dict[str, list[str]] = {}
    for item in items:
        if splits[item.id] == "dev" and item.id not in ACCEPTANCE_IDS:
            by_category.setdefault(item.category, []).append(item.id)
    return {c: sorted(ids) for c, ids in sorted(by_category.items())}


def draw(items: list[Item] | None = None, seed: int = SEED) -> dict[str, list[str]]:
    candidates = pool(items)
    if set(candidates) != set(ALLOCATION):
        raise PreregistrationError(f"dev categories {sorted(candidates)} differ from the allocation")
    rng = random.Random(seed)
    return {c: sorted(rng.sample(candidates[c], ALLOCATION[c])) for c in sorted(ALLOCATION)}


def preregistration(items: list[Item] | None = None) -> dict[str, Any]:
    selected = draw(items)
    ids = [i for c in sorted(selected) for i in selected[c]]
    return {
        "purpose": "Pre-registered manual-review sample for the local full dev run (L1 §G.4).",
        "seed": SEED, "method": METHOD, "allocation": ALLOCATION,
        "pool_size": sum(len(v) for v in pool(items).values()),
        "excluded_acceptance_ids": list(ACCEPTANCE_IDS),
        "by_category": selected, "item_ids": ids,
        "sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
    }


def verify_preregistration(path: Path, items: list[Item] | None = None) -> dict[str, Any]:
    """Load a pre-registration file and check it is exactly what the method produces."""
    try:
        recorded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PreregistrationError("the pre-registration file could not be read") from exc
    expected = preregistration(items)
    if recorded != expected:
        raise PreregistrationError("the pre-registration file does not match the pre-registered method and seed")
    return recorded


def _shown(record: dict[str, Any]) -> str:
    if record.get("status") == "answered" and record.get("explanation"):
        return str(record["explanation"])
    if record.get("status") == "refused":
        return f"[refused] {record.get('reason') or ''}".strip()
    return f"[{record.get('status')}] {record.get('reason') or ''}".strip()


PREVIEW_ROWS = 10


def _preview(record: dict[str, Any]) -> str:
    if record.get("result_columns") is None:
        return ""
    preview = {"columns": record["result_columns"], "rows": (record.get("result_rows") or [])[:PREVIEW_ROWS],
               "row_count": record.get("result_row_count")}
    return json.dumps(preview, default=str)


def review_rows(records: list[dict[str, Any]], item_ids: list[str], questions: dict[str, str],
                seed: int = SEED) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    """Rows for every (run, item) among ``records`` whose item is in ``item_ids``, shuffled; plus the key."""
    wanted = set(item_ids)
    chosen = [r for r in records if r["item_id"] in wanted]
    missing = wanted - {r["item_id"] for r in chosen}
    if missing:
        raise PreregistrationError(f"selected items have no record: {sorted(missing)}")
    random.Random(seed).shuffle(chosen)
    rows, key = [], []
    for n, record in enumerate(chosen, start=1):
        sample_id = f"L{n:03d}"
        rows.append({c: "" for c in COLUMNS} | {
            "sample_id": sample_id, "question": questions[record["item_id"]],
            "result_preview": _preview(record),
            "explanation": _shown(record)})
        key.append({"sample_id": sample_id, "run_id": record.get("run_id"), "model": record.get("model"),
                    "item_id": record["item_id"], "repetition": record.get("repetition", 1),
                    "status": record.get("status")})
    return rows, key


def write_local_review(folder: Path, records: list[dict[str, Any]], item_ids: list[str]) -> int:
    questions = {i.id: i.question for i in load_items()}
    rows, key = review_rows(records, item_ids, questions)
    write_review_files(folder, rows, key, SEED)
    return len(rows)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m evals.local_review")
    p.add_argument("--write-preregistration", type=Path, metavar="FILE",
                   help="write the pre-registered 15-item sample (refuses to replace a file)")
    args = p.parse_args(argv)
    if args.write_preregistration is None:
        print(json.dumps(preregistration(), indent=2))
        return 0
    with args.write_preregistration.open("x", encoding="utf-8") as handle:
        json.dump(preregistration(), handle, indent=2)
    print(f"written: {args.write_preregistration.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""``holdout.lock``: freezes the hold-out split before any real-model call (design §3.7).

The lock lists every hold-out item id with a fingerprint covering:

* the item exactly as written (question, expected behaviour, reference, controls),
* the fingerprint of its dataset (records, rendering, declared ingestion),
* the gold answer computed from that dataset (for answerable items).

``verify`` compares the lock with the current benchmark and returns every problem:
a different benchmark version, an item missing from or added to the hold-out set,
or a changed fingerprint (question, expected answer, data or gold). Any problem
means hold-out items must not run. Changing a hold-out item requires a new benchmark
version and a new lock; earlier results keep their version label.
"""

import hashlib
import json
from pathlib import Path
from typing import Any

from evals import datasets
from evals.benchmark import BENCHMARK_DIR, Item, assign_splits, load_items, version
from evals.gold import gold_for

LOCK_PATH = BENCHMARK_DIR / "holdout.lock"
LOCK_FORMAT = 1


class LockError(Exception):
    """The hold-out lock does not match the benchmark: hold-out items must not run."""


def item_fingerprint(item: Item) -> str:
    payload: dict[str, Any] = {
        "item_sha256": item.content_sha256(),
        "dataset_sha256": datasets.get(item.dataset).fingerprint(),
        "gold": gold_for(item.dataset, item.gold_spec).to_json() if item.answerable else None,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def build_lock(items: list[Item] | None = None) -> dict[str, Any]:
    items = items if items is not None else load_items()
    splits = assign_splits(items)
    return {
        "format": LOCK_FORMAT,
        "benchmark_version": version(),
        "split_rule": "per category, items sorted by SHA-256 of their id; the first round(30%) are hold-out",
        "items": {i.id: item_fingerprint(i) for i in sorted(items, key=lambda i: i.id) if splits[i.id] == "holdout"},
    }


def render_lock(lock: dict[str, Any]) -> str:
    return json.dumps(lock, indent=2, sort_keys=True) + "\n"


def lock_sha256(path: Path = LOCK_PATH) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(path: Path = LOCK_PATH, items: list[Item] | None = None) -> list[str]:
    """Every difference between the lock file and the current benchmark (empty if none)."""
    try:
        locked = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"holdout.lock cannot be read: {exc}"]
    if not isinstance(locked, dict) or locked.get("format") != LOCK_FORMAT or not isinstance(locked.get("items"), dict):
        return ["holdout.lock has an unknown format"]
    current = build_lock(items)
    problems = []
    if locked.get("benchmark_version") != current["benchmark_version"]:
        problems.append(f"lock is for benchmark {locked.get('benchmark_version')}, "
                        f"the benchmark is {current['benchmark_version']}")
    for item_id in sorted(set(locked["items"]) - set(current["items"])):
        problems.append(f"{item_id}: locked as hold-out but missing from the current hold-out set")
    for item_id in sorted(set(current["items"]) - set(locked["items"])):
        problems.append(f"{item_id}: in the hold-out set but not in the lock")
    for item_id in sorted(set(locked["items"]) & set(current["items"])):
        if locked["items"][item_id] != current["items"][item_id]:
            problems.append(f"{item_id}: changed since it was locked (question, expected answer, data or gold)")
    return problems


def require_valid(path: Path = LOCK_PATH) -> None:
    problems = verify(path)
    if problems:
        raise LockError("hold-out items cannot run: " + "; ".join(problems[:5])
                        + (f" (+{len(problems) - 5} more)" if len(problems) > 5 else ""))

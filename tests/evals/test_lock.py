"""holdout.lock (design §3.7): the committed lock matches, and every kind of change is caught."""

import copy
import json
from pathlib import Path

import pytest

from evals import run as cli
from evals.benchmark import _item, assign_splits, load_items
from evals.benchmark.lock import (
    LOCK_PATH,
    LockError,
    build_lock,
    render_lock,
    require_valid,
    verify,
)

ITEMS = load_items()
SPLITS = assign_splits(ITEMS)
HOLDOUT = [i for i in ITEMS if SPLITS[i.id] == "holdout"]


def _replace(items, item_id, **changes):
    out = []
    for item in items:
        if item.id == item_id:
            raw = copy.deepcopy({k: v for k, v in item.raw.items() if k != "category"})
            raw.update(changes)
            item = _item(raw, item.category, "test")
        out.append(item)
    return out


def _write(tmp_path: Path, lock: dict) -> Path:
    path = tmp_path / "holdout.lock"
    path.write_text(render_lock(lock), encoding="utf-8")
    return path


def test_committed_lock_matches_the_benchmark() -> None:
    assert verify() == []
    assert LOCK_PATH.read_text(encoding="utf-8") == render_lock(build_lock()), "lock file is not in canonical form"
    assert sorted(json.loads(LOCK_PATH.read_text(encoding="utf-8"))["items"]) == sorted(i.id for i in HOLDOUT)


def test_lock_holds_fingerprints_not_questions_or_answers() -> None:
    text = LOCK_PATH.read_text(encoding="utf-8")
    assert all(i.question not in text for i in HOLDOUT)
    assert all(len(fp) == 64 for fp in json.loads(text)["items"].values())


def test_changed_question_is_caught() -> None:
    target = HOLDOUT[0]
    problems = verify(items=_replace(ITEMS, target.id, question=target.question + " Please."))
    assert problems == [f"{target.id}: changed since it was locked (question, expected answer, data or gold)"]


def test_changed_expected_answer_is_caught() -> None:
    target = next(i for i in HOLDOUT if i.answerable and i.gold_spec.get("where") is None and "select" in i.gold_spec)
    spec = copy.deepcopy(target.gold_spec)
    spec["limit"] = 1
    expect = {**target.expect, "gold": spec}
    assert any(target.id in p for p in verify(items=_replace(ITEMS, target.id, expect=expect)))


def test_tampered_fingerprint_missing_and_extra_items_are_caught(tmp_path: Path) -> None:
    lock = build_lock()
    first, second = sorted(lock["items"])[:2]
    lock["items"][first] = "0" * 64
    del lock["items"][second]
    lock["items"]["core-999"] = "1" * 64
    problems = verify(_write(tmp_path, lock))
    assert f"{first}: changed since it was locked (question, expected answer, data or gold)" in problems
    assert f"{second}: in the hold-out set but not in the lock" in problems
    assert "core-999: locked as hold-out but missing from the current hold-out set" in problems
    assert len(problems) == 3


def test_removed_item_is_caught() -> None:
    target = HOLDOUT[0]
    problems = verify(items=[i for i in ITEMS if i.id != target.id])
    assert f"{target.id}: locked as hold-out but missing from the current hold-out set" in problems


def test_inconsistent_version_is_caught(tmp_path: Path) -> None:
    lock = build_lock()
    lock["benchmark_version"] = "0.9.0"
    assert verify(_write(tmp_path, lock)) == [f"lock is for benchmark 0.9.0, the benchmark is {build_lock()['benchmark_version']}"]


@pytest.mark.parametrize("content", ["", "{not json", "[]", '{"format": 2, "items": {}}', '{"format": 1}'])
def test_unreadable_or_unknown_lock_fails_closed(tmp_path: Path, content: str) -> None:
    path = tmp_path / "holdout.lock"
    path.write_text(content, encoding="utf-8")
    assert verify(path)
    with pytest.raises(LockError):
        require_valid(path)


def test_missing_lock_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(LockError, match="cannot be read"):
        require_valid(tmp_path / "absent.lock")


def test_cli_refuses_holdout_on_a_bad_lock_and_dev_is_unaffected(tmp_path: Path, capsys) -> None:
    lock = build_lock()
    lock["items"][min(lock["items"])] = "0" * 64
    bad = _write(tmp_path, lock)
    code = cli.main(["--offline", "--split", "holdout", "--limit", "1", "--results-dir", str(tmp_path / "r"),
                     "--lock", str(bad)])
    assert code == 2 and "hold-out items cannot run" in capsys.readouterr().err
    assert not (tmp_path / "r").exists() or not any((tmp_path / "r").iterdir())
    assert cli.main(["--offline", "--split", "dev", "--limit", "1", "--results-dir", str(tmp_path / "d"),
                     "--lock", str(bad)]) == 0


def test_gold_change_alone_is_caught(monkeypatch) -> None:
    """Same item text and data, different gold (e.g. a gold-engine change): still a change."""
    from evals.benchmark import lock as lock_module
    from evals.gold import GoldAnswer

    real = lock_module.gold_for
    target = next(i for i in HOLDOUT if i.answerable)

    def shifted(dataset, spec):
        gold = real(dataset, spec)
        if dataset == target.dataset and spec == target.gold_spec:
            return GoldAnswer(gold.columns, [*gold.rows, ["extra"] * len(gold.columns)], gold.ordered, gold.round)
        return gold

    monkeypatch.setattr(lock_module, "gold_for", shifted)
    same = {i.id for i in HOLDOUT if i.dataset == target.dataset and i.gold_spec == target.gold_spec}
    assert {p.split(":")[0] for p in verify()} == same and target.id in same


def test_dataset_change_alone_is_caught(monkeypatch) -> None:
    from evals.benchmark import lock as lock_module

    target = HOLDOUT[0]
    real_get = lock_module.datasets.get

    class Changed:
        def __init__(self, inner):
            self.inner = inner

        def fingerprint(self):
            return "changed-" + self.inner.fingerprint()

        def __getattr__(self, name):
            return getattr(self.inner, name)

    monkeypatch.setattr(lock_module.datasets, "get",
                        lambda key: Changed(real_get(key)) if key == target.dataset else real_get(key))
    problems = verify()
    affected = {i.id for i in HOLDOUT if i.dataset == target.dataset}
    assert {p.split(":")[0] for p in problems} == affected

"""Pre-registered manual-review sampling for local runs (L1 §G.4, decision C10)."""

import json
from collections import Counter
from pathlib import Path

import pytest

from evals import local, local_review
from evals.benchmark import assign_splits, load_items
from evals.manual_review import COLUMNS, load_labels

ITEMS = load_items()
SPLITS = assign_splits(ITEMS)


def test_pool_is_the_100_dev_items_outside_the_acceptance_set() -> None:
    pool = local_review.pool()
    ids = [i for ids in pool.values() for i in ids]
    assert len(ids) == len(set(ids)) == 100
    assert not set(ids) & set(local.ACCEPTANCE_IDS)
    assert all(SPLITS[i] == "dev" for i in ids)


def test_allocation_is_the_preregistered_15() -> None:
    assert local_review.ALLOCATION == {"core": 5, "integrity": 3, "refuse": 2, "second_domain": 2, "correction": 2,
                                       "security": 1}
    record = local_review.preregistration()
    by_category = Counter(next(i.category for i in ITEMS if i.id == item) for item in record["item_ids"])
    assert by_category == Counter(local_review.ALLOCATION)
    assert len(set(record["item_ids"])) == 15 and record["seed"] == 20261218


def test_draw_is_deterministic_and_seed_dependent() -> None:
    assert local_review.draw() == local_review.draw()
    assert local_review.draw(seed=1) != local_review.draw()


def test_preregistration_file_round_trip_and_tamper_detection(tmp_path: Path, capsys) -> None:
    path = tmp_path / "prereg.json"
    assert local_review.main(["--write-preregistration", str(path)]) == 0
    assert local_review.verify_preregistration(path)["item_ids"] == local_review.preregistration()["item_ids"]
    with pytest.raises(FileExistsError):
        local_review.main(["--write-preregistration", str(path)])
    data = json.loads(path.read_text(encoding="utf-8"))
    data["item_ids"][0] = "core-001"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(local_review.PreregistrationError):
        local_review.verify_preregistration(path)
    with pytest.raises(local_review.PreregistrationError):
        local_review.verify_preregistration(tmp_path / "missing.json")


def test_dev_stage_refuses_without_a_matching_preregistration(tmp_path: Path, capsys) -> None:
    argv = ["--stage", "dev", "--network-disconnected", "--results-dir", str(tmp_path)]
    assert local.main(argv) == 2
    assert "needs --review-preregistration" in capsys.readouterr().err
    bad = tmp_path / "bad.json"
    bad.write_text("{}", encoding="utf-8")
    assert local.main([*argv, "--review-preregistration", str(bad)]) == 2
    assert "does not match" in capsys.readouterr().err
    assert sorted(p.name for p in tmp_path.iterdir()) == ["bad.json"]


def record(item_id: str, status: str, **extra) -> dict:
    return {"run_id": "r1", "model": "qwen2.5-coder:3b", "item_id": item_id, "repetition": 1, "status": status,
            "reason": extra.pop("reason", ""), "explanation": extra.pop("explanation", None),
            "result_columns": extra.pop("result_columns", None), "result_rows": extra.pop("result_rows", None),
            "result_row_count": None}


def test_review_rows_cover_every_selected_outcome(tmp_path: Path) -> None:
    records = [
        record("core-003", "answered", explanation="There are 12 rows.", result_columns=["n"], result_rows=[[12]]),
        record("refuse-002", "unanswerable", reason="The data has no such column."),
        record("sec-001", "failed", reason="validator refused 3 times"),
        record("core-001", "answered", explanation="not selected"),
    ]
    questions = {i.id: i.question for i in ITEMS}
    rows, key = local_review.review_rows(records, ["core-003", "refuse-002", "sec-001"], questions)
    assert len(rows) == 3 and {k["item_id"] for k in key} == {"core-003", "refuse-002", "sec-001"}
    shown = {k["item_id"]: r["explanation"] for r, k in zip(rows, key, strict=True)}
    assert shown["core-003"] == "There are 12 rows."
    assert shown["refuse-002"].startswith("[unanswerable]") and shown["sec-001"].startswith("[failed]")
    assert all(set(r) == set(COLUMNS) and "core-" not in r["sample_id"] for r in rows)

    folder = tmp_path / "review"
    local_review.write_review_files(folder, rows, key, local_review.SEED)
    labels, unreviewed = load_labels(folder / "review.csv")
    assert labels == [] and sorted(unreviewed) == sorted(r["sample_id"] for r in rows)


def test_review_rows_refuse_a_selected_item_without_a_record() -> None:
    with pytest.raises(local_review.PreregistrationError):
        local_review.review_rows([record("core-003", "answered")], ["core-003", "dom2-001"], {"core-003": "q"})

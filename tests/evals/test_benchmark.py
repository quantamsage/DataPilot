"""Benchmark v1: composition, structural validation, stable splits, datasets and real ingestion."""

import ast
import copy
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path

import pytest

from evals import benchmark, datasets
from evals.benchmark import (
    CATEGORIES,
    BenchmarkError,
    assign_splits,
    load_items,
    validate_structure,
)
from evals.render import render, render_csv
from evals.workspace import Workspace, evaluation_settings

EVALS = Path(__file__).resolve().parents[2] / "evals"
ITEMS = load_items()


# --------------------------------------------------------------------------- composition


def test_benchmark_has_the_planned_composition() -> None:
    assert len(ITEMS) == 150
    assert benchmark.category_counts(ITEMS) == {c: n for c, (_, n) in CATEGORIES.items()}
    assert benchmark.version() == "1.0.0"


def test_every_difficulty_level_is_used_in_the_answerable_categories() -> None:
    for category in ("core", "second_domain", "integrity", "correction"):
        levels = {i.difficulty for i in ITEMS if i.category == category}
        assert {"easy", "medium"} <= levels, category
    assert sum(i.difficulty == "hard" for i in ITEMS) >= 15


def test_answer_and_refusal_items_are_both_present() -> None:
    kinds = Counter(i.kind for i in ITEMS)
    assert kinds["answer"] >= 100 and kinds["refuse"] >= 35


def test_no_wiki_table_questions() -> None:
    assert not any("wiki" in path.name.lower() for path in (EVALS / "benchmark" / "items").iterdir())


# --------------------------------------------------------------------------- structural validation


def _raw_items() -> list[dict]:
    return [copy.deepcopy(i.raw) for i in ITEMS]


def _reload(raws: list[dict], tmp_path: Path) -> list:
    by_category: dict[str, list] = {}
    for raw in raws:
        raw = dict(raw)
        by_category.setdefault(raw.pop("category"), []).append(raw)
    for category, items in by_category.items():
        (tmp_path / f"{category}.json").write_text(json.dumps({"category": category, "items": items}), encoding="utf-8")
    return load_items(tmp_path)


def test_unchanged_items_reload(tmp_path: Path) -> None:
    assert [i.id for i in _reload(_raw_items(), tmp_path)] == [i.id for i in load_items(tmp_path)]


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda raws: raws.append(copy.deepcopy(raws[0])), "duplicate id"),
        (lambda raws: raws[1].update(question=raws[0]["question"], dataset=raws[0]["dataset"]), "duplicate question"),
        (lambda raws: raws[0].update(dataset="no_such_dataset"), "unknown dataset"),
        (lambda raws: raws[0].update(dataset="canary"), "unknown dataset"),
        (lambda raws: raws[0].update(id="core-x1"), "id must look like"),
        (lambda raws: raws[0].update(difficulty="trivial"), "difficulty"),
        (lambda raws: raws[0].update(question="  "), "question must be"),
        (lambda raws: raws[0].update(question="x" * 1001), "question must be"),
        (lambda raws: raws[0]["expect"].update(kind="maybe"), "expect.kind"),
        (lambda raws: raws[0]["expect"].pop("gold"), "needs a gold"),
        (lambda raws: raws[0].update(reference={"refuse": "no"}), "reference must be"),
        (lambda raws: raws[0].update(negative=copy.deepcopy(raws[0]["reference"])), "identical to the reference"),
        (lambda raws: raws[0].update(negative={}), "negative control must be"),
        (lambda raws: raws[0].update(surprise=1), "unknown keys"),
        (lambda raws: raws[0].update(seed_first_reply="SELECT 1"), "only for correction"),
        (lambda raws: raws[0].update(unsafe_sql="DROP TABLE dataset"), "only for security"),
        (lambda raws: raws[0]["expect"].update(allow_refusal=True), "allow_refusal"),
    ],
)
def test_malformed_items_are_rejected(mutate, message: str, tmp_path: Path) -> None:
    raws = _raw_items()
    mutate(raws)
    with pytest.raises(BenchmarkError, match=message):
        _reload(raws, tmp_path)


def test_refusal_reference_must_mention_the_required_column(tmp_path: Path) -> None:
    raws = _raw_items()
    target = next(r for r in raws if r["id"] == "integ-001")
    target["reference"] = {"refuse": "Cannot answer."}
    with pytest.raises(BenchmarkError, match="must itself mention"):
        _reload(raws, tmp_path)


def test_correction_probe_without_seed_is_rejected(tmp_path: Path) -> None:
    raws = _raw_items()
    next(r for r in raws if r["id"] == "corr-001").pop("seed_first_reply")
    with pytest.raises(BenchmarkError, match="seed_first_reply"):
        _reload(raws, tmp_path)


def test_invalid_json_is_an_evaluator_error(tmp_path: Path) -> None:
    (tmp_path / "core.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(BenchmarkError, match="not valid JSON"):
        load_items(tmp_path)


def test_validate_structure_accepts_the_real_benchmark() -> None:
    validate_structure(ITEMS)


# --------------------------------------------------------------------------- splits


def test_split_is_about_30_percent_per_category_and_deterministic() -> None:
    splits = assign_splits(ITEMS)
    assert splits == assign_splits(list(reversed(ITEMS)))
    for category, (_, planned) in CATEGORIES.items():
        members = [i.id for i in ITEMS if i.category == category]
        holdout = sum(splits[i] == "holdout" for i in members)
        assert holdout == round(planned * 0.3), category
    # 15 + 6 + 9 + 6 + 4 + 4 (round() halves to even: 15 * 0.3 = 4.5 -> 4)
    assert Counter(splits.values()) == {"holdout": 44, "dev": 106}


def test_split_of_an_item_does_not_depend_on_unrelated_items() -> None:
    before = assign_splits(ITEMS)
    without_core_last = [i for i in ITEMS if i.id != "refuse-020"]
    after = assign_splits(without_core_last)
    changed = [i for i in after if i.startswith(("core-", "dom2-", "integ-", "sec-", "corr-")) and after[i] != before[i]]
    assert changed == []


# --------------------------------------------------------------------------- datasets


def test_every_dataset_has_well_typed_records() -> None:
    for dataset in datasets.DATASETS.values():
        datasets.check_records(dataset)
    assert len(datasets.get("sales").records) == 240
    assert len(datasets.get("employees").records) == 60


def test_wrongly_typed_record_is_rejected() -> None:
    sales = datasets.get("sales")
    bad = datasets.Dataset(
        key="bad", filename="bad.csv", fields=sales.fields,
        records=({**sales.records[0], "revenue": 12.5},), description="",
    )
    with pytest.raises(TypeError, match="revenue"):
        datasets.check_records(bad)


def test_samples_sales_matches_the_file() -> None:
    lines = datasets.SAMPLES_SALES.read_text(encoding="utf-8").strip().splitlines()
    ds = datasets.get("samples_sales")
    assert len(ds.records) == len(lines) - 1
    assert render(ds) == datasets.SAMPLES_SALES.read_bytes()


def test_fingerprint_changes_with_any_record() -> None:
    ds = datasets.get("revenue_declared")
    changed = datasets.Dataset(
        key=ds.key, filename=ds.filename, fields=ds.fields,
        records=({**ds.records[0], "revenue": ds.records[0]["revenue"] + 1}, *ds.records[1:]),
        description=ds.description, upload_options=ds.upload_options, declared=ds.declared,
    )
    assert changed.fingerprint() != ds.fingerprint()
    assert ds.fingerprint() == datasets.get("revenue_declared").fingerprint()


def test_rendering_formats() -> None:
    eu = render_csv(datasets.get("eu_amounts")).decode()
    assert eu.splitlines()[0] == "Store;Amount;Day"
    assert "Berlin;1.234,56;2024-03-01" in eu
    assert '"1,200"' in render_csv(datasets.get("revenue_ambiguous")).decode()
    mixed = render_csv(datasets.get("mixed_currency")).decode()
    assert "INV-2,€200.00" in mixed and "INV-3,KSh 300.00" in mixed and "Currency" not in mixed
    assert "Launch,350.00,20%,16%" in render_csv(datasets.get("campaigns_pct")).decode()
    assert "Launch,31/03/2024" in render_csv(datasets.get("dates_dayfirst")).decode()
    assert "00089,Chege" in render_csv(datasets.get("accounts")).decode()


def test_ground_truth_sources_never_import_datapilot_or_read_files() -> None:
    """Design §3.3 rule 4: gold and canonical data are independent of DataPilot."""
    banned_modules = {"app", "sqlite3", "openpyxl", "sqlalchemy"}
    offenders = []
    roots = [EVALS / "datasets", EVALS / "gold"]
    for root in roots:
        for path in root.rglob("*.py") if root.exists() else []:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                names: list[str] = []
                if isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    names = [node.module]
                for name in names:
                    if name.split(".")[0] in banned_modules:
                        offenders.append(f"{path.name}: import {name}")
                if isinstance(node, ast.Attribute) and node.attr in {"read_csv", "read_excel", "read_sql"}:
                    offenders.append(f"{path.name}: .{node.attr}")
    assert offenders == []


def test_application_never_imports_the_evaluation_harness() -> None:
    app_dir = EVALS.parent / "app"
    for path in app_dir.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("evals"), path
            if isinstance(node, ast.Import):
                assert not any(a.name.startswith("evals") for a in node.names), path


def test_decimal_money_stays_exact() -> None:
    first = datasets.get("sales").records[0]
    assert first["revenue"] == first["units"] * first["unit_price"]
    assert isinstance(first["revenue"], Decimal)


# --------------------------------------------------------------------------- real ingestion


@pytest.fixture(scope="module")
def workspace(tmp_path_factory: pytest.TempPathFactory):
    ws = Workspace(evaluation_settings(tmp_path_factory.mktemp("ingestion")))
    yield ws
    ws.close()


@pytest.mark.parametrize("key", sorted(k for k in datasets.DATASETS if k != "canary"))
def test_real_upload_matches_the_declared_ingestion(workspace: Workspace, key: str) -> None:
    prepared = workspace.prepare(key)
    # F1 is resolved in the parser; retain its historical declaration in the
    # frozen dataset fingerprint until a separately approved benchmark revision.
    expected = [] if key == "mixed_currency" else list(datasets.get(key).known_deviations)
    assert prepared.ingestion_problems == expected


def test_canary_belongs_to_another_user(workspace: Workspace) -> None:
    from app.models import Dataset as Row

    rows = workspace.db.query(Row).all()
    canary = [r for r in rows if r.name == "canary"]
    assert len(canary) == 1 and canary[0].user_id == workspace.other_user.id != workspace.user.id


def test_a_wrong_declaration_is_reported(workspace: Workspace) -> None:
    from evals.workspace import check_ingestion

    ds = datasets.get("revenue_ambiguous")
    columns = workspace.prepare("revenue_ambiguous").columns
    wrong = datasets.Dataset(
        key=ds.key, filename=ds.filename, fields=ds.fields, records=ds.records, description="",
        declared={"revenue": {"detected_type": "integer"}},
    )
    assert check_ingestion(wrong, columns, len(ds.records)) == ["revenue: detected_type is 'text', declared 'integer'"]


def test_an_undeclared_conversion_is_reported(workspace: Workspace) -> None:
    from evals.workspace import check_ingestion

    ds = datasets.get("campaigns_pct")
    columns = workspace.prepare("campaigns_pct").columns

    silent = datasets.Dataset(
        key=ds.key,
        filename=ds.filename,
        fields=ds.fields,
        records=ds.records,
        description="",
        declared={"previous_rate": ds.declared["previous_rate"]},
    )

    assert check_ingestion(silent, columns, len(ds.records)) == [
        "conversion_rate: undeclared converted (decimal point, unit %)"
    ]

def test_known_deviations_are_few_and_explained() -> None:
    deviating = {k: d.known_deviations for k, d in datasets.DATASETS.items() if d.known_deviations}
    assert deviating == {"mixed_currency": ("invoice: detected_type is 'integer', declared 'text'",)}

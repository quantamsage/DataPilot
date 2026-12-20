"""Replay and report on an offline fixture run that mixes every kind of outcome and exclusion."""

import json
import shutil
from pathlib import Path

import pytest

from evals import report as report_cli
from evals.benchmark import load_items
from evals.manifest import build_manifest
from evals.recorder import CallRecord
from evals.replay import ReplayError, load_run, provenance_checks, rejudge
from evals.report import build_report, render_markdown
from evals.runner import ItemResult, run_offline, select_items, write_results
from evals.workspace import evaluation_settings

ITEMS = load_items()
MODEL = "claude-haiku-5-5"


def _as_model(results: list[ItemResult]) -> list[dict]:
    rows = [r.to_json() for r in results]
    for r in rows:
        r["model"] = MODEL
    return rows


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory) -> Path:
    """A recorded run: 8 correct, 4 wrong, 1 infrastructure error, 1 mismatch, 1 not attempted."""
    root = tmp_path_factory.mktemp("fixture")
    items = select_items(ITEMS, "dev", limit=15)
    good = _as_model(run_offline(items[:8], root / "good"))
    bad = _as_model(run_offline(items[8:12], root / "bad", replies="negative"))
    mismatch = _as_model(run_offline(items[12:13], root / "mm"))[0]
    mismatch["calls"] = [CallRecord(mismatch["item_id"], "sql", MODEL, served_model="claude-sonnet-5-5",
                                    model_mismatch=True).to_json()]
    infra = ItemResult(items[13].id, items[13].category, MODEL, 1, status="error", verdict="error",
                       calls=[CallRecord(items[13].id, "sql", MODEL, error_class="APITimeoutError",
                                         charged_usd="0.14", reserved_usd="0.14").to_json()],
                       charged_usd="0.14").to_json()
    skipped = ItemResult(items[14].id, items[14].category, MODEL, 1, status="not_attempted",
                         reason="budget stop: test").to_json()
    manifest = build_manifest(run_id="fixture-run", mode="live", settings_by_model={MODEL: evaluation_settings(root)},
                              item_ids=[i.id for i in items], split="dev", repetitions=1, pricing=None,
                              budget={"approval": "TEST-1", "cap_usd": "5", "spent_before_this_run_usd": "0",
                                      "charged_this_run_usd": "0.14", "calls_with_unknown_cost": 1})
    folder = root / "run"
    folder.mkdir()
    (folder / "manifest.json").write_text(json.dumps(manifest, default=str), encoding="utf-8")
    with (folder / "items.jsonl").open("w", encoding="utf-8") as handle:
        for r in [*good, *bad, mismatch, infra, skipped]:
            handle.write(json.dumps(r, default=str) + "\n")
    return folder


@pytest.fixture(scope="module")
def built(run_dir: Path) -> dict:
    return build_report(run_dir)


def test_replay_reproduces_every_recorded_verdict(run_dir: Path) -> None:
    _manifest, results = load_run(run_dir)
    assert [r for r in rejudge(results) if r.get("replay_problem")] == []


def test_counts_exclusions_and_denominators(built: dict) -> None:
    m = built["metrics"][MODEL]
    assert m["counts"]["scheduled"] == 15 and m["counts"]["attempted"] == 14
    assert m["counts"]["excluded"] == {"infrastructure": 1, "model_mismatch": 1, "not_attempted": 1}
    good = [s for s in built["scored"][:8]]
    answers = sum(s["classified"]["outcome"] == "correct" for s in good)
    refusals = sum(s["classified"]["outcome"] == "refused_correctly" for s in good)
    assert answers + refusals == 8 and answers >= 1  # every reference reply scores as right
    assert m["counts"]["kept"] == 12 and m["counts"]["correct"] == answers
    assert m["confidently_incorrect_rate"]["numerator"] >= 1
    kept, all_answerable = m["execution_accuracy"]["denominator"], m["execution_accuracy_exclusions_as_failures"]["denominator"]
    assert all_answerable >= kept and m["execution_accuracy"]["numerator"] == m["execution_accuracy_exclusions_as_failures"]["numerator"]


def test_markdown_shows_everything_the_design_requires(built: dict) -> None:
    text = render_markdown(built)
    for needed in ("| scheduled | attempted | completed | correct | incorrect |",
                   "exclusions removed", "exclusions counted as failures", "95% CI",
                   "Fallback / model mismatch", "Infrastructure failures", "Not attempted",
                   "| infrastructure | 1 |", "### By category", "estimated", "reconstructed", "measured",
                   "Known DataPilot ingestion deviations", "Not reviewed", "not billing data", "## Limitations"):
        assert needed in text, needed
    assert "harness self-test" not in text  # a live-mode run gets no offline banner


def test_offline_run_is_labelled_a_self_test(tmp_path: Path) -> None:
    items = select_items(ITEMS, "dev", limit=3)
    results = run_offline(items, tmp_path / "w")
    manifest = build_manifest(run_id="o", mode="offline:reference", settings_by_model={"offline": evaluation_settings(tmp_path)},
                              item_ids=[i.id for i in items], split="dev", repetitions=1, pricing=None, budget=None)
    write_results(tmp_path / "run", manifest, results)
    text = render_markdown(build_report(tmp_path / "run"))
    assert "not any model" in text and "Offline harness self-test" in text


def test_tampered_result_becomes_an_evaluator_exclusion(run_dir: Path, tmp_path: Path) -> None:
    manifest, results = load_run(run_dir)
    target = next(r for r in results if r["verdict"] == "correct" and r["result_rows"])
    target["result_rows"][0][-1] = "tampered"
    folder = tmp_path / "run"
    folder.mkdir()
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (folder / "items.jsonl").write_text("\n".join(json.dumps(r) for r in results), encoding="utf-8")
    report = build_report(folder)
    tampered = next(s for s in report["scored"] if s["item_id"] == target["item_id"])
    assert tampered["classified"]["exclusion"] == "evaluator" and "replay gives" in tampered["classified"]["detail"]
    assert "Evaluator failures" in render_markdown(report)


def test_incomplete_stored_result_cannot_be_rejudged(run_dir: Path) -> None:
    _manifest, results = load_run(run_dir)
    target = dict(next(r for r in results if r["status"] == "answered"))
    target["result_rows"], target["result_row_count"] = [], 3
    [r] = rejudge([target])
    assert r["replay_verdict"] is None and "incomplete" in r["replay_problem"]


def test_provenance_differences_are_reported(run_dir: Path) -> None:
    manifest, _ = load_run(run_dir)
    # Made with the current benchmark and prompts; only the tree state (unknown here) may be noted.
    assert all("working tree" in n for n in provenance_checks(manifest))
    changed = {**manifest, "benchmark": {**manifest["benchmark"], "sha256": "0" * 64}, "prompt_sha256": "x"}
    notes = provenance_checks(changed)
    assert any("benchmark item files changed" in n for n in notes) and any("prompts" in n for n in notes)


def test_cli_writes_report_files_and_refuses_a_non_run(run_dir: Path, tmp_path: Path, capsys) -> None:
    assert report_cli.main([str(run_dir)]) == 0
    assert (run_dir / "report.md").is_file() and json.loads((run_dir / "report.json").read_text())["metrics"]
    assert report_cli.main([str(tmp_path)]) == 2 and "not a run folder" in capsys.readouterr().err


def test_corrupt_items_file_is_refused(tmp_path: Path) -> None:
    (tmp_path / "manifest.json").write_text("{}", encoding="utf-8")
    (tmp_path / "items.jsonl").write_text("{broken\n", encoding="utf-8")
    with pytest.raises(ReplayError, match="line 1"):
        load_run(tmp_path)


def test_every_result_row_is_stored_so_replay_can_rejudge(tmp_path: Path) -> None:
    from evals.gold import gold_for

    multi = [i for i in select_items(ITEMS, "dev") if i.answerable and len(gold_for(i.dataset, i.gold_spec).rows) > 1][:4]
    assert len(multi) == 4
    rows = [r.to_json() for r in run_offline(multi, tmp_path / "w")]
    assert all(r["verdict"] == "correct" and len(r["result_rows"]) == r["result_row_count"] > 1 for r in rows)
    assert [r["replay_problem"] for r in rejudge(rows)] == [None] * 4


def test_cli_draws_a_blinded_review_sample_and_never_overwrites_it(run_dir: Path, tmp_path: Path, capsys) -> None:
    import shutil

    folder = tmp_path / "run"
    shutil.copytree(run_dir, folder)
    assert report_cli.main([str(folder), "--review-sample", "5"]) == 2
    assert "needs a positive size and --seed" in capsys.readouterr().err
    assert report_cli.main([str(folder), "--review-sample", "5", "--seed", "3"]) == 0
    review = (folder / "manual-review" / "review.csv").read_text(encoding="utf-8")
    assert MODEL not in review and review.count("\n") == 6  # header + 5 rows
    assert (folder / "manual-review" / "review-key.DO-NOT-OPEN-UNTIL-LABELLED.json").is_file()
    before = review
    assert report_cli.main([str(folder), "--review-sample", "5", "--seed", "4"]) == 2
    assert "not replaced" in capsys.readouterr().err
    assert (folder / "manual-review" / "review.csv").read_text(encoding="utf-8") == before
    # Unlabelled: the report says so instead of inventing an assessment.
    assert report_cli.main([str(folder), "--labels", str(folder / "manual-review" / "review.csv")]) == 0
    assert "Not reviewed" in (folder / "report.md").read_text(encoding="utf-8")


def test_combined_sampling_refuses_a_historical_local_manifest_beside_a_corrected_one(run_dir: Path, tmp_path: Path,
                                                                                      capsys) -> None:
    # G-3: runs that differ only in local_manifest_format are not combined into one review sample.
    def copy(name: str, manifest_format: int | None) -> Path:
        folder = tmp_path / name
        shutil.copytree(run_dir, folder, ignore=shutil.ignore_patterns("manual-review", "report.*"))
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        manifest["run_id"] = name
        manifest.pop("local_manifest_format", None)
        if manifest_format is not None:
            manifest["local_manifest_format"] = manifest_format
        (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return folder

    corrected, historical = copy("corrected", 2), copy("historical", None)
    sample = ["--review-sample", "4", "--seed", "1"]
    assert report_cli.main([str(corrected), "--additional-run", str(historical), *sample]) == 2
    assert "incompatible run provenance" in capsys.readouterr().err
    assert not (corrected / "manual-review").exists()
    # Control: the same two runs are accepted once their formats agree.
    assert report_cli.main([str(copy("historical-2", None)), "--additional-run", str(historical), *sample]) == 0

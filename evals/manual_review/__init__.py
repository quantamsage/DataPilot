"""Blinded manual review of explanations (see PROTOCOL.md in this folder).

``draw_sample`` picks a stratified, blinded sample and returns the review rows (all
label fields blank) plus a separate key. ``load_labels`` reads a filled-in CSV and
rejects anything that is not a valid, attributed label. ``agreement`` compares the
labels with the automatic checks. Nothing here ever writes a label.
"""

import csv
import json
import random
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

LABELS = ("faithful", "minor_issue", "misleading")
FLAGS = ("invented_number", "wrong_unit", "wrong_percentage_wording", "overclaiming")
COLUMNS = ("sample_id", "question", "result_preview", "explanation", "label", *FLAGS, "reviewer", "reviewed_on", "notes")
PREVIEW_ROWS = 10


class ReviewError(ValueError):
    pass


def draw_sample(scored: list[dict[str, Any]], size: int, seed: int,
                questions: dict[str, str]) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    """Return (review rows, key). Rows carry no model name, run id or item id."""
    eligible = [s for s in scored if s["status"] == "answered" and s.get("explanation")
                and s["classified"]["exclusion"] is None]
    rng = random.Random(seed)
    by_category: dict[str, list[dict[str, Any]]] = {}
    for s in sorted(eligible, key=lambda s: (s["category"], s["model"], s["item_id"], s.get("repetition", 1))):
        by_category.setdefault(s["category"], []).append(s)
    for group in by_category.values():
        rng.shuffle(group)
    picked: list[dict[str, Any]] = []
    while len(picked) < size and any(by_category.values()):
        for category in sorted(by_category):
            if by_category[category] and len(picked) < size:
                picked.append(by_category[category].pop())
    rng.shuffle(picked)  # so the order does not reveal category or model
    rows, key = [], []
    for n, s in enumerate(picked, 1):
        sample_id = f"S{n:02d}"
        preview = {"columns": s.get("result_columns"), "rows": (s.get("result_rows") or [])[:PREVIEW_ROWS],
                   "row_count": s.get("result_row_count"), "truncated": s.get("result_truncated")}
        rows.append({"sample_id": sample_id, "question": questions[s["item_id"]],
                     "result_preview": json.dumps(preview, default=str), "explanation": s["explanation"],
                     **{c: "" for c in COLUMNS if c not in ("sample_id", "question", "result_preview", "explanation")}})
        key.append({"sample_id": sample_id, "model": s["model"], "item_id": s["item_id"],
                    "repetition": s.get("repetition", 1),
                    "auto_flags": [f["flag"] for f in (s.get("explanation_check") or {}).get("flags", [])]})
    return rows, key


def write_review_files(folder: Path, rows: list[dict[str, str]], key: list[dict[str, Any]], seed: int) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "review.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    (folder / "review-key.DO-NOT-OPEN-UNTIL-LABELLED.json").write_text(
        json.dumps({"seed": seed, "samples": key}, indent=2), encoding="utf-8")


@dataclass(frozen=True)
class Label:
    sample_id: str
    label: str
    flags: dict[str, bool]
    reviewer: str
    reviewed_on: str


def load_labels(path: Path) -> tuple[list[Label], list[str]]:
    """(labels, ids of rows not reviewed). Raises ReviewError on anything invalid."""
    labels, unreviewed = [], []
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = [c for c in COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ReviewError(f"review file is missing columns {missing}")
        for row in reader:
            sid = row["sample_id"]
            label = row["label"].strip()
            if not label:
                if any(row[f].strip() for f in FLAGS):
                    raise ReviewError(f"{sid}: flags are filled but the label is blank")
                unreviewed.append(sid)
                continue
            if label not in LABELS:
                raise ReviewError(f"{sid}: label must be one of {LABELS}, got {label!r}")
            flags = {}
            for f in FLAGS:
                value = row[f].strip().lower()
                if value not in ("yes", "no"):
                    raise ReviewError(f"{sid}: {f} must be yes or no")
                flags[f] = value == "yes"
            if not row["reviewer"].strip():
                raise ReviewError(f"{sid}: a label needs the reviewer")
            try:
                date.fromisoformat(row["reviewed_on"].strip())
            except ValueError as exc:
                raise ReviewError(f"{sid}: reviewed_on must be a YYYY-MM-DD date") from exc
            labels.append(Label(sid, label, flags, row["reviewer"].strip(), row["reviewed_on"].strip()))
    return labels, unreviewed


def agreement(labels: list[Label], key: list[dict[str, Any]]) -> dict[str, Any]:
    """Automatic checks versus human labels, on reviewed rows only."""
    by_id = {k["sample_id"]: k for k in key}
    unknown = [lab.sample_id for lab in labels if lab.sample_id not in by_id]
    if unknown:
        raise ReviewError(f"labels for samples not in the key: {unknown}")
    agree = missed = false_alarm = 0
    for lab in labels:
        auto_clean = not by_id[lab.sample_id]["auto_flags"]
        human_clean = lab.label == "faithful"
        if auto_clean == human_clean:
            agree += 1
        elif auto_clean:
            missed += 1  # the checks passed something the reviewer found wrong
        else:
            false_alarm += 1  # the checks flagged something the reviewer found faithful
    counts = {name: sum(lab.label == name for lab in labels) for name in LABELS}
    return {"reviewed": len(labels), "agree": agree, "auto_missed_problem": missed,
            "auto_false_alarm": false_alarm, "labels": counts,
            "note": "single reviewer; no inter-rater agreement" if labels else "not reviewed"}

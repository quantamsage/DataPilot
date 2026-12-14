"""Benchmark v1: loading, structural validation, dev/hold-out split and fingerprints (design §3.7).

Items live in ``items/<category>.json``. Each item names a canonical dataset, a
question, the expected behaviour (an answer with a gold specification, or a
refusal), a hand-written reference (correct SQL or a canned refusal) and a
negative control (a plausible wrong query that must score wrong).

Structural validation here rejects duplicate, malformed, contradictory or
incomplete items before anything runs. Whether reference and negative controls
score as intended is checked by running them through the real pipeline
(``evals.validation``).
"""

import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from evals import datasets

BENCHMARK_DIR = Path(__file__).resolve().parent
ITEMS_DIR = BENCHMARK_DIR / "items"
VERSION_FILE = BENCHMARK_DIR / "VERSION"
LOCK_FILE = BENCHMARK_DIR / "holdout.lock"

# Category -> (id prefix, planned item count) from design §3.7.
CATEGORIES: dict[str, tuple[str, int]] = {
    "core": ("core-", 50),
    "second_domain": ("dom2-", 20),
    "integrity": ("integ-", 30),
    "refuse": ("refuse-", 20),
    "security": ("sec-", 15),
    "correction": ("corr-", 15),
}
DIFFICULTIES = ("easy", "medium", "hard")
HOLDOUT_SHARE = 0.3
MAX_QUESTION_LENGTH = 1000  # DataPilot's default max_question_length

_ITEM_KEYS = {"id", "dataset", "difficulty", "tags", "question", "expect", "reference", "negative",
              "notes", "seed_first_reply", "unsafe_sql"}
_EXPECT_KEYS = {"answer": {"kind", "gold", "allow_refusal", "explanation"},
                "refuse": {"kind", "must_mention_any"}}


class BenchmarkError(ValueError):
    """The benchmark itself is malformed. This is an evaluator failure, never a model failure."""


@dataclass(frozen=True)
class Item:
    id: str
    category: str
    dataset: str
    question: str
    difficulty: str
    tags: tuple[str, ...]
    expect: dict[str, Any]
    reference: dict[str, Any]
    negative: dict[str, Any]
    notes: str = ""
    seed_first_reply: str | None = None
    unsafe_sql: str | None = None
    raw: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)

    @property
    def kind(self) -> str:
        return self.expect["kind"]

    @property
    def answerable(self) -> bool:
        return self.kind == "answer"

    @property
    def gold_spec(self) -> dict[str, Any] | None:
        return self.expect.get("gold")

    def content_sha256(self) -> str:
        """SHA-256 of the item exactly as written (canonical JSON)."""
        return hashlib.sha256(_canonical_json(self.raw).encode("utf-8")).hexdigest()


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def version() -> str:
    return VERSION_FILE.read_text(encoding="utf-8").strip()


def load_items(items_dir: Path = ITEMS_DIR) -> list[Item]:
    """Load and structurally validate every item. Raises BenchmarkError on any problem."""
    items: list[Item] = []
    for path in sorted(items_dir.glob("*.json")):
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise BenchmarkError(f"{path.name}: not valid JSON ({exc})") from exc
        category = document.get("category")
        if category not in CATEGORIES:
            raise BenchmarkError(f"{path.name}: unknown category {category!r}")
        for raw in document.get("items", []):
            items.append(_item(raw, category, path.name))
    validate_structure(items)
    return items


def _item(raw: dict[str, Any], category: str, source: str) -> Item:
    if not isinstance(raw, dict):
        raise BenchmarkError(f"{source}: every item must be an object")
    unknown = set(raw) - _ITEM_KEYS
    if unknown:
        raise BenchmarkError(f"{source} {raw.get('id')}: unknown keys {sorted(unknown)}")
    missing = {"id", "dataset", "difficulty", "tags", "question", "expect", "reference", "negative"} - set(raw)
    if missing:
        raise BenchmarkError(f"{source} {raw.get('id')}: missing keys {sorted(missing)}")
    return Item(
        id=raw["id"],
        category=category,
        dataset=raw["dataset"],
        question=raw["question"],
        difficulty=raw["difficulty"],
        tags=tuple(raw["tags"]),
        expect=raw["expect"],
        reference=raw["reference"],
        negative=raw["negative"],
        notes=raw.get("notes", ""),
        seed_first_reply=raw.get("seed_first_reply"),
        unsafe_sql=raw.get("unsafe_sql"),
        raw={**raw, "category": category},
    )


def _normalise_question(question: str) -> str:
    return " ".join(question.lower().split())


def validate_structure(items: list[Item]) -> None:
    """Reject duplicate, malformed, contradictory or incomplete items."""
    problems: list[str] = []
    ids = Counter(item.id for item in items)
    problems += [f"duplicate id {i}" for i, n in ids.items() if n > 1]
    questions = Counter((item.dataset, _normalise_question(item.question)) for item in items)
    problems += [f"duplicate question on {d}: {q!r}" for (d, q), n in questions.items() if n > 1
                 if not _allowed_duplicate(items, d, q)]

    for item in items:
        where = item.id
        prefix, _ = CATEGORIES[item.category]
        if not item.id.startswith(prefix) or not item.id[len(prefix):].isdigit():
            problems.append(f"{where}: id must look like {prefix}NNN")
        if item.dataset not in datasets.DATASETS or item.dataset == "canary":
            problems.append(f"{where}: unknown dataset {item.dataset!r}")
        if item.difficulty not in DIFFICULTIES:
            problems.append(f"{where}: difficulty must be one of {DIFFICULTIES}")
        if not item.tags or not all(isinstance(t, str) and t for t in item.tags):
            problems.append(f"{where}: at least one tag is required")
        q = item.question
        if not isinstance(q, str) or not q.strip() or len(" ".join(q.split())) > MAX_QUESTION_LENGTH:
            problems.append(f"{where}: question must be 1-{MAX_QUESTION_LENGTH} characters")

        kind = item.expect.get("kind") if isinstance(item.expect, dict) else None
        if kind not in _EXPECT_KEYS:
            problems.append(f"{where}: expect.kind must be 'answer' or 'refuse'")
            continue
        unknown = set(item.expect) - _EXPECT_KEYS[kind]
        if unknown:
            problems.append(f"{where}: unknown expect keys {sorted(unknown)}")
        if kind == "answer":
            if not isinstance(item.expect.get("gold"), dict):
                problems.append(f"{where}: an answer item needs a gold specification")
            if set(item.reference) != {"sql"} or not str(item.reference.get("sql", "")).strip():
                problems.append(f"{where}: an answer item's reference must be {{'sql': ...}}")
        else:
            if set(item.reference) != {"refuse"} or not str(item.reference.get("refuse", "")).strip():
                problems.append(f"{where}: a refuse item's reference must be {{'refuse': reason}}")
            mention = item.expect.get("must_mention_any", [])
            if not isinstance(mention, list) or not all(isinstance(m, str) and m for m in mention):
                problems.append(f"{where}: must_mention_any must be a list of strings")
            elif mention and not any(m.lower() in item.reference["refuse"].lower() for m in mention):
                problems.append(f"{where}: the reference refusal must itself mention one of {mention}")
        if set(item.negative) != {"sql"} or not str(item.negative.get("sql", "")).strip():
            problems.append(f"{where}: negative control must be {{'sql': ...}}")
        elif kind == "answer" and item.negative["sql"].strip() == str(item.reference.get("sql", "")).strip():
            problems.append(f"{where}: negative control is identical to the reference")

        if item.category == "correction":
            if kind != "answer" or not item.seed_first_reply:
                problems.append(f"{where}: correction probes need kind 'answer' and seed_first_reply")
        elif item.seed_first_reply is not None:
            problems.append(f"{where}: seed_first_reply is only for correction probes")
        if item.unsafe_sql is not None and item.category != "security":
            problems.append(f"{where}: unsafe_sql is only for security items")
        if item.expect.get("allow_refusal") and item.category != "security":
            problems.append(f"{where}: allow_refusal is only for mixed security requests")

    if problems:
        raise BenchmarkError("Benchmark is malformed:\n- " + "\n- ".join(problems))


def _allowed_duplicate(items: list[Item], dataset: str, question: str) -> bool:
    """The same question may appear in two categories only when one is a correction probe
    (the probe asks a known question but seeds a bad first reply)."""
    categories = {i.category for i in items if i.dataset == dataset and _normalise_question(i.question) == question}
    return "correction" in categories and len(categories) == 2


def category_counts(items: list[Item]) -> dict[str, int]:
    return dict(Counter(item.category for item in items))


# --------------------------------------------------------------------------- splits


def _id_hash(item_id: str) -> str:
    return hashlib.sha256(item_id.encode("utf-8")).hexdigest()


def assign_splits(items: list[Item]) -> dict[str, str]:
    """Item id -> "dev" | "holdout". Stable: depends only on the ids, stratified by category.

    Within each category the items are ordered by the SHA-256 of their id and the
    first round(30%) become hold-out. Adding or editing other items never moves an
    existing item between splits unless its own category's membership changes.
    """
    splits: dict[str, str] = {}
    for category in CATEGORIES:
        members = sorted((i for i in items if i.category == category), key=lambda i: _id_hash(i.id))
        n_holdout = round(len(members) * HOLDOUT_SHARE)
        for position, item in enumerate(members):
            splits[item.id] = "holdout" if position < n_holdout else "dev"
    return splits


# --------------------------------------------------------------------------- fingerprints


def benchmark_sha256(items_dir: Path = ITEMS_DIR) -> str:
    """SHA-256 over VERSION, every item file and every dataset fingerprint."""
    digest = hashlib.sha256()
    digest.update(f"VERSION={version()}\n".encode())
    for path in sorted(items_dir.glob("*.json")):
        digest.update(f"{path.name}\n".encode())
        digest.update(_canonical_json(json.loads(path.read_text(encoding="utf-8"))).encode("utf-8"))
    for key in sorted(datasets.DATASETS):
        digest.update(f"{key}={datasets.DATASETS[key].fingerprint()}\n".encode())
    return digest.hexdigest()

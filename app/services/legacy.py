"""Datasets uploaded before column interpretation was recorded.

Their tables are left exactly as they are (no migration). Instead, the first
time such a dataset is used, each column gets an interpretation record saying
what is known about it, so the old arithmetic bug cannot quietly continue:

* A text column whose stored values look like numbers ("1,200", "$5", "12%")
  is the original bug: SQLite would sum it by numeric prefix. It is restricted
  ("strict") and flagged ``legacy_text_numbers`` with a re-upload message.
* A text column of codes with leading zeros is restricted as an identifier.
* A datetime column may have been read with a guessed day/month order; that
  cannot be checked after the fact (the original text was not kept), so it gets
  a visible ``legacy_dates`` notice.
* Other columns are marked ``legacy`` only.
"""

import logging

from sqlalchemy import Engine
from sqlalchemy.orm import Session

from app.models import Dataset
from app.services import dataset_storage
from app.services.interpretation import interpret_column

logger = logging.getLogger(__name__)

LEGACY_TEXT_NUMBERS_REASON = (
    "This dataset was uploaded before DataPilot checked number formats. Values such as “{example}” are "
    "stored as text, and calculations on text can give wrong answers, so calculations, numeric comparisons "
    "and sorting on this column are blocked. Re-upload the file to have the column read as numbers."
)
LEGACY_DATES_REASON = (
    "This dataset was uploaded before DataPilot checked date orders, so dates such as 01/02/2024 may have "
    "been read month-first without asking. The original text was not kept, so this cannot be verified now. "
    "Re-upload the file if the dates were not written year-month-day."
)


def needs_classification(dataset: Dataset) -> bool:
    return any(column.interpretation is None for column in dataset.columns)


def classify_legacy_columns(db: Session, datasets_engine: Engine, dataset: Dataset) -> bool:
    """Record an interpretation for every column that has none. Returns True if anything changed.

    Only metadata is written; the dataset table is read, never modified.
    """
    pending = [c for c in dataset.columns if c.interpretation is None]
    if not pending:
        return False
    text_columns = [c.column_name for c in pending if c.detected_type == "text"]
    frame = dataset_storage.read_table(datasets_engine, dataset.table_name, text_columns) if text_columns else None

    for column in pending:
        if column.detected_type == "datetime":
            column.interpretation = {"status": "legacy", "issue": "legacy_dates", "reason": LEGACY_DATES_REASON}
            continue
        if column.detected_type != "text" or frame is None:
            column.interpretation = {"status": "legacy"}
            continue
        values = frame[column.column_name].astype(object)
        result = interpret_column(values.where(values.notna(), ""))
        if result.status == "text":
            column.interpretation = {"status": "legacy"}
        elif result.status == "identifier":
            column.interpretation = {"status": "legacy", "restriction": "identifier", "reason": result.reason}
        else:
            examples = [v for v in values.dropna().astype(str).head(200).unique()[:5]]
            column.interpretation = {
                "status": "legacy",
                "issue": "legacy_text_numbers",
                "restriction": "strict",
                "reason": LEGACY_TEXT_NUMBERS_REASON.format(example=examples[0] if examples else "1,200"),
                "examples": examples,
            }
    db.commit()
    logger.info("Recorded legacy interpretation for %d column(s) of dataset %s", len(pending), dataset.id)
    return True

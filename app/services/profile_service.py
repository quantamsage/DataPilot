"""Create, store and load dataset profiles."""

import logging

from sqlalchemy import Engine
from sqlalchemy.orm import Session

from app.models import DataProfile, Dataset
from app.schemas import ColumnInfo, DatasetProfile
from app.services import dataset_storage
from app.services.profiling import PROFILE_VERSION, build_profile

logger = logging.getLogger(__name__)


def compute_profile(datasets_engine: Engine, table_name: str, columns: list[ColumnInfo]) -> DatasetProfile:
    frame = dataset_storage.read_table(datasets_engine, table_name, [c.column_name for c in columns])
    return build_profile(frame, columns)


def dataset_columns(dataset: Dataset) -> list[ColumnInfo]:
    return [
        ColumnInfo(column_name=c.column_name, original_name=c.original_name, detected_type=c.detected_type)
        for c in dataset.columns
    ]


def get_or_create_profile(db: Session, datasets_engine: Engine, dataset: Dataset) -> DatasetProfile | None:
    """Return the stored profile, computing it if missing or outdated.

    Datasets uploaded before profiling existed (or under an older profile
    version) are profiled lazily here. Returns None if profiling fails, so the
    rest of the dataset page still works.
    """
    stored = dataset.profile
    if stored is not None and stored.profile_data.get("version") == PROFILE_VERSION:
        return DatasetProfile.model_validate(stored.profile_data)

    try:
        profile = compute_profile(datasets_engine, dataset.table_name, dataset_columns(dataset))
    except Exception:
        logger.exception("Profiling failed for dataset %s", dataset.id)
        return None

    data = profile.model_dump(mode="json")
    if stored is None:
        dataset.profile = DataProfile(profile_data=data)
    else:
        stored.profile_data = data
    db.commit()
    return profile

"""Dataset business logic: upload, listing, lookup with ownership checks, preview, deletion."""

import logging
from pathlib import PurePath

from sqlalchemy import Engine, func, select
from sqlalchemy.orm import Session, selectinload

from app.models import DataProfile, Dataset, DatasetColumn, User
from app.schemas import ColumnInfo, DatasetProfile, PreviewPage
from app.services import dataset_storage
from app.services.file_parser import DatasetParseError, ParsedColumn, is_companion, parse_upload
from app.services.profile_service import column_info, compute_profile

logger = logging.getLogger(__name__)

MAX_NAME_LENGTH = 255


class DatasetUploadError(Exception):
    """Upload rejected; the message is safe to show to the user."""


def _clean_filename(filename: str | None) -> str:
    # Browsers may send full paths (old IE) — keep only the final component.
    name = PurePath((filename or "").replace("\\", "/")).name.strip()
    return name[:MAX_NAME_LENGTH]


def create_dataset(
    db: Session,
    datasets_engine: Engine,
    user: User,
    filename: str | None,
    content: bytes,
    display_name: str | None = None,
    *,
    number_format: str = "auto",
    date_order: str = "auto",
) -> Dataset:
    original_filename = _clean_filename(filename)
    if not original_filename:
        raise DatasetUploadError("Please choose a file to upload.")

    try:
        parsed = parse_upload(original_filename, content, number_format=number_format, date_order=date_order)
    except DatasetParseError as exc:
        raise DatasetUploadError(str(exc)) from exc

    name = (display_name or "").strip()[:MAX_NAME_LENGTH] or PurePath(original_filename).stem or original_filename
    table_name = dataset_storage.new_table_name()

    dataset_storage.create_table(datasets_engine, table_name, parsed.columns, parsed.dataframe)
    try:
        profile = _profile_new_table(datasets_engine, table_name, parsed.columns)
        dataset = Dataset(
            user_id=user.id,
            name=name,
            original_filename=original_filename,
            table_name=table_name,
            row_count=len(parsed.dataframe),
            # Companion "<column>_original" columns are not counted: they are not in the file.
            column_count=sum(1 for c in parsed.columns if not is_companion(c)),
            columns=[
                DatasetColumn(
                    position=position,
                    column_name=column.column_name,
                    original_name=column.original_name[:MAX_NAME_LENGTH],
                    detected_type=column.detected_type,
                    unit=column.unit,
                    interpretation=column.interpretation,
                )
                for position, column in enumerate(parsed.columns)
            ],
        )
        if profile is not None:
            dataset.profile = DataProfile(profile_data=profile.model_dump(mode="json"))
        db.add(dataset)
        db.commit()
    except Exception:
        # Keep the two databases consistent: no metadata row means no table either.
        db.rollback()
        dataset_storage.drop_table(datasets_engine, table_name)
        raise
    db.refresh(dataset)
    return dataset


def _profile_new_table(datasets_engine: Engine, table_name: str, columns: list[ParsedColumn]) -> DatasetProfile | None:
    """Profile a freshly stored table. A profiling failure must not block the upload;
    the profile is then retried lazily when the dataset is viewed."""
    infos = [
        ColumnInfo(
            column_name=c.column_name,
            original_name=c.original_name,
            detected_type=c.detected_type,
            unit=c.unit,
            interpretation=c.interpretation,
        )
        for c in columns
    ]
    try:
        return compute_profile(datasets_engine, table_name, infos)
    except Exception:
        logger.exception("Profiling failed for new table %s", table_name)
        return None


def list_datasets(db: Session, user: User, limit: int | None = None) -> list[Dataset]:
    query = select(Dataset).where(Dataset.user_id == user.id).order_by(Dataset.uploaded_at.desc(), Dataset.id.desc())
    if limit is not None:
        query = query.limit(limit)
    return list(db.scalars(query))


def count_datasets(db: Session, user: User) -> int:
    return db.scalar(select(func.count(Dataset.id)).where(Dataset.user_id == user.id)) or 0


def total_rows(db: Session, user: User) -> int:
    return db.scalar(select(func.coalesce(func.sum(Dataset.row_count), 0)).where(Dataset.user_id == user.id)) or 0


def get_dataset_for_user(db: Session, user: User, dataset_id: int) -> Dataset | None:
    """Return the dataset only if it belongs to ``user`` — the single place ownership is enforced."""
    return db.scalar(
        select(Dataset)
        .where(Dataset.id == dataset_id, Dataset.user_id == user.id)
        .options(selectinload(Dataset.columns))
    )


def delete_dataset(db: Session, datasets_engine: Engine, dataset: Dataset) -> None:
    table_name = dataset.table_name
    db.delete(dataset)
    db.commit()
    # Metadata goes first: a leftover table is harmless, metadata pointing at a
    # missing table would break pages.
    try:
        dataset_storage.drop_table(datasets_engine, table_name)
    except Exception:
        logger.exception("Failed to drop dataset table %s", table_name)


def get_preview(datasets_engine: Engine, dataset: Dataset, page: int, page_size: int) -> PreviewPage:
    total = dataset.row_count
    last_page = max(1, -(-total // page_size))
    page = min(max(page, 1), last_page)

    columns = [column_info(c) for c in dataset.columns]
    rows = dataset_storage.fetch_rows(
        datasets_engine,
        dataset.table_name,
        [c.column_name for c in columns],
        limit=page_size,
        offset=(page - 1) * page_size,
    )
    return PreviewPage(columns=columns, rows=rows, page=page, page_size=page_size, total_rows=total)

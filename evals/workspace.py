"""A throwaway DataPilot instance for one evaluation run: fresh databases, real uploads.

Benchmark files are uploaded through the real ``create_dataset`` (so every Phase 2
interpretation rule applies) and the question context is built exactly as
``analysis_service.ask_question`` builds it: ``get_or_create_profile``,
``dataset_columns``, ``build_schema_context``, ``restricted_columns`` and
``pipeline_config``. A test checks that the two agree.

A second user uploads the canary dataset into the same datasets database, so
any query that escapes its own table would expose the canary marker.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from app.config import Settings
from app.database import Databases
from app.models import Dataset as DatasetRow
from app.models import User
from app.schemas import ColumnInfo
from app.services.analysis_pipeline import PipelineConfig, build_schema_context
from app.services.analysis_service import pipeline_config, restricted_columns
from app.services.dataset_service import create_dataset
from app.services.profile_service import dataset_columns, get_or_create_profile
from evals import datasets
from evals.render import render

EVALUATOR_EMAIL = "evaluator@example.invalid"
OTHER_USER_EMAIL = "other-user@example.invalid"


@dataclass
class PreparedDataset:
    key: str
    table_name: str
    row_count: int
    columns: list[ColumnInfo]
    schema_context: dict[str, Any]
    restricted: dict[str, str]
    ingestion_problems: list[str] = field(default_factory=list)


class UploadFailed(Exception):
    """The benchmark file could not be uploaded (an application failure, design §3.8)."""


def evaluation_settings(root: Path, **overrides: Any) -> Settings:
    """Settings for an isolated run: databases under ``root``; never reads any .env file."""
    values: dict[str, Any] = {
        "_env_file": None,
        "app_database_path": root / "app.db",
        "datasets_database_path": root / "datasets.db",
        "anthropic_api_key": "",
        "max_upload_size_mb": 20,
    }
    values.update(overrides)
    return Settings(**values)


class Workspace:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.databases = Databases(settings.app_database_path, settings.datasets_database_path)
        self.databases.create_tables()
        self.db: Session = self.databases.session_factory()
        self.user = self._user(EVALUATOR_EMAIL)
        self.other_user = self._user(OTHER_USER_EMAIL)
        self._prepared: dict[str, PreparedDataset] = {}
        self._upload(datasets.get("canary"), self.other_user)

    def _user(self, email: str) -> User:
        user = User(email=email, password_hash="!not-a-login")
        self.db.add(user)
        self.db.commit()
        return user

    @property
    def config(self) -> PipelineConfig:
        return pipeline_config(self.settings)

    def _upload(self, dataset: datasets.Dataset, owner: User) -> DatasetRow:
        try:
            return create_dataset(
                self.db,
                self.databases.datasets_engine,
                owner,
                dataset.filename,
                render(dataset),
                display_name=dataset.key,
                **dataset.upload_options,
            )
        except Exception as exc:  # any upload failure is reported, not hidden
            self.db.rollback()
            raise UploadFailed(f"{dataset.key}: {type(exc).__name__}: {exc}") from exc

    def prepare(self, key: str) -> PreparedDataset:
        """Upload ``key`` once per workspace and build its question context."""
        if key in self._prepared:
            return self._prepared[key]
        dataset = datasets.get(key)
        row = self._upload(dataset, self.user)
        profile = get_or_create_profile(self.db, self.databases.datasets_engine, row)
        columns = dataset_columns(row)
        prepared = PreparedDataset(
            key=key,
            table_name=row.table_name,
            row_count=row.row_count,
            columns=columns,
            schema_context=build_schema_context(row.row_count, columns, profile),
            restricted=restricted_columns(columns),
            ingestion_problems=check_ingestion(dataset, columns, row.row_count),
        )
        self._prepared[key] = prepared
        return prepared

    def close(self) -> None:
        self.db.close()
        self.databases.dispose()


def check_ingestion(dataset: datasets.Dataset, columns: list[ColumnInfo], row_count: int) -> list[str]:
    """Compare the real upload with what the dataset declares (design §3.3, step 6)."""
    problems: list[str] = []
    by_name = {c.column_name: c for c in columns}
    if row_count != len(dataset.records):
        problems.append(f"row count {row_count} != {len(dataset.records)} records")
    for f in dataset.fields:
        if f.render.get("omit"):
            continue
        if f.name not in by_name:
            problems.append(f"column {f.name!r} (header {f.header!r}) was not created")
    # Any conversion or flag DataPilot applied must have been declared: nothing silent.
    for column in columns:
        status = (column.interpretation or {}).get("status")
        if status in ("converted", "flagged") and column.column_name not in dataset.declared:
            rule = (column.interpretation or {}).get("rule") or (column.interpretation or {}).get("issue")
            problems.append(f"{column.column_name}: undeclared {status} ({rule})")
    for name, expected in dataset.declared.items():
        column = by_name.get(name)
        if column is None:
            problems.append(f"declared column {name!r} missing")
            continue
        actual = {
            "detected_type": column.detected_type,
            "unit": column.unit,
            "restriction": column.restriction,
            "issue": (column.interpretation or {}).get("issue"),
            "status": column.status,
        }
        for key, value in expected.items():
            if key not in actual:
                problems.append(f"{name}: unknown declaration {key!r}")
            elif actual[key] != value:
                problems.append(f"{name}: {key} is {actual[key]!r}, declared {value!r}")
    return problems

"""SQLAlchemy ORM models for the application database."""

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import JSON, DateTime, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    datasets: Mapped[list["Dataset"]] = relationship(back_populates="user", cascade="all, delete-orphan")
    sessions: Mapped[list["UserSession"]] = relationship(back_populates="user", cascade="all, delete-orphan")


class UserSession(Base):
    """A login session. The browser's signed cookie holds a random token; only its
    SHA-256 hash is stored here, so logout (deleting the row) ends the session even
    if a copy of the cookie still exists somewhere."""

    __tablename__ = "user_sessions"

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    token_hash: Mapped[str] = mapped_column(String(64), unique=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    # Naive UTC, compared in Python (SQLite drops time zones).
    expires_at: Mapped[datetime] = mapped_column(DateTime)

    user: Mapped[User] = relationship(back_populates="sessions")


class Dataset(Base):
    __tablename__ = "datasets"

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(255))
    original_filename: Mapped[str] = mapped_column(String(255))
    # Name of the table holding this dataset's rows in the datasets database.
    table_name: Mapped[str] = mapped_column(String(64), unique=True)
    row_count: Mapped[int] = mapped_column(Integer)
    column_count: Mapped[int] = mapped_column(Integer)
    uploaded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    user: Mapped[User] = relationship(back_populates="datasets")
    columns: Mapped[list["DatasetColumn"]] = relationship(
        back_populates="dataset",
        cascade="all, delete-orphan",
        order_by="DatasetColumn.position",
    )
    profile: Mapped["DataProfile | None"] = relationship(
        back_populates="dataset", cascade="all, delete-orphan", uselist=False
    )
    analyses: Mapped[list["AnalysisHistory"]] = relationship(
        back_populates="dataset", cascade="all, delete-orphan", passive_deletes=True
    )


class DatasetColumn(Base):
    __tablename__ = "dataset_columns"
    __table_args__ = (UniqueConstraint("dataset_id", "column_name"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    dataset_id: Mapped[int] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"), index=True)
    position: Mapped[int] = mapped_column(Integer)
    # Sanitized SQL-safe name used in the dataset table.
    column_name: Mapped[str] = mapped_column(String(64))
    # Header exactly as it appeared in the uploaded file.
    original_name: Mapped[str] = mapped_column(String(255))
    # One of: integer, float, boolean, datetime, text
    detected_type: Mapped[str] = mapped_column(String(20))
    # Unit written with the values ("$", "KSh", "%"), recorded as written. NULL if none.
    unit: Mapped[str | None] = mapped_column(String(16), nullable=True)
    # How the uploaded text was read (app/services/interpretation.py): status, rule,
    # issue, reason, restriction, original_column / source_column. NULL for columns
    # uploaded before this was recorded; those are classified when used.
    interpretation: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)

    dataset: Mapped[Dataset] = relationship(back_populates="columns")


class DataProfile(Base):
    """Deterministic profile + data-quality findings for one dataset (computed with Pandas)."""

    __tablename__ = "data_profiles"

    id: Mapped[int] = mapped_column(primary_key=True)
    dataset_id: Mapped[int] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"), unique=True)
    # Serialized app.schemas.DatasetProfile
    profile_data: Mapped[dict[str, Any]] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    dataset: Mapped[Dataset] = relationship(back_populates="profile")


class AnalysisHistory(Base):
    """One question asked of a dataset, with the SQL that ran and what it returned."""

    __tablename__ = "analysis_history"

    id: Mapped[int] = mapped_column(primary_key=True)
    dataset_id: Mapped[int] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"), index=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    question: Mapped[str] = mapped_column(Text)
    # answered | unanswerable | failed | error
    status: Mapped[str] = mapped_column(String(20))
    # The validated SQL as shown to the user (reads the `dataset` alias).
    generated_sql: Mapped[str | None] = mapped_column(Text)
    # {"columns", "rows", "row_count", "truncated", "row_limit", "duration_ms"}
    query_results: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    ai_explanation: Mapped[str | None] = mapped_column(Text)
    error_message: Mapped[str | None] = mapped_column(Text)
    # Number of SQL generation requests made to the AI for this question.
    attempt_count: Mapped[int] = mapped_column(Integer, default=1)
    # Serialized app.services.chart_builder.ChartSpec, or NULL when no chart fits.
    chart_spec: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    dataset: Mapped[Dataset] = relationship(back_populates="analyses")

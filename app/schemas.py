"""Pydantic schemas for request validation and service results."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, EmailStr, Field, field_validator, model_validator

from app.security import MAX_PASSWORD_BYTES


class RegisterForm(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8)
    confirm_password: str

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: str) -> str:
        return value.strip().lower()

    @field_validator("password")
    @classmethod
    def password_not_too_long(cls, value: str) -> str:
        if len(value.encode("utf-8")) > MAX_PASSWORD_BYTES:
            raise ValueError(f"Password must be at most {MAX_PASSWORD_BYTES} bytes long.")
        return value

    @model_validator(mode="after")
    def passwords_match(self) -> "RegisterForm":
        if self.password != self.confirm_password:
            raise ValueError("Passwords do not match.")
        return self


class LoginForm(BaseModel):
    email: str = Field(min_length=1)
    password: str = Field(min_length=1)

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: str) -> str:
        return value.strip().lower()


class ColumnInfo(BaseModel):
    column_name: str
    original_name: str
    detected_type: str
    unit: str | None = None
    # See DatasetColumn.interpretation. None means "not recorded" (older uploads).
    interpretation: dict[str, Any] | None = None

    @property
    def restriction(self) -> str | None:
        """"strict" or "identifier" when the SQL validator limits how the column may be used."""
        value = (self.interpretation or {}).get("restriction")
        return value if isinstance(value, str) else None

    @property
    def status(self) -> str | None:
        value = (self.interpretation or {}).get("status")
        return value if isinstance(value, str) else None

    @property
    def is_original(self) -> bool:
        """A companion column holding the uploaded text of a converted column."""
        return self.status == "original"


class DatasetSummary(BaseModel):
    id: int
    name: str
    original_filename: str
    row_count: int
    column_count: int
    uploaded_at: datetime


class PreviewPage(BaseModel):
    columns: list[ColumnInfo]
    rows: list[list[Any]]
    page: int
    page_size: int
    total_rows: int

    @property
    def total_pages(self) -> int:
        return max(1, -(-self.total_rows // self.page_size))

    @property
    def has_previous(self) -> bool:
        return self.page > 1

    @property
    def has_next(self) -> bool:
        return self.page < self.total_pages

    @property
    def first_row_number(self) -> int:
        return 0 if self.total_rows == 0 else (self.page - 1) * self.page_size + 1

    @property
    def last_row_number(self) -> int:
        return min(self.page * self.page_size, self.total_rows)


# --------------------------------------------------------------------------- profiling


class NumericStats(BaseModel):
    mean: float | None
    std: float | None
    min: float | None
    q1: float | None
    median: float | None
    q3: float | None
    max: float | None


class DatetimeStats(BaseModel):
    min: str | None
    max: str | None


class BooleanStats(BaseModel):
    true_count: int
    false_count: int


class ValueCount(BaseModel):
    value: str
    count: int


class ColumnProfile(BaseModel):
    column_name: str
    original_name: str
    detected_type: str
    unit: str | None = None
    interpretation: dict[str, Any] | None = None
    non_null_count: int
    missing_count: int
    missing_pct: float
    unique_count: int
    numeric: NumericStats | None = None
    dates: DatetimeStats | None = None
    boolean: BooleanStats | None = None
    top_values: list[ValueCount] = []

    @property
    def is_original(self) -> bool:
        return (self.interpretation or {}).get("status") == "original"


Severity = Literal["high", "medium", "low", "info"]


class QualityIssue(BaseModel):
    issue_type: str
    severity: Severity
    title: str
    columns: list[str]
    explanation: str
    recommendation: str
    stats: dict[str, Any] = {}


class DatasetProfile(BaseModel):
    version: int
    row_count: int
    column_count: int
    total_cells: int
    missing_cells: int
    duplicate_row_count: int
    columns: list[ColumnProfile]
    issues: list[QualityIssue]

    @property
    def missing_cells_pct(self) -> float:
        return round(100 * self.missing_cells / self.total_cells, 2) if self.total_cells else 0.0

    @property
    def duplicate_row_pct(self) -> float:
        return round(100 * self.duplicate_row_count / self.row_count, 2) if self.row_count else 0.0

    def issue_counts(self) -> dict[str, int]:
        counts = {"high": 0, "medium": 0, "low": 0, "info": 0}
        for issue in self.issues:
            counts[issue.severity] += 1
        return counts

    def issues_for_column(self, column_name: str) -> list[QualityIssue]:
        return [i for i in self.issues if column_name in i.columns]

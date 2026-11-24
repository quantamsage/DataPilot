"""Pydantic schemas for request validation and service results."""

from datetime import datetime
from typing import Any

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

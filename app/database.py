"""Database engines and sessions.

DataPilot uses two SQLite files:

* the *application* database holds users and dataset metadata (SQLAlchemy ORM);
* the *datasets* database holds one dynamically created table per uploaded file.

Keeping uploaded data in a separate file means code that queries datasets never
has the application tables (users, password hashes, ...) in scope.
"""

from collections.abc import Iterator
from pathlib import Path

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker


class Base(DeclarativeBase):
    pass


def _sqlite_engine(path: Path) -> Engine:
    path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(f"sqlite:///{path}", connect_args={"check_same_thread": False})

    @event.listens_for(engine, "connect")
    def _enable_foreign_keys(dbapi_connection, _record) -> None:  # type: ignore[no-untyped-def]
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    return engine


class Databases:
    """Holds both engines plus a session factory for the application database."""

    def __init__(self, app_db_path: Path, datasets_db_path: Path) -> None:
        self.app_engine = _sqlite_engine(app_db_path)
        self.datasets_engine = _sqlite_engine(datasets_db_path)
        self.session_factory = sessionmaker(bind=self.app_engine, autoflush=False, expire_on_commit=False)

    def create_tables(self) -> None:
        from app import models  # noqa: F401  (register models with Base.metadata)

        Base.metadata.create_all(self.app_engine)

    def session(self) -> Iterator[Session]:
        db = self.session_factory()
        try:
            yield db
        finally:
            db.close()

    def dispose(self) -> None:
        self.app_engine.dispose()
        self.datasets_engine.dispose()

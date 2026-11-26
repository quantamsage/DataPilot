"""FastAPI dependencies shared by the routers."""

from collections.abc import Iterator

from fastapi import Depends, Request
from sqlalchemy import Engine
from sqlalchemy.orm import Session

from app.config import Settings
from app.database import Databases
from app.models import User
from app.services.ai_provider import AIProvider
from app.services.auth_service import get_user

SESSION_USER_KEY = "user_id"


class NotAuthenticatedError(Exception):
    """Raised when a page requires a logged-in user; handled by redirecting to /login."""


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def _databases(request: Request) -> Databases:
    return request.app.state.databases


def get_db(request: Request) -> Iterator[Session]:
    yield from _databases(request).session()


def get_datasets_engine(request: Request) -> Engine:
    return _databases(request).datasets_engine


def get_optional_user(request: Request, db: Session = Depends(get_db)) -> User | None:
    user_id = request.session.get(SESSION_USER_KEY)
    if not isinstance(user_id, int):
        return None
    user = get_user(db, user_id)
    if user is None:  # user was deleted; drop the stale session
        request.session.clear()
    return user


def require_user(user: User | None = Depends(get_optional_user)) -> User:
    if user is None:
        raise NotAuthenticatedError()
    return user


def get_ai_provider(request: Request) -> AIProvider | None:
    return request.app.state.ai_provider

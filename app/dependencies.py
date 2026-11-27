"""FastAPI dependencies shared by the routers."""

from collections.abc import Iterator

from fastapi import Depends, Request
from sqlalchemy import Engine
from sqlalchemy.orm import Session

from app.config import Settings
from app.database import Databases
from app.models import User
from app.services.ai_provider import AIProvider
from app.services.auth_service import get_session_user
from app.services.rate_limit import LoginThrottle, SlidingWindowLimiter

SESSION_USER_KEY = "user_id"
SESSION_TOKEN_KEY = "sid"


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
    token = request.session.get(SESSION_TOKEN_KEY)
    if not isinstance(user_id, int) or not isinstance(token, str):
        return None
    user = get_session_user(db, user_id, token)
    if user is None:  # revoked, expired, or the user was deleted: drop the stale session
        request.session.pop(SESSION_USER_KEY, None)
        request.session.pop(SESSION_TOKEN_KEY, None)
    return user


def require_user(user: User | None = Depends(get_optional_user)) -> User:
    if user is None:
        raise NotAuthenticatedError()
    return user


def get_ai_provider(request: Request) -> AIProvider | None:
    return request.app.state.ai_provider


def get_login_throttle(request: Request) -> LoginThrottle:
    return request.app.state.login_throttle


def get_registration_limiter(request: Request) -> SlidingWindowLimiter:
    return request.app.state.registration_limiter


def client_address(request: Request) -> str:
    return request.client.host if request.client else "unknown"

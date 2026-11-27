"""User registration and authentication logic."""

import hashlib
import secrets
from datetime import datetime, timedelta, timezone

from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models import User, UserSession
from app.schemas import LoginForm, RegisterForm
from app.security import DUMMY_PASSWORD_HASH, hash_password, verify_password


class EmailAlreadyRegisteredError(Exception):
    pass


def register_user(db: Session, form: RegisterForm) -> User:
    if db.scalar(select(User.id).where(User.email == form.email)) is not None:
        raise EmailAlreadyRegisteredError(form.email)

    user = User(email=form.email, password_hash=hash_password(form.password))
    db.add(user)
    try:
        db.commit()
    except IntegrityError as exc:  # concurrent registration with the same email
        db.rollback()
        raise EmailAlreadyRegisteredError(form.email) from exc
    db.refresh(user)
    return user


def authenticate_user(db: Session, form: LoginForm) -> User | None:
    user = db.scalar(select(User).where(User.email == form.email))
    if user is None:
        verify_password(form.password, DUMMY_PASSWORD_HASH)
        return None
    if not verify_password(form.password, user.password_hash):
        return None
    return user


def get_user(db: Session, user_id: int) -> User | None:
    return db.get(User, user_id)


# --------------------------------------------------------------------------- sessions


def _naive_utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def create_session(db: Session, user: User, ttl: timedelta) -> str:
    """Start a login session and return the token to put in the session cookie."""
    now = _naive_utcnow()
    db.execute(delete(UserSession).where(UserSession.expires_at <= now))  # opportunistic cleanup
    token = secrets.token_urlsafe(32)
    db.add(UserSession(user_id=user.id, token_hash=_hash_token(token), expires_at=now + ttl))
    db.commit()
    return token


def get_session_user(db: Session, user_id: int, token: str) -> User | None:
    """The user for a live session, or None if the session was revoked or expired."""
    row = db.scalar(select(UserSession).where(UserSession.token_hash == _hash_token(token)))
    if row is None or row.user_id != user_id or row.expires_at <= _naive_utcnow():
        return None
    return db.get(User, user_id)


def revoke_session(db: Session, token: str) -> None:
    db.execute(delete(UserSession).where(UserSession.token_hash == _hash_token(token)))
    db.commit()

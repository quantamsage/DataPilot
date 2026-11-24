"""User registration and authentication logic."""

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models import User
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

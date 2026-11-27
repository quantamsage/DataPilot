"""Registration, login and logout pages."""

from datetime import timedelta

from fastapi import APIRouter, Depends, Form, Request, Response
from fastapi.responses import HTMLResponse, RedirectResponse
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.config import Settings
from app.dependencies import (
    SESSION_TOKEN_KEY,
    SESSION_USER_KEY,
    client_address,
    get_db,
    get_login_throttle,
    get_optional_user,
    get_registration_limiter,
    get_settings,
)
from app.models import User
from app.schemas import LoginForm, RegisterForm
from app.services.auth_service import (
    EmailAlreadyRegisteredError,
    authenticate_user,
    create_session,
    register_user,
    revoke_session,
)
from app.services.rate_limit import LoginThrottle, SlidingWindowLimiter, wait_message
from app.web import flash, redirect, render

router = APIRouter()


def _validation_messages(exc: ValidationError) -> list[str]:
    messages = []
    for error in exc.errors():
        field = error["loc"][0] if error["loc"] else None
        msg = error["msg"].removeprefix("Value error, ")
        messages.append(f"{str(field).replace('_', ' ').capitalize()}: {msg}" if field else msg)
    return messages


def _log_in(request: Request, db: Session, settings: Settings, user: User) -> None:
    old_token = request.session.get(SESSION_TOKEN_KEY)
    if isinstance(old_token, str):
        revoke_session(db, old_token)
    # A fresh session (and CSRF token) at every login prevents session fixation.
    request.session.clear()
    request.session[SESSION_USER_KEY] = user.id
    request.session[SESSION_TOKEN_KEY] = create_session(db, user, timedelta(hours=settings.session_ttl_hours))


@router.get("/register", response_class=HTMLResponse)
def register_page(request: Request, user: User | None = Depends(get_optional_user)) -> Response:
    if user is not None:
        return redirect("/")
    return render(request, "auth/register.html")


@router.post("/register", response_class=HTMLResponse)
def register_submit(
    request: Request,
    email: str = Form(""),
    password: str = Form(""),
    confirm_password: str = Form(""),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    limiter: SlidingWindowLimiter = Depends(get_registration_limiter),
) -> Response:
    address = client_address(request)
    wait = limiter.retry_after(address)
    if wait is not None:
        errors = [f"Too many accounts were created from your network recently. Try again in {wait_message(wait)}."]
        return render(request, "auth/register.html", {"errors": errors, "email": email}, 429)
    try:
        form = RegisterForm(email=email, password=password, confirm_password=confirm_password)
        user = register_user(db, form)
    except ValidationError as exc:
        return render(request, "auth/register.html", {"errors": _validation_messages(exc), "email": email}, 400)
    except EmailAlreadyRegisteredError:
        errors = ["An account with this email already exists."]
        return render(request, "auth/register.html", {"errors": errors, "email": email}, 400)

    limiter.hit(address)
    _log_in(request, db, settings, user)
    flash(request, "Welcome to DataPilot! Your account has been created.", "success")
    return redirect("/")


@router.get("/login", response_class=HTMLResponse)
def login_page(request: Request, user: User | None = Depends(get_optional_user)) -> Response:
    if user is not None:
        return redirect("/")
    return render(request, "auth/login.html")


@router.post("/login", response_class=HTMLResponse)
def login_submit(
    request: Request,
    email: str = Form(""),
    password: str = Form(""),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    throttle: LoginThrottle = Depends(get_login_throttle),
) -> Response:
    address = client_address(request)
    account = email.strip().lower()
    wait = throttle.retry_after(address, account)
    if wait is not None:
        errors = [f"Too many failed login attempts. Try again in {wait_message(wait)}."]
        return render(request, "auth/login.html", {"errors": errors, "email": email}, 429)

    try:
        user = authenticate_user(db, LoginForm(email=email, password=password))
    except ValidationError:
        user = None
    if user is None:
        throttle.record_failure(address, account)
        errors = ["Invalid email or password."]
        return render(request, "auth/login.html", {"errors": errors, "email": email}, 400)

    throttle.record_success(account)
    _log_in(request, db, settings, user)
    return redirect("/")


@router.post("/logout")
def logout(request: Request, db: Session = Depends(get_db)) -> RedirectResponse:
    token = request.session.get(SESSION_TOKEN_KEY)
    if isinstance(token, str):
        revoke_session(db, token)  # ends the session server-side, not just in this browser
    request.session.clear()
    flash(request, "You have been logged out.", "info")
    return redirect("/login")

"""Registration, login and logout pages."""

from fastapi import APIRouter, Depends, Form, Request, Response
from fastapi.responses import HTMLResponse, RedirectResponse
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.dependencies import SESSION_USER_KEY, get_db, get_optional_user
from app.models import User
from app.schemas import LoginForm, RegisterForm
from app.services.auth_service import EmailAlreadyRegisteredError, authenticate_user, register_user
from app.web import flash, redirect, render

router = APIRouter()


def _validation_messages(exc: ValidationError) -> list[str]:
    messages = []
    for error in exc.errors():
        field = error["loc"][0] if error["loc"] else None
        msg = error["msg"].removeprefix("Value error, ")
        messages.append(f"{str(field).replace('_', ' ').capitalize()}: {msg}" if field else msg)
    return messages


def _log_in(request: Request, user: User) -> None:
    request.session.clear()  # avoid carrying anything over from an earlier session
    request.session[SESSION_USER_KEY] = user.id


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
) -> Response:
    try:
        form = RegisterForm(email=email, password=password, confirm_password=confirm_password)
        user = register_user(db, form)
    except ValidationError as exc:
        return render(request, "auth/register.html", {"errors": _validation_messages(exc), "email": email}, 400)
    except EmailAlreadyRegisteredError:
        errors = ["An account with this email already exists."]
        return render(request, "auth/register.html", {"errors": errors, "email": email}, 400)

    _log_in(request, user)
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
) -> Response:
    try:
        user = authenticate_user(db, LoginForm(email=email, password=password))
    except ValidationError:
        user = None
    if user is None:
        errors = ["Invalid email or password."]
        return render(request, "auth/login.html", {"errors": errors, "email": email}, 400)

    _log_in(request, user)
    return redirect("/")


@router.post("/logout")
def logout(request: Request) -> RedirectResponse:
    request.session.clear()
    flash(request, "You have been logged out.", "info")
    return redirect("/login")

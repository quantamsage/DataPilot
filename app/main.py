"""FastAPI application factory.

Run with:  uvicorn app.main:create_app --factory --reload
"""

import logging
import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.sessions import SessionMiddleware

from app.body_limit import UPLOAD_OVERHEAD_BYTES, BodySizeLimitMiddleware
from app.config import Settings, get_settings
from app.csrf import csrf_protect
from app.security_headers import add_security_headers, apply_security_headers
from app.database import Databases
from app.dependencies import NotAuthenticatedError, get_optional_user
from app.models import User
from app.routers import analysis, auth, dashboard, datasets
from app.services.ai_provider import build_provider
from app.services.rate_limit import LoginThrottle, SlidingWindowLimiter
from app.web import redirect, render, templates

logger = logging.getLogger(__name__)

_ERROR_MESSAGES = {
    400: "The request contained invalid parameters.",
    404: "The page you were looking for could not be found.",
    405: "This action is not available here.",
    413: "The request is too large.",
    429: "Too many requests. Please wait a moment and try again.",
    500: "Something went wrong on our side. The problem has been logged; please try again.",
}
# Ordinary forms (login, questions...) never need more than this.
FORM_BODY_LIMIT_BYTES = 1024 * 1024
STATIC_DIR = Path(__file__).parent / "static"


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    databases = Databases(settings.app_database_path, settings.datasets_database_path)
    databases.create_tables()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        yield
        databases.dispose()

    # CSRF applies to every route: a new POST handler cannot forget it.
    app = FastAPI(title=settings.app_name, lifespan=lifespan, dependencies=[Depends(csrf_protect)])
    app.state.settings = settings
    app.state.databases = databases
    # None when no API key is configured; the analysis page then explains how to enable it.
    app.state.ai_provider = build_provider(settings)
    app.state.login_throttle = LoginThrottle(
        settings.login_max_failures_per_account,
        settings.login_max_failures_per_address,
        settings.login_window_minutes * 60,
    )
    app.state.registration_limiter = SlidingWindowLimiter(settings.registrations_per_address_per_hour, 3600)

    session_secret = settings.secret_key.get_secret_value()
    if not session_secret:
        logger.warning("SECRET_KEY is not set; using a random key, so sessions end when the server restarts.")
        session_secret = secrets.token_urlsafe(32)
    app.add_middleware(
        SessionMiddleware,
        secret_key=session_secret,
        session_cookie="datapilot_session",
        same_site="lax",
        https_only=settings.session_https_only,
        max_age=settings.session_ttl_hours * 3600,
    )
    app.middleware("http")(add_security_headers)
    # Added last so it runs first: oversized bodies are refused before any parsing.
    app.add_middleware(
        BodySizeLimitMiddleware,
        default_limit=FORM_BODY_LIMIT_BYTES,
        path_limits={"/datasets/upload": settings.max_upload_size_bytes + UPLOAD_OVERHEAD_BYTES},
    )
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    app.include_router(auth.router)
    app.include_router(dashboard.router)
    app.include_router(datasets.router)
    app.include_router(analysis.router)

    _register_exception_handlers(app)
    return app


def _current_user(request: Request) -> User | None:
    """The logged-in user, so error pages keep the navigation (never raises)."""
    try:
        with request.app.state.databases.session_factory() as db:
            return get_optional_user(request, db)
    except Exception:  # an error page must render even if the database is the problem
        return None


def _register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(NotAuthenticatedError)
    async def not_authenticated(_request: Request, _exc: NotAuthenticatedError) -> RedirectResponse:
        return redirect("/login")

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, _exc: RequestValidationError) -> HTMLResponse:
        return render(
            request,
            "error.html",
            {"status_code": 400, "message": "The request contained invalid parameters."},
            status_code=400,
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException) -> HTMLResponse:
        if exc.status_code == 403 and exc.detail:
            message = str(exc.detail)  # our own user-facing explanation (e.g. CSRF)
        else:
            message = _ERROR_MESSAGES.get(exc.status_code, "The request could not be completed.")
        context = {"status_code": exc.status_code, "message": message, "user": _current_user(request)}
        return render(request, "error.html", context, status_code=exc.status_code)

    @app.exception_handler(Exception)
    async def unexpected_error(request: Request, exc: Exception) -> HTMLResponse:
        # Full details go to the server log only; users never see stack traces,
        # SQL, file paths or internal table names.
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        response = templates.TemplateResponse(
            request,
            "error.html",
            {"status_code": 500, "message": _ERROR_MESSAGES[500], "flashes": [], "csrf_token": ""},
            status_code=500,
        )
        return apply_security_headers(request, response)

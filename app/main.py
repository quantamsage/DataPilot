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
from app.database import Databases
from app.dependencies import NotAuthenticatedError
from app.routers import analysis, auth, dashboard, datasets
from app.services.ai_provider import build_provider
from app.services.rate_limit import LoginThrottle, SlidingWindowLimiter
from app.web import redirect, render

logger = logging.getLogger(__name__)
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
        messages = {404: "The page you were looking for could not be found."}
        message = messages.get(exc.status_code, str(exc.detail))
        return render(
            request,
            "error.html",
            {"status_code": exc.status_code, "message": message},
            status_code=exc.status_code,
        )

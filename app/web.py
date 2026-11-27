"""Template rendering and flash-message helpers."""

from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from app.csrf import csrf_token

TEMPLATES_DIR = Path(__file__).parent / "templates"
templates = Jinja2Templates(directory=TEMPLATES_DIR)


def _format_datetime(value: datetime | None) -> str:
    # SQLite returns naive datetimes; they were stored in UTC.
    return value.strftime("%d %b %Y, %H:%M UTC") if value else ""


def _format_number(value: int | float | None) -> str:
    return f"{value:,}" if value is not None else ""


def _format_stat(value: object) -> str:
    """Readable numbers for statistics: thousands separators, at most 4 decimals."""
    if value is None:
        return "—"
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return str(value)
    if float(value).is_integer():
        return f"{int(value):,}"
    if abs(value) >= 1000:
        return f"{value:,.2f}"
    return f"{value:.4f}".rstrip("0").rstrip(".")


def _humanize(key: str) -> str:
    return key.replace("_", " ").capitalize().replace(" pct", " %")


templates.env.filters["stat"] = _format_stat
templates.env.filters["humanize"] = _humanize
templates.env.filters["datetime"] = _format_datetime
templates.env.filters["number"] = _format_number

_FLASH_KEY = "_flash"


def flash(request: Request, message: str, category: str = "info") -> None:
    """Store a one-time message shown on the next rendered page."""
    messages = request.session.get(_FLASH_KEY, [])
    messages.append({"message": message, "category": category})
    request.session[_FLASH_KEY] = messages


def _pop_flashes(request: Request) -> list[dict[str, str]]:
    return request.session.pop(_FLASH_KEY, [])


def render(
    request: Request,
    template: str,
    context: dict[str, Any] | None = None,
    status_code: int = 200,
) -> HTMLResponse:
    ctx: dict[str, Any] = {"flashes": _pop_flashes(request), "csrf_token": csrf_token(request)}
    ctx.update(context or {})
    return templates.TemplateResponse(request, template, ctx, status_code=status_code)


def redirect(url: str) -> RedirectResponse:
    # 303 makes the browser follow up with GET after a form POST.
    return RedirectResponse(url, status_code=303)

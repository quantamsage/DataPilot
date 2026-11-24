"""Template rendering and flash-message helpers."""

from pathlib import Path
from typing import Any

from fastapi import Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

TEMPLATES_DIR = Path(__file__).parent / "templates"
templates = Jinja2Templates(directory=TEMPLATES_DIR)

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
    ctx: dict[str, Any] = {"flashes": _pop_flashes(request)}
    ctx.update(context or {})
    return templates.TemplateResponse(request, template, ctx, status_code=status_code)


def redirect(url: str) -> RedirectResponse:
    # 303 makes the browser follow up with GET after a form POST.
    return RedirectResponse(url, status_code=303)

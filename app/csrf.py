"""CSRF protection for every state-changing request.

Each browser session gets a random token stored in the (signed) session cookie.
Every POST/PUT/PATCH/DELETE must echo it back, either in a ``csrf_token`` form
field or an ``X-CSRF-Token`` header, and must not come from another origin.

``csrf_protect`` is installed as an application-wide dependency, so a new route
cannot forget it; for safe methods it does nothing.
"""

import hmac
import secrets
from urllib.parse import urlsplit

from fastapi import HTTPException, Request

CSRF_SESSION_KEY = "_csrf"
CSRF_FORM_FIELD = "csrf_token"
CSRF_HEADER = "x-csrf-token"
SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})

REJECTED_MESSAGE = "This form has expired or was submitted from another site. Reload the page and try again."


def csrf_token(request: Request) -> str:
    """The session's CSRF token, created on first use."""
    token = request.session.get(CSRF_SESSION_KEY)
    if not isinstance(token, str) or not token:
        token = secrets.token_urlsafe(32)
        request.session[CSRF_SESSION_KEY] = token
    return token


def _same_origin(request: Request) -> bool:
    """Reject requests whose Origin (or Referer) names another host.

    Requests carrying neither header are allowed through to the token check.
    """
    source = request.headers.get("origin") or request.headers.get("referer")
    if not source:
        return True
    if source == "null":
        return False
    parts = urlsplit(source)
    return bool(parts.netloc) and parts.netloc.lower() == (request.headers.get("host") or "").lower()


async def _submitted_token(request: Request) -> str | None:
    header = request.headers.get(CSRF_HEADER)
    if header:
        return header
    content_type = request.headers.get("content-type", "")
    if content_type.startswith(("application/x-www-form-urlencoded", "multipart/form-data")):
        form = await request.form()  # cached by Starlette; route parameters reuse it
        value = form.get(CSRF_FORM_FIELD)
        return value if isinstance(value, str) else None
    return None


async def csrf_protect(request: Request) -> None:
    if request.method in SAFE_METHODS:
        return
    if not _same_origin(request):
        raise HTTPException(status_code=403, detail=REJECTED_MESSAGE)
    expected = request.session.get(CSRF_SESSION_KEY)
    provided = await _submitted_token(request)
    if not (isinstance(expected, str) and expected and provided and hmac.compare_digest(expected, provided)):
        raise HTTPException(status_code=403, detail=REJECTED_MESSAGE)

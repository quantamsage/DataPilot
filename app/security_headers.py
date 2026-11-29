"""Security-related response headers for every response."""

from collections.abc import Awaitable, Callable

from fastapi import Request, Response

# Scripts, styles and images come only from DataPilot itself (Chart.js is
# vendored). No inline scripts, event handlers or style attributes are allowed;
# chart data travels in <script type="application/json"> blocks, which are
# never executed.
CONTENT_SECURITY_POLICY = "; ".join(
    [
        "default-src 'self'",
        "script-src 'self'",
        "style-src 'self'",
        "img-src 'self' data:",
        "font-src 'self'",
        "connect-src 'self'",
        "object-src 'none'",
        "base-uri 'self'",
        "form-action 'self'",
        "frame-ancestors 'none'",
    ]
)


async def add_security_headers(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
    return apply_security_headers(request, await call_next(request))


def apply_security_headers(request: Request, response: Response) -> Response:
    """Also called directly by the 500 handler, which runs outside the middleware stack."""
    headers = response.headers
    headers.setdefault("Content-Security-Policy", CONTENT_SECURITY_POLICY)
    headers.setdefault("X-Content-Type-Options", "nosniff")
    headers.setdefault("X-Frame-Options", "DENY")
    headers.setdefault("Referrer-Policy", "same-origin")
    headers.setdefault("Cross-Origin-Opener-Policy", "same-origin")
    headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    if not request.url.path.startswith("/static/"):
        # Pages contain private data; never let browsers or proxies cache them.
        headers.setdefault("Cache-Control", "no-store")
    return response

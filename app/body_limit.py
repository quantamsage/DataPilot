"""Reject oversized request bodies before they are read into memory or onto disk.

Starlette parses multipart uploads in full (spooling them to temporary files)
before a route handler runs, so a size check inside the handler comes too late
to protect the server. This middleware enforces limits while the body streams:

* the Content-Length header, when present, is checked up front;
* otherwise the bytes received are counted and the request is cut off with
  413 as soon as the limit is exceeded.
"""

from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

# Multipart framing and the other form fields need a little room on top of the file.
UPLOAD_OVERHEAD_BYTES = 64 * 1024


class BodySizeLimitMiddleware:
    def __init__(self, app: ASGIApp, default_limit: int, path_limits: dict[str, int]) -> None:
        self.app = app
        self.default_limit = default_limit
        self.path_limits = path_limits

    def _limit_for(self, path: str) -> int:
        return self.path_limits.get(path, self.default_limit)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] in ("GET", "HEAD", "OPTIONS"):
            await self.app(scope, receive, send)
            return

        limit = self._limit_for(scope["path"])
        headers = dict(scope.get("headers") or [])
        declared = headers.get(b"content-length")
        if declared is not None:
            try:
                too_big = int(declared) > limit
            except ValueError:
                too_big = False
            if too_big:
                await _reject(send, limit)
                return

        received = 0
        rejected = False
        response_started = False

        async def limited_receive() -> Message:
            nonlocal received, rejected
            if rejected:
                return {"type": "http.disconnect"}
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    # Answer 413 now, then tell the app the client went away so it
                    # stops reading. (Raising instead would be turned into a
                    # generic 400 by FastAPI's body parsing.)
                    rejected = True
                    if not response_started:
                        await _reject(send, limit)
                    return {"type": "http.disconnect"}
            return message

        async def guarded_send(message: Message) -> None:
            nonlocal response_started
            if rejected:
                return  # the app's own reply to the cut-off request is discarded
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        await self.app(scope, limited_receive, guarded_send)


async def _reject(send: Send, limit: int) -> None:
    megabytes = max(1, limit // (1024 * 1024))
    body = (
        "<!doctype html><meta charset=utf-8><title>Upload too large</title>"
        f"<p>The request is larger than the {megabytes} MB limit. Go back and choose a smaller file.</p>"
        "<p><a href=\"/datasets/upload\">Upload a different file</a></p>"
    ).encode("utf-8")
    await send({
        "type": "http.response.start",
        "status": 413,
        "headers": [(b"content-type", b"text/html; charset=utf-8"), (b"content-length", str(len(body)).encode())],
    })
    await send({"type": "http.response.body", "body": body})

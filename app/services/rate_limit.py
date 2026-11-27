"""In-memory sliding-window rate limits for login and registration.

State lives in the application process (one instance per app), which suits a
single-process deployment like DataPilot's. Behind several worker processes the
limits would apply per process; a shared store would then be needed.
"""

import math
import threading
import time
from collections import deque
from collections.abc import Callable

# Keys with no recent events are dropped once the table grows past this size,
# so a flood of distinct keys cannot grow memory without bound.
_MAX_TRACKED_KEYS = 10_000


class SlidingWindowLimiter:
    """Counts events per key within the last ``window_seconds``."""

    def __init__(self, limit: int, window_seconds: float, clock: Callable[[], float] = time.monotonic) -> None:
        self.limit = limit
        self.window = window_seconds
        self._clock = clock
        self._events: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def _recent(self, key: str, now: float) -> deque[float]:
        events = self._events.get(key)
        if events is None:
            return deque()
        while events and events[0] <= now - self.window:
            events.popleft()
        if not events:
            del self._events[key]
        return events

    def _prune(self, now: float) -> None:
        if len(self._events) <= _MAX_TRACKED_KEYS:
            return
        for key in list(self._events):
            self._recent(key, now)
        if len(self._events) > _MAX_TRACKED_KEYS:  # still full of active keys: drop the oldest
            oldest = sorted(self._events, key=lambda k: self._events[k][-1])
            for key in oldest[: len(oldest) - _MAX_TRACKED_KEYS]:
                del self._events[key]

    def retry_after(self, key: str) -> int | None:
        """Seconds until ``key`` may act again, or None if it is under the limit."""
        with self._lock:
            now = self._clock()
            events = self._recent(key, now)
            if len(events) < self.limit:
                return None
            return max(1, math.ceil(events[0] + self.window - now))

    def hit(self, key: str) -> None:
        with self._lock:
            now = self._clock()
            self._prune(now)
            self._events.setdefault(key, deque()).append(now)

    def reset(self, key: str) -> None:
        with self._lock:
            self._events.pop(key, None)


class LoginThrottle:
    """Limits failed logins per account (email) and per client address.

    Once a limit is reached, further attempts are refused, even with the correct
    password, until the window passes. A successful login clears the account's
    counter but not the address's, so one valid account cannot be used to keep
    resetting a brute-force run against others.
    """

    def __init__(
        self,
        max_failures_per_account: int,
        max_failures_per_address: int,
        window_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.accounts = SlidingWindowLimiter(max_failures_per_account, window_seconds, clock)
        self.addresses = SlidingWindowLimiter(max_failures_per_address, window_seconds, clock)

    def retry_after(self, address: str, email: str) -> int | None:
        waits = [w for w in (self.accounts.retry_after(email), self.addresses.retry_after(address)) if w]
        return max(waits) if waits else None

    def record_failure(self, address: str, email: str) -> None:
        self.accounts.hit(email)
        self.addresses.hit(address)

    def record_success(self, email: str) -> None:
        self.accounts.reset(email)


def wait_message(seconds: int) -> str:
    minutes = math.ceil(seconds / 60)
    return f"{minutes} minute{'s' if minutes != 1 else ''}"

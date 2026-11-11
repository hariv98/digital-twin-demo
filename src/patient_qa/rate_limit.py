"""A simple per-minute rate limiter for POST /patient/{id}/ask. There is still no
authentication anywhere in this API (see PROGRESS.md's Known Issues) -- without it, this is the
one guard against an unbounded number of real Claude API calls (and their real dollar cost)
being triggered by anyone who can reach this endpoint.

Deliberately simple: one global fixed-window counter, not keyed per caller -- there's no caller
identity to key on without authentication, so this only caps *total* request volume across
everyone, which is good enough for a local, single-user demo and not meant to be a production
rate-limiting strategy.
"""

import os
import threading
import time

PATIENT_QA_RATE_LIMIT_PER_MINUTE = int(os.environ.get("PATIENT_QA_RATE_LIMIT_PER_MINUTE", "10"))


class RateLimiter:
    def __init__(self, limit_per_minute: int):
        self.limit_per_minute = limit_per_minute
        self._lock = threading.Lock()
        self._window_start = time.monotonic()
        self._count = 0

    def allow(self) -> bool:
        """True if this call is within the current one-minute window's limit (and counts
        against it); False if the window is already exhausted. A new minute-long window starts
        the first time `allow()` is called after the previous one elapsed."""
        with self._lock:
            now = time.monotonic()
            if now - self._window_start >= 60:
                self._window_start = now
                self._count = 0
            if self._count >= self.limit_per_minute:
                return False
            self._count += 1
            return True

    def reset(self) -> None:
        """Test-only: clears the current window so a test suite's own earlier calls to
        `allow()` never leak into a later test's expectations."""
        with self._lock:
            self._window_start = time.monotonic()
            self._count = 0


patient_qa_rate_limiter = RateLimiter(PATIENT_QA_RATE_LIMIT_PER_MINUTE)

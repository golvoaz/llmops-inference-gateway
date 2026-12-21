"""Per-client request rate limit and token budget.

State is in memory, so limits apply per replica. With N replicas a client can
get up to N times its quota; acceptable for a first version and documented in
the README. A shared store (Redis) is the next step if quotas must be exact.
"""

import threading
import time
from collections import deque


class TokenBucket:
    """Classic token bucket: `capacity` requests, refilled continuously."""

    def __init__(self, per_minute: int, clock=time.monotonic) -> None:
        self.capacity = float(per_minute)
        self.rate = per_minute / 60.0
        self.tokens = self.capacity
        self.clock = clock
        self.updated = clock()
        self.lock = threading.Lock()

    def acquire(self) -> tuple[bool, float]:
        """Returns (allowed, seconds until the next request would be allowed)."""
        with self.lock:
            now = self.clock()
            self.tokens = min(self.capacity, self.tokens + (now - self.updated) * self.rate)
            self.updated = now
            if self.tokens >= 1:
                self.tokens -= 1
                return True, 0.0
            return False, (1 - self.tokens) / self.rate


class TokenBudget:
    """LLM tokens consumed in a sliding 60 s window.

    Usage is only known after the response, so the check is "budget already
    exhausted?" before a request and accounting afterwards. One large request
    can overshoot the budget once; the next request is then rejected.
    """

    def __init__(self, per_minute: int, clock=time.monotonic) -> None:
        self.limit = per_minute
        self.clock = clock
        self.events: deque[tuple[float, int]] = deque()
        self.lock = threading.Lock()

    def _used(self, now: float) -> int:
        while self.events and now - self.events[0][0] > 60:
            self.events.popleft()
        return sum(tokens for _, tokens in self.events)

    def exhausted(self) -> bool:
        with self.lock:
            return self._used(self.clock()) >= self.limit

    def add(self, tokens: int) -> None:
        with self.lock:
            self.events.append((self.clock(), tokens))

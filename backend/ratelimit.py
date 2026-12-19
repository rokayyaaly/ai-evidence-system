"""Small in-memory sliding-window rate limiter, keyed by client IP.

Best effort: each server instance counts separately and counts vanish on restart, which is
enough to stop one client from hammering the analyser. Nothing is written to disk.
"""

import threading
import time
from collections import deque

from fastapi import Request


def parse(spec: str) -> tuple[int, float] | None:
    try:
        count, _, seconds = spec.partition("/")
        count, seconds = int(count), float(seconds or 60)
    except ValueError:
        return None
    return (count, seconds) if count > 0 and seconds > 0 else None


def client_ip(request: Request) -> str:
    # Behind Vercel's proxy the visitor's address is the first X-Forwarded-For entry.
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    real = request.headers.get("x-real-ip")
    if real:
        return real.strip()
    return request.client.host if request.client else "unknown"


class RateLimiter:
    def __init__(self, spec: str):
        self.rule = parse(spec)
        self._hits: dict[str, deque] = {}
        self._lock = threading.Lock()

    def check(self, key: str, now: float | None = None) -> float | None:
        """Record a request; return None if allowed, else seconds until the next slot."""
        if not self.rule:
            return None
        limit, window = self.rule
        now = time.monotonic() if now is None else now
        with self._lock:
            q = self._hits.setdefault(key, deque())
            while q and q[0] <= now - window:
                q.popleft()
            if len(q) >= limit:
                return max(1.0, q[0] + window - now)
            q.append(now)
            if len(self._hits) > 10_000:          # forget idle clients
                for k in [k for k, v in self._hits.items() if not v or v[-1] <= now - window]:
                    del self._hits[k]
            return None

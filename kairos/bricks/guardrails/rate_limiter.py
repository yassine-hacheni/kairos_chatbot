import time
from collections import defaultdict, deque
from threading import Lock


class RateLimiter:
    """In-memory sliding-window limiter, keyed by an identifier (e.g. client IP)."""

    def __init__(self, messages_per_minute=5, uploads_per_minute=2, requests_per_hour=100, **_):
        self.limits = {
            "message": (messages_per_minute, 60),
            "upload": (uploads_per_minute, 60),
            "request": (requests_per_hour, 3600),
        }
        self._hits = defaultdict(deque)
        self._lock = Lock()

    def check(self, key, kind="request"):
        """Returns (allowed: bool, retry_after_seconds: float)."""
        limit, window = self.limits[kind]
        now = time.time()
        with self._lock:
            dq = self._hits[(key, kind)]
            while dq and dq[0] <= now - window:
                dq.popleft()
            if len(dq) >= limit:
                return False, round(window - (now - dq[0]), 1)
            dq.append(now)
            return True, 0.0

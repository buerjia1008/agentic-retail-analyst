"""Bounded admission control shared by the HTTP service and the demo UI."""
import threading
import time


class BoundedScheduler:
    """Bounded admission control for agent runs.

    At most `max_concurrent` runs execute at once; up to `max_queue` more wait;
    beyond that (or after `timeout_seconds`) callers get rejected so the
    service degrades gracefully (503 + Retry-After) instead of collapsing under
    burst traffic.
    """

    def __init__(self, max_concurrent=4, max_queue=16, timeout_seconds=15.0):
        self.max_concurrent = max(1, int(max_concurrent))
        self.max_queue = max(0, int(max_queue))
        self.timeout_seconds = float(timeout_seconds)
        self._cond = threading.Condition()
        self.active = 0
        self.waiting = 0
        self.total = 0
        self.rejected_overload = 0
        self.rejected_timeout = 0

    def acquire(self):
        with self._cond:
            self.total += 1
            if self.active < self.max_concurrent:
                self.active += 1
                return True, 0.0, "admitted"
            if self.waiting >= self.max_queue:
                self.rejected_overload += 1
                return False, 1.0, "queue_full"
            self.waiting += 1
            deadline = time.monotonic() + self.timeout_seconds
            while self.active >= self.max_concurrent:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self.waiting -= 1
                    self.rejected_timeout += 1
                    return False, 2.0, "queue_timeout"
                self._cond.wait(remaining)
            self.waiting -= 1
            self.active += 1
            return True, 0.0, "admitted"

    def release(self):
        with self._cond:
            self.active = max(0, self.active - 1)
            self._cond.notify()

    def metrics(self):
        with self._cond:
            return {
                "max_concurrent": self.max_concurrent,
                "max_queue": self.max_queue,
                "active": self.active,
                "waiting": self.waiting,
                "total": self.total,
                "rejected_overload": self.rejected_overload,
                "rejected_timeout": self.rejected_timeout,
            }

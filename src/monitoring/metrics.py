"""Tiny in-process request metrics exposed at /api/metrics."""
import threading
import time


class Metrics:
    def __init__(self):
        self._lock = threading.Lock()
        self.started = time.time()
        self.requests = 0
        self.errors = 0
        self.total_latency = 0.0

    def record(self, seconds: float, ok: bool = True):
        with self._lock:
            self.requests += 1
            self.total_latency += seconds
            if not ok:
                self.errors += 1

    def snapshot(self) -> dict:
        with self._lock:
            n = self.requests
            return {
                "uptime_s": round(time.time() - self.started),
                "requests": n,
                "errors": self.errors,
                "avg_latency_ms": round(1000 * self.total_latency / n) if n else 0,
            }


metrics = Metrics()

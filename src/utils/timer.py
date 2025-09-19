# src/utils/timer.py
import time
import collections

class FpsMeter:
    def __init__(self, window: int = 30):
        self.times = collections.deque(maxlen=window)
        self.last = None

    def tick(self):
        now = time.time()
        if self.last is not None:
            self.times.append(now - self.last)
        self.last = now

    def fps(self) -> float:
        if not self.times:
            return 0.0
        avg = sum(self.times) / len(self.times)
        return 1.0 / avg if avg > 0 else 0.0

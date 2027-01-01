"""Small in-memory limits for the public demo. They reset when the service restarts."""
import threading
import time
from collections import Counter
from datetime import datetime, timezone

from . import config


class Limiter:
    def __init__(self):
        self._lock = threading.Lock()
        self._day = self._minute = ""
        self._today: Counter[str] = Counter()         # model-backed questions per visitor
        self._this_minute: Counter[str] = Counter()   # all questions per visitor

    def check(self, visitor: str) -> str | None:
        """Return a message if the question should be refused, else None and count it."""
        now = datetime.now(timezone.utc)
        day, minute = now.date().isoformat(), str(int(time.time() // 60))
        with self._lock:
            if day != self._day:
                self._day = day
                self._today.clear()
            if minute != self._minute:
                self._minute = minute
                self._this_minute.clear()
            if self._today.total() >= config.DAILY_QUESTIONS:
                return "This demo has reached its daily question limit. It resets at midnight UTC."
            if self._today[visitor] >= config.PER_VISITOR_PER_DAY:
                return "You have used today's questions for this demo. The example questions may still work."
            if self._this_minute[visitor] >= config.PER_VISITOR_PER_MINUTE:
                return "That is a lot of questions at once. Please wait a minute and try again."
            self._today[visitor] += 1
            self._this_minute[visitor] += 1
        return None

    def refund(self, visitor: str) -> None:
        """A question refused without calling the model costs nothing, so give the daily count back."""
        with self._lock:
            self._today[visitor] -= 1
            if self._today[visitor] <= 0:
                del self._today[visitor]

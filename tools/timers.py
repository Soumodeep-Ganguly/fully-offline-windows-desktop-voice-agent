"""Timers and reminders.

``TimerService`` is plain Python — no Qt, no threads of its own — so a tool
handler can schedule from the pipeline thread while the UI polls
``pop_due()`` once a second. Firing is the application's job (speak + notify),
which keeps this module unit-testable without audio or a window.

Persistence is optional and duck-typed: pass anything with
``save_timer``/``delete_timer``/``clear_timers``/``load_timers``
(the application passes ``MemoryManager``). Timers are stored with wall-clock
epoch due times so closing the app does not pause them; ``restore()`` brings
them back at startup, and anything already overdue fires on the first poll.
"""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass
from typing import Any

from tools.registry import Tool, ToolContext

MAX_SECONDS = 12 * 3600.0

_DURATION_PART = re.compile(r"(\d+(?:[.,]\d+)?)\s*([a-z]*)")
_UNIT_SECONDS = {
    "": 60.0,            # a bare number in speech ("timer for 5") = minutes
    "s": 1.0, "sec": 1.0, "secs": 1.0, "second": 1.0, "seconds": 1.0,
    "m": 60.0, "min": 60.0, "mins": 60.0, "minute": 60.0, "minutes": 60.0,
    "h": 3600.0, "hr": 3600.0, "hrs": 3600.0, "hour": 3600.0, "hours": 3600.0,
}


def parse_duration(text: str) -> float | None:
    """'5m' / '1h 30m' / '90 seconds' / '5' -> seconds, or None.

    A bare number means minutes ("set a timer for 5"), which is how people
    usually say it; anything unrecognised returns None rather than guessing.
    """
    if text is None:
        return None
    cleaned = str(text).strip().lower().replace(",", ".")
    if not cleaned:
        return None
    parts = _DURATION_PART.findall(cleaned)
    if not parts:
        return None
    total = 0.0
    for value, unit in parts:
        factor = _UNIT_SECONDS.get(unit)
        if factor is None:
            return None
        try:
            total += float(value) * factor
        except ValueError:
            return None
    # Reject junk like "5 minutes of rain" (trailing unrelated words).
    leftover = _DURATION_PART.sub("", cleaned)
    leftover = leftover.replace("and", "").strip(" .-+")
    if leftover:
        return None
    return total


def humanize(seconds: float) -> str:
    """Seconds -> short spoken form ('4 minutes 30 seconds')."""
    seconds = max(0, int(round(seconds)))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    bits: list[str] = []
    if hours:
        bits.append(f"{hours} hour{'s' if hours != 1 else ''}")
    if minutes:
        bits.append(f"{minutes} minute{'s' if minutes != 1 else ''}")
    if secs or not bits:
        bits.append(f"{secs} second{'s' if secs != 1 else ''}")
    return " ".join(bits)


@dataclass(frozen=True)
class Timer:
    id: int
    label: str
    seconds: float
    created_at: float
    due_at: float
    due_epoch: float = 0.0        # wall-clock due time, for persistence

    def remaining(self, now: float) -> float:
        return max(0.0, self.due_at - now)

    def describe(self, now: float) -> str:
        text = f"{humanize(self.remaining(now))} left"
        return f"{self.label}: {text}" if self.label else text


class TimerService:
    """Timers that are safe to touch from several threads.

    ``store`` is optional; when given it keeps timers across restarts.
    Clock and wall_clock are injectable so tests never sleep.
    """

    def __init__(self, clock=time.monotonic, wall_clock=time.time,
                 store: Any = None) -> None:
        self._clock = clock
        self._wall_clock = wall_clock
        self._store = store
        self._lock = threading.Lock()
        self._timers: dict[int, Timer] = {}
        self._next_id = 1

    def set_timer(self, seconds: float, label: str = "") -> Timer:
        seconds = max(1.0, min(MAX_SECONDS, float(seconds)))
        now = self._clock()
        wall = self._wall_clock()
        with self._lock:
            timer = Timer(
                id=self._next_id,
                label=str(label or "").strip(),
                seconds=seconds,
                created_at=now,
                due_at=now + seconds,
                due_epoch=wall + seconds,
            )
            self._next_id += 1
            self._timers[timer.id] = timer
        self._store_save(timer)
        return timer

    def cancel(self, timer_id: int | None = None) -> int:
        """Cancel one timer, or every timer when ``timer_id`` is None."""
        with self._lock:
            if timer_id is None:
                count = len(self._timers)
                self._timers.clear()
            else:
                count = 1 if self._timers.pop(int(timer_id), None) is not None else 0
        if count:
            if timer_id is None:
                self._store_clear()
            else:
                self._store_delete(int(timer_id))
        return count

    def list_timers(self) -> list[Timer]:
        with self._lock:
            return sorted(self._timers.values(), key=lambda t: t.due_at)

    def pop_due(self) -> list[Timer]:
        now = self._clock()
        with self._lock:
            due = [t for t in self._timers.values() if t.due_at <= now]
            for timer in due:
                self._timers.pop(timer.id, None)
        for timer in due:
            self._store_delete(timer.id)
        return sorted(due, key=lambda t: t.due_at)

    def restore(self) -> int:
        """Reload pending timers from the store (call once at startup).

        Remaining time is computed against the wall clock, so a timer set
        before the app closed keeps running; overdue ones are scheduled to
        fire immediately on the next poll. Returns how many were restored.
        """
        if self._store is None:
            return 0
        try:
            rows = self._store.load_timers()
        except Exception:  # noqa: BLE001 - a damaged store must not block startup
            return 0
        now = self._clock()
        wall = self._wall_clock()
        restored = 0
        with self._lock:
            for row in rows:
                try:
                    row = dict(row)
                    timer_id = int(row["id"])
                    seconds = float(row["seconds"])
                    due_epoch = float(row["due_at"])
                except (KeyError, TypeError, ValueError):
                    continue
                remaining = max(0.0, due_epoch - wall)
                self._timers[timer_id] = Timer(
                    id=timer_id,
                    label=str(row.get("label") or ""),
                    seconds=seconds,
                    created_at=now,
                    due_at=now + remaining,
                    due_epoch=due_epoch,
                )
                self._next_id = max(self._next_id, timer_id + 1)
                restored += 1
        return restored

    def __len__(self) -> int:
        with self._lock:
            return len(self._timers)

    # ------------------------------------------------------------ persistence

    def _store_save(self, timer: Timer) -> None:
        if self._store is None:
            return
        try:
            self._store.save_timer(timer.id, timer.label, timer.seconds,
                                   timer.due_epoch - timer.seconds, timer.due_epoch)
        except Exception:  # noqa: BLE001 - timers must work without a DB
            pass

    def _store_delete(self, timer_id: int) -> None:
        if self._store is None:
            return
        try:
            self._store.delete_timer(timer_id)
        except Exception:  # noqa: BLE001
            pass

    def _store_clear(self) -> None:
        if self._store is None:
            return
        try:
            self._store.clear_timers()
        except Exception:  # noqa: BLE001
            pass


# ------------------------------------------------------------------- tools


def _set_timer(seconds: float | None = None, duration: str | None = None,
               label: str = "", _ctx: ToolContext = None) -> dict:
    total = None
    if seconds is not None:
        try:
            total = float(seconds)
        except (TypeError, ValueError):
            total = None
    if total is None and duration:
        total = parse_duration(duration)
    if total is None or total <= 0:
        return {
            "success": False,
            "output": "Tell me how long the timer should be, like '5 minutes'.",
        }
    ctx = _ctx
    service: TimerService | None = getattr(ctx, "timers", None)
    if service is None:
        return {"success": False, "output": "Timers are unavailable right now."}
    timer = service.set_timer(total, label)
    when = humanize(timer.seconds)
    spoken = f"Timer set for {when}." if not timer.label else f"Reminder set: {timer.label} in {when}."
    return {
        "success": True,
        "output": spoken,
        "data": {"timer_id": timer.id, "seconds": timer.seconds, "label": timer.label},
    }


def _list_timers(_ctx: ToolContext = None) -> dict:
    service: TimerService | None = getattr(_ctx, "timers", None)
    if service is None:
        return {"success": False, "output": "Timers are unavailable right now."}
    timers = service.list_timers()
    if not timers:
        return {"success": True, "output": "No timers running.", "data": {"timers": []}}
    now = time.monotonic()
    described = [t.describe(now) for t in timers]
    return {
        "success": True,
        "output": f"{len(timers)} timer(s): " + "; ".join(described),
        "data": {"timers": [{"id": t.id, "label": t.label,
                             "remaining_s": round(t.remaining(now))} for t in timers]},
    }


def _cancel_timer(timer_id: int | None = None, _ctx: ToolContext = None) -> dict:
    service: TimerService | None = getattr(_ctx, "timers", None)
    if service is None:
        return {"success": False, "output": "Timers are unavailable right now."}
    cancelled = service.cancel(timer_id)
    if not cancelled:
        return {"success": False, "output": "No timer matched that."}
    return {"success": True, "output": "Timer cancelled." if cancelled == 1
            else f"Cancelled {cancelled} timers.", "data": {"cancelled": cancelled}}


def build_tools() -> list:
    return [
        Tool(
            name="set_timer",
            description=(
                "Set a timer or reminder that speaks up when it finishes. "
                "Give either seconds or a spoken duration string."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "seconds": {"type": "number", "description": "Duration in seconds"},
                    "duration": {"type": "string",
                                 "description": "Spoken duration, e.g. '5 minutes' or '1h 30m'"},
                    "label": {"type": "string",
                              "description": "What the timer is for, e.g. 'stretch'"},
                },
            },
            handler=_set_timer,
        ),
        Tool(
            name="list_timers",
            description="List the timers and reminders that are still running.",
            parameters={"type": "object", "properties": {}},
            handler=_list_timers,
        ),
        Tool(
            name="cancel_timer",
            description="Cancel one timer by id, or all timers when no id is given.",
            parameters={
                "type": "object",
                "properties": {
                    "timer_id": {"type": "integer", "description": "Timer to cancel"}
                },
            },
            handler=_cancel_timer,
        ),
    ]

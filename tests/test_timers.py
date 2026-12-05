"""Tests for the timer/reminder service and its tools (no Qt, no audio)."""

from memory.database import Database
from memory.manager import MemoryManager
from tools.registry import ToolContext, ToolRegistry
from tools.timers import (
    TimerService,
    build_tools as timer_tools,
    humanize,
    parse_duration,
)


class FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def make_registry() -> tuple[ToolRegistry, TimerService]:
    context = ToolContext()
    context.timers = TimerService()
    registry = ToolRegistry(context)
    for tool in timer_tools():
        registry.register(tool)
    return registry, context.timers


# ----------------------------------------------------------- duration parsing


def test_parse_duration_units():
    assert parse_duration("5m") == 300
    assert parse_duration("90 seconds") == 90
    assert parse_duration("2 hours") == 7200
    assert parse_duration("1h 30m") == 5400
    assert parse_duration("45s") == 45


def test_parse_duration_bare_number_means_minutes():
    assert parse_duration("5") == 300


def test_parse_duration_rejects_junk():
    assert parse_duration("") is None
    assert parse_duration("soon") is None
    assert parse_duration("5 minutes of rain") is None
    assert parse_duration("5 lightyears") is None


def test_humanize():
    assert humanize(30) == "30 seconds"
    assert humanize(60) == "1 minute"
    assert humanize(90) == "1 minute 30 seconds"
    assert humanize(3660) == "1 hour 1 minute"


# ------------------------------------------------------------------- service


def test_timer_fires_once_when_due():
    clock = FakeClock()
    service = TimerService(clock=clock)
    timer = service.set_timer(30, "stretch")
    assert timer.label == "stretch"
    assert service.pop_due() == []
    clock.advance(30)
    due = service.pop_due()
    assert [t.id for t in due] == [timer.id]
    assert service.pop_due() == []          # fires exactly once
    assert len(service) == 0


def test_cancel_one_and_all():
    clock = FakeClock()
    service = TimerService(clock=clock)
    first = service.set_timer(10)
    service.set_timer(20)
    assert service.cancel(first.id) == 1
    assert service.cancel(first.id) == 0
    assert service.cancel() == 1
    assert service.list_timers() == []


def test_timer_describe_includes_label_and_remaining():
    clock = FakeClock()
    service = TimerService(clock=clock)
    service.set_timer(120, "tea")
    clock.advance(60)
    text = service.list_timers()[0].describe(clock())
    assert "tea" in text and "1 minute" in text


def test_duration_is_clamped():
    service = TimerService(clock=FakeClock())
    assert service.set_timer(0).seconds == 1
    assert service.set_timer(10 ** 9).seconds == 12 * 3600


# --------------------------------------------------------------------- tools


def test_set_timer_tool_with_duration_string():
    registry, timers = make_registry()
    result = registry.execute("set_timer", {"duration": "5 minutes", "label": "tea"})
    assert result.success is True
    assert result.data["seconds"] == 300
    assert "5 minutes" in result.output
    assert len(timers) == 1


def test_set_timer_tool_accepts_seconds():
    registry, timers = make_registry()
    result = registry.execute("set_timer", {"seconds": 45})
    assert result.success is True
    assert result.data["seconds"] == 45


def test_set_timer_tool_needs_a_duration():
    registry, timers = make_registry()
    result = registry.execute("set_timer", {"label": "tea"})
    assert result.success is False
    assert "how long" in result.output.lower()
    assert len(timers) == 0


def test_list_and_cancel_tools():
    registry, timers = make_registry()
    registry.execute("set_timer", {"seconds": 30})
    listed = registry.execute("list_timers", {})
    assert listed.success is True
    assert "1 timer" in listed.output.lower()

    cancelled = registry.execute("cancel_timer", {})
    assert cancelled.success is True
    assert len(timers) == 0

    empty = registry.execute("list_timers", {})
    assert "no timers" in empty.output.lower()


def test_cancel_unknown_timer_reports_failure():
    registry, _ = make_registry()
    result = registry.execute("cancel_timer", {"timer_id": 99})
    assert result.success is False


# --------------------------------------------------------------- persistence


def make_persistent(tmp_path, mono=None, wall=None):
    db = Database(tmp_path / "timers.db")
    memory = MemoryManager(db)
    service = TimerService(clock=mono or FakeClock(1000.0),
                           wall_clock=wall or FakeClock(1_700_000_000.0),
                           store=memory)
    return service, memory


def test_timers_survive_a_restart(tmp_path):
    service, memory = make_persistent(tmp_path)
    first = service.set_timer(300, "tea")

    # "Restart": a brand-new service on the same database.
    reopened, _ = make_persistent(tmp_path)
    assert reopened.restore() == 1
    timers = reopened.list_timers()
    assert [t.id for t in timers] == [first.id]
    assert timers[0].label == "tea"
    assert timers[0].seconds == 300
    assert abs((timers[0].due_at - timers[0].created_at) - 300) < 1.0


def test_restored_timer_keeps_counting_while_closed(tmp_path):
    mono, wall = FakeClock(1000.0), FakeClock(1_700_000_000.0)
    service, _ = make_persistent(tmp_path, mono, wall)
    service.set_timer(600, "bake")

    # 5 of the 10 minutes pass with the app shut down.
    wall.advance(300)
    reopened, _ = make_persistent(tmp_path, FakeClock(50.0), wall)
    assert reopened.restore() == 1
    timer = reopened.list_timers()[0]
    assert abs((timer.due_at - timer.created_at) - 300) < 1.0


def test_overdue_reminder_fires_on_first_poll(tmp_path):
    mono, wall = FakeClock(1000.0), FakeClock(1_700_000_000.0)
    service, _ = make_persistent(tmp_path, mono, wall)
    service.set_timer(30, "stretch")

    wall.advance(120)          # closed for longer than the timer ran
    later, _ = make_persistent(tmp_path, FakeClock(200.0), wall)
    assert later.restore() == 1
    assert [t.label for t in later.pop_due()] == ["stretch"]


def test_cancel_removes_the_persisted_row(tmp_path):
    service, _ = make_persistent(tmp_path)
    timer = service.set_timer(120, "call back")
    assert service.cancel(timer.id) == 1

    reopened, _ = make_persistent(tmp_path)
    assert reopened.restore() == 0


def test_firing_removes_the_persisted_row(tmp_path):
    mono, wall = FakeClock(10.0), FakeClock(1_700_000_000.0)
    service, _ = make_persistent(tmp_path, mono, wall)
    service.set_timer(5)
    mono.advance(5)
    assert len(service.pop_due()) == 1

    reopened, _ = make_persistent(tmp_path, FakeClock(0.0), wall)
    assert reopened.restore() == 0


def test_ids_never_collide_after_restore(tmp_path):
    mono, wall = FakeClock(10.0), FakeClock(1_700_000_000.0)
    service, _ = make_persistent(tmp_path, mono, wall)
    first = service.set_timer(60)

    reopened, _ = make_persistent(tmp_path, FakeClock(20.0), wall)
    reopened.restore()
    second = reopened.set_timer(60)
    assert second.id != first.id
    assert len(reopened) == 2


def test_broken_store_never_breaks_timers(tmp_path):
    class BrokenStore:
        def save_timer(self, *a, **k):
            raise RuntimeError("db locked")

        def delete_timer(self, *a, **k):
            raise RuntimeError("db locked")

        def clear_timers(self):
            raise RuntimeError("db locked")

        def load_timers(self):
            raise RuntimeError("db locked")

    service = TimerService(clock=FakeClock(), wall_clock=FakeClock(),
                           store=BrokenStore())
    timer = service.set_timer(5, "still works")
    assert service.restore() == 0
    assert service.cancel(timer.id) == 1


def test_tools_without_service_fail_gracefully():
    registry = ToolRegistry(ToolContext())      # no .timers
    for tool in timer_tools():
        registry.register(tool)
    result = registry.execute("set_timer", {"seconds": 10})
    assert result.success is False
    assert "unavailable" in result.output.lower()

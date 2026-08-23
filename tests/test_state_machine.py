import pytest

from app.events import EventBus
from app.state_machine import (
    ERROR, EXECUTING_TOOL, IDLE, LISTENING, SPEAKING, THINKING,
    TRANSCRIBING, InvalidTransition, StateMachine,
)


@pytest.fixture
def machine():
    bus = EventBus()
    sm = StateMachine(bus)
    events = []
    bus.subscribe("state", lambda _topic, state: events.append(state))
    sm.events = events
    return sm


def test_initial_state_is_idle(machine):
    assert machine.state == IDLE


def test_valid_pipeline(machine):
    machine.transition(LISTENING)
    machine.transition(TRANSCRIBING)
    machine.transition(THINKING)
    machine.transition(EXECUTING_TOOL)
    machine.transition(THINKING)
    machine.transition(SPEAKING)
    machine.transition(IDLE)
    assert machine.state == IDLE


def test_invalid_transition_raises(machine):
    with pytest.raises(InvalidTransition):
        machine.transition(SPEAKING)  # IDLE -> SPEAKING is not allowed
    assert machine.state == IDLE


def test_any_state_can_go_to_error(machine):
    machine.transition(LISTENING)
    machine.transition(ERROR)
    assert machine.state == ERROR
    machine.transition(IDLE)  # ERROR -> IDLE recovery
    assert machine.state == IDLE


def test_speaking_can_be_interrupted_to_listening(machine):
    machine.transition(THINKING)
    machine.transition(SPEAKING)
    machine.transition(LISTENING)  # interruption
    assert machine.state == LISTENING


def test_state_events_published(machine):
    machine.transition(LISTENING)
    assert machine.events[-1] == LISTENING


def test_can_check_membership(machine):
    machine.transition(LISTENING)
    assert machine.is_in(LISTENING)
    assert not machine.is_in(TRANSCRIBING)


def test_reset_returns_to_idle(machine):
    machine.transition(THINKING)
    machine.reset()
    assert machine.state == IDLE


def test_set_state_is_idempotent_for_repeated_speaking():
    """Regression: the pipeline re-requests SPEAKING for every streamed
    sentence. The redundant transition must be a no-op -- the old fallback
    (reset + retry) published IDLE mid-speech and could not get back to
    SPEAKING (IDLE->SPEAKING is not a legal move), leaving the UI idle
    while audio kept playing."""
    from app.application import VoiceAgentApplication

    class _Harness:
        def __init__(self):
            self.state = StateMachine(EventBus())

    h = _Harness()
    events = []
    h.state.add_listener(lambda _o, n: events.append(n))

    VoiceAgentApplication._set_state(h, THINKING)
    VoiceAgentApplication._set_state(h, SPEAKING)   # first sentence
    VoiceAgentApplication._set_state(h, SPEAKING)   # second sentence
    VoiceAgentApplication._set_state(h, SPEAKING)   # third sentence

    assert h.state.state == SPEAKING
    assert events == [THINKING, SPEAKING]  # no spurious IDLE flash

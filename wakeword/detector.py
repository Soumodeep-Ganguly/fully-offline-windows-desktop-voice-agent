"""Wake-word gating logic — phrase matching and trigger cooldowns.

Pure Python (no Qt, no audio, no models) so every rule here is unit-tested:
what counts as the phrase, how a noisy score becomes a trigger, and how
often a trigger may fire.
"""

from __future__ import annotations

import re
import time
from collections import deque
from typing import Iterable

DEFAULT_PHRASE = "hey luna"

# Only the greeting is fixed; the rest of the phrase is the assistant's name.
GREETING = "Hey"

_WORD = re.compile(r"[a-z0-9']+")


def normalize_text(text: str) -> str:
    """Lower-case and keep only words, so punctuation/casing never matter."""
    return " ".join(_WORD.findall((text or "").lower()))


def phrase_for_name(name: str | None) -> str:
    """The wake phrase for an assistant called ``name``: "Hey <name>".

    The name is the single source of truth (setup wizard, Settings -> General,
    or a conversational rename), so the phrase can never go stale: renaming
    the assistant renames the wake phrase with it.
    """
    cleaned = " ".join(str(name or "").split())
    return f"{GREETING} {cleaned}" if cleaned else DEFAULT_PHRASE


def parse_phrases(value: str | Iterable[str] | None) -> list[str]:
    """Accept "hey luna", "hey luna, hey computer" or a list; never empty."""
    if value is None:
        parts: list[str] = []
    elif isinstance(value, str):
        parts = value.split(",")
    else:
        parts = [str(part) for part in value]
    phrases = [normalize_text(part) for part in parts]
    phrases = [phrase for phrase in phrases if phrase]
    return phrases or [DEFAULT_PHRASE]


def matches_transcript(text: str, phrases: str | Iterable[str]) -> bool:
    """True when the transcript contains the wake phrase as whole words.

    Whole-word matching matters: "hey luna" must not fire on "they lunar".
    """
    haystack = f" {normalize_text(text)} "
    if haystack.strip() == "":
        return False
    for phrase in parse_phrases(phrases):
        if f" {phrase} " in haystack:
            return True
    return False


class WakeGate:
    """Cooldown: one trigger, then silence for ``cooldown_s`` seconds."""

    def __init__(self, cooldown_s: float = 3.0, clock=time.monotonic) -> None:
        self.cooldown_s = max(0.0, float(cooldown_s))
        self._clock = clock
        self._last_fired: float | None = None

    def try_fire(self) -> bool:
        now = self._clock()
        if self._last_fired is not None and now - self._last_fired < self.cooldown_s:
            return False
        self._last_fired = now
        return True

    def reset(self) -> None:
        self._last_fired = None


class ScoreGate:
    """Turn a per-frame wake-word score into a debounced trigger.

    Uses the mean of the last ``confirm_frames`` scores so a single noisy
    frame cannot wake the assistant, then applies the cooldown.
    """

    def __init__(self, threshold: float = 0.55, confirm_frames: int = 3,
                 cooldown_s: float = 2.0, clock=time.monotonic) -> None:
        self.threshold = max(0.0, min(1.0, float(threshold)))
        self.confirm_frames = max(1, int(confirm_frames))
        self._scores: deque[float] = deque(maxlen=self.confirm_frames)
        self._gate = WakeGate(cooldown_s, clock)

    def feed(self, score: float) -> bool:
        try:
            value = float(score)
        except (TypeError, ValueError):
            return False
        self._scores.append(max(0.0, min(1.0, value)))
        if len(self._scores) < self.confirm_frames:
            return False
        if sum(self._scores) / len(self._scores) < self.threshold:
            return False
        return self._gate.try_fire()

    def reset(self) -> None:
        self._scores.clear()
        self._gate.reset()

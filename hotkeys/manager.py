"""Global hotkey manager (pynput).

Modes:
* MODE 1 — push-to-talk:  CTRL + WINDOWS  (press = listen, release = stop)
* MODE 2 — auto-stop:     CTRL + WINDOWS + SPACE (VAD ends the utterance)

The Win key is suppressed only while it is part of an active combo so the
Start menu does not pop open during voice use. Plain Win-key use is untouched.
"""

from __future__ import annotations

import threading
from typing import Callable

MOD_PUSH_TO_TALK = ("ctrl", "win")
MOD_AUTO_STOP = ("ctrl", "win", "space")


def _normalize(key) -> str | None:
    try:
        if hasattr(key, "name"):
            name = key.name.lower()
            if name in ("ctrl_l", "ctrl_r"):
                return "ctrl"
            if name in ("cmd", "cmd_l", "cmd_r", "win", "win_l", "win_r"):
                return "win"
            if name == "space":
                return "space"
            if name in ("alt", "shift"):
                return name
            return None
        return None
    except Exception:
        return None


class HotkeyManager:
    def __init__(self, push_to_talk: tuple = MOD_PUSH_TO_TALK,
                 auto_stop: tuple = MOD_AUTO_STOP,
                 listener_factory=None) -> None:
        self.push_to_talk = set(push_to_talk)
        self.auto_stop = set(auto_stop)
        self._listener_factory = listener_factory  # resolved lazily in start()
        self._pressed: set[str] = set()
        self._lock = threading.Lock()
        self._listener = None

        self.on_ptt_press: Callable[[], None] | None = None
        self.on_ptt_release: Callable[[], None] | None = None
        self.on_auto_stop: Callable[[], None] | None = None

    # -------------------------------------------------------------- startup

    def start(self) -> bool:
        try:
            factory = self._listener_factory
            if factory is None:
                from pynput import keyboard  # lazy — pynput may be absent

                factory = keyboard.Listener
            self._listener = factory(
                on_press=self._on_press,
                on_release=self._on_release,
            )
            self._listener.start()
            return True
        except Exception:
            return False

    def stop(self) -> None:
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception:
                pass
            self._listener = None

    @property
    def running(self) -> bool:
        return bool(self._listener and self._listener.running)

    # ------------------------------------------------------------ callbacks

    def _combo_active(self) -> bool:
        return self.push_to_talk.issubset(self._pressed) and "space" not in self._pressed

    def _combo_active_with_space(self) -> bool:
        return self.auto_stop.issubset(self._pressed)

    def _on_press(self, key) -> bool | None:
        name = _normalize(key)
        with self._lock:
            if name:
                was_active = self._combo_active()
                self._pressed.add(name)
                now_active = self._combo_active()

                if now_active and not was_active:
                    # Push-to-talk engaged — swallow the Win key so the
                    # Start menu doesn't open.
                    if self.on_ptt_press:
                        self.on_ptt_press()
                    return False if name == "win" else None

                if name == "space" and self._combo_active_with_space():
                    if self.on_auto_stop:
                        self.on_auto_stop()
                    return False  # swallow space too
        return None

    def _on_release(self, key) -> None:
        name = _normalize(key)
        with self._lock:
            if not name:
                return
            was_active = self._combo_active()
            self._pressed.discard(name)
            if was_active and not self._combo_active():
                if self.on_ptt_release:
                    self.on_ptt_release()

    def reset_keys(self) -> None:
        """Clear pressed state (used on errors so a stuck modifier doesn't
        leave the app listening forever)."""
        with self._lock:
            self._pressed.clear()

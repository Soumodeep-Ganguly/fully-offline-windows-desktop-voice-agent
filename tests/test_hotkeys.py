from hotkeys.manager import HotkeyManager


class Key:
    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return f"Key.{self.name}"


class FakeListener:
    def __init__(self, on_press, on_release):
        self.on_press = on_press
        self.on_release = on_release
        self.running = True

    def start(self):
        pass

    def stop(self):
        self.running = False


def make_manager():
    manager = HotkeyManager(listener_factory=lambda on_press, on_release: FakeListener(on_press, on_release))
    events = []
    manager.on_ptt_press = lambda: events.append("press")
    manager.on_ptt_release = lambda: events.append("release")
    manager.on_auto_stop = lambda: events.append("auto")
    manager.events = events
    manager.start()
    return manager


def test_push_to_talk_press_and_release():
    manager = make_manager()
    assert manager._on_press(Key("ctrl_l")) is None
    assert manager._on_press(Key("cmd")) is False  # win swallowed
    assert manager.events == ["press"]
    manager._on_release(Key("ctrl_l"))
    assert manager.events == ["press", "release"]


def test_auto_stop_with_space():
    manager = make_manager()
    manager._on_press(Key("ctrl_r"))
    manager._on_press(Key("cmd"))
    assert manager.events == ["press"]
    manager._on_press(Key("space"))
    assert manager.events == ["press", "auto"]


def test_plain_win_key_not_swallowed():
    manager = make_manager()
    # Win pressed alone must propagate (return None), never start listening.
    assert manager._on_press(Key("cmd")) is None
    assert manager.events == []


def test_reset_keys_clears_state():
    manager = make_manager()
    manager._on_press(Key("ctrl_l"))
    manager._on_press(Key("cmd"))
    assert manager.events == ["press"]
    manager.reset_keys()
    manager._on_release(Key("ctrl_l"))
    assert manager.events == ["press"]  # no spurious release event


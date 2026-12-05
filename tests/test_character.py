"""Tests for the character animator and mouth-level smoothing (no Qt)."""

from ui.character_widget import CharacterAnimator, smooth_level


def make_animator(state="IDLE"):
    a = CharacterAnimator()
    a.set_state(state)
    return a


def test_smooth_level_rises_fast_falls_slow():
    # attack: approaches target quickly
    v = 0.0
    for _ in range(20):
        v = smooth_level(v, 1.0)
    assert v > 0.99
    # release: decays slowly
    v = 1.0
    for _ in range(5):
        v = smooth_level(v, 0.0)
    assert 0.3 < v < 0.9


def test_mouth_only_moves_while_speaking():
    a = make_animator("IDLE")
    a.set_mouth_level(1.0)
    a.tick()
    assert a.mouth_open() == 0.0
    a.set_state("SPEAKING")
    a.set_mouth_level(1.0)
    a.tick()
    assert a.mouth_open() > 0.0


def test_mouth_clamped_to_unit_range():
    a = make_animator("SPEAKING")
    a.set_mouth_level(100.0)   # absurd RMS must clamp
    for _ in range(60):
        a.tick()
        assert 0.0 <= a.mouth_open() <= 1.0


def test_mouth_decays_when_events_stop():
    a = make_animator("SPEAKING")
    a.set_mouth_level(1.0)
    for _ in range(10):
        a.tick()
    opened = a.mouth_open()
    for _ in range(200):       # no further events; target decays to ~0
        a.tick()
    assert a.mouth_open() < opened * 0.05


def test_set_same_state_keeps_mouth_target():
    a = make_animator("SPEAKING")
    a.set_mouth_level(1.0)
    a.set_state("SPEAKING")    # no-op transition
    a.tick()
    assert a.mouth_open() > 0.0


def test_eye_open_blinks_between_zero_and_one():
    a = make_animator("IDLE")
    values = [a.eye_open()]
    for _ in range(600):
        a.tick(0.033)
        values.append(a.eye_open())
        assert 0.0 < a.eye_open() <= 1.0
    # a blink must have occurred within ~20 s of ticks
    assert min(values) < 0.4


def test_look_offsets_per_state():
    idle = make_animator("IDLE").look()
    thinking = make_animator("THINKING").look()
    assert idle != thinking
    for x, y in (idle, thinking):
        assert -1.0 <= x <= 1.0 and -1.0 <= y <= 1.0


def test_animation_clock_advances():
    a = CharacterAnimator()
    before = a.t
    a.tick(0.033)
    assert a.t > before


def test_emotion_fades_back_to_neutral():
    a = make_animator("SPEAKING")
    assert a.set_emotion("happy", seconds=1.0) is True
    assert a.set_emotion("bogus") is False          # unknown emotion ignored
    for _ in range(20):
        a.tick()
    assert a.emotion == "happy"
    assert a.emotion_weight() > 0.5
    for _ in range(300):                            # ~10 s: long past its life
        a.tick()
    assert a.emotion == "neutral"
    assert a.emotion_weight() == 0.0


def test_emotion_drives_mouth_curve_and_blush():
    sad = make_animator("IDLE")
    happy = make_animator("IDLE")
    sad.set_emotion("sad")
    happy.set_emotion("happy")
    for _ in range(60):
        sad.tick()
        happy.tick()
    assert sad.mouth_curve() < 0 < happy.mouth_curve()
    assert happy.blush() > sad.blush()
    assert happy.happy_eyes() is True
    assert sad.happy_eyes() is False


def test_brows_react_to_emotion():
    neutral = make_animator("IDLE").brow_raise()
    surprised = make_animator("IDLE")
    surprised.set_emotion("surprised")
    neutral_anim = make_animator("IDLE")
    for _ in range(60):
        surprised.tick()
        neutral_anim.tick()
    assert surprised.brow_raise() > neutral and surprised.brow_raise() > neutral_anim.brow_raise()


def test_gaze_aims_eyes_and_stays_in_range():
    a = make_animator("IDLE")
    a.set_gaze(9.0, -9.0)          # clamped to the edges
    for _ in range(200):
        a.tick()
    x, y = a.look()
    assert -1.0 <= x <= 1.0 and -1.0 <= y <= 1.0
    assert x > 0 and y < 0          # looks right and up toward the cursor


def test_gaze_returns_to_the_state_pose_when_cursor_is_centred():
    a = make_animator("THINKING")
    a.set_gaze(0.0, 0.0)
    for _ in range(60):
        a.tick()
    assert a.look() == make_animator("THINKING").look()


def test_head_tilt_and_bob_stay_subtle():
    for state in ("IDLE", "LISTENING", "THINKING", "SPEAKING", "ERROR"):
        a = make_animator(state)
        if state == "SPEAKING":
            a.set_mouth_level(1.0)
        for _ in range(200):
            a.tick()
            assert abs(a.head_tilt()) <= 15.0
            assert abs(a.head_bob()) <= 4.0


def test_mouth_shape_varies_only_when_speaking():
    idle = make_animator("IDLE")
    assert idle.mouth_shape() == 0.5
    shapes = set()
    a = make_animator("SPEAKING")
    for _ in range(40):
        a.tick()
        shapes.add(round(a.mouth_shape(), 3))
    assert len(shapes) > 5          # vowel variety, not a fixed shape


def test_emotion_for_text():
    from ui.character_widget import emotion_for_text

    assert emotion_for_text("Great, it's done!") == "happy"
    assert emotion_for_text("Sorry, I couldn't find that file.") == "sad"
    assert emotion_for_text("Wow, that's unexpected.") == "surprised"
    assert emotion_for_text("The window is open.") == "neutral"
    assert emotion_for_text("") == "neutral"


def test_hands_ease_toward_state_pose():
    a = CharacterAnimator()
    start = a.hands
    a.set_state("LISTENING")
    for _ in range(80):          # ~2.6 s of ticks
        a.tick()
    target_l, target_r = __import__("ui.character_widget",
                                    fromlist=["HAND_POSES"]).HAND_POSES["LISTENING"]
    # close to target after easing
    assert abs(a.hands[1][0] - target_r[0]) < 0.02
    assert abs(a.hands[1][1] - target_r[1]) < 0.02
    assert a.hands != start

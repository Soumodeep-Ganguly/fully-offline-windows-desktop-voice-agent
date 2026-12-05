"""Tests for the LAN WebSocket bridge (no network access beyond localhost)."""

import base64
import json
import os
import socket
import time

import pytest

from net.ws_server import LANBridge, accept_key, encode_frame


# --------------------------------------------------------------- raw client


def _read_exact(sock, size: int) -> bytes:
    chunks = b""
    while len(chunks) < size:
        chunk = sock.recv(size - len(chunks))
        if not chunk:
            raise EOFError("connection closed")
        chunks += chunk
    return chunks


def ws_connect(port: int, token: str = "", path: str = "/"):
    sock = socket.create_connection(("127.0.0.1", port), timeout=5.0)
    key = base64.b64encode(os.urandom(16)).decode()
    request = (
        f"GET {path}?token={token} HTTP/1.1\r\n"
        "Host: 127.0.0.1\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Key: {key}\r\n"
        "Sec-WebSocket-Version: 13\r\n\r\n"
    )
    sock.sendall(request.encode())
    response = b""
    while b"\r\n\r\n" not in response:
        chunk = sock.recv(1)
        if not chunk:
            raise EOFError("closed during handshake")
        response += chunk
    return sock, response.decode("latin-1"), key


def recv_frame(sock):
    first, second = _read_exact(sock, 2)
    opcode = first & 0x0F
    size = second & 0x7F
    if size == 126:
        size = int.from_bytes(_read_exact(sock, 2), "big")
    elif size == 127:
        size = int.from_bytes(_read_exact(sock, 8), "big")
    data = _read_exact(sock, size) if size else b""
    return opcode, data


def recv_json(sock, timeout: float = 5.0) -> dict:
    deadline = time.time() + timeout
    sock.settimeout(max(0.05, deadline - time.time()))
    opcode, data = recv_frame(sock)
    assert opcode == 0x1, f"unexpected opcode {opcode}"
    return json.loads(data.decode("utf-8"))


def send_json(sock, payload: dict) -> None:
    send_frame(sock, json.dumps(payload).encode("utf-8"), opcode=0x1)


def send_frame(sock, data: bytes, opcode: int = 0x2) -> None:
    mask = os.urandom(4)
    header = bytearray([0x80 | opcode])
    if len(data) < 126:
        header.append(0x80 | len(data))
    elif len(data) < 65536:
        header.append(0x80 | 126)
        header += len(data).to_bytes(2, "big")
    else:
        header.append(0x80 | 127)
        header += len(data).to_bytes(8, "big")
    masked = bytes(byte ^ mask[index % 4] for index, byte in enumerate(data))
    sock.sendall(bytes(header) + mask + masked)


def wait_for(messages: list, predicate, timeout: float = 2.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if any(predicate(m) for m in messages):
            return
        time.sleep(0.02)
    raise AssertionError(f"condition not met, got {messages!r}")


# ------------------------------------------------------------------ fixtures


@pytest.fixture
def bridge():
    chats: list[str] = []
    instance = LANBridge(host="127.0.0.1", port=0, token="secret",
                         on_chat=chats.append, agent_name="Luna")
    assert instance.start(), instance.error
    instance.chats = chats
    yield instance
    instance.stop()


@pytest.fixture
def open_bridge():
    """Bridge with no token and no chat handler."""
    instance = LANBridge(host="127.0.0.1", port=0)
    assert instance.start(), instance.error
    yield instance
    instance.stop()


@pytest.fixture
def voice_bridge():
    """Bridge that collects phone utterances instead of transcribing them."""
    received: list[tuple[bytes, int, int]] = []
    instance = LANBridge(host="127.0.0.1", port=0, token="secret",
                         on_chat=lambda text: None,
                         on_audio=lambda pcm, rate, channels:
                             received.append((pcm, rate, channels)))
    assert instance.start(), instance.error
    instance.audio = received
    yield instance
    instance.stop()


# --------------------------------------------------------------------- tests


def test_accept_key_matches_rfc6455_example():
    assert accept_key("dGhlIHNhbXBsZSBub25jZQ==") == "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="


def test_encode_frame_lengths():
    small = encode_frame(b"hi")
    assert small[0] == 0x81 and small[1] == 2 and small[2:] == b"hi"

    medium = encode_frame(b"x" * 300)
    assert medium[1] == 126 and int.from_bytes(medium[2:4], "big") == 300

    large = encode_frame(b"x" * 70000)
    assert large[1] == 127 and int.from_bytes(large[2:10], "big") == 70000


def test_handshake_and_hello(bridge):
    sock, response, key = ws_connect(bridge.port, "secret")
    try:
        assert response.startswith("HTTP/1.1 101")
        assert accept_key(key) in response
        hello = recv_json(sock)
        assert hello["type"] == "hello"
        assert hello["agent"] == "Luna"
        assert "chat" in hello["features"]
    finally:
        sock.close()


def test_wrong_token_is_rejected(bridge):
    sock, response, _ = ws_connect(bridge.port, "nope")
    try:
        assert response.startswith("HTTP/1.1 401")
    finally:
        sock.close()


def test_broadcast_reaches_the_phone(bridge):
    sock, _, _ = ws_connect(bridge.port, "secret")
    try:
        recv_json(sock)                       # hello
        bridge.broadcast({"type": "state", "state": "IDLE"})
        assert recv_json(sock) == {"type": "state", "state": "IDLE"}

        bridge.broadcast({"type": "transcript", "role": "assistant",
                          "text": "hello there", "final": True})
        message = recv_json(sock)
        assert message["type"] == "transcript" and message["role"] == "assistant"
    finally:
        sock.close()


def test_chat_is_acked_and_forwarded(bridge):
    sock, _, _ = ws_connect(bridge.port, "secret")
    try:
        recv_json(sock)                       # hello
        send_json(sock, {"type": "chat", "id": 7, "text": "what time is it"})
        ack = recv_json(sock)
        assert ack == {"type": "ack", "id": 7}
        wait_for(bridge.chats, lambda text: text == "what time is it")

        send_json(sock, {"type": "ping"})
        assert recv_json(sock)["type"] == "pong"
    finally:
        sock.close()


def test_unknown_message_type_gets_an_error(bridge):
    sock, _, _ = ws_connect(bridge.port, "secret")
    try:
        recv_json(sock)
        send_json(sock, {"type": "launch_missiles"})
        error = recv_json(sock)
        assert error["type"] == "error" and "launch_missiles" in error["message"]
    finally:
        sock.close()


def test_chat_without_handler_reports_error(open_bridge):
    sock, _, _ = ws_connect(open_bridge.port)
    try:
        recv_json(sock)
        send_json(sock, {"type": "chat", "text": "hi"})
        error = recv_json(sock)
        assert error["type"] == "error"
    finally:
        sock.close()


def test_application_starts_bridge_and_forwards_events(tmp_path):
    from types import MethodType, SimpleNamespace

    from app.application import VoiceAgentApplication
    from app.config import Settings
    from app.events import EventBus, TOPIC_STATE, TOPIC_TRANSCRIPT

    settings = Settings(path=tmp_path / "config.json")
    settings.update({"mobile": {"enabled": True, "host": "127.0.0.1",
                                "port": 0}})
    notes = []
    app = SimpleNamespace(
        settings=settings, bus=EventBus(), mobile_bridge=None,
        _mobile_unsubs=[], _mobile_amplitude_at=0.0, _shutting_down=False,
        _mobile_applied=None,
        _notify=lambda title, message: notes.append((title, message)),
    )
    for name in ("_on_mobile_chat", "_on_mobile_state", "_on_mobile_audio",
                 "_on_mobile_transcript", "_on_mobile_amplitude",
                 "_mobile_signature"):
        setattr(app, name, MethodType(getattr(VoiceAgentApplication, name), app))

    assert VoiceAgentApplication._start_mobile_bridge(app) is True
    bridge = app.mobile_bridge
    assert bridge is not None and bridge.running
    # A token is generated once and persisted, so the phone can be told it.
    assert settings.get("mobile.token")
    assert notes and "ws://" in notes[-1][1]

    sock, response, _ = ws_connect(bridge.port, settings.get("mobile.token"))
    try:
        assert response.startswith("HTTP/1.1 101")
        assert recv_json(sock)["type"] == "hello"
        app.bus.publish(TOPIC_STATE, "IDLE")
        assert recv_json(sock) == {"type": "state", "state": "IDLE"}
        app.bus.publish(TOPIC_TRANSCRIPT, {"final": True, "text": "hi",
                                           "role": "user"})
        message = recv_json(sock)
        assert message == {"type": "transcript", "role": "user",
                           "text": "hi", "final": True}
    finally:
        sock.close()

    VoiceAgentApplication._stop_mobile_bridge(app)
    assert app.mobile_bridge is None


def test_mobile_bridge_stays_off_by_default(tmp_path):
    from types import MethodType, SimpleNamespace

    from app.application import VoiceAgentApplication
    from app.config import Settings
    from app.events import EventBus

    app = SimpleNamespace(settings=Settings(path=tmp_path / "config.json"),
                          bus=EventBus(), mobile_bridge=None,
                          _mobile_unsubs=[], _mobile_amplitude_at=0.0,
                          _mobile_applied=None)
    app._mobile_signature = MethodType(
        VoiceAgentApplication._mobile_signature, app)
    assert VoiceAgentApplication._start_mobile_bridge(app) is False
    assert app.mobile_bridge is None


def test_saving_unrelated_settings_keeps_the_bridge_running(tmp_path):
    """A Settings save that touches nothing mobile must not drop phones."""
    from types import MethodType, SimpleNamespace

    from app.application import VoiceAgentApplication
    from app.config import Settings
    from app.events import EventBus

    settings = Settings(path=tmp_path / "config.json")
    settings.update({"mobile": {"enabled": True, "host": "127.0.0.1",
                                "port": 0}})
    app = SimpleNamespace(
        settings=settings, bus=EventBus(), mobile_bridge=None,
        _mobile_unsubs=[], _mobile_amplitude_at=0.0, _shutting_down=False,
        _mobile_applied=None,
        _notify=lambda title, message: None,
    )
    for name in ("_mobile_signature", "_start_mobile_bridge",
                 "_stop_mobile_bridge", "_apply_mobile_settings",
                 "_on_mobile_chat", "_on_mobile_audio", "_on_mobile_state",
                 "_on_mobile_transcript", "_on_mobile_amplitude"):
        setattr(app, name, MethodType(getattr(VoiceAgentApplication, name), app))

    assert app._start_mobile_bridge() is True
    bridge = app.mobile_bridge
    assert bridge is not None and bridge.running

    # e.g. the TTS voice changed: same bridge instance, still connected.
    app._apply_mobile_settings()
    assert app.mobile_bridge is bridge and bridge.running

    # A new token does require a restart so the old URL stops working.
    settings.set("mobile.token", "rotated-token")
    app._apply_mobile_settings()
    assert app.mobile_bridge is not bridge
    assert app.mobile_bridge.token == "rotated-token"
    app._stop_mobile_bridge()


def _chat_app(run):
    from types import MethodType, SimpleNamespace

    from app.application import VoiceAgentApplication
    from app.events import EventBus

    sent = []
    app = SimpleNamespace(
        _shutting_down=False,
        bus=EventBus(),
        memory=SimpleNamespace(add_message=lambda role, text: None),
        agent=SimpleNamespace(run=run),
        mobile_bridge=SimpleNamespace(broadcast=sent.append),
    )
    app._run_mobile_chat = MethodType(
        VoiceAgentApplication._run_mobile_chat, app)
    app._answer_mobile = MethodType(VoiceAgentApplication._answer_mobile, app)
    return app, sent


def test_mobile_chat_answers_with_text_only():
    app, sent = _chat_app(lambda text: f"echo {text}")
    app._run_mobile_chat("what time is it")
    assert sent == [{"type": "reply", "text": "echo what time is it"}]


def test_mobile_chat_failure_is_reported_not_raised():
    def boom(_text):
        raise RuntimeError("model offline")

    app, sent = _chat_app(boom)
    app._run_mobile_chat("hello")
    assert sent == [{"type": "error", "message": "model offline"}]


def test_broadcast_after_stop_is_a_no_op(bridge):
    bridge.stop()
    bridge.broadcast({"type": "state", "state": "IDLE"})   # must not raise
    assert not bridge.running


# --------------------------------------------------------------------- voice


def test_voice_capability_is_announced(voice_bridge):
    sock, _, _ = ws_connect(voice_bridge.port, "secret")
    try:
        hello = recv_json(sock)
        assert "voice" in hello["features"]
        assert hello["audio"]["format"] == "pcm_s16le"
        assert hello["audio"]["sample_rate"] == 16000
        assert hello["audio"]["max_seconds"] == 60
    finally:
        sock.close()


def test_audio_frames_are_collected_until_end(voice_bridge):
    sock, _, _ = ws_connect(voice_bridge.port, "secret")
    pcm = b"\x01\x00" * 8000                 # 1 s of 16 kHz mono PCM16
    try:
        recv_json(sock)                       # hello
        send_json(sock, {"type": "audio_begin", "id": 11,
                         "sample_rate": 16000, "channels": 1})
        assert recv_json(sock) == {"type": "ack", "id": 11}
        send_frame(sock, pcm[:16000])
        send_frame(sock, pcm[16000:])
        send_json(sock, {"type": "audio_end", "id": 11})
        event = recv_json(sock)
        assert event["type"] == "voice" and event["status"] == "received"
        assert event["seconds"] == pytest.approx(0.5)
        wait_for(voice_bridge.audio, lambda item: item[0] == pcm)
        assert voice_bridge.audio[0][1:] == (16000, 1)
    finally:
        sock.close()


def test_audio_end_without_begin_is_an_error(voice_bridge):
    sock, _, _ = ws_connect(voice_bridge.port, "secret")
    try:
        recv_json(sock)
        send_json(sock, {"type": "audio_end"})
        assert recv_json(sock)["type"] == "error"
        assert voice_bridge.audio == []
    finally:
        sock.close()


def test_audio_too_short_is_rejected(voice_bridge):
    sock, _, _ = ws_connect(voice_bridge.port, "secret")
    try:
        recv_json(sock)
        send_json(sock, {"type": "audio_begin"})
        recv_json(sock)                       # ack
        send_frame(sock, b"\x00\x00" * 100)  # ~6 ms
        send_json(sock, {"type": "audio_end"})
        error = recv_json(sock)
        assert error["type"] == "error" and "too short" in error["message"]
        assert voice_bridge.audio == []
    finally:
        sock.close()


def test_audio_too_long_is_rejected(voice_bridge, monkeypatch):
    monkeypatch.setattr("net.ws_server.MAX_AUDIO_BYTES", 64)
    sock, _, _ = ws_connect(voice_bridge.port, "secret")
    try:
        recv_json(sock)
        send_json(sock, {"type": "audio_begin"})
        recv_json(sock)
        send_frame(sock, b"\x00\x00" * 64)
        error = recv_json(sock)
        assert error["type"] == "error" and "too long" in error["message"]
    finally:
        sock.close()


def test_unsupported_audio_settings_are_rejected(voice_bridge):
    sock, _, _ = ws_connect(voice_bridge.port, "secret")
    try:
        recv_json(sock)
        send_json(sock, {"type": "audio_begin", "sample_rate": 100})
        assert recv_json(sock)["type"] == "error"
        send_json(sock, {"type": "audio_begin", "channels": 6})
        assert recv_json(sock)["type"] == "error"
        send_json(sock, {"type": "audio_begin", "format": "wav"})
        assert recv_json(sock)["type"] == "error"
    finally:
        sock.close()


def test_voice_disabled_is_reported_to_the_phone():
    instance = LANBridge(host="127.0.0.1", port=0, token="secret",
                         on_audio=lambda pcm, rate, channels: None,
                         voice_enabled=False)
    assert instance.start(), instance.error
    try:
        sock, _, _ = ws_connect(instance.port, "secret")
        try:
            assert "voice" not in recv_json(sock)["features"]
            send_json(sock, {"type": "audio_begin"})
            error = recv_json(sock)
            assert error["type"] == "error" and "disabled" in error["message"]
        finally:
            sock.close()
    finally:
        instance.stop()


def test_pcm_to_float_mono_and_stereo():
    import numpy as np

    from app.application import VoiceAgentApplication

    mono = np.frombuffer(b"\x00\x80" * 4, dtype="<i2")   # -32768 samples
    audio = VoiceAgentApplication._pcm_to_float(b"\x00\x80" * 4, 1)
    assert audio.shape == mono.shape and audio.dtype == np.float32
    assert audio[0] == pytest.approx(-1.0)

    stereo = b"\x00\x40\x00\xc0" * 2                     # +16384 / -16384
    mixed = VoiceAgentApplication._pcm_to_float(stereo, 2)
    assert mixed.shape == (2,)
    assert all(abs(value) < 1e-6 for value in mixed)


def _voice_app(transcribe):
    """An app stub wired for `_run_mobile_audio` (no STT engine, no Qt)."""
    import threading
    from types import MethodType, SimpleNamespace

    from app.application import VoiceAgentApplication
    from app.events import EventBus

    sent: list[dict] = []
    app = SimpleNamespace(
        _shutting_down=False,
        bus=EventBus(),
        memory=SimpleNamespace(add_message=lambda role, text: None),
        agent=SimpleNamespace(run=lambda text: f"reply to {text}"),
        mobile_bridge=SimpleNamespace(broadcast=sent.append),
        stt=SimpleNamespace(load=lambda: None, transcribe=transcribe),
        _stt_lock=threading.Lock(),
        _build_audio=lambda: None,
        _pcm_to_float=VoiceAgentApplication._pcm_to_float,
    )
    app._answer_mobile = MethodType(VoiceAgentApplication._answer_mobile, app)
    app._run_mobile_audio = MethodType(VoiceAgentApplication._run_mobile_audio, app)
    return app, sent


def test_phone_audio_is_transcribed_and_answered():
    from app.events import TOPIC_TRANSCRIPT

    calls: list[tuple] = []
    app, sent = _voice_app(
        lambda audio, rate: calls.append((audio, rate)) or "what time is it")
    transcripts: list[dict] = []
    app.bus.subscribe(TOPIC_TRANSCRIPT, lambda _topic, payload: transcripts.append(payload))

    app._run_mobile_audio(b"\x00\x01" * 16000, 16000, 1)

    assert sent[0] == {"type": "voice", "status": "transcribing"}
    assert {"type": "reply", "text": "reply to what time is it"} in sent
    assert sent[-1] == {"type": "voice", "status": "done"}
    assert calls and calls[0][1] == 16000
    assert transcripts == [{"final": True, "text": "what time is it",
                            "role": "user"}]


def test_phone_audio_with_no_speech_is_reported():
    app, sent = _voice_app(lambda audio, rate: "   ")
    app._run_mobile_audio(b"\x00\x00" * 16000, 16000, 1)
    assert any(message.get("type") == "error" for message in sent)
    assert sent[-1] == {"type": "voice", "status": "done"}
    assert not any(message.get("type") == "reply" for message in sent)


def test_phone_audio_stt_failure_is_reported():
    def boom(_audio, _rate):
        raise RuntimeError("whisper model missing")

    app, sent = _voice_app(boom)
    app._run_mobile_audio(b"\x00\x01" * 16000, 16000, 1)
    errors = [m for m in sent if m.get("type") == "error"]
    assert errors and "Speech recognition failed" in errors[0]["message"]
    assert sent[-1] == {"type": "voice", "status": "done"}


def test_phone_voice_end_to_end_over_a_socket(tmp_path):
    """Real bridge + app handlers: PCM in, transcript and reply out."""
    import threading
    from types import MethodType, SimpleNamespace

    from app.application import VoiceAgentApplication
    from app.config import Settings
    from app.events import EventBus

    settings = Settings(path=tmp_path / "config.json")
    settings.update({"mobile": {"enabled": True, "host": "127.0.0.1",
                                "port": 0}})
    heard: list[tuple] = []
    app = SimpleNamespace(
        settings=settings, bus=EventBus(), mobile_bridge=None,
        _mobile_unsubs=[], _mobile_amplitude_at=0.0, _shutting_down=False,
        _mobile_applied=None,
        _stt_lock=threading.Lock(),
        stt=SimpleNamespace(load=lambda: None,
                            transcribe=lambda audio, rate:
                                heard.append((audio.shape, rate)) or "book a table"),
        memory=SimpleNamespace(add_message=lambda role, text: None),
        agent=SimpleNamespace(run=lambda text: f"okay: {text}"),
        _pcm_to_float=VoiceAgentApplication._pcm_to_float,
        _notify=lambda title, message: None,
    )
    for name in ("_start_mobile_bridge", "_stop_mobile_bridge",
                 "_on_mobile_chat", "_on_mobile_audio", "_run_mobile_audio",
                 "_answer_mobile", "_on_mobile_state",
                 "_on_mobile_transcript", "_on_mobile_amplitude",
                 "_mobile_signature"):
        setattr(app, name, MethodType(getattr(VoiceAgentApplication, name), app))

    assert app._start_mobile_bridge() is True
    bridge = app.mobile_bridge
    sock, _, _ = ws_connect(bridge.port, settings.get("mobile.token"))
    try:
        hello = recv_json(sock)
        assert "voice" in hello["features"]
        send_json(sock, {"type": "audio_begin", "id": 1,
                         "sample_rate": 16000, "channels": 1})
        assert recv_json(sock) == {"type": "ack", "id": 1}
        send_frame(sock, b"\x10\x00" * 8000)         # 0.5 s
        send_json(sock, {"type": "audio_end", "id": 1})

        messages = []
        while True:
            message = recv_json(sock)
            messages.append(message)
            if message == {"type": "voice", "status": "done"}:
                break
        types = [message["type"] for message in messages]
        assert "voice" in types
        spoken = [m for m in messages if m["type"] == "transcript"]
        assert spoken == [{"type": "transcript", "role": "user",
                           "text": "book a table", "final": True}]
        assert {"type": "reply", "text": "okay: book a table"} in messages
        assert heard == [((8000,), 16000)]
    finally:
        sock.close()
        app._stop_mobile_bridge()

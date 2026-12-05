"""LAN WebSocket bridge for the mobile client — standard library only.

The desktop app is the source of truth: the phone connects over the local
network, receives live state / transcript / mouth-amplitude events, and can
send text or microphone audio to the same agent. Audio arrives as raw PCM in
binary frames (see the voice protocol below) and is handed to the app in one
piece when the phone ends the utterance — transcription stays on the desktop,
so the phone only needs a microphone.

Implementation notes:
* one dedicated thread runs an asyncio loop, so Qt and the audio threads never
  block on sockets;
* ``broadcast()`` is thread-safe — it hands work to that loop;
* the handshake and framing are the minimal RFC 6455 subset needed for text
  messages, ping/pong and close. Anything else is refused.

Security: bind to the LAN only when the user enables it, and require the token
in ``?token=``. The token is generated once and stored in config.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import socket
import threading
import time
from typing import Any, Callable
from urllib.parse import parse_qs

from utils.logging import get_logger

log = get_logger("lan")

GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
MAX_FRAME = 1 << 20          # 1 MiB per frame
MAX_QUEUE = 100
# 60 s of 16 kHz mono PCM16 — a long spoken question, and a hard cap so a
# stuck phone cannot grow the desktop's memory.
MAX_AUDIO_BYTES = 16_000 * 2 * 60
MIN_AUDIO_SECONDS = 0.2
AUDIO_FORMAT = "pcm_s16le"


def accept_key(key: str) -> str:
    """The Sec-WebSocket-Accept value for a client key."""
    digest = hashlib.sha1((key + GUID).encode("ascii")).digest()
    return base64.b64encode(digest).decode("ascii")


def encode_frame(payload: bytes, opcode: int = 0x1) -> bytes:
    """Server→client frame (never masked)."""
    header = bytearray([0x80 | opcode])
    size = len(payload)
    if size < 126:
        header.append(size)
    elif size < 65536:
        header.append(126)
        header += size.to_bytes(2, "big")
    else:
        header.append(127)
        header += size.to_bytes(8, "big")
    return bytes(header) + payload


async def read_frame(reader: asyncio.StreamReader) -> tuple[int, bytes]:
    """Read one client frame; returns (opcode, unmasked payload)."""
    first, second = await reader.readexactly(2)
    opcode = first & 0x0F
    masked = bool(second & 0x80)
    size = second & 0x7F
    if size == 126:
        size = int.from_bytes(await reader.readexactly(2), "big")
    elif size == 127:
        size = int.from_bytes(await reader.readexactly(8), "big")
    if size > MAX_FRAME:
        raise ValueError(f"frame too large ({size} bytes)")
    mask = await reader.readexactly(4) if masked else b""
    data = await reader.readexactly(size) if size else b""
    if masked:
        data = bytes(byte ^ mask[index % 4] for index, byte in enumerate(data))
    return opcode, data


def lan_ip() -> str:
    """Best-effort local IPv4 address (no packet is actually sent)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"


class _Client:
    def __init__(self, writer: asyncio.StreamWriter) -> None:
        self.writer = writer
        self.queue: asyncio.Queue[str] = asyncio.Queue(maxsize=MAX_QUEUE)
        self.task: asyncio.Task | None = None
        # Utterance in progress (phone microphone streaming).
        self.audio: bytearray | None = None
        self.audio_rate = 16_000
        self.audio_channels = 1
        self.audio_id: object = None


class LANBridge:
    def __init__(self, host: str = "0.0.0.0", port: int = 8765,
                 token: str = "", on_chat: Callable[[str], None] | None = None,
                 agent_name: str = "Luna",
                 on_audio: Callable[[bytes, int, int], None] | None = None,
                 voice_enabled: bool = True) -> None:
        self.host = host
        self.port = int(port)
        self.token = token or ""
        self.on_chat = on_chat
        self.agent_name = agent_name
        # on_audio(pcm16le_bytes, sample_rate, channels) — called once per
        # finished utterance, on the bridge loop thread.
        self.on_audio = on_audio
        self.voice_enabled = voice_enabled
        self.error = ""
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._server: asyncio.AbstractServer | None = None
        self._clients: dict[int, _Client] = {}
        self._ready = threading.Event()

    # --------------------------------------------------------------- control

    @property
    def running(self) -> bool:
        return bool(self._thread and self._thread.is_alive() and self._ready.is_set()
                    and not self.error)

    @property
    def client_count(self) -> int:
        return len(self._clients)

    def start(self, timeout: float = 5.0) -> bool:
        if self.running:
            return True
        self.error = ""
        self._ready.clear()
        self._thread = threading.Thread(target=self._run, name="lan-bridge", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout):
            self.error = "timed out while starting"
            return False
        return not self.error

    def stop(self) -> None:
        loop = self._loop
        if loop is not None and loop.is_running():
            try:
                loop.call_soon_threadsafe(loop.stop)
            except RuntimeError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._thread = None
        self._server = None
        self._loop = None
        self._clients.clear()
        self._ready.clear()

    def connection_url(self) -> str:
        host = lan_ip() if self.host in ("0.0.0.0", "::") else self.host
        query = f"?token={self.token}" if self.token else ""
        return f"ws://{host}:{self.port}{query}"

    # ------------------------------------------------------------- broadcast

    def broadcast(self, payload: dict[str, Any]) -> None:
        """Thread-safe: fan a JSON event out to every connected phone."""
        loop = self._loop
        if loop is None or not loop.is_running():
            return
        try:
            loop.call_soon_threadsafe(self._fanout, payload)
        except RuntimeError:
            pass

    def _fanout(self, payload: dict[str, Any]) -> None:
        data = json.dumps(payload)
        for client in list(self._clients.values()):
            try:
                client.queue.put_nowait(data)
            except asyncio.QueueFull:
                pass          # a stalled phone must not grow memory

    def _send(self, client: _Client, payload: dict[str, Any]) -> None:
        try:
            client.queue.put_nowait(json.dumps(payload))
        except asyncio.QueueFull:
            pass

    # ---------------------------------------------------------------- thread

    def _run(self) -> None:
        loop = asyncio.new_event_loop()
        self._loop = loop
        asyncio.set_event_loop(loop)
        try:
            self._server = loop.run_until_complete(
                asyncio.start_server(self._handle, self.host, self.port))
            socks = self._server.sockets or []
            if socks:
                self.port = socks[0].getsockname()[1]
            self._ready.set()
            log.info("LAN bridge listening on %s", self.connection_url())
            loop.run_forever()
        except Exception as exc:  # noqa: BLE001 - port busy etc.
            self.error = str(exc)
            self._ready.set()
            log.warning("LAN bridge failed to start: %s", exc)
        finally:
            try:
                if self._server is not None:
                    self._server.close()
                    loop.run_until_complete(self._server.wait_closed())
            except Exception:  # noqa: BLE001
                pass
            try:
                loop.close()
            except Exception:  # noqa: BLE001
                pass
            self._loop = None

    # -------------------------------------------------------------- protocol

    async def _handle(self, reader: asyncio.StreamReader,
                      writer: asyncio.StreamWriter) -> None:
        client: _Client | None = None
        try:
            request, headers = await self._read_request(reader)
            parts = request.split(" ")
            target = parts[1] if len(parts) > 1 else "/"
            _, _, query = target.partition("?")
            if headers.get("upgrade", "").lower() != "websocket" \
                    or not headers.get("sec-websocket-key"):
                await self._reject(writer, 400, "Bad Request")
                return
            if self.token and not self._token_matches(query):
                await self._reject(writer, 401, "Unauthorized")
                return
            key = headers["sec-websocket-key"]
            writer.write(
                b"HTTP/1.1 101 Switching Protocols\r\n"
                b"Upgrade: websocket\r\n"
                b"Connection: Upgrade\r\n"
                b"Sec-WebSocket-Accept: " + accept_key(key).encode("ascii")
                + b"\r\n\r\n")
            await writer.drain()

            client = _Client(writer)
            self._clients[id(client)] = client
            client.task = asyncio.create_task(self._writer_loop(client))
            features = ["chat", "state", "transcript", "amplitude"]
            if self.voice_available():
                features.append("voice")
            self._send(client, {
                "type": "hello",
                "agent": self.agent_name,
                "protocol": 1,
                "features": features,
                "audio": {"format": AUDIO_FORMAT, "sample_rate": 16_000,
                          "channels": 1, "max_seconds": MAX_AUDIO_BYTES // 32_000},
            })
            log.info("phone connected (%d active)", len(self._clients))

            while True:
                opcode, data = await read_frame(reader)
                if opcode == 0x8:            # close
                    break
                if opcode == 0x9:            # ping
                    writer.write(encode_frame(data, opcode=0xA))
                    await writer.drain()
                    continue
                if opcode == 0x2:            # binary: PCM from the phone mic
                    self._audio_chunk(client, data)
                    continue
                if opcode != 0x1:
                    continue
                self._dispatch(client, data)
        except (asyncio.IncompleteReadError, ConnectionError, ValueError, OSError):
            pass
        except Exception:  # noqa: BLE001 - one bad phone must not kill the bridge
            log.exception("LAN client failed")
        finally:
            if client is not None:
                self._clients.pop(id(client), None)
                if client.task is not None:
                    client.task.cancel()
            try:
                writer.close()
            except Exception:  # noqa: BLE001
                pass

    async def _read_request(self, reader: asyncio.StreamReader):
        raw = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=10.0)
        lines = raw.decode("latin-1").split("\r\n")
        headers: dict[str, str] = {}
        for line in lines[1:]:
            name, sep, value = line.partition(":")
            if sep:
                headers[name.strip().lower()] = value.strip()
        return lines[0], headers

    async def _reject(self, writer: asyncio.StreamWriter, code: int, reason: str) -> None:
        writer.write(f"HTTP/1.1 {code} {reason}\r\nContent-Length: 0\r\n"
                     "Connection: close\r\n\r\n".encode("latin-1"))
        try:
            await writer.drain()
        finally:
            writer.close()

    def _token_matches(self, query: str) -> bool:
        supplied = (parse_qs(query).get("token") or [""])[0]
        return hmac.compare_digest(str(supplied), self.token)

    def _dispatch(self, client: _Client, data: bytes) -> None:
        try:
            message = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            self._send(client, {"type": "error", "message": "invalid JSON"})
            return
        if not isinstance(message, dict):
            self._send(client, {"type": "error", "message": "expected an object"})
            return
        kind = message.get("type")
        if kind == "ping":
            self._send(client, {"type": "pong", "time": time.time()})
            return
        if kind == "audio_begin":
            self._audio_begin(client, message)
            return
        if kind == "audio_end":
            self._audio_end(client, message)
            return
        if kind != "chat":
            self._send(client, {"type": "error", "message": f"unknown type {kind!r}"})
            return
        text = str(message.get("text", "")).strip()
        if not text:
            self._send(client, {"type": "error", "message": "empty message"})
            return
        if self.on_chat is None:
            self._send(client, {"type": "error", "message": "chat is unavailable"})
            return
        self._send(client, {"type": "ack", "id": message.get("id")})
        try:
            self.on_chat(text)
        except Exception as exc:  # noqa: BLE001
            self._send(client, {"type": "error", "message": str(exc)})

    # ------------------------------------------------------------------ voice

    def voice_available(self) -> bool:
        return bool(self.voice_enabled and self.on_audio is not None)

    def _audio_begin(self, client: _Client, message: dict[str, Any]) -> None:
        """Start collecting PCM16 frames from the phone's microphone."""
        if not self.voice_available():
            self._send(client, {"type": "error",
                                "message": "voice input is disabled on the desktop"})
            return
        try:
            rate = int(message.get("sample_rate", 16_000) or 16_000)
            channels = int(message.get("channels", 1) or 1)
        except (TypeError, ValueError):
            self._send(client, {"type": "error", "message": "invalid audio settings"})
            return
        fmt = str(message.get("format") or AUDIO_FORMAT).lower()
        if fmt != AUDIO_FORMAT:
            self._send(client, {"type": "error",
                                "message": f"unsupported audio format {fmt!r}"})
            return
        if not 8_000 <= rate <= 48_000 or channels not in (1, 2):
            self._send(client, {"type": "error",
                                "message": "unsupported sample rate or channels"})
            return
        # A new utterance replaces any half-finished one (the phone may have
        # restarted mid-recording).
        client.audio = bytearray()
        client.audio_rate = rate
        client.audio_channels = channels
        client.audio_id = message.get("id")
        self._send(client, {"type": "ack", "id": client.audio_id})

    def _audio_chunk(self, client: _Client, data: bytes) -> None:
        """Binary frame while a voice recording is open."""
        if client.audio is None or not data:
            return                     # stray frame — nothing is recording
        if len(client.audio) + len(data) > MAX_AUDIO_BYTES:
            client.audio = None
            self._send(client, {"type": "error",
                                "message": "audio too long (60 s maximum)"})
            return
        client.audio += data

    def _audio_end(self, client: _Client, message: dict[str, Any]) -> None:
        data = client.audio
        rate, channels = client.audio_rate, client.audio_channels
        audio_id = client.audio_id
        client.audio = None
        client.audio_id = None
        if data is None:
            self._send(client, {"type": "error", "message": "no audio in progress"})
            return
        if len(data) % 2:
            del data[-1:]              # keep whole 16-bit samples
        if len(data) < int(rate * MIN_AUDIO_SECONDS) * 2 * channels:
            self._send(client, {"type": "error", "message": "audio too short"})
            return
        seconds = round(len(data) / (rate * 2 * channels), 2)
        self._send(client, {"type": "voice", "status": "received",
                            "seconds": seconds, "id": audio_id})
        try:
            self.on_audio(bytes(data), rate, channels)
        except Exception as exc:  # noqa: BLE001 - report, keep the phone connected
            self._send(client, {"type": "error", "message": str(exc)})

    async def _writer_loop(self, client: _Client) -> None:
        while True:
            data = await client.queue.get()
            try:
                client.writer.write(encode_frame(data.encode("utf-8")))
                await client.writer.drain()
            except (ConnectionError, RuntimeError, asyncio.CancelledError):
                return

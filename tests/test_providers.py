"""Tests for the multi-provider LLM layer (OpenAI/Groq/OpenRouter)."""

import json

import pytest

from app.config import Settings
from ollama.client import OllamaClient, OllamaError
import ollama.providers as providers_module
from ollama.providers import (
    PROVIDERS, FallbackClient, OpenAICompatClient, build_client, check_provider,
    fetch_models, is_chat_model, known_models,
)


# ------------------------------------------------------------- registry


def test_provider_registry_has_required_providers():
    for pid in ("ollama", "openai", "groq", "openrouter", "gemini"):
        assert pid in PROVIDERS
    assert PROVIDERS["openai"]["needs_api_key"] is True
    assert PROVIDERS["ollama"]["needs_api_key"] is False


def test_hosted_providers_expose_key_url_and_openai_base_url():
    for pid, meta in PROVIDERS.items():
        if pid == "ollama":
            continue
        assert meta["base_url"].startswith("https://")
        assert meta["key_url"].startswith("https://")
        assert meta["needs_api_key"] is True
    assert PROVIDERS["gemini"]["base_url"].endswith("/openai")


def test_unknown_saved_provider_falls_back_to_ollama(tmp_path):
    s = Settings(path=tmp_path / "config.json")
    s.set("llm.provider", "not-a-provider")
    assert s.provider == "ollama"


def test_active_model_label_tracks_provider_and_mode(tmp_path):
    s = Settings(path=tmp_path / "config.json")
    s.set("llm.provider", "groq")
    s.set("llm.provider_model", "llama-3.1-8b-instant")
    assert s.active_model_label() == "llama-3.1-8b-instant"
    assert s.provider_label == "Groq"

    s.set("llm.provider", "ollama")
    s.set("llm.connectivity", "offline")
    assert s.active_model_label() == s.local_model
    s.set("llm.connectivity", "hybrid")
    s.set("llm.use_cloud_models", True)
    assert s.active_model_label() == s.cloud_model


def test_fallback_order_defaults_and_appends_missing(tmp_path):
    s = Settings(path=tmp_path / "config.json")
    assert s.fallback_order[:2] == ["openai", "groq"]
    assert "ollama" not in s.fallback_order

    s.set("llm.fallback_order", ["gemini", "openai"])
    assert s.fallback_order[:2] == ["gemini", "openai"]
    assert set(s.fallback_order) == {"openai", "groq", "openrouter", "gemini"}

    # Unknown ids and Ollama itself are dropped; every hosted provider stays.
    s.set("llm.fallback_order", ["bogus", "ollama"])
    assert set(s.fallback_order) == {"openai", "groq", "openrouter", "gemini"}


def test_provider_error_ledger_roundtrip(tmp_path):
    s = Settings(path=tmp_path / "config.json")
    assert s.provider_errors() == {}
    s.record_provider_error("groq", "API error (401):\n  invalid key ")
    entry = s.provider_errors()["groq"]
    assert entry["message"] == "API error (401): invalid key"
    assert "T" in entry["at"] and len(entry["at"]) == 19

    # Reloading from disk keeps the ledger.
    reloaded = Settings(path=tmp_path / "config.json")
    assert reloaded.provider_errors()["groq"]["message"] == entry["message"]


def test_provider_models_cache_roundtrip(tmp_path):
    s = Settings(path=tmp_path / "config.json")
    assert s.provider_models("groq") == []
    s.set_provider_models("groq", ["llama-3.3-70b-versatile", "qwen/qwen3-32b"])
    assert s.provider_models("groq") == ["llama-3.3-70b-versatile", "qwen/qwen3-32b"]
    # Cached ids come back from known_models even before any live fetch.
    assert "qwen/qwen3-32b" in known_models("groq", s)

    # The cache is persisted, not just held in memory.
    reloaded = Settings(path=tmp_path / "config.json")
    assert reloaded.provider_models("groq") == [
        "llama-3.3-70b-versatile", "qwen/qwen3-32b"
    ]


def test_is_chat_model_filters_non_chat_entries():
    assert is_chat_model("llama-3.3-70b-versatile")
    assert is_chat_model("gemini-2.5-flash")
    assert not is_chat_model("text-embedding-3-small")
    assert not is_chat_model("whisper-1")
    assert not is_chat_model("dall-e-3")


# ------------------------------------------------------- health check


def test_check_provider_requires_key():
    ok, message = check_provider("groq", "", "llama-3.3-70b-versatile")
    assert ok is False
    assert "API key" in message


def test_check_provider_reports_bad_key(monkeypatch):
    def boom(self):
        raise OllamaError("401 unauthorized", 401)

    monkeypatch.setattr(OpenAICompatClient, "list_models", boom)
    ok, message = check_provider("groq", "bad", "m")
    assert ok is False
    assert "rejected the API key" in message


def test_check_provider_verifies_model(monkeypatch):
    monkeypatch.setattr(OpenAICompatClient, "list_models", lambda self: [{"id": "m"}])
    monkeypatch.setattr(OpenAICompatClient, "probe_model",
                        lambda self, model, timeout=20.0: ("missing", "not found"))
    ok, message = check_provider("openai", "k", "gpt-nope")
    assert ok is False
    assert "no model named" in message


def test_check_provider_success(monkeypatch):
    monkeypatch.setattr(OpenAICompatClient, "list_models", lambda self: [{"id": "m"}])
    monkeypatch.setattr(OpenAICompatClient, "probe_model",
                        lambda self, model, timeout=20.0: ("ok", ""))
    ok, message = check_provider("gemini", "k", "gemini-2.5-flash")
    assert ok is True
    assert "gemini-2.5-flash" in message


def test_probe_model_maps_status_codes():
    class _Resp:
        def __init__(self, status, text=""):
            self.status_code = status
            self.text = text

    class _Session:
        def __init__(self, resp):
            self.resp = resp

        def post(self, *a, **k):
            return self.resp

    client = OpenAICompatClient("openai", api_key="k")
    client.session = _Session(_Resp(200))
    assert client.probe_model("m")[0] == "ok"
    client.session = _Session(_Resp(403))
    assert client.probe_model("m")[0] == "unauthorized"
    client.session = _Session(_Resp(404))
    assert client.probe_model("m")[0] == "missing"
    client.session = _Session(_Resp(400, "API key not valid"))
    assert client.probe_model("m")[0] == "unauthorized"


# ------------------------------------------------------------- fallback


class _ScriptedClient:
    """Yields canned chunks, or raises before/after yielding."""

    host = "scripted"

    def __init__(self, chunks=None, error=None, yield_first=False):
        self.chunks = list(chunks or [])
        self.error = error
        self.yield_first = yield_first
        self.calls = 0

    def chat_stream(self, model, messages, tools=None, keep_alive=None,
                    options=None, timeout=None, think=None):
        self.calls += 1
        if self.error and not self.yield_first:
            raise self.error
        for chunk in self.chunks:
            yield chunk
        if self.error:
            raise self.error

    def unload_model(self, name):
        pass

    def generate_with_keep_alive(self, name, keep_alive):
        pass


def _fallback_settings(tmp_path, provider="groq", keys=None):
    s = Settings(path=tmp_path / "config.json")
    s.set("llm.provider", provider)
    for pid, key in (keys or {}).items():
        s.set_api_key(pid, key)
    return s


def test_fallback_client_switches_when_primary_fails(monkeypatch, tmp_path):
    settings = _fallback_settings(tmp_path, "groq", {"openai": "sk-test"})
    primary = _ScriptedClient(error=OllamaError("401 unauthorized", 401))
    backup = _ScriptedClient(chunks=[{"message": {"content": "hi"}}])
    monkeypatch.setattr(providers_module, "create_client",
                        lambda provider, **kw: backup)
    seen = []
    client = FallbackClient("groq", primary, settings,
                            on_fallback=lambda pid, model: seen.append((pid, model)))
    chunks = list(client.chat_stream("llama", [{"role": "user", "content": "x"}]))
    assert chunks[0]["message"]["content"] == "hi"
    assert seen == [("openai", "gpt-4o-mini")]

    # The broken provider is skipped on the next turn instead of retried.
    list(client.chat_stream("llama", [{"role": "user", "content": "y"}]))
    assert primary.calls == 1


def test_fallback_delegates_model_queries():
    class _Primary(_ScriptedClient):
        def model_installed(self, name):
            return name == "qwen3.5:4b"

        def model_info(self, name):
            return {"size": 2 * 1024**3}

        def list_models(self):
            return [{"name": "qwen3.5:4b"}]

    client = FallbackClient("ollama", _Primary())
    assert client.model_installed("qwen3.5:4b") is True
    assert client.model_installed("other") is False
    assert client.model_info("qwen3.5:4b")["size"] == 2 * 1024**3
    assert client.list_models()[0]["name"] == "qwen3.5:4b"


def test_fallback_records_the_failed_provider(tmp_path):
    settings = _fallback_settings(tmp_path, "groq")
    client = FallbackClient(
        "groq", _ScriptedClient(error=OllamaError("API error (401)", 401)),
        settings)
    with pytest.raises(OllamaError):
        list(client.chat_stream("m", [{"role": "user", "content": "x"}]))
    assert "401" in settings.provider_errors()["groq"]["message"]


def test_fallback_uses_configured_order(monkeypatch, tmp_path):
    settings = _fallback_settings(tmp_path, "groq",
                                  {"openai": "a", "gemini": "b"})
    settings.set("llm.fallback_order", ["gemini", "openai"])
    calls = []

    def make(provider, **kwargs):
        calls.append(provider)
        return _ScriptedClient(error=OllamaError("429 rate limited", 429))

    monkeypatch.setattr(providers_module, "create_client", make)
    client = FallbackClient(
        "groq", _ScriptedClient(error=OllamaError("401", 401)), settings)
    with pytest.raises(OllamaError):
        list(client.chat_stream("m", [{"role": "user", "content": "x"}]))
    assert calls == ["gemini", "openai"]


def test_fallback_does_not_restart_mid_stream(tmp_path):
    settings = _fallback_settings(tmp_path, "groq", {"openai": "sk-test"})
    primary = _ScriptedClient(chunks=[{"message": {"content": "partial"}}],
                              error=OllamaError("502 bad gateway", 502),
                              yield_first=True)
    client = FallbackClient("groq", primary, settings)
    with pytest.raises(OllamaError):
        list(client.chat_stream("m", [{"role": "user", "content": "x"}]))


def test_fallback_ignores_timeouts_and_keeps_original_error(tmp_path):
    settings = _fallback_settings(tmp_path, "groq", {"openai": "sk-test"})
    primary = _ScriptedClient(error=OllamaError("slow", timeout=True))
    client = FallbackClient("groq", primary, settings)
    with pytest.raises(OllamaError):
        list(client.chat_stream("m", [{"role": "user", "content": "x"}]))


def test_fallback_without_configured_backup_raises(tmp_path):
    settings = _fallback_settings(tmp_path, "groq")
    primary = _ScriptedClient(error=OllamaError("401", 401))
    client = FallbackClient("groq", primary, settings)
    with pytest.raises(OllamaError) as exc:
        list(client.chat_stream("m", [{"role": "user", "content": "x"}]))
    assert exc.value.status == 401


def test_recent_models_are_newest_first_deduped_and_capped(tmp_path):
    settings = Settings(path=tmp_path / "config.json")
    for model in ["a", "b", "a", "c", "d", "e", "f"]:
        settings.remember_recent_model("groq", model)
    assert settings.recent_models("groq") == ["f", "e", "d", "c", "a"]

    settings.remember_recent_model("groq", "  b  ")
    assert settings.recent_models("groq", limit=2) == ["b", "f"]
    assert settings.recent_models("openai") == []

    # Persisted across restarts, and empty ids are ignored.
    settings.remember_recent_model("groq", "   ")
    reloaded = Settings(path=tmp_path / "config.json")
    assert reloaded.recent_models("groq")[0] == "b"


def test_fetch_models_filters_and_sorts(monkeypatch):
    entries = [
        {"id": "llama-3.3-70b-versatile"},
        {"id": "text-embedding-3-small"},
        {"id": "gemini-2.5-flash"},
        {"id": "models/gemini-2.5-pro"},
    ]
    monkeypatch.setattr(OpenAICompatClient, "list_models", lambda self: entries)
    assert fetch_models("groq", "key") == [
        "gemini-2.5-flash", "gemini-2.5-pro", "llama-3.3-70b-versatile",
    ]


def test_build_client_selects_implementation(tmp_path):
    settings = Settings(path=tmp_path / "config.json")
    assert isinstance(build_client("ollama", settings), OllamaClient)
    client = build_client("openai", settings)
    assert isinstance(client, OpenAICompatClient)
    assert client.base_url == "https://api.openai.com/v1"


def test_build_client_rejects_unknown_provider():
    with pytest.raises(ValueError):
        OpenAICompatClient("doesnotexist")


def test_unknown_provider_raises_value_error():
    with pytest.raises(ValueError):
        OpenAICompatClient("nope")


# ------------------------------------------------------------ encoding


def test_encode_messages_maps_tool_role():
    encoded = OpenAICompatClient._encode_messages([
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "",
         "tool_calls": [{"function": {"name": "notes.save",
                                      "arguments": {"text": "x"}}}]},
        {"role": "tool", "name": "notes.save", "content": '{"ok": true}'},
    ])
    assert encoded[0] == {"role": "system", "content": "sys"}
    tc = encoded[2]["tool_calls"][0]
    assert tc["function"]["name"] == "notes.save"
    assert json.loads(tc["function"]["arguments"]) == {"text": "x"}
    assert encoded[3]["role"] == "tool"
    # The tool result must reference the id minted on the assistant message,
    # otherwise OpenAI/Groq reject the follow-up request.
    assert encoded[3]["tool_call_id"] == tc["id"] == "call_notes.save"


def test_encode_messages_matches_each_tool_result_to_its_call():
    encoded = OpenAICompatClient._encode_messages([
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "a", "arguments": {}}},
            {"function": {"name": "b", "arguments": {}}},
        ]},
        {"role": "tool", "name": "b", "content": "1"},
        {"role": "tool", "name": "a", "content": "2"},
    ])
    ids = {m["tool_call_id"] for m in encoded if m.get("role") == "tool"}
    assert ids == {"call_a", "call_b"}
    # Out-of-order results still carry distinct, valid ids.
    assert encoded[1]["tool_call_id"] == "call_b"
    assert encoded[2]["tool_call_id"] == "call_a"


def test_encode_tool_wraps_schema():
    schema = {"function": {"name": "t", "description": "d",
                           "parameters": {"type": "object"}}}
    wrapped = OpenAICompatClient._encode_tool(schema)
    assert wrapped == {"type": "function", "function": {
        "name": "t", "description": "d",
        "parameters": {"type": "object"}}}


# -------------------------------------------------------------- stream


class _FakeResponse:
    def __init__(self, lines):
        self._lines = lines
        self.status_code = 200
        self.text = ""

    def iter_lines(self):
        return iter(self._lines)


class _FakeSession:
    """Returns canned SSE lines for POST; captures the payload."""

    def __init__(self, lines):
        self._lines = lines
        self.payload = None

    def post(self, url, data=None, timeout=None, stream=False):
        self.payload = json.loads(data)
        return _FakeResponse(self._lines)


def _sse(obj) -> str:
    return "data: " + json.dumps(obj)


def test_chat_stream_converts_content_deltas():
    lines = [
        _sse({"choices": [{"delta": {"content": "Hello"}}]}),
        _sse({"choices": [{"delta": {"content": " there."}}]}),
        _sse({"choices": [{"finish_reason": "stop", "delta": {}}]}),
        "data: [DONE]",
    ]
    client = OpenAICompatClient("groq", api_key="k")
    client.session = _FakeSession(lines)
    chunks = list(client.chat_stream("m", [{"role": "user", "content": "hi"}]))
    text = "".join(c["message"]["content"] for c in chunks)
    assert text == "Hello there."
    assert all("tool_calls" not in c["message"] for c in chunks)


def test_chat_stream_accumulates_tool_calls_into_ollama_shape():
    lines = [
        _sse({"choices": [{"delta": {"tool_calls": [
            {"index": 0, "function": {"name": "notes.", "arguments": ""}}]}}]}),
        _sse({"choices": [{"delta": {"tool_calls": [
            {"index": 0, "function": {"name": "save",
                                      "arguments": '{"text"'}}]}}]}),
        _sse({"choices": [{"delta": {"tool_calls": [
            {"index": 0, "function": {"arguments": ': "hi"}'}}]}}]}),
        _sse({"choices": [{"finish_reason": "tool_calls", "delta": {}}]}),
        "data: [DONE]",
    ]
    client = OpenAICompatClient("openrouter", api_key="k")
    client.session = _FakeSession(lines)
    chunks = list(client.chat_stream("m", [{"role": "user", "content": "hi"}]))
    tool_chunks = [c for c in chunks if c["message"].get("tool_calls")]
    assert len(tool_chunks) == 1
    call = tool_chunks[0]["message"]["tool_calls"][0]
    assert call["function"]["name"] == "notes.save"
    assert call["function"]["arguments"] == {"text": "hi"}


def test_chat_stream_sends_openai_payload():
    lines = [_sse({"choices": [{"finish_reason": "stop", "delta": {}}]}),
             "data: [DONE]"]
    session = _FakeSession(lines)
    client = OpenAICompatClient("openai", api_key="secret")
    client.session = session
    list(client.chat_stream(
        "gpt-4o-mini",
        [{"role": "user", "content": "hi"}],
        tools=[{"function": {"name": "t", "description": "", "parameters": {}}}],
        options={"temperature": 0.3},
    ))
    payload = session.payload
    assert payload["model"] == "gpt-4o-mini"
    assert payload["stream"] is True
    assert payload["temperature"] == 0.3
    assert payload["tools"][0]["type"] == "function"
    # The real session carries the API key header (the fake replaced it,
    # so build a fresh client to verify the header wiring).
    fresh = OpenAICompatClient("openai", api_key="secret")
    assert fresh.session.headers["Authorization"] == "Bearer secret"


def test_http_error_maps_to_ollama_error_with_status():
    class _ErrResp:
        status_code = 401

        def iter_lines(self):
            return iter([])

        @property
        def text(self):
            return "unauthorized"

    class _ErrSession:
        headers: dict = {}

        def post(self, *a, **k):
            return _ErrResp()

    client = OpenAICompatClient("openai", api_key="bad")
    client.session = _ErrSession()
    with pytest.raises(OllamaError) as exc:
        list(client.chat_stream("m", [{"role": "user", "content": "hi"}]))
    assert exc.value.status == 401


# ------------------------------------------------------ config properties


def test_settings_connectivity_and_provider_defaults(tmp_path):
    s = Settings(path=tmp_path / "config.json")
    assert s.connectivity_mode == "hybrid"
    assert s.provider == "ollama"
    assert s.local_model_required is True


def test_settings_connectivity_validated(tmp_path):
    s = Settings(path=tmp_path / "config.json")
    s.set("llm.connectivity", "bogus")
    assert s.connectivity_mode == "hybrid"
    s.set("llm.connectivity", "offline")
    assert s.connectivity_mode == "offline"


def test_local_model_required_by_mode_and_provider(tmp_path):
    s = Settings(path=tmp_path / "config.json")

    s.set("llm.provider", "ollama")
    s.set("llm.connectivity", "online")
    assert s.local_model_required is False  # pure online: cloud only
    s.set("llm.connectivity", "offline")
    assert s.local_model_required is True
    s.set("llm.connectivity", "hybrid")
    assert s.local_model_required is True

    s.set("llm.provider", "openai")
    assert s.local_model_required is True   # hybrid falls back to local ollama
    s.set("llm.connectivity", "online")
    assert s.local_model_required is False  # hosted provider, online-only
    s.set("llm.connectivity", "offline")
    assert s.local_model_required is False


def test_api_key_roundtrip(tmp_path):
    s = Settings(path=tmp_path / "config.json")
    assert s.api_key("groq") == ""
    s.set_api_key("groq", " gsk_test_123 ")
    assert s.api_key("groq") == "gsk_test_123"

    # Keys survive a restart without the user retyping them.
    reloaded = Settings(path=tmp_path / "config.json")
    assert reloaded.api_key("groq") == "gsk_test_123"

"""LLM providers — Ollama plus OpenAI-compatible cloud APIs.

``OpenAICompatClient`` speaks the OpenAI chat-completions wire format
(OpenAI, Groq, OpenRouter and Gemini's compatibility endpoint all use it) but
yields **Ollama-style** stream chunks (``{"message": {"content": ...}}``) so
``AgentRuntime`` and the rest of the app work with either client unchanged.
Tool calls are accumulated across deltas and emitted as one final synthetic
chunk in Ollama's shape.

Adding a provider is data-only: append an entry to ``PROVIDERS`` with its
OpenAI-compatible ``base_url``. ``fetch_models`` then gives the Settings UI
that provider's real model list.
"""

from __future__ import annotations

import json
from typing import Any, Iterator

import requests

from ollama.client import OllamaError


# Provider id -> metadata used by the wizard and Settings UI.
PROVIDERS: dict[str, dict[str, Any]] = {
    "ollama": {
        "label": "Ollama (local + Ollama Cloud)",
        "base_url": "",  # local server / ollama.com cloud — handled by OllamaClient
        "models": [],
        "needs_api_key": False,
        "online_only": False,
    },
    "openrouter": {
        "label": "OpenRouter",
        "base_url": "https://openrouter.ai/api/v1",
        "key_url": "https://openrouter.ai/keys",
        "models": [
            "openrouter/auto",
            "anthropic/claude-sonnet-4.5",
            "openai/gpt-4o-mini",
            "google/gemini-2.5-flash",
            "meta-llama/llama-3.3-70b-instruct",
            "deepseek/deepseek-chat",
        ],
        "needs_api_key": True,
        "online_only": True,
    },
    "groq": {
        "label": "Groq",
        "base_url": "https://api.groq.com/openai/v1",
        "key_url": "https://console.groq.com/keys",
        "models": [
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
            "openai/gpt-oss-120b",
            "openai/gpt-oss-20b",
            "qwen/qwen3-32b",
        ],
        "needs_api_key": True,
        "online_only": True,
    },
    "openai": {
        "label": "OpenAI",
        "base_url": "https://api.openai.com/v1",
        "key_url": "https://platform.openai.com/api-keys",
        "models": [
            "gpt-4o-mini",
            "gpt-4o",
            "gpt-4.1-mini",
            "gpt-4.1",
            "o4-mini",
        ],
        "needs_api_key": True,
        "online_only": True,
    },
    "gemini": {
        "label": "Google Gemini",
        # Gemini's OpenAI-compatibility endpoint: /models and
        # /chat/completions hang off this base, same as the others.
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "key_url": "https://aistudio.google.com/apikey",
        "models": [
            "gemini-2.5-flash",
            "gemini-2.5-pro",
            "gemini-2.0-flash",
        ],
        "needs_api_key": True,
        "online_only": True,
    },
}

# Ids a provider lists that cannot do chat with tools (embeddings, speech,
# image and moderation models). Filtered out of the model picker so users
# don't pick a model that will fail on the first request.
_NON_CHAT_MARKERS = (
    "embed", "whisper", "tts", "dall-e", "moderation", "transcribe",
    "realtime", "audio", "image", "sora", "rerank", "guard", "ocr",
)


def is_chat_model(model_id: str) -> bool:
    lowered = model_id.lower()
    return not any(marker in lowered for marker in _NON_CHAT_MARKERS)


def check_provider(provider: str, api_key: str = "", model: str = "",
                   timeout: float = 20.0) -> tuple[bool, str]:
    """Validate a provider's key and model without running a real turn.

    Hosted providers must authenticate (``/models``), and when ``model`` is
    given it is exercised with a single-token chat completion so a typo or an
    unavailable model is caught here rather than in the first conversation.
    Ollama checks reachability plus (for ``:cloud`` models) sign-in status.
    Returns ``(ok, human-readable message)``; never raises for expected
    problems such as a bad key or an unreachable host.
    """
    model = (model or "").strip()
    if provider == "ollama":
        from ollama.client import OllamaClient

        client = OllamaClient(timeout=timeout)
        if not client.ping():
            return False, f"Ollama is not reachable at {client.host}."
        if model.endswith("cloud"):
            state = client.probe_cloud(model, timeout=min(timeout, 10.0))
            if state == "ok":
                return True, f"Ollama Cloud is reachable and {model} is available."
            if state == "unauthorized":
                return False, "Not signed in to Ollama Cloud — run 'ollama signin'."
            return False, f"Could not reach the cloud model {model}."
        if not model:
            return True, f"Ollama is running at {client.host}."
        if client.model_installed(model):
            return True, f"{model} is installed."
        return False, (f"{model} is not installed — run 'ollama pull {model}'.")

    if not api_key.strip():
        return False, "Enter an API key first."
    client = OpenAICompatClient(provider, api_key=api_key, timeout=timeout)
    try:
        client.list_models()
    except OllamaError as exc:
        if exc.status in (401, 403):
            return False, f"{provider} rejected the API key."
        return False, f"Could not reach {provider}: {exc}"
    if not model:
        return True, f"The {provider} API key works."

    state, detail = client.probe_model(model)
    if state == "ok":
        return True, f"{model} answered on {provider}."
    if state == "unauthorized":
        return False, f"{provider} rejected the API key."
    if state == "missing":
        return False, f"{provider} has no model named '{model}'."
    return False, f"{provider} rejected the test request: {detail}"


def fetch_models(provider: str, api_key: str = "", timeout: float = 20.0) -> list[str]:
    """Return the provider's available chat model ids, sorted.

    Network call; callers should run it off the UI thread. Empty API key and
    unknown providers raise ``ValueError``/``OllamaError`` like the clients.
    """
    if provider == "ollama":
        from ollama.client import OllamaClient

        entries = OllamaClient(timeout=timeout).list_models()
        ids = [str(m.get("name") or "") for m in entries]
    else:
        entries = OpenAICompatClient(provider, api_key=api_key, timeout=timeout).list_models()
        ids = [str(m.get("id") or "") for m in entries]
    ids = [i for i in ids if i and is_chat_model(i)]
    # Gemini's listing may return "models/gemini-2.5-flash"; the OpenAI
    # endpoint wants the bare id.
    ids = [i.removeprefix("models/") for i in ids]
    return sorted(set(ids))


class OpenAICompatClient:
    """Minimal OpenAI chat-completions client with an Ollama-like surface.

    Implements exactly the parts of ``OllamaClient`` the app uses:
    ``ping``, ``list_models``, ``model_installed``, ``chat_stream``,
    ``unload_model``, ``generate_with_keep_alive`` (no-ops), and
    ``probe_cloud``. Errors raise ``OllamaError`` so existing handling
    (401 fallback, timeouts) keeps working.
    """

    def __init__(self, provider: str, api_key: str = "",
                 timeout: float = 120.0) -> None:
        meta = PROVIDERS.get(provider)
        if not meta or not meta["base_url"]:
            raise ValueError(f"Unknown OpenAI-compatible provider: {provider}")
        self.provider = provider
        self.base_url = meta["base_url"].rstrip("/")
        self.api_key = api_key.strip()
        self.timeout = timeout
        self.host = self.base_url  # log-message compatibility
        self.session = requests.Session()
        self.session.headers.update({
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        })

    # ------------------------------------------------------------- checking

    def ping(self) -> bool:
        try:
            resp = self.session.get(f"{self.base_url}/models", timeout=5.0)
            return resp.status_code == 200
        except requests.RequestException:
            return False

    def list_models(self) -> list[dict[str, Any]]:
        try:
            resp = self.session.get(f"{self.base_url}/models", timeout=self.timeout)
        except requests.RequestException as exc:
            raise OllamaError(f"{self.provider} unreachable: {exc}") from exc
        if resp.status_code >= 400:
            raise OllamaError(
                f"{self.provider} API error ({resp.status_code}): {resp.text[:300]}",
                resp.status_code)
        try:
            return resp.json().get("data", [])
        except ValueError as exc:
            raise OllamaError("Invalid response from provider") from exc

    def model_installed(self, name: str) -> bool:
        # Cloud models are always "installed"; auth problems surface at
        # request time as a 401 and are handled by the agent's fallback.
        return True

    def probe_cloud(self, model: str, timeout: float = 8.0) -> str:
        return "ok"

    def probe_model(self, model: str, timeout: float = 20.0) -> tuple[str, str]:
        """One-token chat to verify a key + model pair.

        Returns ``(state, detail)`` where state is ``ok``, ``unauthorized``,
        ``missing`` (404) or ``error``. Network failures are reported as
        ``error`` rather than raised so the Settings dialog can show them.
        """
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": "ping"}],
            "max_tokens": 1,
            "stream": False,
        }
        try:
            resp = self.session.post(f"{self.base_url}/chat/completions",
                                     data=json.dumps(payload), timeout=timeout)
        except requests.RequestException as exc:
            return "error", str(exc)
        if resp.status_code == 200:
            return "ok", ""
        detail = (resp.text or "")[:200].strip()
        if resp.status_code in (401, 403):
            return "unauthorized", detail
        if resp.status_code == 404:
            return "missing", detail
        if resp.status_code == 400 and "api key" in detail.lower():
            # Gemini reports an invalid key as 400 INVALID_ARGUMENT.
            return "unauthorized", detail
        return "error", detail

    # ----------------------------------------------------------------- chat

    def chat_stream(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        keep_alive: str | int | None = None,
        options: dict[str, Any] | None = None,
        timeout: float | None = None,
        think: bool | None = None,
    ) -> Iterator[dict[str, Any]]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": self._encode_messages(messages),
            "stream": True,
        }
        if tools:
            payload["tools"] = [self._encode_tool(t) for t in tools]
        temperature = (options or {}).get("temperature")
        if temperature is not None:
            payload["temperature"] = temperature
        yield from self._stream(payload, timeout or self.timeout)

    # ------------------------------------------------------------- internals

    @staticmethod
    def _encode_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Translate the app's Ollama-style history into OpenAI messages.

        Tool results must reference the ``tool_calls[].id`` of the assistant
        message that requested them, so ids are minted here and matched back
        by tool name. Sending a name as the id (the earlier behaviour) makes
        OpenAI/Groq reject the follow-up request with a 400.
        """
        out: list[dict[str, Any]] = []
        pending: list[tuple[str, str]] = []  # (name, call id) in call order
        for msg in messages:
            role = msg.get("role", "")
            if role == "assistant" and msg.get("tool_calls"):
                calls = []
                pending = []
                for i, call in enumerate(msg["tool_calls"]):
                    fn = call.get("function", {})
                    name = fn.get("name", "")
                    call_id = call.get("id") or f"call_{name or i}"
                    pending.append((name, call_id))
                    calls.append({
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": json.dumps(fn.get("arguments", {})),
                        },
                    })
                out.append({
                    "role": "assistant",
                    "content": msg.get("content") or None,
                    "tool_calls": calls,
                })
            elif role == "tool":
                name = msg.get("name", "")
                call_id = msg.get("tool_call_id", "")
                if not call_id:
                    for index, (pending_name, pending_id) in enumerate(pending):
                        if pending_name == name:
                            call_id = pending_id
                            pending.pop(index)
                            break
                if not call_id:
                    call_id = f"call_{name or 'tool'}"
                out.append({"role": "tool", "tool_call_id": call_id,
                            "content": msg.get("content", "")})
            else:
                out.append({"role": role, "content": msg.get("content", "")})
        return out

    @staticmethod
    def _encode_tool(schema: dict[str, Any]) -> dict[str, Any]:
        fn = schema.get("function", schema)
        return {"type": "function", "function": {
            "name": fn.get("name"),
            "description": fn.get("description", ""),
            "parameters": fn.get("parameters", {"type": "object", "properties": {}}),
        }}

    def _stream(self, payload: dict[str, Any], timeout: float):
        try:
            resp = self.session.post(f"{self.base_url}/chat/completions",
                                     data=json.dumps(payload), timeout=timeout,
                                     stream=True)
        except requests.exceptions.ReadTimeout as exc:
            raise OllamaError(
                f"{self.provider} timed out after {timeout}s: {exc}",
                timeout=True) from exc
        except requests.RequestException as exc:
            raise OllamaError(f"{self.provider} unreachable: {exc}") from exc
        if resp.status_code >= 400:
            raise OllamaError(
                f"{self.provider} API error ({resp.status_code}): {resp.text[:300]}",
                resp.status_code)

        tool_acc: dict[int, dict[str, Any]] = {}
        finish_reason = None
        for raw in resp.iter_lines():
            if not raw:
                continue
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8", errors="replace")
            line = raw.strip()
            if line.startswith("data:"):
                line = line[5:].strip()
            if not line or line == "[DONE]":
                continue
            try:
                data = json.loads(line)
            except ValueError:
                continue
            choices = data.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            delta = choice.get("delta") or {}
            content = delta.get("content") or ""
            thinking = delta.get("reasoning") or ""
            for tc in delta.get("tool_calls") or []:
                idx = tc.get("index", 0)
                acc = tool_acc.setdefault(idx, {"function": {"name": "",
                                                             "arguments": ""}})
                fn = tc.get("function") or {}
                if fn.get("id"):
                    acc["id"] = fn["id"]
                if fn.get("name"):
                    acc["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    acc["function"]["arguments"] += fn["arguments"]
            if choice.get("finish_reason"):
                finish_reason = choice["finish_reason"]
            if content or thinking:
                chunk: dict[str, Any] = {"message": {"content": content}}
                if thinking:
                    chunk["message"]["thinking"] = thinking
                yield chunk
        if tool_acc:
            calls = []
            for idx in sorted(tool_acc):
                acc = tool_acc[idx]
                args = acc["function"].get("arguments") or "{}"
                try:
                    parsed = json.loads(args) if args.strip() else {}
                except ValueError:
                    parsed = {}
                calls.append({"function": {"name": acc["function"]["name"],
                                           "arguments": parsed}})
            yield {"message": {"content": "", "tool_calls": calls}}
        if finish_reason == "tool_calls" and not tool_acc:
            raise OllamaError(
                f"{self.provider}: model requested tool calls but none were "
                "parsed from the stream")

    # -------------------------------------------------------------- memory

    def unload_model(self, name: str) -> None:
        pass  # nothing to unload on a hosted API

    def generate_with_keep_alive(self, name: str, keep_alive: str | int) -> None:
        pass


_FALLBACK_STATUSES = {401, 402, 403, 404, 408, 409, 429, 500, 502, 503, 504}


def _fallback_worthy(exc: OllamaError) -> bool:
    """True when another provider could plausibly answer instead.

    Timeouts are excluded: the model is reachable but slow, and silently
    hopping providers would hide that (and take twice as long).
    """
    if getattr(exc, "timeout", False):
        return False
    return exc.status is None or exc.status in _FALLBACK_STATUSES


class FallbackClient:
    """Retries a chat turn on another configured provider.

    A provider that fails **before emitting any text** (auth/key errors, 404
    for a retired model, rate limits, 5xx, DNS/connection failures) is skipped
    and the next configured provider answers the same turn. Once a stream has
    produced output the error is re-raised — restarting mid-sentence would
    duplicate speech or tool calls.

    Settings are never mutated: the failed provider is only skipped for this
    process (``reset_fallbacks``) and the user is notified through
    ``on_fallback(provider, model)``.
    """

    def __init__(self, provider: str, client, settings=None,
                 on_fallback=None) -> None:
        self.provider = provider
        self._primary = client
        self.settings = settings
        self.on_fallback = on_fallback
        self.host = getattr(client, "host", "")
        self._skip: set[str] = set()

    # ------------------------------------------------------------- candidates

    def _candidates(self, model: str):
        if self.provider not in self._skip:
            yield self.provider, model, self._primary
        if self.settings is None:
            return
        # The user's configured order (Settings → LLM → Fallback order).
        order = getattr(self.settings, "fallback_order", None) or list(PROVIDERS)
        for pid in order:
            meta = PROVIDERS.get(pid, {})
            if pid == self.provider or pid in self._skip:
                continue
            if not meta.get("needs_api_key"):
                continue
            key = self.settings.api_key(pid)
            if not key:
                continue
            candidate_model = next(iter(known_models(pid, self.settings)), "")
            if not candidate_model:
                continue
            yield (pid, candidate_model,
                   create_client(pid, api_key=key,
                                 timeout=self.settings.llm_timeout))

    # ------------------------------------------------------------------ chat

    def chat_stream(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        keep_alive: str | int | None = None,
        options: dict[str, Any] | None = None,
        timeout: float | None = None,
        think: bool | None = None,
    ) -> Iterator[dict[str, Any]]:
        last_error: OllamaError | None = None
        for provider, candidate_model, client in self._candidates(model):
            produced = False
            try:
                for chunk in client.chat_stream(
                    candidate_model, messages, tools=tools,
                    keep_alive=keep_alive, options=options, timeout=timeout,
                    think=think,
                ):
                    produced = True
                    yield chunk
            except OllamaError as exc:
                last_error = exc
                if self.settings is not None:
                    self.settings.record_provider_error(provider, str(exc))
                if produced or not _fallback_worthy(exc):
                    raise
                self._skip.add(provider)
                continue
            if provider != self.provider:
                # Keep answering on the healthy provider for this session.
                self._skip.add(self.provider)
                if self.on_fallback:
                    self.on_fallback(provider, candidate_model)
            return
        raise last_error or OllamaError("No LLM provider is available.")

    # ---------------------------------------------------- client surface

    def reset_fallbacks(self) -> None:
        self._skip.clear()

    def ping(self) -> bool:
        return self._primary.ping()

    def list_models(self) -> list[dict[str, Any]]:
        return self._primary.list_models()

    def model_info(self, name: str) -> dict[str, Any]:
        """Delegate: dependency checks ask the primary client for details."""
        return self._primary.model_info(name)

    def model_installed(self, name: str) -> bool:
        return self._primary.model_installed(name)

    def probe_cloud(self, model: str, timeout: float = 8.0) -> str:
        return "ok"

    def unload_model(self, name: str) -> None:
        self._primary.unload_model(name)

    def generate_with_keep_alive(self, name: str, keep_alive: str | int) -> None:
        self._primary.generate_with_keep_alive(name, keep_alive)


def create_client(provider: str, api_key: str = "",
                  host: str = "http://127.0.0.1:11434",
                  timeout: float = 120.0):
    """Build a chat client from explicit values (no settings object)."""
    if provider == "ollama":
        from ollama.client import OllamaClient

        return OllamaClient(host, timeout=timeout)
    return OpenAICompatClient(provider, api_key=api_key, timeout=timeout)


def build_client(provider: str, settings=None):
    """Create the right chat client for ``provider``.

    Ollama keeps using the local-server client; everything else talks to the
    provider's OpenAI-compatible endpoint with the stored API key.
    """
    host = settings.llm_host if settings else "http://127.0.0.1:11434"
    timeout = settings.llm_timeout if settings else 120.0
    api_key = settings.api_key(provider) if settings else ""
    return create_client(provider, api_key=api_key, host=host, timeout=timeout)


def known_models(provider: str, settings=None) -> list[str]:
    """Model ids to show before a live listing arrives.

    Curated defaults first (they are known-good for chat), then anything the
    user previously fetched, so a restarted app still offers the full list.
    """
    meta = PROVIDERS.get(provider) or {}
    cached = settings.provider_models(provider) if settings is not None else []
    seen: list[str] = []
    for model in list(meta.get("models") or []) + list(cached or []):
        if model and model not in seen:
            seen.append(model)
    return seen

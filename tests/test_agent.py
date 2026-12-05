import json
import threading
import time

from app.events import EventBus
from ollama.agent import AgentRuntime
from ollama.client import OllamaError
from ollama.model_router import ModelRouter
from ollama.resource_manager import LLMResourceManager
from response.processor import ResponseProcessor
from tools.registry import Tool, ToolContext, ToolRegistry


class FakeClient:
    def __init__(self, script):
        self.script = script  # list of chunk lists per chat_stream call
        self.chat_calls = 0
        self.unloaded = []
        self.warmed = []
        self.installed = {"qwen3.5:4b", "qwen3.5:9b"}
        self.think_values = []
        self.options_seen = []
        self.prompts = []
        self.tools_seen = []

    def chat_stream(self, model, messages, tools=None, keep_alive=None,
                    options=None, think=None):
        self.think_values.append(think)
        self.options_seen.append(options or {})
        self.prompts.append(messages)
        self.tools_seen.append(tools or [])
        chunks = self.script[self.chat_calls]
        self.chat_calls += 1
        return iter(chunks)

    def unload_model(self, name):
        self.unloaded.append(name)

    def generate_with_keep_alive(self, name, keep_alive):
        self.warmed.append(name)

    def model_installed(self, name):
        return name in self.installed

    def model_info(self, name):
        return {}


def make_agent(script):
    bus = EventBus()
    client = FakeClient(script)
    resources = LLMResourceManager(client, "qwen3.5:4b", "qwen3.5:9b",
                                   keep_alive="10m", bus=bus, ram_provider=lambda: 12.0)
    context = ToolContext()
    registry = ToolRegistry(context)
    registry.register(
        Tool(
            name="open_application",
            description="open an app",
            parameters={"type": "object",
                        "properties": {"name": {"type": "string"}},
                        "required": ["name"]},
            handler=lambda name, _ctx: {"success": True, "output": "opened"},
        )
    )
    return AgentRuntime(client, ModelRouter("qwen3.5:4b", "qwen3.5:9b"),
                        resources, registry, ResponseProcessor(), bus=bus)


class FakeSettings:
    def __init__(self, agent="Luna", user="", local_model="qwen3.5:4b", **overrides):
        self._agent = agent
        self._user = user
        self._local_model = local_model
        self._overrides = overrides

    @property
    def agent_name(self):
        return self._agent

    @property
    def user_name(self):
        return self._user

    @property
    def local_model(self):
        return self._local_model

    def get(self, key, default=None):
        return self._overrides.get(key, default)


def test_system_prompt_uses_agent_and_user_names():
    agent = make_agent([[]])
    agent.settings = FakeSettings(agent="Jarvis", user="Alex")
    prompt = agent.build_system_prompt()
    assert "You are Jarvis" in prompt
    assert "Alex" in prompt


def test_system_prompt_without_user_name():
    agent = make_agent([[]])
    agent.settings = FakeSettings(agent="Luna", user="")
    prompt = agent.build_system_prompt()
    assert "You are Luna" in prompt
    assert "user's name is" not in prompt


def test_cloud_401_falls_back_to_local_model():
    class AuthFailingClient(FakeClient):
        def __init__(self, script):
            super().__init__(script)
            self.cloud_attempts = 0

        def chat_stream(self, model, messages, tools=None, keep_alive=None,
                        options=None, think=None):
            if model.endswith("cloud"):
                self.cloud_attempts += 1
                raise OllamaError('Ollama chat error (401): {"error":"Unauthorized"}', 401)
            return super().chat_stream(model, messages, tools=tools,
                                       keep_alive=keep_alive, options=options)

    bus = EventBus()
    script = [[{"message": {"content": "Done."}}], [{"message": {"content": "ok"}}]]
    client = AuthFailingClient(script)
    resources = LLMResourceManager(client, "deepseek-v4-flash:cloud", "deepseek-v4-flash:cloud",
                                   keep_alive="10m", bus=bus, ram_provider=lambda: 12.0)
    registry = ToolRegistry(ToolContext())
    agent = AgentRuntime(
        client, ModelRouter("deepseek-v4-flash:cloud", "deepseek-v4-flash:cloud"),
        resources, registry, ResponseProcessor(), bus=bus,
        settings=FakeSettings(agent="Luna", user="", local_model="qwen3.5:4b"),
    )

    # First utterance: cloud 401 -> retried on the local model.
    assert agent.run("hi") == "Done."
    assert client.cloud_attempts == 1
    assert agent._cloud_unavailable is True

    # Second utterance: goes straight to the local model, no new 401.
    assert agent.run("again") == "ok"
    assert client.cloud_attempts == 1


def test_plain_response_streams_sentences():
    script = [[
        {"message": {"content": "Sure. "}},
        {"message": {"content": "I'll open Chrome for you."}},
        {"message": {"content": ""}},
    ]]
    agent = make_agent(script)
    sentences = []
    result = agent.run("open chrome", on_sentence=sentences.append)
    assert result == "Sure. I'll open Chrome for you."
    assert sentences == ["Sure.", "I'll open Chrome for you."]


def test_tool_call_loop():
    script = [
        # First turn: tool call, no content.
        [{
            "message": {
                "content": "",
                "tool_calls": [{
                    "function": {"name": "open_application", "arguments": {"name": "notepad"}},
                }],
            }
        }],
        # Second turn: final text.
        [{"message": {"content": "Done. It's open."}}],
    ]
    agent = make_agent(script)
    result = agent.run("open notepad")
    assert "open" in result.lower()
    # Two chat turns: the tool call, then the final response.
    assert agent.client.chat_calls == 2


def test_tool_args_string_arguments():
    script = [
        [{
            "message": {
                "content": "",
                "tool_calls": [{
                    "function": {"name": "open_application",
                                 "arguments": json.dumps({"name": "calc"})},
                }],
            }
        }],
        [{"message": {"content": "Done."}}],
    ]
    agent = make_agent(script)
    result = agent.run("open calculator")
    assert agent.client.chat_calls == 2
    assert "Done" in result


def test_empty_final_response_returns_brief():
    script = [
        [{"message": {"content": ""}}],
    ]
    agent = make_agent(script)
    result = agent.run("hello")
    assert result == "Done."


def test_thinking_only_reply_is_not_silent_done():
    # A reasoning model that streams only ``thinking`` (no content) must not
    # fall back to a silent "Done." — and its reasoning must never be spoken.
    script = [[
        {"message": {"content": "", "thinking": "The user asked for help. "
                                                     "I should call a tool but no "
                                                     "tool is needed. "}},
        {"message": {"content": "", "thinking": "Still reasoning... "}},
        {"message": {"content": ""}},
    ]]
    agent = make_agent(script)
    sentences = []
    result = agent.run("help me", on_sentence=sentences.append)
    assert result != "Done."
    assert "reply" in result.lower()
    # Reasoning is tracked internally but never spoken or returned.
    assert sentences == []
    assert "tool is needed" not in result


def test_mixed_thinking_and_content_speaks_content_only():
    script = [[
        {"message": {"content": "", "thinking": "internal reasoning here "}},
        {"message": {"content": "Sure. ", "thinking": "more reasoning "}},
        {"message": {"content": "I'll do that."}},
    ]]
    agent = make_agent(script)
    sentences = []
    result = agent.run("do the thing", on_sentence=sentences.append)
    assert result == "Sure. I'll do that."
    assert sentences == ["Sure.", "I'll do that."]
    assert "reasoning" not in result


def test_turns_are_serialized_across_threads():
    """A phone turn asked mid-reply must queue, not interleave tool calls."""

    class SlowClient(FakeClient):
        def __init__(self):
            super().__init__([
                [{"message": {"content": "first answer"}}],
                [{"message": {"content": "second answer"}}],
            ])
            self.active = 0
            self.peak = 0
            self.guard = threading.Lock()

        def chat_stream(self, model, messages, tools=None, keep_alive=None,
                        options=None, think=None):
            with self.guard:
                self.active += 1
                self.peak = max(self.peak, self.active)
            try:
                time.sleep(0.15)
                return super().chat_stream(model, messages, tools=tools,
                                           keep_alive=keep_alive, options=options)
            finally:
                with self.guard:
                    self.active -= 1

    agent = make_agent([[]])
    slow = SlowClient()
    agent.client = slow

    results: list[str] = []
    barrier = threading.Barrier(2)

    def worker(text: str) -> None:
        barrier.wait(timeout=5)
        results.append(agent.run(text))

    threads = [threading.Thread(target=worker, args=(text,))
               for text in ("desktop question", "phone question")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert sorted(results) == ["first answer", "second answer"]
    assert slow.peak == 1        # never two turns inside the agent at once
    assert slow.active == 0
    assert agent.busy is False


def test_voice_turns_disable_reasoning_by_default():
    # A CPU running Qwen3.5 spent ~100 s of hidden chain-of-thought before the
    # first spoken word, so voice turns must ask for thinking off.
    agent = make_agent([[{"message": {"content": "Hi."}}]])
    agent.settings = FakeSettings()
    agent.run("hi")
    assert agent.client.think_values == [False]


def test_thinking_setting_can_be_enabled():
    agent = make_agent([[{"message": {"content": "Hi."}}]])
    agent.settings = FakeSettings(**{"llm.thinking": True})
    agent.run("hi")
    assert agent.client.think_values == [True]


def test_reply_generation_is_capped():
    agent = make_agent([[{"message": {"content": "Hi."}}]])
    agent.settings = FakeSettings(**{"llm.max_reply_tokens": 96})
    agent.run("hi")
    options = agent.client.options_seen[0]
    assert options["num_predict"] == 96
    assert options["num_ctx"] == 4096


def test_reply_cap_can_be_disabled():
    agent = make_agent([[{"message": {"content": "Hi."}}]])
    agent.settings = FakeSettings(**{"llm.max_reply_tokens": 0})
    agent.run("hi")
    assert "num_predict" not in agent.client.options_seen[0]


def test_system_prompt_asks_for_short_spoken_answers():
    agent = make_agent([[]])
    agent.settings = FakeSettings()
    prompt = agent.build_system_prompt()
    assert "one or two short spoken sentences" in prompt
    assert "Never read out long lists" in prompt


def test_warm_up_loads_the_model_without_running_a_turn():
    agent = make_agent([[{"message": {"content": "hi"}}]])
    agent.settings = FakeSettings()

    assert agent.warm_up() is True

    # Loading the weights early is the only pre-pay that helps: Ollama's
    # prompt cache is keyed on the exact prompt, so it cannot be primed for a
    # message that has not arrived yet.
    assert agent.client.warmed == ["qwen3.5:4b"]
    assert agent.client.chat_calls == 0
    assert agent.busy is False


def test_warm_up_failure_is_not_fatal():
    class BrokenClient(FakeClient):
        def generate_with_keep_alive(self, name, keep_alive):
            raise OllamaError("ollama is down")

    agent = make_agent([[{"message": {"content": "Hi."}}]])
    agent.client = BrokenClient([[]])
    agent.resources.client = agent.client  # prepare() goes through resources
    agent.settings = FakeSettings()
    assert agent.warm_up() is False


def test_conversational_turn_sends_no_tool_schemas():
    agent = make_agent([[{"message": {"content": "Hi!"}}]])
    agent.settings = FakeSettings()
    agent.run("Hello, how are you?")
    assert agent.client.options_seen  # a turn did happen
    # The single registered tool is an app launcher; a greeting matches it.
    # "open_application" triggers on open/launch/app, none of which appear.
    assert agent.client.tools_seen[0] == []

# ------------------------------------------------- conversation continuity


def test_previous_turn_is_included_as_compact_context():
    script = [
        # turn 1: call the tool, then confirm
        [{"message": {"content": "", "tool_calls": [{
            "function": {"name": "open_application", "arguments": {"name": "chrome"}},
        }]}}],
        [{"message": {"content": "Opening Chrome."}}],
        # turn 2
        [{"message": {"content": "Searching YouTube."}}],
    ]
    agent = make_agent(script)
    agent.settings = FakeSettings()
    agent.run("open chrome")
    agent.run("search marjava song on youtube")

    system_text = "\n".join(
        m["content"] for m in agent.client.prompts[-1] if m["role"] == "system"
    )
    assert "Earlier conversation" in system_text
    assert "open chrome" in system_text.lower()
    assert "Opening Chrome." in system_text
    # Tool/action lines are deliberately absent: they push weaker models to
    # assume the action already happened instead of calling the tool again.
    assert "open_application(" not in system_text


def test_history_is_bounded_to_the_character_budget():
    script = [[{"message": {"content": f"reply {i} " + "x" * 300}}]
              for i in range(5)]
    agent = make_agent(script)
    agent.settings = FakeSettings(**{
        "llm.history_turns": 10,
        "llm.history_max_chars": 200,
    })
    for i in range(5):
        agent.run(f"question {i} " + "y" * 300)

    system_text = "\n".join(
        m["content"] for m in agent.client.prompts[-1] if m["role"] == "system"
    )
    history = system_text.split("Earlier conversation", 1)[1]
    assert len(history) < 400          # compacted, not the full conversation
    assert "question 3" in history     # most recent completed turn is kept
    assert "question 0" not in history # oldest turns are dropped


def test_history_can_be_disabled():
    script = [[{"message": {"content": "first"}}],
              [{"message": {"content": "second"}}]]
    agent = make_agent(script)
    agent.settings = FakeSettings(**{"llm.history_turns": 0})
    agent.run("one")
    agent.run("two")
    system_text = "\n".join(
        m["content"] for m in agent.client.prompts[-1] if m["role"] == "system"
    )
    assert "Earlier conversation" not in system_text

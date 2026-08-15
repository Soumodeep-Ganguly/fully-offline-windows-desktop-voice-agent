import json

from app.events import EventBus
from ollama.agent import AgentRuntime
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
        self.installed = {"nexuz/qwen3.5-agent:4b", "qwen3.5:9b"}

    def chat_stream(self, model, messages, tools=None, keep_alive=None, options=None):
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
    resources = LLMResourceManager(client, "nexuz/qwen3.5-agent:4b", "qwen3.5:9b",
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
    return AgentRuntime(client, ModelRouter("nexuz/qwen3.5-agent:4b", "qwen3.5:9b"),
                        resources, registry, ResponseProcessor(), bus=bus)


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

"""Tests for executing tools discovered through Home Assistant's LLM API."""

from types import SimpleNamespace
from typing import Any

from custom_components.extended_openai_conversation.entity import (
    ExtendedOpenAIBaseLLMEntity,
    _fallback_llm_context,
    _tool_result_data,
)
from homeassistant.components import conversation
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import llm


class _FakeTool(llm.Tool):
    """LLM API tool returning a fixed value or raising."""

    name = "fake_tool"
    description = "Fake tool"

    def __init__(self, result: Any = None, error: Exception | None = None) -> None:
        self._result = result
        self._error = error
        self.seen_context: llm.LLMContext | None = None

    async def async_call(self, hass, tool_input, llm_context):
        self.seen_context = llm_context
        if self._error:
            raise self._error
        return self._result


async def _run(tool: _FakeTool) -> conversation.ToolResultContent:
    entity = SimpleNamespace(
        hass=None,
        entity_id="conversation.test",
        _LLM_API_TOOL_RESULT_MAX_LENGTH=10_000,
    )
    tool_input = llm.ToolInput(tool_name="fake_tool", tool_args={}, id="call_1")
    return await ExtendedOpenAIBaseLLMEntity._execute_llm_api_tool(
        entity, tool, tool_input, None
    )


def test_fallback_llm_context_builds() -> None:
    """The fallback context is valid on the running HA version."""
    context = _fallback_llm_context()
    assert isinstance(context, llm.LLMContext)
    assert context.device_id is None


async def test_dict_result() -> None:
    """A plain dict result is wrapped in a ToolResultContent."""
    tool = _FakeTool(result={"result": "done"})
    content = await _run(tool)

    assert isinstance(content, conversation.ToolResultContent)
    assert content.tool_call_id == "call_1"
    assert _tool_result_data(content) == {"result": "done"}
    assert isinstance(tool.seen_context, llm.LLMContext)


async def test_tool_result_object() -> None:
    """An llm.ToolResult (HA 2026.10+) is unwrapped before stringifying."""
    content = await _run(_FakeTool(result=llm.ToolResult(data={"result": "done"})))
    assert _tool_result_data(content) == {"result": "done"}


async def test_error_becomes_result() -> None:
    """A HomeAssistantError is returned to the model as an error result."""
    content = await _run(_FakeTool(error=HomeAssistantError("boom")))
    assert _tool_result_data(content) == {"result": "{'error': 'boom'}"}

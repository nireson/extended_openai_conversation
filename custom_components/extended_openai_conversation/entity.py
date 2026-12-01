"""Base entity for Extended OpenAI Conversation."""

from __future__ import annotations

from collections.abc import AsyncGenerator
import dataclasses
import json
import logging
from typing import TYPE_CHECKING, Any

from openai import AsyncClient, AsyncStream
from openai.types.chat import (
    ChatCompletionAssistantMessageParam,
    ChatCompletionChunk,
    ChatCompletionMessageParam,
    ChatCompletionToolParam,
)
import orjson
import voluptuous as vol
from voluptuous_openapi import convert

from homeassistant.components import conversation
from homeassistant.config_entries import ConfigSubentry
from homeassistant.exceptions import HomeAssistantError, TemplateError
from homeassistant.helpers import device_registry as dr, llm, template
from homeassistant.helpers.entity import Entity
from homeassistant.util import slugify

from .const import (
    CONF_CHAT_MODEL,
    CONF_CONTEXT_THRESHOLD,
    CONF_CONTEXT_TRUNCATE_STRATEGY,
    CONF_EXTRA_BODY,
    CONF_MAX_FUNCTION_CALLS_PER_CONVERSATION,
    CONF_MAX_TOKENS,
    CONF_REASONING_EFFORT,
    CONF_SERVICE_TIER,
    CONF_SHORTEN_TOOL_CALL_ID,
    CONF_TEMPERATURE,
    CONF_TOP_P,
    DEFAULT_CHAT_MODEL,
    DEFAULT_CONTEXT_THRESHOLD,
    DEFAULT_CONTEXT_TRUNCATE_STRATEGY,
    DEFAULT_EXTRA_BODY,
    DEFAULT_MAX_FUNCTION_CALLS_PER_CONVERSATION,
    DEFAULT_MAX_TOKENS,
    DEFAULT_REASONING_EFFORT,
    DEFAULT_SERVICE_TIER,
    DEFAULT_SHORTEN_TOOL_CALL_ID,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_P,
    DOMAIN,
)
from .exceptions import FunctionNotFound, ParseArgumentsFailed, TokenLengthExceededError
from .functions import get_function
from .helpers import get_model_config

if TYPE_CHECKING:
    from . import ExtendedOpenAIConfigEntry

_LOGGER = logging.getLogger(__name__)

# Max number of back and forth with the LLM to generate a response
MAX_TOOL_ITERATIONS = 20


def _tool_result_data(content: conversation.ToolResultContent) -> Any:
    """Return the data of a tool result across Home Assistant versions.

    Home Assistant 2026.10 replaced ``ToolResultContent.tool_result`` with
    ``ToolResultContent.result`` (an ``llm.ToolResult``) and deprecated the old
    attribute.
    """
    result = getattr(content, "result", None)
    if result is not None:
        return result.data
    return content.tool_result


def _fallback_llm_context() -> llm.LLMContext:
    """Build a default LLMContext across Home Assistant versions.

    Newer Home Assistant releases removed ``LLMContext.user_prompt``; pass it
    only where the dataclass still defines it.
    """
    kwargs: dict[str, Any] = {
        "platform": DOMAIN,
        "context": None,
        "language": "en",
        "assistant": conversation.DOMAIN,
        "device_id": None,
    }
    if "user_prompt" in {f.name for f in dataclasses.fields(llm.LLMContext)}:
        kwargs["user_prompt"] = None
    return llm.LLMContext(**kwargs)


def _make_tool_result_content(
    agent_id: str, tool_call_id: str, tool_name: str, data: dict[str, Any]
) -> conversation.ToolResultContent:
    """Build a ToolResultContent across Home Assistant versions.

    Home Assistant 2026.10 requires ``result=llm.ToolResult(...)`` and no longer
    accepts the ``tool_result`` keyword.
    """
    if hasattr(llm, "ToolResult"):
        return conversation.ToolResultContent(
            agent_id=agent_id,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            result=llm.ToolResult(data=data),
        )
    # Home Assistant before 2026.10
    return conversation.ToolResultContent(  # type: ignore[call-arg]
        agent_id=agent_id,
        tool_call_id=tool_call_id,
        tool_name=tool_name,
        tool_result=data,
    )


def _shorten_tool_call_id(tool_call_id: str) -> str:
    """Shorten tool call ID to exactly 9 alphanumeric characters as Mistral requires."""
    import hashlib

    return hashlib.sha256(tool_call_id.encode()).hexdigest()[:9]


def _adjust_schema(schema: dict[str, Any]) -> None:
    """Adjust the schema to be compatible with OpenAI API."""
    if schema["type"] == "object":
        schema.setdefault("strict", True)
        schema.setdefault("additionalProperties", False)
        if "properties" not in schema:
            return

        if "required" not in schema:
            schema["required"] = []

        # Ensure all properties are required
        for prop, prop_info in schema["properties"].items():
            _adjust_schema(prop_info)
            if prop not in schema["required"]:
                prop_info["type"] = [prop_info["type"], "null"]
                schema["required"].append(prop)

    elif schema["type"] == "array":
        if "items" not in schema:
            return

        _adjust_schema(schema["items"])


def _format_structured_output(
    schema: vol.Schema, llm_api: llm.APIInstance | None
) -> dict[str, Any]:
    """Format the schema to be compatible with OpenAI API."""
    result: dict[str, Any] = convert(
        schema,
        custom_serializer=(
            llm_api.custom_serializer if llm_api else llm.selector_serializer
        ),
    )

    _adjust_schema(result)

    return result


def _convert_content_to_param(
    chat_content: list[conversation.Content],
    shorten_tool_call_id: bool = False,
) -> list[ChatCompletionMessageParam]:
    """Convert chat log content to OpenAI message format."""
    messages: list[ChatCompletionMessageParam] = []

    for content in chat_content:
        if content.role == "system":
            messages.append({"role": "system", "content": content.content})
        elif content.role == "user":
            messages.append({"role": "user", "content": content.content})
        elif content.role == "assistant":
            msg: ChatCompletionAssistantMessageParam = {"role": "assistant"}
            if content.content:
                msg["content"] = content.content
            if content.tool_calls:
                msg["tool_calls"] = [
                    {
                        "id": _shorten_tool_call_id(tool_call.id)
                        if shorten_tool_call_id
                        else tool_call.id,
                        "type": "function",
                        "function": {
                            "name": tool_call.tool_name,
                            "arguments": json.dumps(tool_call.tool_args),
                        },
                    }
                    for tool_call in content.tool_calls
                ]
            # Some OpenAI-compatible APIs (like Mistral) reject empty tool_calls arrays
            # Remove tool_calls field if it's an empty array to maintain compatibility
            if msg.get("tool_calls") == []:
                msg.pop("tool_calls", None)
            messages.append(msg)
        elif content.role == "tool_result":
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": _shorten_tool_call_id(content.tool_call_id)
                    if shorten_tool_call_id
                    else content.tool_call_id,
                    "content": orjson.dumps(_tool_result_data(content)).decode(),
                }
            )

    return messages


class ExtendedOpenAIBaseLLMEntity(Entity):
    """Extended OpenAI base entity."""

    _attr_has_entity_name = True
    _attr_name = None

    def __init__(
        self, entry: ExtendedOpenAIConfigEntry, subentry: ConfigSubentry
    ) -> None:
        """Initialize the entity."""
        self.entry = entry
        self.subentry = subentry
        self._attr_unique_id = subentry.subentry_id
        self._attr_device_info = dr.DeviceInfo(
            identifiers={(DOMAIN, subentry.subentry_id)},
            name=subentry.title,
            manufacturer="OpenAI",
            model=subentry.data.get(CONF_CHAT_MODEL, DEFAULT_CHAT_MODEL),
            entry_type=dr.DeviceEntryType.SERVICE,
        )

    @property
    def _client(self) -> AsyncClient:
        """Return the OpenAI client."""
        return self.entry.runtime_data

    async def _async_handle_chat_log(
        self,
        chat_log: conversation.ChatLog,
        function_tools: list[dict[str, Any]],
        exposed_entities: list[dict[str, Any]],
        llm_context: llm.LLMContext | None = None,
        structure_name: str | None = None,
        structure: vol.Schema | None = None,
    ) -> None:
        """Generate an answer for the chat log with streaming support."""
        options = self.subentry.data
        model = options.get(CONF_CHAT_MODEL, DEFAULT_CHAT_MODEL)
        max_function_calls = options.get(
            CONF_MAX_FUNCTION_CALLS_PER_CONVERSATION,
            DEFAULT_MAX_FUNCTION_CALLS_PER_CONVERSATION,
        )
        shorten_tool_call_id = options.get(
            CONF_SHORTEN_TOOL_CALL_ID,
            DEFAULT_SHORTEN_TOOL_CALL_ID,
        )

        # Get model-specific configuration
        model_config = get_model_config(model)

        messages = _convert_content_to_param(chat_log.content, shorten_tool_call_id)

        # Build functions list from custom functions
        tools: list[ChatCompletionToolParam] = [
            ChatCompletionToolParam(
                type="function",
                function=func_spec["spec"],
            )
            for func_spec in function_tools
        ]

        # Discover and merge tools registered via Home Assistant's LLM API.
        #
        # Other integrations (e.g., mcp_client) register tool providers with
        # ``llm.async_register_api()``.  We query all registered APIs, convert
        # their tool schemas to the OpenAI function-calling format, and append
        # them to the tools list.  YAML-defined tools take priority: if a YAML
        # tool and an LLM API tool share the same name, the LLM API tool is
        # skipped.  Tool execution is routed in the dispatch loop below.
        #
        # The system prompt is saved and restored before discovery because
        # _discover_llm_api_tools appends api_prompt text to it.  If the
        # caller retries (via retry_with_backoff), this method runs again
        # and we must not accumulate duplicate prompts.
        llm_api_tools: dict[str, llm.Tool] = {}
        yaml_tool_names = {f["spec"]["name"] for f in function_tools}
        original_system_content = chat_log.content[0].content

        try:
            llm_api_tools = await self._discover_llm_api_tools(
                chat_log,
                tools,
                yaml_tool_names,
                llm_context,
            )
        except Exception:
            # Restore the system prompt on failure so it is not left in a
            # partially modified state.
            chat_log.content[0] = conversation.SystemContent(
                content=original_system_content
            )
            _LOGGER.warning(
                "Failed to discover LLM API tools, continuing without them",
                exc_info=True,
            )

        # Build API parameters based on model configuration
        api_kwargs: dict[str, Any] = {
            "model": model,
            "stream": True,
            "stream_options": {"include_usage": True},
        }

        # Add token limit parameter based on model support
        max_tokens = options.get(CONF_MAX_TOKENS, DEFAULT_MAX_TOKENS)
        if model_config["supports_max_completion_tokens"]:
            api_kwargs["max_completion_tokens"] = max_tokens
        elif model_config["supports_max_tokens"]:
            api_kwargs["max_tokens"] = max_tokens

        # Add top_p if supported
        if model_config["supports_top_p"]:
            api_kwargs["top_p"] = options.get(CONF_TOP_P, DEFAULT_TOP_P)

        # Add temperature if supported
        if model_config["supports_temperature"]:
            api_kwargs["temperature"] = options.get(
                CONF_TEMPERATURE, DEFAULT_TEMPERATURE
            )

        # Add reasoning_effort if supported (o1, o3, o4, gpt-5 models)
        if model_config.get("supports_reasoning_effort"):
            api_kwargs["reasoning_effort"] = options.get(
                CONF_REASONING_EFFORT, DEFAULT_REASONING_EFFORT
            )

        # Add service_tier if supported (o3, o4, gpt-5 models)
        if model_config.get("supports_service_tier"):
            api_kwargs["service_tier"] = options.get(
                CONF_SERVICE_TIER, DEFAULT_SERVICE_TIER
            )

        # Add extra_body if configured — passthrough for OpenAI-compatible
        # backends that accept extra request-body fields (ollama, llama.cpp,
        # vLLM, LM Studio, etc.). E.g. {"chat_template_kwargs":
        # {"enable_thinking": false}} to disable Qwen3 reasoning, or
        # {"cache_prompt": true} for llama.cpp prompt caching. Value is a
        # Jinja-templatable JSON string; empty string disables.
        extra_body_raw = options.get(CONF_EXTRA_BODY, DEFAULT_EXTRA_BODY) or ""
        if extra_body_raw.strip():
            try:
                rendered = template.Template(extra_body_raw, self.hass).async_render(
                    parse_result=False
                )
                if rendered.strip():
                    api_kwargs["extra_body"] = json.loads(rendered)
            except (TemplateError, json.JSONDecodeError) as err:
                _LOGGER.warning("Invalid extra_body for %s, ignoring: %s", model, err)

        # Add structured output format if provided
        if structure is not None:
            api_kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": slugify(structure_name),
                    "strict": True,
                    "schema": _format_structured_output(structure, chat_log.llm_api),
                },
            }

        # Add tools if available
        tool_kwargs: dict[str, Any] = {}
        if tools:
            tool_kwargs["tools"] = tools
            tool_kwargs["tool_choice"] = "auto"

        # To prevent infinite loops, we limit the number of iterations
        for n_requests in range(MAX_TOOL_ITERATIONS):
            # Update tool_choice based on function call count
            # -1 means unlimited function calls
            if tools and 0 <= max_function_calls <= n_requests:
                tool_kwargs["tool_choice"] = "none"

            _LOGGER.info("Prompt for %s: %s", model, json.dumps(messages))

            stream = await self._client.chat.completions.create(
                messages=messages,
                **api_kwargs,
                **tool_kwargs,
            )

            # Process stream and collect tool calls
            pending_tool_calls: list[llm.ToolInput] = []

            async for content in chat_log.async_add_delta_content_stream(
                self.entity_id, self._transform_stream(chat_log, stream)
            ):
                if (
                    isinstance(content, conversation.AssistantContent)
                    and content.tool_calls
                ):
                    pending_tool_calls.extend(content.tool_calls)

            if pending_tool_calls:
                _LOGGER.info("Response Tool Calls %s", pending_tool_calls)

            # Execute custom functions
            for tool_input in pending_tool_calls:
                # Check YAML function tools first (user-defined take priority)
                function_tool = next(
                    (
                        f
                        for f in (function_tools)
                        if f["spec"]["name"] == tool_input.tool_name
                    ),
                    None,
                )

                if function_tool is not None:
                    tool_result_content = await self._execute_function_tool(
                        function_tool,
                        tool_input,
                        llm_context,
                        exposed_entities,
                    )
                elif tool_input.tool_name in llm_api_tools:
                    tool_result_content = await self._execute_llm_api_tool(
                        llm_api_tools[tool_input.tool_name],
                        tool_input,
                        llm_context,
                    )
                else:
                    raise FunctionNotFound(tool_input.tool_name)

                chat_log.async_add_assistant_content_without_tools(tool_result_content)

            # Update messages for next iteration
            messages = _convert_content_to_param(chat_log.content, shorten_tool_call_id)

            # Check if we need to continue (if there are pending tool results)
            if not chat_log.unresponded_tool_results:
                break

    async def _transform_stream(
        self,
        chat_log: conversation.ChatLog,
        result: AsyncStream[ChatCompletionChunk],
    ) -> AsyncGenerator[
        conversation.AssistantContentDeltaDict | conversation.ToolResultContentDeltaDict
    ]:
        """Transform OpenAI stream to Home Assistant format."""
        current_tool_calls: dict[int, dict[str, Any]] = {}
        first_chunk = True

        async for chunk in result:
            _LOGGER.debug("Received chunk: %s", chunk)

            # Signal new assistant message on first chunk
            if first_chunk:
                yield {"role": "assistant"}
                first_chunk = False

            if not chunk.choices:
                # Track usage from final chunk if available
                if chunk.usage:
                    chat_log.async_trace(
                        {
                            "stats": {
                                "input_tokens": chunk.usage.prompt_tokens,
                                "output_tokens": chunk.usage.completion_tokens,
                            }
                        }
                    )
                    if chunk.usage.total_tokens > self.subentry.data.get(
                        CONF_CONTEXT_THRESHOLD, DEFAULT_CONTEXT_THRESHOLD
                    ):
                        await self._truncate_message_history(chat_log)
                continue

            choice = chunk.choices[0]
            delta = choice.delta

            if delta.content:
                # Ensure content is a string (Mistral might return unexpected types)
                content_value = delta.content
                if not isinstance(content_value, str):
                    _LOGGER.warning(
                        "Received non-string content from API: %s (type: %s)",
                        content_value,
                        type(content_value),
                    )
                    content_value = str(content_value) if content_value else ""
                if content_value:
                    yield {"content": content_value}

            if delta.tool_calls:
                for tool_call_delta in delta.tool_calls:
                    idx = tool_call_delta.index
                    if idx not in current_tool_calls:
                        current_tool_calls[idx] = {
                            "id": tool_call_delta.id or "",
                            "name": "",
                            "arguments": "",
                        }

                    if tool_call_delta.function:
                        if tool_call_delta.function.name:
                            current_tool_calls[idx]["name"] = (
                                tool_call_delta.function.name
                            )
                        if tool_call_delta.function.arguments:
                            current_tool_calls[idx]["arguments"] += (
                                tool_call_delta.function.arguments
                            )

            if current_tool_calls and (choice.finish_reason in {"tool_calls", "stop"}):
                # Yield all accumulated tool calls (marked as external since we handle them ourselves)
                tool_calls_list = []
                for idx in sorted(current_tool_calls.keys()):
                    tool_call = current_tool_calls[idx]
                    try:
                        args = json.loads(tool_call["arguments"])
                    except json.JSONDecodeError as err:
                        raise ParseArgumentsFailed(tool_call["arguments"]) from err
                    tool_calls_list.append(
                        llm.ToolInput(
                            id=tool_call["id"],
                            tool_name=tool_call["name"],
                            tool_args=args,
                            external=True,  # Mark as external so ChatLog doesn't try to execute
                        )
                    )
                if tool_calls_list:
                    yield {"tool_calls": tool_calls_list}
                current_tool_calls.clear()
            if choice.finish_reason == "length":
                raise TokenLengthExceededError(
                    self.subentry.data.get(CONF_MAX_TOKENS, DEFAULT_MAX_TOKENS)
                )

            if choice.finish_reason == "stop":
                break

    async def _execute_function_tool(
        self,
        function_tool: dict[str, Any],
        tool_input: llm.ToolInput,
        llm_context: llm.LLMContext | None,
        exposed_entities: list[dict[str, Any]],
    ) -> conversation.ToolResultContent:
        """Execute a custom function."""
        arguments: dict[str, Any] = tool_input.tool_args
        function_config = function_tool["function"]
        function = get_function(function_config["type"])

        if self.should_run_in_background(arguments):
            # create a delayed function and execute in background
            function_config = self.get_delayed_function_config(
                function_config, arguments
            )
            function = get_function(function_config["type"])
            self.entry.async_create_task(
                self.hass,
                function.execute(
                    self.hass,
                    function_config,
                    arguments,
                    llm_context,
                    exposed_entities,
                ),
            )
            result = "Scheduled"
        else:
            result = await function.execute(
                self.hass, function_config, arguments, llm_context, exposed_entities
            )

        return _make_tool_result_content(
            agent_id=self.entity_id,
            tool_call_id=tool_input.id,
            tool_name=tool_input.tool_name,
            data={"result": str(result)},
        )

    async def _discover_llm_api_tools(
        self,
        chat_log: conversation.ChatLog,
        tools: list[ChatCompletionToolParam],
        yaml_tool_names: set[str],
        llm_context: llm.LLMContext | None,
    ) -> dict[str, llm.Tool]:
        """Discover tools from Home Assistant's LLM API and append them to *tools*.

        Iterates over all APIs registered via ``llm.async_register_api()``
        (skipping the built-in Assist API), converts each tool's voluptuous
        schema to JSON Schema via ``voluptuous_openapi.convert()``, and
        appends them as ``ChatCompletionToolParam`` entries.

        If an API provides an ``api_prompt``, it is appended to the system
        message so the model knows the tools are available.

        Returns a mapping of tool name → ``llm.Tool`` for use in the
        execution dispatch loop.
        """
        llm_api_tools: dict[str, llm.Tool] = {}
        fallback_context = _fallback_llm_context()

        for api in llm.async_get_apis(self.hass):
            # The built-in Assist API provides HA intent tools that overlap
            # with the YAML-defined functions.  Skip it.
            if api.id == "assist":
                continue

            try:
                api_instance = await api.async_get_api_instance(
                    llm_context or fallback_context
                )
            except Exception:
                _LOGGER.warning(
                    "Failed to get LLM API instance '%s', skipping",
                    api.id,
                    exc_info=True,
                )
                continue

            if not api_instance.tools:
                continue

            # Inject the API's descriptive prompt into the system message.
            system_content = chat_log.content[0]
            if api_instance.api_prompt and isinstance(
                system_content, conversation.SystemContent
            ):
                chat_log.content[0] = conversation.SystemContent(
                    content=system_content.content + "\n\n" + api_instance.api_prompt
                )

            custom_serializer = getattr(
                api_instance, "custom_serializer", llm.selector_serializer
            )

            for llm_tool in api_instance.tools:
                if llm_tool.name in yaml_tool_names:
                    _LOGGER.debug(
                        "Skipping LLM API tool '%s' (overridden by YAML)",
                        llm_tool.name,
                    )
                    continue
                try:
                    tool_schema = convert(
                        llm_tool.parameters,
                        custom_serializer=custom_serializer,
                    )
                    _adjust_schema(tool_schema)
                    tools.append(
                        ChatCompletionToolParam(
                            type="function",
                            function={
                                "name": llm_tool.name,
                                "description": llm_tool.description or "",
                                "parameters": tool_schema,
                            },
                        )
                    )
                    llm_api_tools[llm_tool.name] = llm_tool
                except Exception:
                    _LOGGER.warning(
                        "Failed to convert LLM API tool '%s', skipping",
                        llm_tool.name,
                        exc_info=True,
                    )

        if llm_api_tools:
            _LOGGER.info(
                "Discovered %d LLM API tools: %s",
                len(llm_api_tools),
                list(llm_api_tools.keys()),
            )

        return llm_api_tools

    # Maximum size (in characters) for tool results returned to the model.
    # Large results (e.g., from web searches or HA entity dumps) are
    # truncated to prevent context window exhaustion.
    _LLM_API_TOOL_RESULT_MAX_LENGTH = 10_000

    async def _execute_llm_api_tool(
        self,
        tool: llm.Tool,
        tool_input: llm.ToolInput,
        llm_context: llm.LLMContext | None,
    ) -> conversation.ToolResultContent:
        """Execute a tool discovered via Home Assistant's LLM API.

        Calls ``tool.async_call()`` and wraps the result in a
        ``ToolResultContent``.  Errors are caught and returned as tool
        results (``{"error": "..."}``), giving the model the opportunity
        to respond gracefully instead of terminating the conversation.
        """
        _LOGGER.info("Executing LLM API tool: %s", tool_input.tool_name)
        result_data: Any
        try:
            result = await tool.async_call(
                self.hass, tool_input, llm_context or _fallback_llm_context()
            )
            # Home Assistant 2026.10+ may return llm.ToolResult instead of a dict.
            result_data = getattr(result, "data", result)
        except HomeAssistantError as err:
            _LOGGER.warning("LLM API tool '%s' failed: %s", tool_input.tool_name, err)
            result_data = {"error": str(err)}

        if isinstance(result_data, dict):
            result_str = str(result_data.get("result", result_data))
        else:
            result_str = str(result_data)
        if len(result_str) > self._LLM_API_TOOL_RESULT_MAX_LENGTH:
            result_str = (
                result_str[: self._LLM_API_TOOL_RESULT_MAX_LENGTH] + "... (truncated)"
            )

        return _make_tool_result_content(
            self.entity_id,
            tool_input.id,
            tool_input.tool_name,
            {"result": result_str},
        )

    def should_run_in_background(self, arguments: dict[str, Any]) -> bool:
        """Check if function needs delay."""
        return isinstance(arguments, dict) and arguments.get("delay") is not None

    def get_delayed_function_config(
        self, function_config: dict[str, Any], arguments: dict[str, Any]
    ) -> dict[str, Any]:
        """Execute function with delay."""
        # create a composite function with delay in script function
        return {
            "type": "composite",
            "sequence": [
                {
                    "type": "script",
                    "sequence": [{"delay": arguments["delay"]}],
                },
                function_config,
            ],
        }

    async def _truncate_message_history(self, chat_log: conversation.ChatLog) -> None:
        """Truncate message history based on strategy."""
        options = self.subentry.data
        strategy = options.get(
            CONF_CONTEXT_TRUNCATE_STRATEGY, DEFAULT_CONTEXT_TRUNCATE_STRATEGY
        )

        if strategy == "clear":
            # Keep only system prompt and last user message
            # This is handled by refreshing the LLM data
            _LOGGER.info("Context threshold exceeded, conversation history cleared")
            last_user_message_index = None
            messages = chat_log.content
            for i in reversed(range(len(messages))):
                if isinstance(messages[i], conversation.UserContent):
                    last_user_message_index = i
                    break

            if last_user_message_index is not None:
                del messages[1:last_user_message_index]

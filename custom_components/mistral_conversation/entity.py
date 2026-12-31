"""Shared entity and message handling for Mistral AI Conversation."""

from __future__ import annotations

import asyncio
import base64
import json
import mimetypes
from collections.abc import (
    AsyncGenerator,
    AsyncIterable,
    Callable,
    Coroutine,
    Iterator,
    Mapping,
    Sequence,
)
from contextlib import AbstractAsyncContextManager, AsyncExitStack, aclosing
from dataclasses import dataclass, field
from functools import partial
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Any, Never, cast, override

import httpx2
from homeassistant.components import conversation
from homeassistant.config_entries import ConfigSubentry
from homeassistant.const import CONF_MODEL
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers import llm
from homeassistant.helpers.json import json_dumps
from homeassistant.helpers.update_coordinator import CoordinatorEntity
from homeassistant.util import slugify
from mistralai.client.errors import MistralError, NoResponseError
from mistralai.client.models import (
    AssistantMessage,
    ChatCompletionStreamRequestMessage,
    ChatCompletionStreamRequestTool,
    CompletionArgs,
    CompletionEvent,
    ConversationEvents,
    DocumentURLChunk,
    Function,
    FunctionCall,
    ImageURLChunk,
    JSONSchema,
    PromptTokensDetails,
    ReferenceChunk,
    ResponseFormat,
    SystemMessage,
    TextChunk,
    ThinkChunk,
    Tool,
    ToolCall,
    ToolMessage,
    ToolReferenceChunk,
    UsageInfo,
    UserMessage,
)
from mistralai.client.models.contentchunk import ContentChunk
from mistralai.client.models.thinkchunk import Thinking
from mistralai.client.types import UNSET
from mistralai.client.types.basemodel import Unset
from mistralai.client.utils.eventstreaming import EventStreamAsync, stream_events_async
from mistralai.client.utils.unmarshal_json_response import unmarshal_json_response

from .const import (
    CONF_MAX_TOKENS,
    CONF_REASONING_EFFORT,
    CONF_SAFE_PROMPT,
    CONF_TEMPERATURE,
    CONF_WEB_SEARCH,
    DEFAULT_AI_TASK_OPTIONS,
    DEFAULT_CONVERSATION_OPTIONS,
    DEFAULT_MODEL,
    DEFAULT_STT_MODEL,
    DEFAULT_TEMPERATURE,
    DEFAULT_TTS_MODEL,
    DOMAIN,
    LOGGER,
    MAX_ATTACHMENT_BYTES,
    MAX_ATTACHMENTS,
    MAX_TOOL_ITERATIONS,
    MAX_TOOLS,
    REASONING_EFFORT_NONE,
    REASONING_MODEL_DEFAULT,
    REASONING_SETTINGS,
    REQUEST_TIMEOUT_MS,
    SUBENTRY_TYPE_AI_TASK,
    SUBENTRY_TYPE_CONVERSATION,
    SUBENTRY_TYPE_STT,
    SUBENTRY_TYPE_TTS,
    SUPPORTED_DOCUMENT_MIME_TYPES,
    SUPPORTED_IMAGE_MIME_TYPES,
    WEB_SEARCH_MODES,
    WEB_SEARCH_OFF,
    ApiErrorKind,
    MistralModel,
    ReasoningEffort,
    ReasoningSetting,
    WebSearchMode,
)
from .coordinator import MistralConfigEntry, MistralCoordinator
from .errors import api_error_message, classify_api_error
from .model_catalog import web_search_model_unsupported
from .reasoning import invalid_temperature, reasoning_error
from .tool_calls import ToolCallAccumulator, ToolCallDecodeError
from .usage import (
    RequestUsageAccumulator,
    UsageSnapshot,
    extract_chat_usage,
    merge_stream_usage,
    sanitize_raw_usage_mapping,
)
from .web_search import (
    ConversationWebSearchRequest,
    EnabledWebSearchMode,
    build_conversation_tools,
    convert_chat_log_to_conversation_inputs,
    transform_conversation_stream,
    web_search_instructions,
)

if TYPE_CHECKING:
    import probatio as vol
    from homeassistant.util.json import JsonObjectType
else:
    # Keep schema annotations compatible with Home Assistant's runtime alias.
    import voluptuous as vol

type MistralMessage = ChatCompletionStreamRequestMessage
type MistralTool = ChatCompletionStreamRequestTool
type MistralAttachmentChunk = ImageURLChunk | DocumentURLChunk


def _to_openapi(
    schema: Any,
    custom_serializer: Callable[[Any], Any] | None,
) -> dict[str, Any]:
    """Convert a schema with the engine provided by this Home Assistant version."""
    try:
        from probatio import to_openapi  # noqa: PLC0415
    except ModuleNotFoundError:  # Home Assistant 2026.7 and 2026.8
        from voluptuous_openapi import (  # type: ignore[import-not-found]  # noqa: PLC0415
            convert as legacy_to_openapi,
        )

        return cast(
            dict[str, Any],
            legacy_to_openapi(schema, custom_serializer=custom_serializer),
        )

    return to_openapi(schema, custom_serializer=custom_serializer)


def _adjust_structured_output_schema(value: object) -> None:
    """Close every object in a JSON schema while preserving optional fields."""
    if isinstance(value, dict):
        schema = cast(dict[str, object], value)
        if schema.get("type") == "object" or isinstance(schema.get("properties"), dict):
            schema.setdefault("additionalProperties", False)
        for nested_value in schema.values():
            _adjust_structured_output_schema(nested_value)
    elif isinstance(value, list):
        for nested_value in cast(list[object], value):
            _adjust_structured_output_schema(nested_value)


@dataclass(slots=True)
class MistralNativeContent:
    """Provider-native reasoning retained for replay on later turns."""

    thinking: list[Thinking] = field(default_factory=list)
    signature: str | None = None
    closed: bool | None = None

    def add_chunk(self, chunk: ThinkChunk) -> None:
        """Merge one streamed reasoning chunk."""
        self.thinking.extend(chunk.thinking)
        if isinstance(chunk.signature, str):
            self.signature = chunk.signature
        if isinstance(chunk.closed, bool):
            self.closed = chunk.closed

    def as_content_chunk(self) -> ThinkChunk | None:
        """Return a complete reasoning chunk suitable for replay."""
        if not self.thinking:
            return None
        if self.signature is not None:
            return ThinkChunk(
                thinking=self.thinking,
                signature=self.signature,
                closed=self.closed,
            )
        return ThinkChunk(thinking=self.thinking, closed=self.closed)


@dataclass(slots=True)
class MistralRequest:
    """Validated request state reused across tool-call iterations."""

    model: str
    messages: list[MistralMessage]
    tools: list[MistralTool]
    max_tokens: int
    temperature: float
    reasoning_effort: ReasoningEffort | Unset
    safe_prompt: bool
    prompt_cache_key: str | None
    response_format: ResponseFormat | None
    conversation_request: ConversationWebSearchRequest | None = None


@dataclass(slots=True)
class MistralStreamState:
    """Observable state collected while transforming a response stream."""

    has_output: bool = False
    usage: UsageSnapshot | None = None


def _format_tool(
    tool: llm.Tool,
    custom_serializer: Callable[[Any], Any] | None,
) -> Tool:
    """Format a Home Assistant LLM tool for Mistral."""
    return Tool(
        function=Function(
            name=tool.name,
            description=tool.description or None,
            parameters=_to_openapi(
                tool.parameters,
                custom_serializer=custom_serializer,
            ),
            strict=False,
        )
    )


def _assistant_message(
    content: conversation.AssistantContent,
) -> AssistantMessage | None:
    """Convert one Home Assistant assistant item to an SDK message."""
    tool_calls = [
        ToolCall(
            id=tool_call.id,
            index=index,
            function=FunctionCall(
                name=tool_call.tool_name,
                arguments=json_dumps(tool_call.tool_args),
            ),
        )
        for index, tool_call in enumerate(content.tool_calls or [])
        if not tool_call.external
    ]

    native_chunk = (
        content.native.as_content_chunk()
        if isinstance(content.native, MistralNativeContent)
        else None
    )
    if native_chunk is not None:
        content_chunks: list[ContentChunk] = [native_chunk]
        if content.content:
            content_chunks.append(TextChunk(text=content.content))
        if tool_calls:
            return AssistantMessage(content=content_chunks, tool_calls=tool_calls)
        return AssistantMessage(content=content_chunks)

    if content.content is not None and tool_calls:
        return AssistantMessage(content=content.content, tool_calls=tool_calls)
    if content.content is not None:
        return AssistantMessage(content=content.content)
    if tool_calls:
        return AssistantMessage(tool_calls=tool_calls)
    return None


def _convert_content_to_message(
    content: conversation.Content,
) -> MistralMessage | None:
    """Convert a Home Assistant chat-log item to a typed Mistral message."""
    if isinstance(content, conversation.ToolResultContent):
        # Newer Home Assistant exposes native results; older logs use a mapping.
        tool_result = (
            content.result.data if hasattr(content, "result") else content.tool_result
        )
        return ToolMessage(
            tool_call_id=content.tool_call_id,
            name=content.tool_name,
            content=json_dumps(tool_result),
        )

    if isinstance(content, conversation.SystemContent):
        return SystemMessage(content=content.content) if content.content else None

    if isinstance(content, conversation.UserContent):
        if content.content or content.attachments:
            return UserMessage(content=content.content or "")
        return None

    if isinstance(content, conversation.AssistantContent):
        return _assistant_message(content)

    raise HomeAssistantError(
        translation_domain=DOMAIN,
        translation_key="unexpected_chat_log_content",
        translation_placeholders={"type": type(content).__name__},
    )


def _convert_chat_log_to_messages(
    contents: Sequence[conversation.Content],
) -> list[MistralMessage]:
    """Exclude external tool pairs while preserving conversation content."""
    external_tool_call_ids = {
        tool_call.id
        for content in contents
        if isinstance(content, conversation.AssistantContent)
        for tool_call in content.tool_calls or []
        if tool_call.external
    }
    messages: list[MistralMessage] = []
    for content in contents:
        if (
            isinstance(content, conversation.ToolResultContent)
            and content.tool_call_id in external_tool_call_ids
        ):
            continue
        if (message := _convert_content_to_message(content)) is not None:
            messages.append(message)
    return messages


def _thinking_text(chunk: ThinkChunk) -> Iterator[str]:
    """Yield user-visible text from a reasoning chunk."""
    for item in chunk.thinking:
        if isinstance(item, TextChunk) and item.text:
            yield item.text


def _decode_chat_event(response: httpx2.Response, raw: str) -> CompletionEvent:
    """Strip malformed usage fields before Pydantic integer coercion."""
    if '"usage"' in raw or '"prompt_tokens_details"' in raw:
        try:
            event = json.loads(raw)
        except ValueError:
            event = None
        if isinstance(event, dict):
            data = event.get("data")
            usage = data.get("usage") if isinstance(data, dict) else None
            if isinstance(usage, dict) and sanitize_raw_usage_mapping(usage):
                raw = json.dumps(event)
    return unmarshal_json_response(CompletionEvent, response, raw)


def _chat_events(
    stream: AsyncIterable[CompletionEvent],
) -> AsyncIterable[CompletionEvent]:
    """Use the SDK SSE parser with cache validation before model construction."""
    if not isinstance(stream, EventStreamAsync):
        return stream
    return stream_events_async(
        stream.response, partial(_decode_chat_event, stream.response), "[DONE]"
    )


def _cached_input_tokens(usage: UsageInfo) -> int | None:
    """Distinguish a reported zero from the SDK's default for absent fields."""
    details = usage.prompt_tokens_details
    if not isinstance(details, PromptTokensDetails):
        return None
    if (
        "cached_tokens" not in details.model_fields_set
        or "prompt_tokens" not in usage.model_fields_set
        or details.cached_tokens is None
        or usage.prompt_tokens is None
        or not 0 <= details.cached_tokens <= usage.prompt_tokens
    ):
        return None
    return details.cached_tokens


def _accumulate_streamed_calls(
    tool_calls: ToolCallAccumulator,
    streamed_calls: Sequence[ToolCall],
) -> None:
    """Validate and accumulate streamed Chat Completions tool-call deltas."""
    for streamed_call in streamed_calls:
        arguments = streamed_call.function.arguments
        if not isinstance(arguments, str | dict):
            arguments = None

        try:
            tool_calls.add(
                index=streamed_call.index,
                call_id=streamed_call.id,
                name=streamed_call.function.name,
                arguments=arguments,
            )
        except ToolCallDecodeError as err:
            raise HomeAssistantError(
                translation_domain=DOMAIN,
                translation_key="tool_call_invalid",
                translation_placeholders={"message": str(err)},
            ) from err


def _finalize_streamed_calls(
    tool_calls: ToolCallAccumulator,
    terminal_finish: str | None,
    state: MistralStreamState,
) -> list[llm.ToolInput]:
    """Validate terminal finish state and decode accumulated Chat tool calls."""
    if terminal_finish not in ("tool_calls", "stop"):
        LOGGER.debug("Mistral chat stream ended with incomplete tool-call finish state")
        raise HomeAssistantError(
            translation_domain=DOMAIN,
            translation_key="stream_error",
        )
    try:
        completed_calls = tool_calls.complete()
    except ToolCallDecodeError as err:
        raise HomeAssistantError(
            translation_domain=DOMAIN,
            translation_key="tool_call_invalid",
            translation_placeholders={"message": str(err)},
        ) from err

    state.has_output = True
    return [
        llm.ToolInput(
            id=tool_call.id,
            tool_name=tool_call.name,
            tool_args=tool_call.arguments,
        )
        for tool_call in completed_calls
    ]


def _record_stream_usage(
    chat_log: conversation.ChatLog,
    state: MistralStreamState,
    usage: UsageInfo,
) -> None:
    """Capture provider-reported usage for accounting and conversation traces."""
    state.usage = merge_stream_usage(state.usage, extract_chat_usage(usage))
    stats = {
        "input_tokens": usage.prompt_tokens or 0,
        "output_tokens": usage.completion_tokens or 0,
    }
    if (cached_tokens := _cached_input_tokens(usage)) is not None:
        stats["cached_input_tokens"] = cached_tokens
    chat_log.async_trace({"stats": stats})
    LOGGER.debug("Mistral token usage: %s", stats)


async def _transform_stream(  # noqa: PLR0912
    chat_log: conversation.ChatLog,
    stream: AsyncIterable[CompletionEvent],
    state: MistralStreamState,
    *,
    text_only: bool = False,
) -> AsyncGenerator[conversation.AssistantContentDeltaDict]:
    """Transform Mistral streaming events into Home Assistant deltas."""
    tool_calls = ToolCallAccumulator()
    native_content = MistralNativeContent()
    terminal_finish: str | None = None
    yield {"role": "assistant"}

    async for event in _chat_events(stream):
        data = event.data
        if data.usage is not None:
            _record_stream_usage(chat_log, state, data.usage)

        if not data.choices:
            continue

        if len(data.choices) != 1 or data.choices[0].index != 0:
            LOGGER.debug("Mistral chat stream emitted unexpected choice metadata")
            raise HomeAssistantError(
                translation_domain=DOMAIN,
                translation_key="stream_error",
            )

        if terminal_finish is not None:
            LOGGER.debug("Mistral chat stream emitted choice event after completion")
            raise HomeAssistantError(
                translation_domain=DOMAIN,
                translation_key="stream_error",
            )

        choice = data.choices[0]
        if choice.finish_reason == "error":
            raise HomeAssistantError(
                translation_domain=DOMAIN,
                translation_key="stream_error",
            )
        if text_only and (
            choice.delta.tool_calls
            or choice.finish_reason in ("length", "model_length", "tool_calls")
        ):
            raise HomeAssistantError(
                translation_domain=DOMAIN,
                translation_key="evaluation_response_invalid",
            )

        delta_content = choice.delta.content
        if isinstance(delta_content, str):
            if delta_content:
                if delta_content.strip():
                    state.has_output = True
                yield {"content": delta_content}
        elif isinstance(delta_content, list):
            for chunk in delta_content:
                if isinstance(chunk, TextChunk) and chunk.text:
                    if chunk.text.strip():
                        state.has_output = True
                    yield {"content": chunk.text}
                elif isinstance(chunk, ThinkChunk) and not text_only:
                    native_content.add_chunk(chunk)
                    for thinking_text in _thinking_text(chunk):
                        yield {"thinking_content": thinking_text}
                elif isinstance(chunk, ReferenceChunk | ToolReferenceChunk):
                    LOGGER.debug(
                        "Ignoring non-text Mistral response chunk %s",
                        type(chunk).__name__,
                    )

        streamed_calls = choice.delta.tool_calls
        if isinstance(streamed_calls, list):
            _accumulate_streamed_calls(tool_calls, streamed_calls)

        if choice.finish_reason is not None:
            terminal_finish = choice.finish_reason

    if native_content.as_content_chunk() is not None:
        yield {"native": native_content}

    if tool_calls:
        yield {
            "tool_calls": _finalize_streamed_calls(tool_calls, terminal_finish, state)
        }


def _normalize_mime_type(path: Path, supplied_mime_type: str | None) -> str | None:
    """Normalize an attachment MIME type."""
    mime_type = supplied_mime_type or mimetypes.guess_type(path)[0]
    if mime_type is None:
        return None
    normalized = mime_type.partition(";")[0].strip().casefold()
    if normalized == "image/jpg":
        return "image/jpeg"
    return normalized


def _attachment_kind(path: Path, mime_type: str | None) -> str | None:
    """Return the supported attachment kind without reading the file."""
    normalized = _normalize_mime_type(path, mime_type)
    if normalized in SUPPORTED_IMAGE_MIME_TYPES:
        return "image"
    if normalized in SUPPORTED_DOCUMENT_MIME_TYPES:
        return "document"
    return None


async def async_prepare_attachments(
    hass: HomeAssistant,
    attachments: list[tuple[Path, str | None]],
    *,
    images_only: bool = False,
) -> list[MistralAttachmentChunk]:
    """Validate and encode image and PDF attachments for Mistral."""
    if len(attachments) > MAX_ATTACHMENTS:
        raise HomeAssistantError(
            translation_domain=DOMAIN,
            translation_key="too_many_attachments",
            translation_placeholders={"maximum": str(MAX_ATTACHMENTS)},
        )

    def prepare() -> list[MistralAttachmentChunk]:
        prepared: list[MistralAttachmentChunk] = []

        for file_path, supplied_mime_type in attachments:
            if not file_path.is_file():
                raise HomeAssistantError(
                    translation_domain=DOMAIN,
                    translation_key="attachment_not_found",
                    translation_placeholders={"filename": file_path.name},
                )

            mime_type = _normalize_mime_type(file_path, supplied_mime_type)
            kind = _attachment_kind(file_path, mime_type)
            if images_only and kind != "image":
                raise HomeAssistantError(
                    translation_domain=DOMAIN,
                    translation_key="image_attachment_unsupported",
                )
            if kind is None or mime_type is None:
                raise HomeAssistantError(
                    translation_domain=DOMAIN,
                    translation_key="attachment_type_unsupported",
                    translation_placeholders={
                        "filename": file_path.name,
                        "mime_type": mime_type or "unknown",
                    },
                )

            size = file_path.stat().st_size
            if size > MAX_ATTACHMENT_BYTES:
                raise HomeAssistantError(
                    translation_domain=DOMAIN,
                    translation_key="attachment_too_large",
                    translation_placeholders={
                        "filename": file_path.name,
                        "maximum_mb": str(MAX_ATTACHMENT_BYTES // 1024 // 1024),
                    },
                )

            with file_path.open("rb") as attachment_file:
                content = attachment_file.read(MAX_ATTACHMENT_BYTES + 1)
            if len(content) > MAX_ATTACHMENT_BYTES:
                raise HomeAssistantError(
                    translation_domain=DOMAIN,
                    translation_key="attachment_too_large",
                    translation_placeholders={
                        "filename": file_path.name,
                        "maximum_mb": str(MAX_ATTACHMENT_BYTES // 1024 // 1024),
                    },
                )
            encoded = base64.b64encode(content).decode("ascii")
            data_url = f"data:{mime_type};base64,{encoded}"
            if kind == "image":
                prepared.append(ImageURLChunk(image_url=data_url))
            else:
                prepared.append(
                    DocumentURLChunk(
                        document_url=data_url,
                        document_name=file_path.name,
                    )
                )

        return prepared

    return await hass.async_add_executor_job(prepare)


async def async_prepare_image_attachments(
    hass: HomeAssistant,
    attachments: list[tuple[Path, str | None]],
) -> list[str]:
    """Return image-only data URLs while keeping SDK types at this boundary."""
    chunks = await async_prepare_attachments(hass, attachments, images_only=True)
    # The encoder above constructs every image_url directly from a string.
    return [
        cast(str, chunk.image_url)
        for chunk in chunks
        if isinstance(chunk, ImageURLChunk)
    ]


def _has_meaningful_content(contents: Sequence[conversation.Content]) -> bool:
    """Return whether a transformed stream produced usable text or tool calls."""
    return any(
        isinstance(content, conversation.AssistantContent)
        and bool((content.content and content.content.strip()) or content.tool_calls)
        for content in contents
    )


class MistralBaseEntity(CoordinatorEntity[MistralCoordinator]):
    """Base entity for Mistral-backed conversation features."""

    _attr_has_entity_name = True
    _attr_name: str | None = None

    def __init__(self, entry: MistralConfigEntry, subentry: ConfigSubentry) -> None:
        """Initialize the entity."""
        super().__init__(entry.runtime_data)
        self.entry = entry
        self.subentry = subentry
        default_model = {
            SUBENTRY_TYPE_STT: DEFAULT_STT_MODEL,
            SUBENTRY_TYPE_TTS: DEFAULT_TTS_MODEL,
        }.get(subentry.subentry_type, DEFAULT_MODEL)
        configured_model = subentry.data.get(CONF_MODEL, default_model)
        self.model = (
            configured_model
            if isinstance(configured_model, str) and configured_model
            else default_model
        )
        model_info, _ = self.coordinator.get_model_info(self.model)
        self._attr_unique_id = subentry.subentry_id
        self._attr_device_info = dr.DeviceInfo(
            identifiers={(DOMAIN, subentry.subentry_id)},
            name=subentry.title,
            manufacturer="Mistral AI",
            model=model_info.name or model_info.id,
            model_id=self.model,
            entry_type=dr.DeviceEntryType.SERVICE,
        )
        self._added_to_hass = False
        self._active_tasks: set[asyncio.Task[object]] = set()
        self._unloading = False

    @override
    async def async_added_to_hass(self) -> None:
        """Mark the entity active so token updates publish fresh state."""
        await super().async_added_to_hass()
        self._added_to_hass = True

    @override
    async def async_will_remove_from_hass(self) -> None:
        """Cancel and drain active requests before storage and clients close."""
        self._unloading = True
        self._added_to_hass = False
        current = asyncio.current_task()
        while True:
            tasks = tuple(task for task in self._active_tasks if task is not current)
            if not tasks:
                break
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        await super().async_will_remove_from_hass()

    async def _async_track_request[T](
        self,
        operation: Coroutine[Any, Any, T],
        *,
        unloading_error_key: str = "api_connection_error",
    ) -> T:
        """Await a request and reject late calls once entity unload begins."""
        if self._unloading:
            operation.close()
            raise HomeAssistantError(
                translation_domain=DOMAIN,
                translation_key=unloading_error_key,
                translation_placeholders={
                    "message": "Integration is unloading or reloading"
                },
            )
        request = asyncio.create_task(operation)
        self._active_tasks.add(request)
        try:
            return await request
        finally:
            self._active_tasks.discard(request)

    @property
    @override
    def extra_state_attributes(self) -> dict[str, Any]:
        """Expose provider-reported token counts alongside any inherited attributes."""
        base = getattr(self, "_attr_extra_state_attributes", None)
        attributes: dict[str, Any] = dict(base) if isinstance(base, Mapping) else {}
        attributes.update(
            self.coordinator.usage.get_attributes(self.subentry.subentry_id)
        )
        return attributes

    def _commit_request_usage(self, accumulator: RequestUsageAccumulator) -> None:
        """Commit one completed request's usage and publish updated entity state."""
        if (
            self.coordinator.usage.record_request(
                self.subentry.subentry_id, accumulator
            )
            and self._added_to_hass
            and self.hass is not None
            and self.entity_id is not None
        ):
            self.async_write_ha_state()

    def _validate_capabilities(
        self,
        model: MistralModel,
        known: bool,
        chat_log: conversation.ChatLog,
        reasoning_effort: ReasoningSetting,
        attachments: list[tuple[Path, str | None]],
    ) -> None:
        """Reject requests that contradict known provider capabilities."""
        if known and not model.completion_chat:
            raise HomeAssistantError(
                translation_domain=DOMAIN,
                translation_key="model_no_chat",
                translation_placeholders={"model": model.id},
            )
        tools = chat_log.llm_api.tools if chat_log.llm_api else []
        if len(tools) > MAX_TOOLS:
            raise HomeAssistantError(
                translation_domain=DOMAIN,
                translation_key="too_many_tools",
                translation_placeholders={"maximum": str(MAX_TOOLS)},
            )

        if not known:
            return
        if tools and not model.function_calling:
            raise HomeAssistantError(
                translation_domain=DOMAIN,
                translation_key="model_no_tools",
                translation_placeholders={"model": self.model},
            )
        if error := reasoning_error(model, known, reasoning_effort):
            raise HomeAssistantError(
                translation_domain=DOMAIN,
                translation_key=error,
                translation_placeholders={
                    "model": self.model,
                    "effort": reasoning_effort,
                },
            )

        for path, mime_type in attachments:
            attachment_kind = _attachment_kind(path, mime_type)
            if attachment_kind == "image" and not model.vision:
                raise HomeAssistantError(
                    translation_domain=DOMAIN,
                    translation_key="model_no_vision",
                    translation_placeholders={"model": self.model},
                )
            if attachment_kind == "document" and not model.supports_documents:
                raise HomeAssistantError(
                    translation_domain=DOMAIN,
                    translation_key="model_no_documents",
                    translation_placeholders={"model": self.model},
                )

    def _resolve_web_search(
        self,
        options: dict[str, Any],
        model_info: MistralModel,
        safe_prompt: bool,
        *,
        exposed_tool_count: int = 0,
        structured_output: bool = False,
    ) -> WebSearchMode:
        """Validate and resolve the effective web-search mode for this request."""
        if self.subentry.subentry_type != SUBENTRY_TYPE_CONVERSATION:
            return WEB_SEARCH_OFF
        raw_web_search = options.get(CONF_WEB_SEARCH, WEB_SEARCH_OFF)
        if not self.coordinator.supports_web_search:
            if raw_web_search != WEB_SEARCH_OFF:
                LOGGER.debug(
                    "Mistral web search is unavailable outside Global; "
                    "using standard chat for model %s",
                    self.model,
                )
            return WEB_SEARCH_OFF
        if raw_web_search not in WEB_SEARCH_MODES:
            raise HomeAssistantError(
                translation_domain=DOMAIN,
                translation_key="web_search_invalid",
            )
        web_search = cast(WebSearchMode, raw_web_search)
        if web_search != WEB_SEARCH_OFF:
            if safe_prompt:
                raise HomeAssistantError(
                    translation_domain=DOMAIN,
                    translation_key="web_search_safe_prompt",
                )
            if web_search_model_unsupported(model_info):
                raise HomeAssistantError(
                    translation_domain=DOMAIN,
                    translation_key="model_no_web_search",
                    translation_placeholders={"model": self.model},
                )
            if not structured_output and exposed_tool_count + 1 > MAX_TOOLS:
                raise HomeAssistantError(
                    translation_domain=DOMAIN,
                    translation_key="too_many_tools",
                    translation_placeholders={"maximum": str(MAX_TOOLS)},
                )
        return web_search

    def _build_response_format(
        self,
        chat_log: conversation.ChatLog,
        structure_name: str | None,
        structure: vol.Schema | JsonObjectType | None,
    ) -> ResponseFormat | None:
        """Build a strict JSON-schema response format when requested."""
        if structure is None:
            return None
        if isinstance(structure, dict):
            schema: dict[str, Any] = structure
        else:
            schema = _to_openapi(
                structure,
                custom_serializer=(
                    chat_log.llm_api.custom_serializer
                    if chat_log.llm_api
                    else llm.selector_serializer
                ),
            )
            _adjust_structured_output_schema(schema)
        return ResponseFormat(
            type="json_schema",
            json_schema=JSONSchema(
                name=slugify(structure_name or "") or "home_assistant_task",
                schema_definition=schema,
                strict=True,
            ),
        )

    async def _async_build_request(
        self,
        chat_log: conversation.ChatLog,
        structure_name: str | None = None,
        structure: vol.Schema | JsonObjectType | None = None,
    ) -> MistralRequest:
        """Build and validate the first provider request."""
        if not chat_log.content or not isinstance(
            chat_log.content[0], conversation.SystemContent
        ):
            raise HomeAssistantError(
                translation_domain=DOMAIN,
                translation_key="system_message_not_found",
            )

        default_options = (
            DEFAULT_AI_TASK_OPTIONS
            if self.subentry.subentry_type == SUBENTRY_TYPE_AI_TASK
            else DEFAULT_CONVERSATION_OPTIONS
        )
        options = default_options | dict(self.subentry.data)
        messages = _convert_chat_log_to_messages(chat_log.content)

        last_content = chat_log.content[-1]
        attachments: list[tuple[Path, str | None]] = []
        if isinstance(last_content, conversation.UserContent):
            attachments = [
                (attachment.path, attachment.mime_type)
                for attachment in last_content.attachments or []
            ]

        raw_reasoning_effort = options[CONF_REASONING_EFFORT]
        reasoning_effort: ReasoningSetting = (
            raw_reasoning_effort
            if raw_reasoning_effort in REASONING_SETTINGS
            else REASONING_EFFORT_NONE
        )
        model_info, model_known = self.coordinator.get_model_info(self.model)
        self._validate_capabilities(
            model_info,
            model_known,
            chat_log,
            reasoning_effort,
            attachments,
        )

        if invalid_temperature(model_info, options[CONF_TEMPERATURE]):
            raise HomeAssistantError(
                translation_domain=DOMAIN,
                translation_key="model_temperature",
                translation_placeholders={"model": self.model},
            )

        max_tokens = cast(int, options[CONF_MAX_TOKENS])
        if (
            model_known
            and model_info.max_context_length is not None
            and max_tokens > model_info.max_context_length
        ):
            raise HomeAssistantError(
                translation_domain=DOMAIN,
                translation_key="max_tokens_context",
                translation_placeholders={
                    "maximum": str(model_info.max_context_length),
                    "model": self.model,
                },
            )

        safe_prompt = bool(options[CONF_SAFE_PROMPT])
        web_search = self._resolve_web_search(
            options,
            model_info,
            safe_prompt,
            exposed_tool_count=len(chat_log.llm_api.tools) if chat_log.llm_api else 0,
            structured_output=structure is not None,
        )

        attachment_chunks: list[MistralAttachmentChunk] = []
        if attachments:
            if not messages or not isinstance(messages[-1], UserMessage):
                raise HomeAssistantError(
                    translation_domain=DOMAIN,
                    translation_key="user_message_not_found",
                )
            attachment_chunks = await async_prepare_attachments(self.hass, attachments)
            last_message = messages[-1]
            content_chunks: list[ContentChunk] = []
            if isinstance(last_message.content, str) and last_message.content:
                content_chunks.append(TextChunk(text=last_message.content))
            content_chunks.extend(attachment_chunks)
            messages[-1] = UserMessage(content=content_chunks)

        chat_tools = (
            [
                _format_tool(tool, chat_log.llm_api.custom_serializer)
                for tool in chat_log.llm_api.tools
            ]
            if chat_log.llm_api
            else []
        )
        tools: list[MistralTool] = list(chat_tools)
        response_format = self._build_response_format(
            chat_log, structure_name, structure
        )

        trace_data: dict[str, Any] = {
            "model": self.model,
            "reasoning_effort": reasoning_effort,
            "safe_prompt": safe_prompt,
            "structured_output": response_format is not None,
            "tool_count": len(tools),
        }
        if self.subentry.subentry_type == SUBENTRY_TYPE_CONVERSATION:
            trace_data["web_search"] = web_search
        chat_log.async_trace({"mistral": trace_data})

        raw_temperature = options[CONF_TEMPERATURE]
        temperature = (
            float(raw_temperature)
            if not isinstance(raw_temperature, bool)
            and isinstance(raw_temperature, int | float)
            else DEFAULT_TEMPERATURE
        )
        resolved_reasoning: ReasoningEffort | Unset = (
            UNSET
            if reasoning_effort == REASONING_MODEL_DEFAULT
            or (
                reasoning_effort == REASONING_EFFORT_NONE
                and not (model_known and model_info.reasoning)
            )
            else reasoning_effort
        )

        conversation_request: ConversationWebSearchRequest | None = None
        if web_search != WEB_SEARCH_OFF and response_format is None:
            instructions, inputs = convert_chat_log_to_conversation_inputs(
                chat_log.content,
                attachments=attachment_chunks,
            )
            enabled_mode = cast(EnabledWebSearchMode, web_search)
            conversation_request = ConversationWebSearchRequest(
                model=self.model,
                instructions=web_search_instructions(instructions),
                inputs=inputs,
                tools=build_conversation_tools(enabled_mode, chat_tools),
                max_tokens=max_tokens,
                temperature=temperature,
                reasoning_effort=resolved_reasoning,
                web_search=enabled_mode,
            )

        return MistralRequest(
            model=self.model,
            messages=messages,
            tools=tools,
            max_tokens=max_tokens,
            temperature=temperature,
            # Non-reasoning models reject even "none". Keep an explicit "none"
            # only when discovery confirms reasoning support; otherwise omit it.
            reasoning_effort=resolved_reasoning,
            safe_prompt=safe_prompt,
            # Route repeated system/tool prefixes together across conversations.
            # Use only opaque configuration IDs and the model, never prompt data.
            prompt_cache_key=(
                sha256(
                    json_dumps(
                        [
                            DOMAIN,
                            self.entry.entry_id,
                            self.subentry.subentry_id,
                            self.model,
                        ]
                    ).encode("utf-8")
                ).hexdigest()
                if self.subentry.subentry_type == SUBENTRY_TYPE_CONVERSATION
                else chat_log.conversation_id
            ),
            response_format=response_format,
            conversation_request=conversation_request,
        )

    async def _async_process_api_error(self, err: BaseException) -> tuple[str, str]:
        """Update coordinator state and return a translated runtime error."""
        coordinator = self.coordinator
        error_kind = classify_api_error(err)
        message = api_error_message(err)

        if error_kind is ApiErrorKind.AUTHENTICATION:
            await coordinator.async_request_refresh()
            return "api_authentication_error", message

        if error_kind in (ApiErrorKind.CONNECTION, ApiErrorKind.TIMEOUT):
            coordinator.mark_connection_error()
        else:
            coordinator.mark_connected()

        translation_key = {
            ApiErrorKind.CONNECTION: "api_connection_error",
            ApiErrorKind.TIMEOUT: "api_timeout",
            ApiErrorKind.RATE_LIMIT: "api_rate_limit",
        }.get(error_kind, "api_error")
        return translation_key, message

    async def _async_handle_api_error(self, err: BaseException) -> Never:
        """Update coordinator state and raise a translated runtime error."""
        translation_key, message = await self._async_process_api_error(err)
        raise HomeAssistantError(
            translation_domain=DOMAIN,
            translation_key=translation_key,
            translation_placeholders={"message": message},
        ) from err

    async def _async_open_chat_stream(
        self, request: MistralRequest
    ) -> EventStreamAsync[CompletionEvent]:
        """Send a validated request through the shared SDK client."""
        return await self.coordinator.client.chat.stream_async(
            model=request.model,
            messages=request.messages,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            safe_prompt=request.safe_prompt,
            prompt_cache_key=request.prompt_cache_key,
            reasoning_effort=request.reasoning_effort,
            response_format=request.response_format,
            tools=request.tools or None,
            tool_choice="auto" if request.tools else None,
            parallel_tool_calls=bool(request.tools),
            timeout_ms=REQUEST_TIMEOUT_MS,
        )

    async def _async_open_conversation_stream(
        self, request: ConversationWebSearchRequest
    ) -> EventStreamAsync[ConversationEvents]:
        """Send a stateless Conversations API stream request with web search."""
        return await self.coordinator.client.beta.conversations.start_stream_async(
            model=request.model,
            store=False,
            instructions=request.instructions,
            inputs=list(request.inputs),
            tools=list(request.tools),
            completion_args=CompletionArgs(
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                reasoning_effort=request.reasoning_effort,
                tool_choice="auto",
            ),
            timeout_ms=REQUEST_TIMEOUT_MS,
        )

    async def _async_handle_evaluation_chat_log(
        self, chat_log: conversation.ChatLog, schema: JsonObjectType
    ) -> str:
        """Collect evaluation text without publishing conversation deltas or tools."""
        request = await self._async_build_request(
            chat_log,
            structure_name="home_assistant_evaluation",
            structure=schema,
        )
        accumulator = RequestUsageAccumulator()
        stream_state = MistralStreamState()
        call_started = False
        try:
            call_started = True
            async with (
                await self._async_open_chat_stream(request) as stream,
                aclosing(
                    _transform_stream(chat_log, stream, stream_state, text_only=True)
                ) as deltas,
            ):
                text = "".join(
                    [part async for delta in deltas if (part := delta.get("content"))]
                )
        except (MistralError, NoResponseError, httpx2.HTTPError, TimeoutError) as err:
            translation_key, _ = await self._async_process_api_error(err)
            raise HomeAssistantError(
                translation_domain=DOMAIN,
                translation_key=translation_key,
                translation_placeholders={"message": "Evaluation request failed"},
            ) from None
        except UnicodeError:
            raise HomeAssistantError(
                translation_domain=DOMAIN,
                translation_key="stream_error",
            ) from None
        finally:
            if call_started:
                accumulator.record_call(stream_state.usage)
                self._commit_request_usage(accumulator)

        if not text.strip():
            raise HomeAssistantError(
                translation_domain=DOMAIN,
                translation_key="empty_response",
            )
        self.coordinator.mark_connected()
        return text

    async def _async_handle_chat_log(
        self,
        chat_log: conversation.ChatLog,
        structure_name: str | None = None,
        structure: vol.Schema | None = None,
        max_iterations: int = MAX_TOOL_ITERATIONS,
    ) -> None:
        """Generate an answer and execute requested Home Assistant tools."""
        request = await self._async_build_request(
            chat_log,
            structure_name=structure_name,
            structure=structure,
        )
        accumulator = RequestUsageAccumulator()

        try:
            for _iteration in range(max_iterations):
                stream_state = MistralStreamState()
                call_started = False
                try:
                    call_started = True
                    if request.conversation_request is not None:
                        conv_stream = await self._async_open_conversation_stream(
                            request.conversation_request
                        )
                        async with conv_stream:
                            new_contents = [
                                content
                                async for content in (
                                    chat_log.async_add_delta_content_stream(
                                        self.entity_id,
                                        transform_conversation_stream(
                                            chat_log,
                                            conv_stream,
                                            stream_state,
                                            MistralNativeContent(),
                                        ),
                                    )
                                )
                            ]
                    else:
                        stream = await self._async_open_chat_stream(request)
                        async with AsyncExitStack() as stack:
                            if isinstance(stream, AbstractAsyncContextManager):
                                stream = await stack.enter_async_context(stream)
                            new_contents = [
                                content
                                async for content in (
                                    chat_log.async_add_delta_content_stream(
                                        self.entity_id,
                                        _transform_stream(
                                            chat_log, stream, stream_state
                                        ),
                                    )
                                )
                            ]
                except (
                    MistralError,
                    NoResponseError,
                    httpx2.HTTPError,
                    TimeoutError,
                ) as err:
                    await self._async_handle_api_error(err)
                finally:
                    if call_started:
                        accumulator.record_call(stream_state.usage)

                if not stream_state.has_output or not _has_meaningful_content(
                    new_contents
                ):
                    raise HomeAssistantError(
                        translation_domain=DOMAIN,
                        translation_key="empty_response",
                    )

                if request.conversation_request is not None:
                    _, new_entries = convert_chat_log_to_conversation_inputs(
                        new_contents
                    )
                    request.conversation_request.inputs.extend(new_entries)
                else:
                    request.messages.extend(_convert_chat_log_to_messages(new_contents))

                if not chat_log.unresponded_tool_results:
                    self.coordinator.mark_connected()
                    return

            LOGGER.warning(
                "Stopped after %s Mistral tool iterations with unresolved tool calls",
                max_iterations,
            )
            raise HomeAssistantError(
                translation_domain=DOMAIN,
                translation_key="max_tool_iterations",
                translation_placeholders={"maximum": str(max_iterations)},
            )
        finally:
            self._commit_request_usage(accumulator)

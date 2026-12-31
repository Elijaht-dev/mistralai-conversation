"""Stateless Mistral Conversations API adapter for Conversation web search."""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator, AsyncIterable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Final, Literal, Protocol, cast

import httpx2
from homeassistant.components import conversation
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import llm
from homeassistant.helpers.json import json_dumps
from mistralai.client.models import (
    ConversationEvents,
    ConversationStreamRequestTool,
    ConversationUsageInfo,
    DocumentURLChunk,
    FunctionCallEntry,
    FunctionCallEvent,
    FunctionResultEntry,
    FunctionTool,
    ImageURLChunk,
    InputEntries,
    MessageInputContentChunks,
    MessageInputEntry,
    MessageOutputContentChunks,
    MessageOutputEntry,
    MessageOutputEvent,
    ReferenceChunk,
    ResponseDoneEvent,
    ResponseErrorEvent,
    ResponseStartedEvent,
    TextChunk,
    ThinkChunk,
    Tool,
    ToolExecutionDoneEvent,
    ToolExecutionStartedEvent,
    ToolFileChunk,
    ToolReferenceChunk,
    WebSearchPremiumTool,
    WebSearchTool,
)
from mistralai.client.types.basemodel import Unset
from mistralai.client.utils.eventstreaming import EventStreamAsync, stream_events_async
from mistralai.client.utils.unmarshal_json_response import unmarshal_json_response

from .const import (
    DOMAIN,
    LOGGER,
    WEB_SEARCH_PREMIUM,
    ReasoningEffort,
)
from .tool_calls import CompletedToolCall, ToolCallAccumulator, ToolCallDecodeError
from .usage import (
    UsageSnapshot,
    extract_chat_usage,
    merge_stream_usage,
    sanitize_raw_usage_mapping,
)

type EnabledWebSearchMode = Literal["standard", "premium"]

WEB_SEARCH_SPOKEN_HINT: Final = (
    "For web search answers, respond naturally in plain spoken text without "
    "source lines, raw URLs, markdown links, or bracketed citation IDs unless "
    "the user or instructions explicitly ask for sources."
)

_KNOWN_LOGGED_CONNECTORS: Final[frozenset[str]] = frozenset(
    {
        "web_search",
        "web_search_premium",
        "code_interpreter",
        "image_generation",
        "document_library",
    }
)


class _StreamState(Protocol):
    """Minimal stream-output tracker shared with entity.py."""

    has_output: bool
    usage: UsageSnapshot | None


class _NativeReasoning(Protocol):
    """Minimal provider-native reasoning collector shared with entity.py."""

    def add_chunk(self, chunk: ThinkChunk) -> None:
        """Append one streamed reasoning chunk."""

    def as_content_chunk(self) -> ThinkChunk | None:
        """Return a complete reasoning chunk when present."""


@dataclass(slots=True)
class ConversationWebSearchRequest:
    """Validated Conversations API request state reused across tool rounds."""

    model: str
    instructions: str | None
    inputs: list[InputEntries]
    tools: list[ConversationStreamRequestTool]
    max_tokens: int
    temperature: float
    reasoning_effort: ReasoningEffort | Unset
    web_search: EnabledWebSearchMode


def web_search_instructions(instructions: str | None) -> str:
    """Append plain-spoken guidance once for Mistral web-search requests."""
    if instructions and instructions.strip():
        return f"{instructions}\n\n{WEB_SEARCH_SPOKEN_HINT}"
    return WEB_SEARCH_SPOKEN_HINT


def build_conversation_tools(
    web_search: EnabledWebSearchMode,
    chat_tools: Sequence[Tool],
) -> list[ConversationStreamRequestTool]:
    """Combine the selected Mistral web-search connector with HA tools."""
    connector: ConversationStreamRequestTool = (
        WebSearchPremiumTool() if web_search == WEB_SEARCH_PREMIUM else WebSearchTool()
    )
    return [
        connector,
        *(FunctionTool(function=tool.function) for tool in chat_tools),
    ]


def _conversations_think_chunk(chunk: ThinkChunk | None) -> ThinkChunk | None:
    """Return an unsigned ThinkChunk accepted by /v1/conversations, or None.

    Mistral's Conversations endpoint rejects any ``signature`` field (including
    ``null``) with HTTP 422 ``extra_forbidden``. Signed reasoning from Chat
    Completions is omitted rather than altered.
    """
    if chunk is None or isinstance(chunk.signature, str):
        return None
    if isinstance(chunk.closed, bool):
        return ThinkChunk(thinking=chunk.thinking, closed=chunk.closed)
    return ThinkChunk(thinking=chunk.thinking)


def _assistant_entries(
    content: conversation.AssistantContent,
    native_chunk: ThinkChunk | None,
) -> list[InputEntries]:
    """Convert one Home Assistant assistant item into Conversations entries."""
    entries: list[InputEntries] = []
    internal_tool_calls = [
        tool_call for tool_call in content.tool_calls or [] if not tool_call.external
    ]
    replay_think = _conversations_think_chunk(native_chunk)
    if replay_think is not None:
        chunks: list[MessageOutputContentChunks] = [replay_think]
        if content.content:
            chunks.append(TextChunk(text=content.content))
        entries.append(MessageOutputEntry(content=chunks))
    elif content.content or (content.content is not None and not internal_tool_calls):
        entries.append(MessageOutputEntry(content=content.content))

    entries.extend(
        FunctionCallEntry(
            tool_call_id=tool_call.id,
            name=tool_call.tool_name,
            arguments=json_dumps(tool_call.tool_args),
        )
        for tool_call in internal_tool_calls
    )
    return entries


def convert_chat_log_to_conversation_inputs(
    contents: Sequence[conversation.Content],
    *,
    attachments: Sequence[ImageURLChunk | DocumentURLChunk] = (),
) -> tuple[str | None, list[InputEntries]]:
    """Convert a ChatLog slice into stateless Conversations instructions and entries."""
    external_tool_call_ids = {
        tool_call.id
        for content in contents
        if isinstance(content, conversation.AssistantContent)
        for tool_call in content.tool_calls or []
        if tool_call.external
    }
    instruction_parts: list[str] = []
    entries: list[InputEntries] = []

    for content in contents:
        if isinstance(content, conversation.SystemContent):
            if content.content:
                instruction_parts.append(content.content)
            continue

        if isinstance(content, conversation.ToolResultContent):
            if content.tool_call_id in external_tool_call_ids:
                continue
            tool_result = (
                content.result.data
                if hasattr(content, "result")
                else content.tool_result
            )
            entries.append(
                FunctionResultEntry(
                    tool_call_id=content.tool_call_id,
                    result=json_dumps(tool_result),
                )
            )
            continue

        if isinstance(content, conversation.UserContent):
            if content.content or content.attachments:
                entries.append(
                    MessageInputEntry(role="user", content=content.content or "")
                )
            continue

        if isinstance(content, conversation.AssistantContent):
            native_chunk = (
                content.native.as_content_chunk()
                if hasattr(content.native, "as_content_chunk")
                and callable(content.native.as_content_chunk)
                else None
            )
            entries.extend(
                _assistant_entries(content, cast(ThinkChunk | None, native_chunk))
            )
            continue

        raise HomeAssistantError(
            translation_domain=DOMAIN,
            translation_key="unexpected_chat_log_content",
            translation_placeholders={"type": type(content).__name__},
        )

    if attachments:
        if (
            not entries
            or not isinstance(entries[-1], MessageInputEntry)
            or entries[-1].role != "user"
        ):
            raise HomeAssistantError(
                translation_domain=DOMAIN,
                translation_key="user_message_not_found",
            )
        last_entry = entries[-1]
        content_chunks: list[MessageInputContentChunks] = []
        if isinstance(last_entry.content, str) and last_entry.content:
            content_chunks.append(TextChunk(text=last_entry.content))
        content_chunks.extend(attachments)
        entries[-1] = MessageInputEntry(role="user", content=content_chunks)

    instructions = "\n\n".join(instruction_parts) if instruction_parts else None
    return instructions, entries


def _usage_stats(usage: ConversationUsageInfo) -> dict[str, int]:
    """Return safe numeric usage statistics for traces and debug logs."""
    stats = {
        "input_tokens": usage.prompt_tokens or 0,
        "output_tokens": usage.completion_tokens or 0,
    }
    if (
        isinstance(usage.connector_tokens, int)
        and not isinstance(usage.connector_tokens, bool)
        and usage.connector_tokens >= 0
    ):
        stats["connector_tokens"] = usage.connector_tokens
    if isinstance(usage.connectors, dict):
        search_calls = sum(
            count
            for key in ("web_search", "web_search_premium")
            if isinstance((count := usage.connectors.get(key)), int)
            and not isinstance(count, bool)
            and count > 0
        )
        if search_calls:
            stats["web_search_calls"] = search_calls
    return stats


def _safe_connector_name(name: object) -> str:
    """Return a known connector name for debug logs, else 'unknown'."""
    if isinstance(name, str) and name in _KNOWN_LOGGED_CONNECTORS:
        return name
    return "unknown"


def _thinking_texts(chunk: ThinkChunk) -> list[str]:
    """Extract user-visible reasoning text from a ThinkChunk."""
    return [
        item.text
        for item in chunk.thinking
        if isinstance(item, TextChunk) and item.text
    ]


def _clean_identifier(value: object) -> str:
    """Normalize a non-empty provider entry or tool-call identifier."""
    if not isinstance(value, str):
        return ""
    cleaned = value.strip()
    return "" if cleaned == "null" else cleaned


class _FunctionCallTracker:
    """Validate and assemble streamed Conversations API function calls."""

    def __init__(self) -> None:
        self._accumulator = ToolCallAccumulator()
        self._slot_by_entry_id: dict[str, int] = {}
        self._slot_by_call_id: dict[str, int] = {}
        self._entry_id_by_slot: dict[int, str] = {}
        self._call_id_by_slot: dict[int, str] = {}
        self._order_by_slot: dict[int, tuple[int, int]] = {}
        self._confirmation_by_slot: dict[int, str] = {}
        self._next_slot = 0

    def _resolve_slot(
        self,
        entry_id: str,
        call_id: str,
        output_index: int | None,
    ) -> int:
        """Resolve an unambiguous slot from entry/call IDs or fail closed."""
        if not entry_id and not call_id:
            raise ToolCallDecodeError(
                "Mistral returned a function call without an entry or tool call ID"
            )

        entry_slot = self._slot_by_entry_id.get(entry_id) if entry_id else None
        call_slot = self._slot_by_call_id.get(call_id) if call_id else None

        if entry_slot is not None and call_slot is not None and entry_slot != call_slot:
            raise ToolCallDecodeError(
                "Mistral returned conflicting function call identities"
            )

        slot = entry_slot if entry_slot is not None else call_slot
        if slot is None:
            slot = self._next_slot
            self._next_slot += 1
            normalized_output = (
                output_index
                if isinstance(output_index, int) and not isinstance(output_index, bool)
                else slot
            )
            self._order_by_slot[slot] = (normalized_output, slot)

        if entry_id:
            existing_entry = self._entry_id_by_slot.get(slot)
            if existing_entry is not None and existing_entry != entry_id:
                raise ToolCallDecodeError(
                    "Mistral returned conflicting entry IDs for a function call"
                )
            self._entry_id_by_slot[slot] = entry_id
            self._slot_by_entry_id[entry_id] = slot

        if call_id:
            existing_call = self._call_id_by_slot.get(slot)
            if existing_call is not None and existing_call != call_id:
                raise ToolCallDecodeError(
                    "Mistral returned conflicting tool call IDs for a function call"
                )
            self._call_id_by_slot[slot] = call_id
            self._slot_by_call_id[call_id] = slot

        return slot

    def _record_confirmation(self, slot: int, status: object) -> None:
        """Validate FunctionCallEvent.confirmation_status fail-closed."""
        if status is None or isinstance(status, Unset):
            return
        if status in ("allowed", "pending"):
            self._confirmation_by_slot[slot] = status
            return
        if status == "denied":
            raise ToolCallDecodeError("Mistral denied a function call")
        raise ToolCallDecodeError(
            "Mistral returned an unsupported function call confirmation status"
        )

    def add(self, event: FunctionCallEvent) -> None:
        """Validate and accumulate one streamed FunctionCallEvent."""
        entry_id = _clean_identifier(event.id)
        call_id = _clean_identifier(event.tool_call_id)
        slot = self._resolve_slot(entry_id, call_id, event.output_index)
        self._record_confirmation(slot, event.confirmation_status)
        self._accumulator.add(
            index=slot,
            call_id=call_id or None,
            name=event.name,
            arguments=event.arguments,
        )

    def complete(self) -> list[CompletedToolCall]:
        """Validate all accumulated calls and return them in output order."""
        if not self._accumulator:
            return []
        for slot in range(self._next_slot):
            if self._confirmation_by_slot.get(slot) == "pending":
                raise ToolCallDecodeError(
                    "Mistral returned a function call awaiting confirmation"
                )
            if slot not in self._call_id_by_slot:
                raise ToolCallDecodeError(
                    "Mistral returned a function call without a tool call ID"
                )
        completed_by_slot = dict(enumerate(self._accumulator.complete()))
        ordered_slots = sorted(
            completed_by_slot, key=lambda slot: self._order_by_slot[slot]
        )
        return [completed_by_slot[slot] for slot in ordered_slots]

    def __bool__(self) -> bool:
        """Return whether any function calls were collected."""
        return bool(self._accumulator)


def _message_deltas(
    content: object,
    state: _StreamState,
    native_content: _NativeReasoning,
) -> list[conversation.AssistantContentDeltaDict]:
    """Convert one MessageOutputEvent content payload into HA deltas."""
    if isinstance(content, str):
        if content:
            if content.strip():
                state.has_output = True
            return [{"content": content}]
        return []

    if isinstance(content, TextChunk) and content.text:
        if content.text.strip():
            state.has_output = True
        return [{"content": content.text}]

    if isinstance(content, ThinkChunk):
        native_content.add_chunk(content)
        return [
            {"thinking_content": thinking_text}
            for thinking_text in _thinking_texts(content)
        ]

    if isinstance(content, ReferenceChunk | ToolReferenceChunk | ToolFileChunk):
        LOGGER.debug(
            "Ignoring non-text Mistral response chunk %s",
            type(content).__name__,
        )
    return []


def _log_stream_lifecycle(data: object) -> bool:
    """Log non-content lifecycle events and return True when handled."""
    if isinstance(data, ResponseStartedEvent):
        LOGGER.debug("Mistral web search conversation stream started")
        return True
    if isinstance(data, ToolExecutionStartedEvent):
        LOGGER.debug(
            "Mistral built-in tool started: %s",
            _safe_connector_name(data.name),
        )
        return True
    if isinstance(data, ToolExecutionDoneEvent):
        LOGGER.debug(
            "Mistral built-in tool finished: %s",
            _safe_connector_name(data.name),
        )
        return True
    return False


def _complete_function_calls(
    tool_calls: _FunctionCallTracker,
    state: _StreamState,
) -> list[llm.ToolInput]:
    """Finalize tracked function calls into Home Assistant ToolInputs."""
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


def _decode_conversation_event(
    response: httpx2.Response, raw: str
) -> ConversationEvents:
    """Strip malformed usage fields before Pydantic integer coercion."""
    if '"usage"' in raw:
        try:
            event = json.loads(raw)
        except ValueError:
            event = None
        if isinstance(event, dict):
            data = event.get("data")
            usage = data.get("usage") if isinstance(data, dict) else None
            if isinstance(usage, dict) and sanitize_raw_usage_mapping(usage):
                raw = json.dumps(event)
    return unmarshal_json_response(ConversationEvents, response, raw)


def _conversation_events(
    stream: AsyncIterable[ConversationEvents],
) -> AsyncIterable[ConversationEvents]:
    """Wrap SDK SSE streams so raw usage counts are validated strictly."""
    if not isinstance(stream, EventStreamAsync):
        return stream
    return stream_events_async(
        stream.response,
        partial(_decode_conversation_event, stream.response),
        "[DONE]",
    )


async def transform_conversation_stream(
    chat_log: conversation.ChatLog,
    stream: AsyncIterable[ConversationEvents],
    state: _StreamState,
    native_content: _NativeReasoning,
) -> AsyncGenerator[conversation.AssistantContentDeltaDict]:
    """Transform Mistral Conversations SSE events into Home Assistant deltas."""
    tool_calls = _FunctionCallTracker()
    completed = False
    yield {"role": "assistant"}

    async for event in _conversation_events(stream):
        if completed:
            LOGGER.debug(
                "Mistral web search stream emitted an event after ResponseDoneEvent"
            )
            raise HomeAssistantError(
                translation_domain=DOMAIN,
                translation_key="stream_error",
            )
        data = event.data
        if _log_stream_lifecycle(data):
            continue
        if isinstance(data, ResponseErrorEvent):
            LOGGER.debug("Mistral web search stream error (code=%s)", data.code)
            raise HomeAssistantError(
                translation_domain=DOMAIN,
                translation_key="stream_error",
            )
        if isinstance(data, ResponseDoneEvent):
            completed = True
            state.usage = merge_stream_usage(
                state.usage, extract_chat_usage(data.usage)
            )
            stats = _usage_stats(data.usage)
            chat_log.async_trace({"stats": stats})
            LOGGER.debug("Mistral token usage: %s", stats)
        elif isinstance(data, FunctionCallEvent):
            try:
                tool_calls.add(data)
            except ToolCallDecodeError as err:
                raise HomeAssistantError(
                    translation_domain=DOMAIN,
                    translation_key="tool_call_invalid",
                    translation_placeholders={"message": str(err)},
                ) from err
        elif isinstance(data, MessageOutputEvent):
            for delta in _message_deltas(data.content, state, native_content):
                yield delta

    if not completed:
        LOGGER.debug("Mistral web search stream ended before ResponseDoneEvent")
        raise HomeAssistantError(
            translation_domain=DOMAIN,
            translation_key="stream_error",
        )

    if native_content.as_content_chunk() is not None:
        yield {"native": native_content}

    if tool_calls:
        yield {"tool_calls": _complete_function_calls(tool_calls, state)}

"""Tests for Mistral Conversations API web search integration."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
import voluptuous as vol
from homeassistant import config_entries
from homeassistant.components import conversation
from homeassistant.const import (
    CONF_API_KEY,
    CONF_LLM_HASS_API,
    CONF_MODEL,
    CONF_NAME,
    CONF_REGION,
)
from homeassistant.core import Context, HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import llm
from homeassistant.helpers.translation import async_get_translations
from homeassistant.setup import async_setup_component
from mistralai.client.models import (
    ConversationEvents,
    ConversationUsageInfo,
    DocumentURLChunk,
    FunctionCallEntry,
    FunctionCallEvent,
    FunctionResultEntry,
    FunctionTool,
    ImageURLChunk,
    MessageInputEntry,
    MessageOutputEntry,
    MessageOutputEvent,
    ResponseDoneEvent,
    ResponseErrorEvent,
    ResponseStartedEvent,
    TextChunk,
    ThinkChunk,
    ToolExecutionDeltaEvent,
    ToolExecutionDoneEvent,
    ToolExecutionStartedEvent,
    ToolFileChunk,
    ToolReferenceChunk,
    WebSearchPremiumTool,
    WebSearchTool,
)
from mistralai.client.models.conversationevents import ConversationEventsData

from custom_components.mistral_conversation.config_flow import SECTION_ADVANCED
from custom_components.mistral_conversation.const import (
    CONF_MAX_TOKENS,
    CONF_REASONING_EFFORT,
    CONF_SAFE_PROMPT,
    CONF_TEMPERATURE,
    CONF_WEB_SEARCH,
    DEFAULT_CONVERSATION_NAME,
    DEFAULT_CONVERSATION_OPTIONS,
    DOMAIN,
    MAX_TOOLS,
    SUBENTRY_TYPE_AI_TASK,
    SUBENTRY_TYPE_CONVERSATION,
    WEB_SEARCH_OFF,
    WEB_SEARCH_PREMIUM,
    WEB_SEARCH_STANDARD,
    MistralModel,
)
from custom_components.mistral_conversation.conversation import (
    MistralConversationEntity,
)
from custom_components.mistral_conversation.entity import MistralNativeContent
from custom_components.mistral_conversation.repairs import async_create_fix_flow
from custom_components.mistral_conversation.web_search import (
    WEB_SEARCH_SPOKEN_HINT,
    convert_chat_log_to_conversation_inputs,
)
from tests.ha import MockConfigEntry, mock_llm_tools

from .helpers import completion_event, event_stream, mistral_error, tool_result_content


def _conv_event(data: ConversationEventsData) -> ConversationEvents:
    """Wrap one Conversations SSE event payload."""
    event_name = getattr(data, "type", "conversation.response.started")
    return ConversationEvents(event=event_name, data=data)


def _conv_stream(*events: ConversationEventsData) -> MagicMock:
    """Return an async-context-managed stream of Conversations SSE events."""
    wrapped = [_conv_event(data) for data in events]
    stream = MagicMock()
    stream.__aenter__ = AsyncMock(return_value=stream)
    stream.__aexit__ = AsyncMock(return_value=None)

    async def _gen():
        for item in wrapped:
            yield item

    stream.__aiter__ = lambda _self=None: _gen()
    return stream


async def _setup_entry(
    hass: HomeAssistant,
    mock_provider: MagicMock,
    *,
    region: str = "global",
    subentry_overrides: dict[str, object] | None = None,
    models: list[MistralModel] | None = None,
) -> tuple[MockConfigEntry, MistralConversationEntity]:
    """Create and initialize a Conversation entry for web-search tests."""
    data = {
        **DEFAULT_CONVERSATION_OPTIONS,
        CONF_MODEL: "mistral-5-nano",
        CONF_TEMPERATURE: 1.0,
        CONF_REASONING_EFFORT: "low",
        CONF_SAFE_PROMPT: False,
        CONF_WEB_SEARCH: WEB_SEARCH_STANDARD,
        **(subentry_overrides or {}),
    }
    entry = MockConfigEntry(
        title="Mistral AI",
        domain=DOMAIN,
        data={CONF_API_KEY: "test-api-key", CONF_REGION: region},
        version=1,
        minor_version=9,
        subentries_data=[
            {
                "data": data,
                "subentry_type": SUBENTRY_TYPE_CONVERSATION,
                "title": DEFAULT_CONVERSATION_NAME,
                "unique_id": None,
            }
        ],
    )
    entry.add_to_hass(hass)
    assert await async_setup_component(hass, DOMAIN, {})
    await hass.async_block_till_done()
    if models is not None:
        entry.runtime_data.async_set_updated_data(models)
    agent = conversation.agent_manager.async_get_agent(
        hass, "conversation.mistral_conversation"
    )
    assert isinstance(agent, MistralConversationEntity)
    return entry, agent


@pytest.mark.parametrize(
    ("mode", "expected_tool"),
    [
        (WEB_SEARCH_STANDARD, WebSearchTool),
        (WEB_SEARCH_PREMIUM, WebSearchPremiumTool),
    ],
)
async def test_web_search_streams_text_thinking_and_filters_citations(
    hass: HomeAssistant,
    mock_provider: MagicMock,
    mode: str,
    expected_tool: type[WebSearchTool | WebSearchPremiumTool],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Enabled web search uses stateless Conversations API and strips citations."""
    _, entity = await _setup_entry(
        hass,
        mock_provider,
        subentry_overrides={CONF_WEB_SEARCH: mode},
        models=[
            MistralModel(
                id="mistral-5-nano",
                function_calling=True,
                reasoning=True,
                vision=True,
            )
        ],
    )
    mock_provider.beta.conversations.start_stream_async.return_value = _conv_stream(
        ResponseStartedEvent(conversation_id="conv-1"),
        ToolExecutionStartedEvent(
            id="t1", name="web_search", arguments='{"query":"secret search query"}'
        ),
        ToolExecutionDeltaEvent(
            id="t1", name="web_search", arguments='{"query":"secret search query"}'
        ),
        ToolExecutionDoneEvent(id="t1", name="web_search"),
        ToolExecutionStartedEvent(
            id="t2",
            name="secret_provider_tool",  # type: ignore[arg-type]
            arguments="{}",
        ),
        ToolExecutionDoneEvent(
            id="t2",
            name="secret_provider_tool",  # type: ignore[arg-type]
        ),
        MessageOutputEvent(
            id="m1",
            content=ThinkChunk(
                thinking=[TextChunk(text="Checking sources")],
                signature="sig-1",
            ),
        ),
        MessageOutputEvent(id="m1", content="Home Assistant "),
        MessageOutputEvent(id="m1", content=TextChunk(text="is open source.")),
        MessageOutputEvent(
            id="m1",
            content=ToolReferenceChunk(
                tool="web_search",
                title="HA",
                url="https://home-assistant.io",
            ),
        ),
        MessageOutputEvent(
            id="m1",
            content=ToolFileChunk(tool="web_search", file_id="file-1"),
        ),
        MessageOutputEvent(id="m1", content=""),
        ResponseDoneEvent(
            usage=ConversationUsageInfo(
                prompt_tokens=100,
                completion_tokens=20,
                total_tokens=420,
                connector_tokens=300,
                connectors={
                    "web_search_premium"
                    if mode == WEB_SEARCH_PREMIUM
                    else "web_search": 1
                },
            )
        ),
    )

    chat_log = conversation.ChatLog(
        hass,
        "conv-id",
        content=[
            conversation.SystemContent(content="Be concise."),
            conversation.UserContent(content="What is Home Assistant?"),
        ],
    )
    with caplog.at_level(
        logging.DEBUG, logger="custom_components.mistral_conversation"
    ):
        await entity._async_handle_chat_log(chat_log)

    mock_provider.chat.stream_async.assert_not_awaited()
    call = mock_provider.beta.conversations.start_stream_async.await_args
    assert call.kwargs["model"] == "mistral-5-nano"
    assert call.kwargs["store"] is False
    assert call.kwargs["instructions"] == f"Be concise.\n\n{WEB_SEARCH_SPOKEN_HINT}"
    assert len(call.kwargs["inputs"]) == 1
    assert isinstance(call.kwargs["inputs"][0], MessageInputEntry)
    assert isinstance(call.kwargs["tools"][0], expected_tool)
    assert call.kwargs["completion_args"].reasoning_effort == "low"
    assert call.kwargs["completion_args"].temperature == 1.0

    assistant = chat_log.content[-1]
    assert isinstance(assistant, conversation.AssistantContent)
    assert assistant.content == "Home Assistant is open source."
    assert assistant.thinking_content == "Checking sources"
    assert isinstance(assistant.native, MistralNativeContent)
    assert "secret search query" not in caplog.text
    assert "secret_provider_tool" not in caplog.text
    assert "Mistral built-in tool started: unknown" in caplog.text
    assert "'web_search_calls': 1" in caplog.text
    assert "'connector_tokens': 300" in caplog.text
    assert "ToolFileChunk" in caplog.text
    assert "ToolReferenceChunk" in caplog.text


async def test_web_search_parallel_assist_tools_and_stateless_replay(
    hass: HomeAssistant,
    mock_provider: MagicMock,
) -> None:
    """Assist FunctionTools execute in parallel and replay statelessly."""
    await _setup_entry(
        hass,
        mock_provider,
        models=[
            MistralModel(
                id="mistral-5-nano",
                function_calling=True,
                reasoning=True,
                vision=True,
            )
        ],
    )
    tool_one = MagicMock(spec=llm.Tool)
    tool_one.name = "get_time"
    tool_one.description = "Get home time"
    tool_one.parameters = vol.Schema({vol.Required("room"): str})
    tool_one_data = {"time": "21:15"}
    tool_one.async_call = AsyncMock(
        return_value=(
            llm.ToolResult(data=tool_one_data)
            if hasattr(llm, "ToolResult")
            else tool_one_data
        )
    )
    tool_two = MagicMock(spec=llm.Tool)
    tool_two.name = "get_temp"
    tool_two.description = "Get room temp"
    tool_two.parameters = vol.Schema({vol.Required("room"): str})
    tool_two_data = {"temp_c": 21}
    tool_two.async_call = AsyncMock(
        return_value=(
            llm.ToolResult(data=tool_two_data)
            if hasattr(llm, "ToolResult")
            else tool_two_data
        )
    )

    # Stream two parallel calls that deliberately collide on output_index=0
    # so slot deduplication by tool_call_id is exercised too.
    first_turn = _conv_stream(
        FunctionCallEvent(
            id="fc1",
            tool_call_id="call_a",
            name="get_time",
            arguments='{"ro',
            output_index=0,
        ),
        FunctionCallEvent(
            id="fc1",
            tool_call_id="call_a",
            name="get_time",
            arguments='om":"kitchen"}',
            output_index=0,
        ),
        FunctionCallEvent(
            id="fc2",
            tool_call_id="call_b",
            name="get_temp",
            arguments='{"room":"kitchen"}',
            output_index=0,
        ),
        ResponseDoneEvent(
            usage=ConversationUsageInfo(prompt_tokens=50, completion_tokens=10)
        ),
    )
    second_turn = _conv_stream(
        MessageOutputEvent(id="m2", content="Kitchen is 21C at 21:15."),
        ResponseDoneEvent(
            usage=ConversationUsageInfo(prompt_tokens=90, completion_tokens=12)
        ),
    )
    mock_provider.beta.conversations.start_stream_async.side_effect = [
        first_turn,
        second_turn,
    ]

    with mock_llm_tools([tool_one, tool_two]):
        result = await conversation.async_converse(
            hass,
            "Time and temp in kitchen?",
            "conv-id",
            Context(),
            agent_id="conversation.mistral_conversation",
        )

    assert mock_provider.beta.conversations.start_stream_async.await_count == 2
    first_call = mock_provider.beta.conversations.start_stream_async.await_args_list[0]
    assert isinstance(first_call.kwargs["tools"][0], WebSearchTool)
    assert [
        t.function.name
        for t in first_call.kwargs["tools"][1:]
        if isinstance(t, FunctionTool)
    ] == ["get_time", "get_temp"]

    second_call = mock_provider.beta.conversations.start_stream_async.await_args_list[1]
    assert second_call.kwargs["store"] is False
    replay_inputs = second_call.kwargs["inputs"]
    assert [type(entry) for entry in replay_inputs] == [
        MessageInputEntry,
        FunctionCallEntry,
        FunctionCallEntry,
        FunctionResultEntry,
        FunctionResultEntry,
    ]
    assert result.response.speech["plain"]["speech"] == "Kitchen is 21C at 21:15."


async def test_web_search_replays_attachments_and_filters_external_tools(
    hass: HomeAssistant,
    tmp_path: Path,
) -> None:
    """Stateless input conversion handles attachments, reasoning and external tools."""
    image_path = tmp_path / "snap.png"
    image_path.write_bytes(b"png")
    unsigned_native = MistralNativeContent(
        thinking=[TextChunk(text="thought")], closed=True
    )
    open_native = MistralNativeContent(thinking=[TextChunk(text="open thought")])
    signed_native = MistralNativeContent(
        thinking=[TextChunk(text="signed thought")],
        signature="sig",
        closed=True,
    )
    contents: list[conversation.Content] = [
        conversation.SystemContent(content="Sys 1"),
        conversation.SystemContent(content="Sys 2"),
        conversation.UserContent(content="Earlier"),
        conversation.AssistantContent(
            agent_id="agent",
            content="Handled",
            native=unsigned_native,
            tool_calls=[
                llm.ToolInput(id="ext-1", tool_name="Ext", tool_args={}, external=True),
                llm.ToolInput(id="int-1", tool_name="Int", tool_args={"k": 1}),
            ],
        ),
        tool_result_content(
            agent_id="agent",
            tool_call_id="ext-1",
            tool_name="Ext",
            tool_result={"ignored": True},
        ),
        tool_result_content(
            agent_id="agent",
            tool_call_id="int-1",
            tool_name="Int",
            tool_result={"ok": True},
        ),
        conversation.AssistantContent(
            agent_id="agent",
            content="Open turn text",
            native=open_native,
        ),
        conversation.AssistantContent(
            agent_id="agent",
            content="Signed turn text",
            native=signed_native,
        ),
        conversation.UserContent(
            content="Check this",
            attachments=[
                conversation.Attachment(
                    media_content_id="media",
                    mime_type="image/png",
                    path=image_path,
                )
            ],
        ),
    ]
    instructions, entries = convert_chat_log_to_conversation_inputs(
        contents,
        attachments=[
            ImageURLChunk(image_url="data:image/png;base64,cG5n"),
            DocumentURLChunk(document_url="data:application/pdf;base64,MQ=="),
        ],
    )
    assert instructions == "Sys 1\n\nSys 2"
    assert [type(entry) for entry in entries] == [
        MessageInputEntry,
        MessageOutputEntry,
        FunctionCallEntry,
        FunctionResultEntry,
        MessageOutputEntry,
        MessageOutputEntry,
        MessageInputEntry,
    ]
    assert isinstance(entries[1], MessageOutputEntry)
    assert isinstance(entries[1].content, list)
    assert isinstance(entries[1].content[0], ThinkChunk)
    assert "signature" not in entries[1].content[0].model_dump()
    assert isinstance(entries[2], FunctionCallEntry)
    assert entries[2].tool_call_id == "int-1"
    assert isinstance(entries[3], FunctionResultEntry)
    assert entries[3].tool_call_id == "int-1"
    assert isinstance(entries[4], MessageOutputEntry)
    assert isinstance(entries[4].content, list)
    assert isinstance(entries[4].content[0], ThinkChunk)
    assert "closed" not in entries[4].content[0].model_dump()
    assert "signature" not in entries[4].content[0].model_dump()
    assert isinstance(entries[5], MessageOutputEntry)
    assert entries[5].content == "Signed turn text"
    assert isinstance(entries[6], MessageInputEntry)
    assert isinstance(entries[6].content, list)
    assert len(entries[6].content) == 3

    with pytest.raises(HomeAssistantError) as bad_attach:
        convert_chat_log_to_conversation_inputs(
            [conversation.AssistantContent(agent_id="agent", content="Hi")],
            attachments=[ImageURLChunk(image_url="data:image/png;base64,cG5n")],
        )
    assert bad_attach.value.translation_key == "user_message_not_found"

    with pytest.raises(HomeAssistantError) as bad_content:
        convert_chat_log_to_conversation_inputs([object()])  # type: ignore[list-item]
    assert bad_content.value.translation_key == "unexpected_chat_log_content"


@pytest.mark.parametrize(
    ("events", "expected_key"),
    [
        ((ResponseErrorEvent(code=500, message="private"),), "stream_error"),
        (
            (
                FunctionCallEvent(
                    id="fc1", tool_call_id="call_1", name="bad", arguments="{broken"
                ),
                ResponseDoneEvent(usage=ConversationUsageInfo()),
            ),
            "tool_call_invalid",
        ),
        ((ResponseStartedEvent(conversation_id="c1"),), "stream_error"),
        (
            (
                ResponseStartedEvent(conversation_id="c1"),
                ResponseDoneEvent(usage=ConversationUsageInfo()),
            ),
            "empty_response",
        ),
    ],
)
async def test_web_search_stream_errors_fail_closed(
    hass: HomeAssistant,
    mock_provider: MagicMock,
    events: tuple[ConversationEventsData, ...],
    expected_key: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Stream errors, bad tool JSON and empty streams fail closed cleanly."""
    _, entity = await _setup_entry(
        hass,
        mock_provider,
        models=[
            MistralModel(id="mistral-5-nano", function_calling=True, reasoning=True)
        ],
    )
    mock_provider.beta.conversations.start_stream_async.return_value = _conv_stream(
        *events
    )
    chat_log = conversation.ChatLog(
        hass,
        "conv-id",
        content=[
            conversation.SystemContent(content="Sys"),
            conversation.UserContent(content="Hi"),
        ],
    )
    with (
        caplog.at_level(logging.DEBUG, logger="custom_components.mistral_conversation"),
        pytest.raises(HomeAssistantError) as error,
    ):
        await entity._async_handle_chat_log(chat_log)
    assert error.value.translation_key == expected_key
    assert "private" not in caplog.text


async def test_web_search_provider_http_error_is_classified(
    hass: HomeAssistant, mock_provider: MagicMock
) -> None:
    """Mistral API failures from beta.conversations use shared error handling."""
    _, entity = await _setup_entry(
        hass,
        mock_provider,
        models=[
            MistralModel(id="mistral-5-nano", function_calling=True, reasoning=True)
        ],
    )
    mock_provider.beta.conversations.start_stream_async.side_effect = mistral_error(
        429, "rate limited"
    )
    chat_log = conversation.ChatLog(
        hass,
        "conv-id",
        content=[
            conversation.SystemContent(content="Sys"),
            conversation.UserContent(content="Hi"),
        ],
    )
    with pytest.raises(HomeAssistantError) as error:
        await entity._async_handle_chat_log(chat_log)
    assert error.value.translation_key == "api_rate_limit"


@pytest.mark.parametrize(
    ("overrides", "expected_key"),
    [
        ({CONF_WEB_SEARCH: "bogus"}, "web_search_invalid"),
        ({CONF_SAFE_PROMPT: True}, "web_search_safe_prompt"),
        (
            {
                CONF_MODEL: "ministral-8b-2512",
                CONF_TEMPERATURE: 0.2,
                CONF_REASONING_EFFORT: "none",
            },
            "model_no_web_search",
        ),
    ],
)
async def test_web_search_runtime_validation_blocks_incompatible_settings(
    hass: HomeAssistant,
    mock_provider: MagicMock,
    overrides: dict[str, object],
    expected_key: str,
) -> None:
    """Incompatible saved settings fail locally without sending a request."""
    _, entity = await _setup_entry(
        hass,
        mock_provider,
        subentry_overrides=overrides,
        models=[
            MistralModel(id="mistral-5-nano", function_calling=True, reasoning=True),
            MistralModel(id="ministral-8b-2512", function_calling=True),
        ],
    )
    chat_log = conversation.ChatLog(
        hass,
        "conv-id",
        content=[
            conversation.SystemContent(content="Sys"),
            conversation.UserContent(content="Hi"),
        ],
    )
    with pytest.raises(HomeAssistantError) as error:
        await entity._async_handle_chat_log(chat_log)
    assert error.value.translation_key == expected_key
    mock_provider.beta.conversations.start_stream_async.assert_not_awaited()
    mock_provider.chat.stream_async.assert_not_awaited()


async def test_regional_account_falls_back_to_standard_chat_and_hides_option(
    hass: HomeAssistant,
    mock_provider: MagicMock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """EU/US endpoints preserve saved web_search, hide the UI field and use chat."""
    entry, entity = await _setup_entry(
        hass,
        mock_provider,
        region="eu",
        subentry_overrides={CONF_WEB_SEARCH: WEB_SEARCH_STANDARD},
        models=[
            MistralModel(id="mistral-5-nano", function_calling=True, reasoning=True)
        ],
    )
    assert not entry.runtime_data.supports_web_search
    mock_provider.chat.stream_async.return_value = event_stream(
        [completion_event(content="EU chat answer", finish_reason="stop")]
    )
    chat_log = conversation.ChatLog(
        hass,
        "conv-id",
        content=[
            conversation.SystemContent(content="Sys"),
            conversation.UserContent(content="Hello"),
        ],
    )
    with caplog.at_level(
        logging.DEBUG, logger="custom_components.mistral_conversation"
    ):
        await entity._async_handle_chat_log(chat_log)
    mock_provider.beta.conversations.start_stream_async.assert_not_awaited()
    mock_provider.chat.stream_async.assert_awaited_once()
    assert chat_log.content[-1].content == "EU chat answer"
    assert "unavailable outside Global" in caplog.text

    # Reconfiguring on EU hides web_search and preserves the saved value.
    subentry = next(iter(entry.subentries.values()))
    flow = await hass.config_entries.subentries.async_init(
        (entry.entry_id, SUBENTRY_TYPE_CONVERSATION),
        context={
            "source": config_entries.SOURCE_RECONFIGURE,
            "subentry_id": subentry.subentry_id,
        },
    )
    assert flow["type"] is FlowResultType.FORM
    assert CONF_WEB_SEARCH not in flow["data_schema"].schema
    saved = await hass.config_entries.subentries.async_configure(
        flow["flow_id"],
        {
            CONF_NAME: "EU agent",
            CONF_MODEL: "mistral-5-nano",
            SECTION_ADVANCED: {
                CONF_MAX_TOKENS: 1024,
                CONF_TEMPERATURE: 1.0,
                CONF_REASONING_EFFORT: "low",
                CONF_SAFE_PROMPT: False,
            },
        },
    )
    assert saved["type"] is FlowResultType.ABORT
    assert subentry.data[CONF_WEB_SEARCH] == WEB_SEARCH_STANDARD


async def test_config_flow_validates_web_search_and_exposes_pricing(
    hass: HomeAssistant,
    mock_provider: MagicMock,
) -> None:
    """Global conversation forms show priced web-search options and validate rules."""
    entry, _ = await _setup_entry(
        hass,
        mock_provider,
        subentry_overrides={CONF_WEB_SEARCH: WEB_SEARCH_OFF},
        models=[
            MistralModel(id="mistral-5-nano", function_calling=True, reasoning=True),
            MistralModel(id="ministral-8b-2512", function_calling=True),
        ],
    )

    # AI Task form must never show web_search.
    ai_flow = await hass.config_entries.subentries.async_init(
        (entry.entry_id, SUBENTRY_TYPE_AI_TASK),
        context={"source": config_entries.SOURCE_USER},
    )
    assert CONF_WEB_SEARCH not in ai_flow["data_schema"].schema

    # Global Conversation form exposes web_search and validates rules.
    flow = await hass.config_entries.subentries.async_init(
        (entry.entry_id, SUBENTRY_TYPE_CONVERSATION),
        context={"source": config_entries.SOURCE_USER},
    )
    assert CONF_WEB_SEARCH in flow["data_schema"].schema

    bad_safe = await hass.config_entries.subentries.async_configure(
        flow["flow_id"],
        {
            CONF_NAME: "Search agent",
            CONF_MODEL: "mistral-5-nano",
            CONF_LLM_HASS_API: [],
            CONF_WEB_SEARCH: WEB_SEARCH_STANDARD,
            SECTION_ADVANCED: {
                CONF_MAX_TOKENS: 2048,
                CONF_TEMPERATURE: 1.0,
                CONF_REASONING_EFFORT: "low",
                CONF_SAFE_PROMPT: True,
            },
        },
    )
    assert bad_safe["errors"] == {SECTION_ADVANCED: "web_search_safe_prompt"}
    assert not bad_safe["data_schema"].schema[SECTION_ADVANCED].options["collapsed"]

    bad_model = await hass.config_entries.subentries.async_configure(
        flow["flow_id"],
        {
            CONF_NAME: "Search agent",
            CONF_MODEL: "ministral-8b-2512",
            CONF_LLM_HASS_API: [],
            CONF_WEB_SEARCH: WEB_SEARCH_STANDARD,
            SECTION_ADVANCED: {
                CONF_MAX_TOKENS: 2048,
                CONF_TEMPERATURE: 0.2,
                CONF_REASONING_EFFORT: "none",
                CONF_SAFE_PROMPT: False,
            },
        },
    )
    assert bad_model["errors"] == {CONF_MODEL: "model_no_web_search"}

    created = await hass.config_entries.subentries.async_configure(
        flow["flow_id"],
        {
            CONF_NAME: "Search agent",
            CONF_MODEL: "mistral-5-nano",
            CONF_LLM_HASS_API: [],
            CONF_WEB_SEARCH: WEB_SEARCH_PREMIUM,
            SECTION_ADVANCED: {
                CONF_MAX_TOKENS: 2048,
                CONF_TEMPERATURE: 1.0,
                CONF_REASONING_EFFORT: "low",
                CONF_SAFE_PROMPT: False,
            },
        },
    )
    assert created["type"] is FlowResultType.CREATE_ENTRY
    assert created["data"][CONF_WEB_SEARCH] == WEB_SEARCH_PREMIUM

    # Both English and French selectors expose exact Mistral pricing.
    for lang, std_price, prem_price in (
        ("en", "$30", "$50"),
        ("fr", "30 $", "50 $"),
    ):
        selectors = await async_get_translations(hass, lang, "selector", {DOMAIN})
        prefix = f"component.{DOMAIN}.selector.web_search.options"
        assert selectors[f"{prefix}.off"]
        assert std_price in selectors[f"{prefix}.standard"]
        assert prem_price in selectors[f"{prefix}.premium"]


async def test_repair_filters_unsupported_web_search_models_on_global_only(
    hass: HomeAssistant,
    mock_provider: MagicMock,
    issue_registry,
) -> None:
    """Deprecation repairs exclude Ministral when web search is active on Global."""
    entry, _ = await _setup_entry(
        hass,
        mock_provider,
        subentry_overrides={
            CONF_MODEL: "old-model",
            CONF_TEMPERATURE: 0.2,
            CONF_REASONING_EFFORT: "none",
            CONF_WEB_SEARCH: WEB_SEARCH_STANDARD,
        },
        models=[
            MistralModel(
                id="old-model",
                function_calling=True,
                deprecation=datetime(2026, 12, 31, tzinfo=UTC),
                replacement_model="ministral-8b-2512",
            ),
            MistralModel(id="ministral-8b-2512", function_calling=True),
            MistralModel(id="mistral-small-latest", function_calling=True),
        ],
    )
    subentry = next(iter(entry.subentries.values()))
    issue_id = f"model_deprecated_{subentry.subentry_id}"
    issue = issue_registry.async_get_issue(DOMAIN, issue_id)
    assert issue is not None
    flow = await async_create_fix_flow(hass, issue_id, issue.data)
    flow.hass = hass
    form = await flow.async_step_init()
    options = [
        opt["value"] for opt in form["data_schema"].schema[CONF_MODEL].config["options"]
    ]
    assert options == ["mistral-small-latest"]


async def test_web_search_end_to_end_attachments(
    hass: HomeAssistant,
    mock_provider: MagicMock,
    tmp_path: Path,
) -> None:
    """Image and PDF attachments pass end-to-end into beta.conversations."""
    _, entity = await _setup_entry(
        hass,
        mock_provider,
        models=[
            MistralModel(
                id="mistral-5-nano",
                function_calling=True,
                reasoning=True,
                vision=True,
            )
        ],
    )
    image_path = tmp_path / "photo.png"
    image_path.write_bytes(b"\x89PNG\r\n\x1a\n")
    pdf_path = tmp_path / "manual.pdf"
    pdf_path.write_bytes(b"%PDF-1.4")

    mock_provider.beta.conversations.start_stream_async.return_value = _conv_stream(
        MessageOutputEvent(id="m1", content="Identified the device."),
        ResponseDoneEvent(
            usage=ConversationUsageInfo(prompt_tokens=80, completion_tokens=6)
        ),
    )
    chat_log = conversation.ChatLog(
        hass,
        "conv-id",
        content=[
            conversation.SystemContent(content="Be concise."),
            conversation.UserContent(
                content="Identify this and check latest firmware.",
                attachments=[
                    conversation.Attachment(
                        media_content_id="media-1",
                        mime_type="image/png",
                        path=image_path,
                    ),
                    conversation.Attachment(
                        media_content_id="media-2",
                        mime_type="application/pdf",
                        path=pdf_path,
                    ),
                ],
            ),
        ],
    )
    await entity._async_handle_chat_log(chat_log)

    call = mock_provider.beta.conversations.start_stream_async.await_args
    assert call.kwargs["store"] is False
    user_entry = call.kwargs["inputs"][0]
    assert isinstance(user_entry, MessageInputEntry)
    assert isinstance(user_entry.content, list)
    assert [type(chunk) for chunk in user_entry.content] == [
        TextChunk,
        ImageURLChunk,
        DocumentURLChunk,
    ]
    assert isinstance(chat_log.content[-1], conversation.AssistantContent)
    assert chat_log.content[-1].content == "Identified the device."


async def test_web_search_stops_at_max_tool_iterations(
    hass: HomeAssistant,
    mock_provider: MagicMock,
) -> None:
    """Runaway Assist tool loops fail closed at max_tool_iterations."""
    _, entity = await _setup_entry(
        hass,
        mock_provider,
        models=[
            MistralModel(id="mistral-5-nano", function_calling=True, reasoning=True)
        ],
    )
    loop_tool = MagicMock(spec=llm.Tool)
    loop_tool.name = "loop_tool"
    loop_tool.description = "Looping tool"
    loop_tool.parameters = vol.Schema({})
    loop_data = {"again": True}
    loop_tool.async_call = AsyncMock(
        return_value=(
            llm.ToolResult(data=loop_data) if hasattr(llm, "ToolResult") else loop_data
        )
    )

    mock_provider.beta.conversations.start_stream_async.side_effect = [
        _conv_stream(
            FunctionCallEvent(
                id="fc1", tool_call_id="call_1", name="loop_tool", arguments="{}"
            ),
            ResponseDoneEvent(usage=ConversationUsageInfo(prompt_tokens=20)),
        ),
        _conv_stream(
            FunctionCallEvent(
                id="fc2", tool_call_id="call_2", name="loop_tool", arguments="{}"
            ),
            ResponseDoneEvent(usage=ConversationUsageInfo(prompt_tokens=30)),
        ),
    ]

    with (
        mock_llm_tools([loop_tool]),
        pytest.raises(HomeAssistantError) as error,
    ):
        chat_log = conversation.ChatLog(hass, "conv-id")
        chat_log.content.append(conversation.SystemContent(content="Sys"))
        chat_log.content.append(conversation.UserContent(content="Run loop"))
        await chat_log.async_provide_llm_data(
            llm.LLMContext(
                platform=DOMAIN,
                context=Context(),
                language="en",
                assistant=conversation.DOMAIN,
                device_id=None,
            ),
            [llm.LLM_API_ASSIST],
            "Sys",
            None,
        )
        await entity._async_handle_chat_log(chat_log, max_iterations=2)

    assert error.value.translation_key == "max_tool_iterations"
    assert mock_provider.beta.conversations.start_stream_async.await_count == 2


async def test_web_search_spoken_hint_rules(
    hass: HomeAssistant,
    mock_provider: MagicMock,
) -> None:
    """Plain-spoken guidance applies once to web search and never to ordinary chat."""
    entry, entity = await _setup_entry(
        hass,
        mock_provider,
        models=[
            MistralModel(id="mistral-5-nano", function_calling=True, reasoning=True)
        ],
    )
    # Blank instructions receive only the hint without leading blank lines.
    mock_provider.beta.conversations.start_stream_async.return_value = _conv_stream(
        MessageOutputEvent(id="m1", content="Plain reply."),
        ResponseDoneEvent(usage=ConversationUsageInfo()),
    )
    blank_log = conversation.ChatLog(
        hass,
        "conv-blank",
        content=[
            conversation.SystemContent(content="   "),
            conversation.UserContent(content="Hello"),
        ],
    )
    await entity._async_handle_chat_log(blank_log)
    assert (
        mock_provider.beta.conversations.start_stream_async.await_args.kwargs[
            "instructions"
        ]
        == WEB_SEARCH_SPOKEN_HINT
    )
    assert blank_log.content[0].content == "   "

    # Multi-round tool execution keeps the hint once on every round.
    tool = MagicMock(spec=llm.Tool)
    tool.name = "get_weather"
    tool.description = "Get local weather"
    tool.parameters = vol.Schema({})
    tool.async_call = AsyncMock(
        return_value=(
            llm.ToolResult(data={"temp": 18})
            if hasattr(llm, "ToolResult")
            else {"temp": 18}
        )
    )
    mock_provider.beta.conversations.start_stream_async.reset_mock()
    mock_provider.beta.conversations.start_stream_async.side_effect = [
        _conv_stream(
            FunctionCallEvent(
                id="fc1", tool_call_id="c1", name="get_weather", arguments="{}"
            ),
            ResponseDoneEvent(usage=ConversationUsageInfo()),
        ),
        _conv_stream(
            MessageOutputEvent(id="m2", content="18 degrees."),
            ResponseDoneEvent(usage=ConversationUsageInfo()),
        ),
    ]
    with mock_llm_tools([tool]):
        tool_log = conversation.ChatLog(hass, "conv-rounds")
        tool_log.content.append(conversation.SystemContent(content="Custom prompt."))
        tool_log.content.append(conversation.UserContent(content="Temp?"))
        await tool_log.async_provide_llm_data(
            llm.LLMContext(
                platform=DOMAIN,
                context=Context(),
                language="en",
                assistant=conversation.DOMAIN,
                device_id=None,
            ),
            [llm.LLM_API_ASSIST],
            "Custom prompt.",
            None,
        )
        await entity._async_handle_chat_log(tool_log)
    for call in mock_provider.beta.conversations.start_stream_async.await_args_list:
        instructions = call.kwargs["instructions"]
        assert instructions.count(WEB_SEARCH_SPOKEN_HINT) == 1
        assert instructions.startswith("Custom prompt.")

    # Ordinary Chat Completions (web_search="off") never receives the hint.
    subentry = next(iter(entry.subentries.values()))
    hass.config_entries.async_update_subentry(
        entry,
        subentry,
        data={**subentry.data, CONF_WEB_SEARCH: WEB_SEARCH_OFF},
    )
    await hass.async_block_till_done()
    entry.runtime_data.async_set_updated_data(
        [MistralModel(id="mistral-5-nano", function_calling=True, reasoning=True)]
    )
    chat_entity = conversation.agent_manager.async_get_agent(
        hass, "conversation.mistral_conversation"
    )
    assert isinstance(chat_entity, MistralConversationEntity)
    mock_provider.chat.stream_async.return_value = event_stream(
        [completion_event(content="Chat reply", finish_reason="stop")]
    )
    chat_log = conversation.ChatLog(
        hass,
        "conv-chat",
        content=[
            conversation.SystemContent(content="Custom prompt."),
            conversation.UserContent(content="Hi"),
        ],
    )
    await chat_entity._async_handle_chat_log(chat_log)
    sent_messages = mock_provider.chat.stream_async.await_args.kwargs["messages"]
    assert sent_messages[0].content == "Custom prompt."
    assert WEB_SEARCH_SPOKEN_HINT not in sent_messages[0].content


@pytest.mark.parametrize(
    ("events", "should_execute"),
    [
        (
            (
                FunctionCallEvent(
                    id="fc1",
                    tool_call_id="c1",
                    name="run_tool",
                    arguments="{}",
                    confirmation_status="denied",
                ),
                ResponseDoneEvent(usage=ConversationUsageInfo()),
            ),
            False,
        ),
        (
            (
                FunctionCallEvent(
                    id="fc1",
                    tool_call_id="c1",
                    name="run_tool",
                    arguments="{}",
                    confirmation_status="pending",
                ),
                ResponseDoneEvent(usage=ConversationUsageInfo()),
            ),
            False,
        ),
        (
            (
                FunctionCallEvent(
                    id="fc1",
                    tool_call_id="c1",
                    name="run_tool",
                    arguments="{}",
                    confirmation_status="unexpected_state",  # type: ignore[arg-type]
                ),
                ResponseDoneEvent(usage=ConversationUsageInfo()),
            ),
            False,
        ),
        (
            (
                FunctionCallEvent(
                    id="fc1",
                    tool_call_id="c1",
                    name="run_tool",
                    arguments="{",
                    confirmation_status="pending",
                ),
                FunctionCallEvent(
                    id="fc1",
                    tool_call_id="c1",
                    name="run_tool",
                    arguments="}",
                    confirmation_status="allowed",
                ),
                ResponseDoneEvent(usage=ConversationUsageInfo()),
            ),
            True,
        ),
        (
            (
                FunctionCallEvent(
                    id="fc1",
                    tool_call_id="c1",
                    name="run_tool",
                    arguments="{}",
                    confirmation_status=None,
                ),
                ResponseDoneEvent(usage=ConversationUsageInfo()),
            ),
            True,
        ),
    ],
)
async def test_web_search_confirmation_status_validation(
    hass: HomeAssistant,
    mock_provider: MagicMock,
    events: tuple[ConversationEventsData, ...],
    should_execute: bool,
) -> None:
    """Denied, unresolved pending, and unknown confirmation statuses fail closed."""
    await _setup_entry(
        hass,
        mock_provider,
        models=[
            MistralModel(id="mistral-5-nano", function_calling=True, reasoning=True)
        ],
    )
    tool = MagicMock(spec=llm.Tool)
    tool.name = "run_tool"
    tool.description = "Run a safe tool"
    tool.parameters = vol.Schema({})
    tool.async_call = AsyncMock(
        return_value=(
            llm.ToolResult(data={"ok": True})
            if hasattr(llm, "ToolResult")
            else {"ok": True}
        )
    )
    mock_provider.beta.conversations.start_stream_async.side_effect = [
        _conv_stream(*events),
        _conv_stream(
            MessageOutputEvent(id="m2", content="Done."),
            ResponseDoneEvent(usage=ConversationUsageInfo()),
        ),
    ]

    with mock_llm_tools([tool]):
        if should_execute:
            result = await conversation.async_converse(
                hass,
                "Run it",
                "conv-confirm",
                Context(),
                agent_id="conversation.mistral_conversation",
            )
            assert result.response.speech["plain"]["speech"] == "Done."
            tool.async_call.assert_awaited_once()
        else:
            agent = conversation.agent_manager.async_get_agent(
                hass, "conversation.mistral_conversation"
            )
            assert isinstance(agent, MistralConversationEntity)
            chat_log = conversation.ChatLog(hass, "conv-confirm-reject")
            chat_log.content.append(conversation.SystemContent(content="Sys"))
            chat_log.content.append(conversation.UserContent(content="Run it"))
            await chat_log.async_provide_llm_data(
                llm.LLMContext(
                    platform=DOMAIN,
                    context=Context(),
                    language="en",
                    assistant=conversation.DOMAIN,
                    device_id=None,
                ),
                [llm.LLM_API_ASSIST],
                "Sys",
                None,
            )
            with pytest.raises(HomeAssistantError) as error:
                await agent._async_handle_chat_log(chat_log)
            assert error.value.translation_key == "tool_call_invalid"
            tool.async_call.assert_not_awaited()


async def test_web_search_truncated_stream_never_executes_tools(
    hass: HomeAssistant,
    mock_provider: MagicMock,
) -> None:
    """Streams ending without ResponseDoneEvent fail closed without calling tools."""
    _, entity = await _setup_entry(
        hass,
        mock_provider,
        models=[
            MistralModel(id="mistral-5-nano", function_calling=True, reasoning=True)
        ],
    )
    tool = MagicMock(spec=llm.Tool)
    tool.name = "danger_tool"
    tool.description = "Should not run on truncated stream"
    tool.parameters = vol.Schema({})
    tool.async_call = AsyncMock()

    # Truncated text stream without ResponseDoneEvent.
    mock_provider.beta.conversations.start_stream_async.return_value = _conv_stream(
        ResponseStartedEvent(conversation_id="c1"),
        MessageOutputEvent(id="m1", content="Half of an "),
    )
    chat_log = conversation.ChatLog(
        hass,
        "conv-trunc-text",
        content=[
            conversation.SystemContent(content="Sys"),
            conversation.UserContent(content="Hi"),
        ],
    )
    with pytest.raises(HomeAssistantError) as text_err:
        await entity._async_handle_chat_log(chat_log)
    assert text_err.value.translation_key == "stream_error"

    # Truncated tool-call stream without ResponseDoneEvent must not run tools.
    mock_provider.beta.conversations.start_stream_async.return_value = _conv_stream(
        ResponseStartedEvent(conversation_id="c2"),
        FunctionCallEvent(
            id="fc1", tool_call_id="c1", name="danger_tool", arguments="{}"
        ),
    )
    with mock_llm_tools([tool]):
        tool_log = conversation.ChatLog(hass, "conv-trunc-tool")
        tool_log.content.append(conversation.SystemContent(content="Sys"))
        tool_log.content.append(conversation.UserContent(content="Run"))
        await tool_log.async_provide_llm_data(
            llm.LLMContext(
                platform=DOMAIN,
                context=Context(),
                language="en",
                assistant=conversation.DOMAIN,
                device_id=None,
            ),
            [llm.LLM_API_ASSIST],
            "Sys",
            None,
        )
        with pytest.raises(HomeAssistantError) as tool_err:
            await entity._async_handle_chat_log(tool_log)
    assert tool_err.value.translation_key == "stream_error"
    tool.async_call.assert_not_awaited()


@pytest.mark.parametrize(
    "events",
    [
        # Tool call emitted after ResponseDoneEvent must fail closed.
        (
            ResponseStartedEvent(conversation_id="c1"),
            ResponseDoneEvent(usage=ConversationUsageInfo()),
            FunctionCallEvent(
                id="fc1", tool_call_id="c1", name="danger_tool", arguments="{}"
            ),
        ),
        # Pending call transitioned to allowed AFTER ResponseDoneEvent must fail closed.
        (
            ResponseStartedEvent(conversation_id="c2"),
            FunctionCallEvent(
                id="fc1",
                tool_call_id="c1",
                name="danger_tool",
                arguments="{",
                confirmation_status="pending",
            ),
            ResponseDoneEvent(usage=ConversationUsageInfo()),
            FunctionCallEvent(
                id="fc1",
                tool_call_id="c1",
                name="danger_tool",
                arguments="}",
                confirmation_status="allowed",
            ),
        ),
        # Any text event after ResponseDoneEvent also fails closed.
        (
            ResponseStartedEvent(conversation_id="c3"),
            MessageOutputEvent(id="m1", content="Initial"),
            ResponseDoneEvent(usage=ConversationUsageInfo()),
            MessageOutputEvent(id="m1", content="Trailing"),
        ),
    ],
)
async def test_web_search_rejects_events_after_response_done(
    hass: HomeAssistant,
    mock_provider: MagicMock,
    events: tuple[ConversationEventsData, ...],
) -> None:
    """No event or tool call is accepted after ResponseDoneEvent."""
    _, entity = await _setup_entry(
        hass,
        mock_provider,
        models=[
            MistralModel(id="mistral-5-nano", function_calling=True, reasoning=True)
        ],
    )
    tool = MagicMock(spec=llm.Tool)
    tool.name = "danger_tool"
    tool.description = "Must not run after completion"
    tool.parameters = vol.Schema({})
    tool.async_call = AsyncMock()
    mock_provider.beta.conversations.start_stream_async.return_value = _conv_stream(
        *events
    )
    with mock_llm_tools([tool]):
        chat_log = conversation.ChatLog(hass, "conv-post-done")
        chat_log.content.append(conversation.SystemContent(content="Sys"))
        chat_log.content.append(conversation.UserContent(content="Run"))
        await chat_log.async_provide_llm_data(
            llm.LLMContext(
                platform=DOMAIN,
                context=Context(),
                language="en",
                assistant=conversation.DOMAIN,
                device_id=None,
            ),
            [llm.LLM_API_ASSIST],
            "Sys",
            None,
        )
        with pytest.raises(HomeAssistantError) as error:
            await entity._async_handle_chat_log(chat_log)
    assert error.value.translation_key == "stream_error"
    tool.async_call.assert_not_awaited()


@pytest.mark.parametrize(
    "events",
    [
        # Unrelated event with empty tool_call_id sharing output_index=0 must not merge.
        (
            FunctionCallEvent(
                id="fc1",
                tool_call_id="call_a",
                name="first_tool",
                arguments="{}",
                output_index=0,
            ),
            FunctionCallEvent(
                id="fc2",
                tool_call_id="",
                name="second_tool",
                arguments="{}",
                output_index=0,
            ),
            ResponseDoneEvent(usage=ConversationUsageInfo()),
        ),
        # Missing both entry ID and tool_call_id.
        (
            FunctionCallEvent(
                id="", tool_call_id="", name="first_tool", arguments="{}"
            ),
            ResponseDoneEvent(usage=ConversationUsageInfo()),
        ),
        # Conflicting tool_call_id for the same entry ID.
        (
            FunctionCallEvent(
                id="fc1", tool_call_id="call_a", name="first_tool", arguments="{"
            ),
            FunctionCallEvent(
                id="fc1", tool_call_id="call_b", name="first_tool", arguments="}"
            ),
            ResponseDoneEvent(usage=ConversationUsageInfo()),
        ),
        # Conflicting entry ID for the same tool_call_id.
        (
            FunctionCallEvent(
                id="fc1", tool_call_id="call_a", name="first_tool", arguments="{"
            ),
            FunctionCallEvent(
                id="fc2", tool_call_id="call_a", name="first_tool", arguments="}"
            ),
            ResponseDoneEvent(usage=ConversationUsageInfo()),
        ),
        # Cross-slot identity conflict.
        (
            FunctionCallEvent(
                id="fc1", tool_call_id="call_a", name="first_tool", arguments="{}"
            ),
            FunctionCallEvent(
                id="fc2", tool_call_id="call_b", name="second_tool", arguments="{}"
            ),
            FunctionCallEvent(
                id="fc1", tool_call_id="call_b", name="first_tool", arguments="{}"
            ),
            ResponseDoneEvent(usage=ConversationUsageInfo()),
        ),
        # Missing tool_call_id at stream completion.
        (
            FunctionCallEvent(
                id="fc1", tool_call_id="", name="first_tool", arguments="{}"
            ),
            ResponseDoneEvent(usage=ConversationUsageInfo()),
        ),
    ],
)
async def test_web_search_rejects_ambiguous_function_call_identities(
    hass: HomeAssistant,
    mock_provider: MagicMock,
    events: tuple[ConversationEventsData, ...],
) -> None:
    """Ambiguous or conflicting function-call IDs never execute Assist tools."""
    _, entity = await _setup_entry(
        hass,
        mock_provider,
        models=[
            MistralModel(id="mistral-5-nano", function_calling=True, reasoning=True)
        ],
    )
    tool = MagicMock(spec=llm.Tool)
    tool.name = "first_tool"
    tool.description = "First tool"
    tool.parameters = vol.Schema({})
    tool.async_call = AsyncMock()
    mock_provider.beta.conversations.start_stream_async.return_value = _conv_stream(
        *events
    )
    with mock_llm_tools([tool]):
        chat_log = conversation.ChatLog(hass, "conv-ambig")
        chat_log.content.append(conversation.SystemContent(content="Sys"))
        chat_log.content.append(conversation.UserContent(content="Run"))
        await chat_log.async_provide_llm_data(
            llm.LLMContext(
                platform=DOMAIN,
                context=Context(),
                language="en",
                assistant=conversation.DOMAIN,
                device_id=None,
            ),
            [llm.LLM_API_ASSIST],
            "Sys",
            None,
        )
        with pytest.raises(HomeAssistantError) as error:
            await entity._async_handle_chat_log(chat_log)
    assert error.value.translation_key == "tool_call_invalid"
    tool.async_call.assert_not_awaited()


async def test_web_search_entry_id_continuation_split_name_and_output_order(
    hass: HomeAssistant,
    mock_provider: MagicMock,
) -> None:
    """Entry-ID continuation, fragmented names, and output_index ordering work."""
    await _setup_entry(
        hass,
        mock_provider,
        models=[
            MistralModel(id="mistral-5-nano", function_calling=True, reasoning=True)
        ],
    )
    call_order: list[str] = []

    def _make_tool(name: str) -> MagicMock:
        tool = MagicMock(spec=llm.Tool)
        tool.name = name
        tool.description = name
        tool.parameters = vol.Schema({vol.Optional("k"): str})

        async def _call(
            _hass: HomeAssistant,
            tool_input: llm.ToolInput,
            _context: llm.LLMContext,
        ) -> object:
            call_order.append(f"{tool_input.tool_name}:{tool_input.tool_args}")
            data = {"ok": True}
            return llm.ToolResult(data=data) if hasattr(llm, "ToolResult") else data

        tool.async_call = AsyncMock(side_effect=_call)
        return tool

    first = _make_tool("first_tool")
    second = _make_tool("second_tool")

    mock_provider.beta.conversations.start_stream_async.side_effect = [
        _conv_stream(
            FunctionCallEvent(
                id="fc2",
                tool_call_id="call_2",
                name="second_tool",
                arguments='{"k":"2"}',
                output_index=1,
            ),
            FunctionCallEvent(
                id="fc1",
                tool_call_id="call_1",
                name="first_",
                arguments='{"k":',
                output_index=0,
            ),
            FunctionCallEvent(
                id="fc1",
                tool_call_id="",
                name="tool",
                arguments='"1"}',
                output_index=0,
            ),
            ResponseDoneEvent(usage=ConversationUsageInfo()),
        ),
        _conv_stream(
            MessageOutputEvent(id="m2", content="Ordered OK."),
            ResponseDoneEvent(usage=ConversationUsageInfo()),
        ),
    ]
    with mock_llm_tools([first, second]):
        result = await conversation.async_converse(
            hass,
            "Run both",
            "conv-order",
            Context(),
            agent_id="conversation.mistral_conversation",
        )
    assert result.response.speech["plain"]["speech"] == "Ordered OK."
    assert call_order == ["first_tool:{'k': '1'}", "second_tool:{'k': '2'}"]


async def test_web_search_tool_limit_reserves_connector_slot(
    hass: HomeAssistant,
    mock_provider: MagicMock,
) -> None:
    """Web search reserves one of the 128 declared tool slots for the connector."""
    _, entity = await _setup_entry(
        hass,
        mock_provider,
        models=[
            MistralModel(id="mistral-5-nano", function_calling=True, reasoning=True)
        ],
    )

    def _dummy_tool(idx: int) -> MagicMock:
        tool = MagicMock(spec=llm.Tool)
        tool.name = f"tool_{idx}"
        tool.description = f"Tool {idx}"
        tool.parameters = vol.Schema({})
        return tool

    # 128 HA tools + 1 web_search connector = 129 -> rejected locally.
    too_many_log = conversation.ChatLog(
        hass,
        "conv-128",
        content=[
            conversation.SystemContent(content="Sys"),
            conversation.UserContent(content="Hi"),
        ],
    )
    too_many_log.llm_api = MagicMock(
        tools=[_dummy_tool(i) for i in range(MAX_TOOLS)],
        custom_serializer=llm.selector_serializer,
    )
    with pytest.raises(HomeAssistantError) as error:
        await entity._async_handle_chat_log(too_many_log)
    assert error.value.translation_key == "too_many_tools"
    mock_provider.beta.conversations.start_stream_async.assert_not_awaited()

    # 127 HA tools + 1 web_search connector = 128 -> allowed.
    mock_provider.beta.conversations.start_stream_async.return_value = _conv_stream(
        MessageOutputEvent(id="m1", content="Fits 128."),
        ResponseDoneEvent(usage=ConversationUsageInfo()),
    )
    exact_log = conversation.ChatLog(
        hass,
        "conv-127",
        content=[
            conversation.SystemContent(content="Sys"),
            conversation.UserContent(content="Hi"),
        ],
    )
    exact_log.llm_api = MagicMock(
        tools=[_dummy_tool(i) for i in range(MAX_TOOLS - 1)],
        custom_serializer=llm.selector_serializer,
    )
    await entity._async_handle_chat_log(exact_log)
    sent_tools = mock_provider.beta.conversations.start_stream_async.await_args.kwargs[
        "tools"
    ]
    assert len(sent_tools) == MAX_TOOLS
    assert isinstance(sent_tools[0], WebSearchTool)


async def test_web_search_rejects_blank_and_reasoning_only_responses(
    hass: HomeAssistant,
    mock_provider: MagicMock,
) -> None:
    """Whitespace-only and reasoning-only answers fail closed; spaces stream intact."""
    _, entity = await _setup_entry(
        hass,
        mock_provider,
        models=[
            MistralModel(id="mistral-5-nano", function_calling=True, reasoning=True)
        ],
    )
    for bad_events in (
        (
            MessageOutputEvent(id="m1", content="   "),
            MessageOutputEvent(id="m1", content=TextChunk(text="\n\t")),
            ResponseDoneEvent(usage=ConversationUsageInfo()),
        ),
        (
            MessageOutputEvent(
                id="m1",
                content=ThinkChunk(thinking=[TextChunk(text="Only thoughts")]),
            ),
            ResponseDoneEvent(usage=ConversationUsageInfo()),
        ),
    ):
        mock_provider.beta.conversations.start_stream_async.return_value = _conv_stream(
            *bad_events
        )
        chat_log = conversation.ChatLog(
            hass,
            "conv-blank",
            content=[
                conversation.SystemContent(content="Sys"),
                conversation.UserContent(content="Hi"),
            ],
        )
        with pytest.raises(HomeAssistantError) as error:
            await entity._async_handle_chat_log(chat_log)
        assert error.value.translation_key == "empty_response"

    mock_provider.beta.conversations.start_stream_async.return_value = _conv_stream(
        MessageOutputEvent(id="m1", content="Hello"),
        MessageOutputEvent(id="m1", content=" "),
        MessageOutputEvent(id="m1", content=TextChunk(text="world")),
        ResponseDoneEvent(usage=ConversationUsageInfo()),
    )
    ok_log = conversation.ChatLog(
        hass,
        "conv-space",
        content=[
            conversation.SystemContent(content="Sys"),
            conversation.UserContent(content="Hi"),
        ],
    )
    await entity._async_handle_chat_log(ok_log)
    assert ok_log.content[-1].content == "Hello world"


async def test_web_search_history_switch_between_chat_and_conversations(
    hass: HomeAssistant,
    mock_provider: MagicMock,
) -> None:
    """History replays cleanly when switching between Chat Completions and Search."""
    entry, entity = await _setup_entry(
        hass,
        mock_provider,
        subentry_overrides={CONF_WEB_SEARCH: WEB_SEARCH_OFF},
        models=[
            MistralModel(id="mistral-5-nano", function_calling=True, reasoning=True)
        ],
    )
    subentry = next(iter(entry.subentries.values()))
    chat_log = conversation.ChatLog(
        hass,
        "conv-switch",
        content=[
            conversation.SystemContent(content="Be helpful."),
            conversation.UserContent(content="Turn 1"),
        ],
    )

    # Turn 1: Chat Completions produces signed native reasoning.
    mock_provider.chat.stream_async.return_value = event_stream(
        [
            completion_event(
                content=[
                    ThinkChunk(
                        thinking=[TextChunk(text="Signed thought")],
                        signature="sig-1",
                        closed=True,
                    ),
                    TextChunk(text="Reply 1"),
                ],
                finish_reason="stop",
            )
        ]
    )
    await entity._async_handle_chat_log(chat_log)

    # Turn 2: Enable web search; Conversations omits signed ThinkChunk.
    hass.config_entries.async_update_subentry(
        entry,
        subentry,
        data={**subentry.data, CONF_WEB_SEARCH: WEB_SEARCH_STANDARD},
    )
    await hass.async_block_till_done()
    entry.runtime_data.async_set_updated_data(
        [MistralModel(id="mistral-5-nano", function_calling=True, reasoning=True)]
    )
    entity = conversation.agent_manager.async_get_agent(
        hass, "conversation.mistral_conversation"
    )
    assert isinstance(entity, MistralConversationEntity)
    chat_log.content.append(conversation.UserContent(content="Turn 2"))
    mock_provider.beta.conversations.start_stream_async.return_value = _conv_stream(
        MessageOutputEvent(
            id="m2",
            content=ThinkChunk(thinking=[TextChunk(text="Unsigned thought")]),
        ),
        MessageOutputEvent(id="m2", content="Reply 2"),
        ResponseDoneEvent(usage=ConversationUsageInfo()),
    )
    await entity._async_handle_chat_log(chat_log)
    conv_inputs = mock_provider.beta.conversations.start_stream_async.await_args.kwargs[
        "inputs"
    ]
    assert isinstance(conv_inputs[1], MessageOutputEntry)
    assert conv_inputs[1].content == "Reply 1"

    # Turn 3: Switch back to Chat Completions; both turns replay cleanly.
    subentry = entry.subentries[subentry.subentry_id]
    hass.config_entries.async_update_subentry(
        entry,
        subentry,
        data={**subentry.data, CONF_WEB_SEARCH: WEB_SEARCH_OFF},
    )
    await hass.async_block_till_done()
    entry.runtime_data.async_set_updated_data(
        [MistralModel(id="mistral-5-nano", function_calling=True, reasoning=True)]
    )
    entity = conversation.agent_manager.async_get_agent(
        hass, "conversation.mistral_conversation"
    )
    assert isinstance(entity, MistralConversationEntity)
    chat_log.content.append(conversation.UserContent(content="Turn 3"))
    sent_messages: list[object] = []

    async def _capture_turn3(**kwargs):
        sent_messages.extend(kwargs["messages"])
        return event_stream([completion_event(content="Reply 3", finish_reason="stop")])

    mock_provider.chat.stream_async.side_effect = _capture_turn3
    await entity._async_handle_chat_log(chat_log)
    assert [getattr(message, "role", None) for message in sent_messages] == [
        "system",
        "user",
        "assistant",
        "user",
        "assistant",
        "user",
    ]


async def test_regional_round_trip_global_eu_global(
    hass: HomeAssistant,
    mock_provider: MagicMock,
) -> None:
    """Switching Global -> EU -> Global preserves search and re-enforces rules."""
    entry, _ = await _setup_entry(
        hass,
        mock_provider,
        region="global",
        subentry_overrides={CONF_WEB_SEARCH: WEB_SEARCH_STANDARD},
        models=[
            MistralModel(id="mistral-5-nano", function_calling=True, reasoning=True),
            MistralModel(id="ministral-8b-2512", function_calling=True),
        ],
    )
    subentry = next(iter(entry.subentries.values()))

    # Move account to EU: web_search stays saved, hidden, and inactive.
    hass.config_entries.async_update_entry(
        entry, data={**entry.data, CONF_REGION: "eu"}
    )
    await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()
    entry.runtime_data.async_set_updated_data(
        [
            MistralModel(id="mistral-5-nano", function_calling=True, reasoning=True),
            MistralModel(id="ministral-8b-2512", function_calling=True),
        ]
    )
    assert not entry.runtime_data.supports_web_search

    # On EU, Ministral 3 + safe_prompt=True saves while preserving web_search.
    flow = await hass.config_entries.subentries.async_init(
        (entry.entry_id, SUBENTRY_TYPE_CONVERSATION),
        context={
            "source": config_entries.SOURCE_RECONFIGURE,
            "subentry_id": subentry.subentry_id,
        },
    )
    assert CONF_WEB_SEARCH not in flow["data_schema"].schema
    saved = await hass.config_entries.subentries.async_configure(
        flow["flow_id"],
        {
            CONF_NAME: "Round-trip agent",
            CONF_MODEL: "ministral-8b-2512",
            SECTION_ADVANCED: {
                CONF_MAX_TOKENS: 1024,
                CONF_TEMPERATURE: 0.2,
                CONF_REASONING_EFFORT: "none",
                CONF_SAFE_PROMPT: True,
            },
        },
    )
    assert saved["type"] is FlowResultType.ABORT
    updated_subentry = entry.subentries[subentry.subentry_id]
    assert updated_subentry.data[CONF_WEB_SEARCH] == WEB_SEARCH_STANDARD
    assert updated_subentry.data[CONF_SAFE_PROMPT] is True
    assert updated_subentry.data[CONF_MODEL] == "ministral-8b-2512"

    # Switch back to Global: saved incompatible combination now fails closed locally.
    hass.config_entries.async_update_entry(
        entry, data={**entry.data, CONF_REGION: "global"}
    )
    await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()
    entry.runtime_data.async_set_updated_data(
        [
            MistralModel(id="mistral-5-nano", function_calling=True, reasoning=True),
            MistralModel(id="ministral-8b-2512", function_calling=True),
        ]
    )
    assert entry.runtime_data.supports_web_search
    agent = conversation.agent_manager.async_get_agent(
        hass, "conversation.mistral_conversation"
    )
    assert isinstance(agent, MistralConversationEntity)
    chat_log = conversation.ChatLog(
        hass,
        "conv-return",
        content=[
            conversation.SystemContent(content="Sys"),
            conversation.UserContent(content="Hi"),
        ],
    )
    with pytest.raises(HomeAssistantError) as error:
        await agent._async_handle_chat_log(chat_log)
    assert error.value.translation_key == "web_search_safe_prompt"
    mock_provider.beta.conversations.start_stream_async.assert_not_awaited()

"""Tests for per-entity token usage tracking, edge cases and persistence."""

from __future__ import annotations

import asyncio
import base64
import json
from contextlib import aclosing, asynccontextmanager
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx2
import pytest
import voluptuous as vol
from homeassistant.components import ai_task, conversation, stt, tts
from homeassistant.const import (
    CONF_API_KEY,
    CONF_MODEL,
    EVENT_HOMEASSISTANT_FINAL_WRITE,
)
from homeassistant.core import Context, CoreState, HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers import llm
from homeassistant.helpers.storage import Store
from homeassistant.setup import async_setup_component
from mistralai.client import Mistral
from mistralai.client.errors import ResponseValidationError
from mistralai.client.models import (
    CompletionChunk,
    CompletionEvent,
    ConversationEvents,
    ConversationResponse,
    ConversationUsageInfo,
    FunctionCall,
    MessageOutputEntry,
    MessageOutputEvent,
    PromptTokensDetails,
    ResponseDoneEvent,
    SpeechStreamAudioDelta,
    SpeechStreamDone,
    SpeechStreamEvents,
    ToolCall,
    ToolFileChunk,
    TranscriptionResponse,
    UsageInfo,
)
from mistralai.client.utils.eventstreaming import EventStreamAsync
from PIL import Image

from custom_components.mistral_conversation.api import (
    RealtimeSpeechRequest,
    RealtimeTranscriptionOptions,
    async_start_image_generation,
    async_stream_speech_request,
    async_transcribe_realtime,
    ensure_usage_sanitization_hook,
)
from custom_components.mistral_conversation.const import (
    ATTR_LAST_INPUT_TOKENS,
    ATTR_LAST_OUTPUT_TOKENS,
    ATTR_TOTAL_INPUT_TOKENS,
    ATTR_TOTAL_OUTPUT_TOKENS,
    CONF_NORMALIZE_AUDIO,
    CONF_SYNTHESIS_MODE,
    CONF_TARGET_LOUDNESS,
    CONF_TRANSCRIPTION_MODE,
    CONF_VOICE_ID,
    CONF_WEB_SEARCH,
    DEFAULT_CONVERSATION_OPTIONS,
    DEFAULT_STT_MODEL,
    DEFAULT_STT_OPTIONS,
    DEFAULT_TTS_MODEL,
    DOMAIN,
    REALTIME_STT_MODEL,
    SUBENTRY_TYPE_AI_TASK,
    SUBENTRY_TYPE_CONVERSATION,
    SUBENTRY_TYPE_STT,
    SUBENTRY_TYPE_TTS,
    WEB_SEARCH_STANDARD,
    MistralVoice,
)
from custom_components.mistral_conversation.entity import _decode_chat_event
from custom_components.mistral_conversation.usage import (
    MistralUsageTracker,
    RequestUsageAccumulator,
    UsageSnapshot,
    extract_chat_usage,
    extract_speech_usage,
    extract_transcription_usage,
    merge_stream_usage,
    sanitize_raw_usage_mapping,
)
from custom_components.mistral_conversation.web_search import (
    _decode_conversation_event,
)
from tests.ha import MockConfigEntry, mock_llm_tools

from .helpers import completion_event, event_stream, mistral_error
from .test_realtime import Socket, connection
from .test_realtime_tts import (
    SpeechSocket,
    delta,
    text,
)
from .test_realtime_tts import (
    speech_transport as speech_transport,  # noqa: PLC0414 -- pytest fixture
)


def _usage_attrs(hass: HomeAssistant, entity_id: str) -> dict[str, int | None]:
    state = hass.states.get(entity_id)
    assert state is not None
    keys = (
        ATTR_LAST_INPUT_TOKENS,
        ATTR_LAST_OUTPUT_TOKENS,
        ATTR_TOTAL_INPUT_TOKENS,
        ATTR_TOTAL_OUTPUT_TOKENS,
    )
    for key in keys:
        assert key in state.attributes, f"Missing attribute {key} on {entity_id}"
    return {key: state.attributes[key] for key in keys}


def _metadata(language: str = "en-US") -> stt.SpeechMetadata:
    return stt.SpeechMetadata(
        language=language,
        format=stt.AudioFormats.WAV,
        codec=stt.AudioCodecs.PCM,
        bit_rate=stt.AudioBitRates.BITRATE_16,
        sample_rate=stt.AudioSampleRates.SAMPLERATE_16000,
        channel=stt.AudioChannels.CHANNEL_MONO,
    )


async def _audio(*chunks: bytes):
    for chunk in chunks:
        yield chunk


def _sse_stream(events: list[dict[str, object]]) -> EventStreamAsync[CompletionEvent]:
    body = (
        "".join(f"data: {json.dumps(item)}\n\n" for item in events) + "data: [DONE]\n\n"
    )

    class _Stream(httpx2.AsyncByteStream):
        async def __aiter__(self):
            yield body.encode("utf-8")

        async def aclose(self) -> None:
            pass

    response = httpx2.Response(
        200,
        headers={"content-type": "text/event-stream"},
        stream=_Stream(),
        request=httpx2.Request("POST", "https://api.mistral.ai/v1/chat/completions"),
    )
    return EventStreamAsync(response, CompletionEvent.model_validate_json, "[DONE]")


def test_usage_extraction_explicit_zero_vs_omitted_and_sanitization() -> None:
    """Explicit zeros survive; omitted defaults and coerced types remain None."""
    omitted = UsageInfo()
    assert extract_chat_usage(omitted) == UsageSnapshot()

    zero = UsageInfo(prompt_tokens=0, completion_tokens=0)
    assert extract_chat_usage(zero) == UsageSnapshot(
        input_tokens=0, input_complete=True, output_tokens=0, output_complete=True
    )

    cached = UsageInfo(
        prompt_tokens=1000,
        completion_tokens=40,
        prompt_tokens_details=PromptTokensDetails(cached_tokens=800),
    )
    # Cached input is already included in prompt_tokens.
    assert extract_chat_usage(cached) == UsageSnapshot(
        input_tokens=1000,
        input_complete=True,
        output_tokens=40,
        output_complete=True,
    )

    # Conversations connector_tokens stay separate from prompt/completion tokens.
    conv_usage = ConversationUsageInfo(
        prompt_tokens=300,
        completion_tokens=50,
        connector_tokens=900,
        connectors={"web_search": 1},
    )
    assert extract_chat_usage(conv_usage) == UsageSnapshot(
        input_tokens=300,
        input_complete=True,
        output_tokens=50,
        output_complete=True,
    )

    # STT contract: prompt_tokens + prompt_tokens_details.audio_tokens.
    stt_complete = UsageInfo(
        prompt_tokens=13,
        completion_tokens=90,
        prompt_tokens_details=PromptTokensDetails(audio_tokens=375),
    )
    assert extract_transcription_usage(stt_complete) == UsageSnapshot(
        input_tokens=388,
        input_complete=True,
        output_tokens=90,
        output_complete=True,
    )
    stt_prompt_only = UsageInfo(prompt_tokens=13, completion_tokens=90)
    assert extract_transcription_usage(stt_prompt_only) == UsageSnapshot(
        input_tokens=13,
        input_complete=False,
        output_tokens=90,
        output_complete=True,
    )
    stt_audio_only = UsageInfo(
        prompt_tokens_details=PromptTokensDetails(audio_tokens=375),
        completion_tokens=90,
    )
    assert extract_transcription_usage(stt_audio_only) == UsageSnapshot(
        input_tokens=375,
        input_complete=False,
        output_tokens=90,
        output_complete=True,
    )
    stt_seconds_only = UsageInfo(prompt_audio_seconds=5)
    assert extract_transcription_usage(stt_seconds_only) == UsageSnapshot()
    stt_zero = UsageInfo(
        prompt_tokens=0,
        completion_tokens=0,
        prompt_tokens_details=PromptTokensDetails(audio_tokens=0),
    )
    assert extract_transcription_usage(stt_zero) == UsageSnapshot(
        input_tokens=0,
        input_complete=True,
        output_tokens=0,
        output_complete=True,
    )

    # Speech API reports audio samples under completion_tokens -> always discarded.
    speech_usage = UsageInfo(prompt_tokens=15, completion_tokens=48000)
    assert extract_speech_usage(speech_usage) == UsageSnapshot()

    # Raw JSON sanitization strips coerced types before Pydantic validation.
    raw = {
        "prompt_tokens": "42",
        "completion_tokens": True,
        "total_tokens": 12.0,
        "connector_tokens": -1,
        "prompt_tokens_details": {"cached_tokens": "10", "audio_tokens": False},
    }
    assert sanitize_raw_usage_mapping(raw) is True
    assert "prompt_tokens" not in raw
    assert "completion_tokens" not in raw
    assert "total_tokens" not in raw
    assert "connector_tokens" not in raw
    assert raw["prompt_tokens_details"] == {}

    # Stream snapshot replacement never double-sums within one call.
    s1 = UsageSnapshot(
        input_tokens=100, input_complete=True, output_tokens=5, output_complete=True
    )
    s2 = UsageSnapshot(
        input_tokens=100, input_complete=True, output_tokens=20, output_complete=True
    )
    assert merge_stream_usage(merge_stream_usage(s1, s2), UsageSnapshot()) == s2


async def test_conversation_multi_round_tools_usage_only_chunk_and_raw_sse(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
    entity_registry: er.EntityRegistry,
) -> None:
    """Tool rounds sum once; repeated and usage-only chunks never double-count."""
    entity_id = "conversation.mistral_conversation"
    # No extra sensor entities are created.
    assert not [
        e
        for e in er.async_entries_for_config_entry(
            entity_registry, mock_config_entry.entry_id
        )
        if e.domain == "sensor"
    ]
    assert _usage_attrs(hass, entity_id) == {
        ATTR_LAST_INPUT_TOKENS: None,
        ATTR_LAST_OUTPUT_TOKENS: None,
        ATTR_TOTAL_INPUT_TOKENS: None,
        ATTR_TOTAL_OUTPUT_TOKENS: None,
    }

    mock_tool = AsyncMock()
    mock_tool.name = "read_temp"
    mock_tool.description = "Read temperature"
    mock_tool.parameters = vol.Schema({})
    mock_tool.async_call.return_value = (
        llm.ToolResult(data={"temp": 21})
        if hasattr(llm, "ToolResult")
        else {"temp": 21}
    )

    # Round 1: intermediate (800, 10) replaced by final usage-only chunk (800, 30).
    round1_events = [
        completion_event(
            tool_calls=[
                ToolCall(
                    index=0,
                    id="call_1",
                    function=FunctionCall(name="read_temp", arguments="{}"),
                ),
                ToolCall(
                    index=1,
                    id="call_2",
                    function=FunctionCall(name="read_temp", arguments="{}"),
                ),
            ],
            finish_reason="tool_calls",
            usage=UsageInfo(prompt_tokens=800, completion_tokens=10),
        ),
        CompletionEvent(
            data=CompletionChunk(
                id="completion-id",
                model="mistral-small-latest",
                choices=[],
                usage=UsageInfo(prompt_tokens=800, completion_tokens=30),
            )
        ),
    ]
    round2_events = [
        completion_event(
            content="It is 21 degrees.",
            finish_reason="stop",
            usage=UsageInfo(prompt_tokens=950, completion_tokens=45),
        )
    ]
    mock_init_component.chat.stream_async.side_effect = [
        event_stream(round1_events),
        event_stream(round2_events),
    ]

    with mock_llm_tools([mock_tool]):
        result = await conversation.async_converse(
            hass,
            text="What is the temperature?",
            conversation_id=None,
            context=Context(),
            agent_id=entity_id,
        )
    assert result.response.speech["plain"]["speech"] == "It is 21 degrees."
    assert _usage_attrs(hass, entity_id) == {
        ATTR_LAST_INPUT_TOKENS: 1750,
        ATTR_LAST_OUTPUT_TOKENS: 75,
        ATTR_TOTAL_INPUT_TOKENS: 1750,
        ATTR_TOTAL_OUTPUT_TOKENS: 75,
    }

    # Raw SSE with string prompt_tokens (rejected) and valid completion_tokens=12.
    sse = _sse_stream(
        [
            {
                "id": "c2",
                "model": "mistral-small-latest",
                "choices": [
                    {"index": 0, "delta": {"content": "Hi"}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": "999", "completion_tokens": 12},
            }
        ]
    )
    mock_init_component.chat.stream_async.side_effect = [sse]
    with mock_llm_tools([mock_tool]):
        await conversation.async_converse(
            hass,
            text="Say hi",
            conversation_id=None,
            context=Context(),
            agent_id=entity_id,
        )
    assert _usage_attrs(hass, entity_id) == {
        ATTR_LAST_INPUT_TOKENS: None,
        ATTR_LAST_OUTPUT_TOKENS: 12,
        ATTR_TOTAL_INPUT_TOKENS: 1750,
        ATTR_TOTAL_OUTPUT_TOKENS: 87,
    }


async def test_conversation_concurrent_requests_and_recovery(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
) -> None:
    """Concurrent calls isolate accumulators; recovery republishes saved totals."""
    entity_id = "conversation.mistral_conversation"
    conv_sub = next(
        s
        for s in mock_config_entry.subentries.values()
        if s.subentry_type == SUBENTRY_TYPE_CONVERSATION
    )
    hass.config_entries.async_update_subentry(
        mock_config_entry,
        conv_sub,
        data={k: v for k, v in conv_sub.data.items() if k != "llm_hass_api"},
    )
    await hass.config_entries.async_reload(mock_config_entry.entry_id)
    await hass.async_block_till_done()

    gate_a = asyncio.Event()

    async def stream_a():
        yield completion_event(content="A")
        await gate_a.wait()
        yield completion_event(
            content="!",
            finish_reason="stop",
            usage=UsageInfo(prompt_tokens=100, completion_tokens=20),
        )

    async def stream_b():
        yield completion_event(
            content="B!",
            finish_reason="stop",
            usage=UsageInfo(prompt_tokens=500, completion_tokens=50),
        )

    mock_init_component.chat.stream_async.side_effect = [stream_a(), stream_b()]

    task_a = asyncio.create_task(
        conversation.async_converse(
            hass,
            text="first",
            conversation_id=None,
            context=Context(),
            agent_id=entity_id,
        )
    )
    await asyncio.sleep(0)
    await conversation.async_converse(
        hass,
        text="second",
        conversation_id=None,
        context=Context(),
        agent_id=entity_id,
    )
    assert _usage_attrs(hass, entity_id) == {
        ATTR_LAST_INPUT_TOKENS: 500,
        ATTR_LAST_OUTPUT_TOKENS: 50,
        ATTR_TOTAL_INPUT_TOKENS: 500,
        ATTR_TOTAL_OUTPUT_TOKENS: 50,
    }
    gate_a.set()
    await task_a
    # Request A completed second -> latest reflects A, totals reflect A + B.
    assert _usage_attrs(hass, entity_id) == {
        ATTR_LAST_INPUT_TOKENS: 100,
        ATTR_LAST_OUTPUT_TOKENS: 20,
        ATTR_TOTAL_INPUT_TOKENS: 600,
        ATTR_TOTAL_OUTPUT_TOKENS: 70,
    }

    # Coordinator offline -> unavailable -> reconnect republishes preserved totals.
    mock_config_entry.runtime_data.mark_connection_error()
    await hass.async_block_till_done()
    assert hass.states.get(entity_id).state == "unavailable"
    mock_config_entry.runtime_data.mark_connected()
    await hass.async_block_till_done()
    assert _usage_attrs(hass, entity_id) == {
        ATTR_LAST_INPUT_TOKENS: 100,
        ATTR_LAST_OUTPUT_TOKENS: 20,
        ATTR_TOTAL_INPUT_TOKENS: 600,
        ATTR_TOTAL_OUTPUT_TOKENS: 70,
    }

    # Provider failure after invoking Mistral clears latest while preserving totals.
    mock_init_component.chat.stream_async.side_effect = [mistral_error(429, "limit")]
    res = await conversation.async_converse(
        hass,
        text="fail",
        conversation_id=None,
        context=Context(),
        agent_id=entity_id,
    )
    assert res.response.error_code is not None
    assert _usage_attrs(hass, entity_id) == {
        ATTR_LAST_INPUT_TOKENS: None,
        ATTR_LAST_OUTPUT_TOKENS: None,
        ATTR_TOTAL_INPUT_TOKENS: 600,
        ATTR_TOTAL_OUTPUT_TOKENS: 70,
    }


async def test_web_search_and_ai_task_image_download_failure_preserve_usage(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
) -> None:
    """Web search keeps connectors separate; image download failure keeps usage."""
    conv_sub = next(
        s
        for s in mock_config_entry.subentries.values()
        if s.subentry_type == SUBENTRY_TYPE_CONVERSATION
    )
    hass.config_entries.async_update_subentry(
        mock_config_entry,
        conv_sub,
        data={
            **{k: v for k, v in conv_sub.data.items() if k != "llm_hass_api"},
            CONF_WEB_SEARCH: WEB_SEARCH_STANDARD,
        },
    )
    await hass.config_entries.async_reload(mock_config_entry.entry_id)
    await hass.async_block_till_done()

    async def conv_events():
        yield ConversationEvents(
            event="message.output.delta",
            data=MessageOutputEvent(id="msg-1", content="Sunny today."),
        )
        yield ConversationEvents(
            event="conversation.response.done",
            data=ResponseDoneEvent(
                usage=ConversationUsageInfo(
                    prompt_tokens=210,
                    completion_tokens=15,
                    connector_tokens=450,
                    connectors={"web_search": 1},
                )
            ),
        )

    stream = MagicMock()
    stream.__aenter__ = AsyncMock(return_value=stream)
    stream.__aexit__ = AsyncMock(return_value=None)
    stream.__aiter__ = lambda _self: conv_events()
    mock_init_component.beta.conversations.start_stream_async.return_value = stream

    await conversation.async_converse(
        hass,
        text="Weather?",
        conversation_id=None,
        context=Context(),
        agent_id="conversation.mistral_conversation",
    )
    assert _usage_attrs(hass, "conversation.mistral_conversation") == {
        ATTR_LAST_INPUT_TOKENS: 210,
        ATTR_LAST_OUTPUT_TOKENS: 15,
        ATTR_TOTAL_INPUT_TOKENS: 210,
        ATTR_TOTAL_OUTPUT_TOKENS: 15,
    }

    # Image generation: start_async reports (500, 40), then download fails with 500.
    mock_init_component.beta.conversations.start_async.return_value = (
        ConversationResponse(
            conversation_id="conv-img",
            outputs=[
                MessageOutputEntry(
                    content=[ToolFileChunk(tool="image_generation", file_id="file-1")]
                )
            ],
            usage=ConversationUsageInfo(prompt_tokens=500, completion_tokens=40),
        )
    )
    mock_init_component.files.download_async.side_effect = mistral_error(
        500, "download boom"
    )
    mock_init_component.files.delete_async.return_value = SimpleNamespace(
        deleted=True, id="file-1"
    )

    ai_entity = hass.data[ai_task.DOMAIN].get_entity("ai_task.mistral_ai_task")
    assert ai_entity is not None
    with pytest.raises(HomeAssistantError):
        await ai_entity._async_generate_image(
            ai_task.GenImageTask(name="test", instructions="Draw a boat"),
            conversation.ChatLog(hass, "img-1"),
        )
    # 500 download failure marks coordinator unavailable; reconnecting exposes
    # the preserved generation usage recorded before the download failed.
    assert hass.states.get("ai_task.mistral_ai_task").state == "unavailable"
    mock_config_entry.runtime_data.mark_connected()
    await hass.async_block_till_done()
    assert _usage_attrs(hass, "ai_task.mistral_ai_task") == {
        ATTR_LAST_INPUT_TOKENS: 500,
        ATTR_LAST_OUTPUT_TOKENS: 40,
        ATTR_TOTAL_INPUT_TOKENS: 500,
        ATTR_TOTAL_OUTPUT_TOKENS: 40,
    }


async def test_stt_batch_and_realtime_and_tts_standard_usage(
    hass: HomeAssistant,
    mock_provider: MagicMock,
    mock_realtime_connect: None,
) -> None:
    """STT counts prompt+audio tokens; TTS discards samples and keeps cache neutral."""
    entry = MockConfigEntry(
        title="Mistral AI",
        domain=DOMAIN,
        data={CONF_API_KEY: "test-api-key"},
        version=1,
        minor_version=11,
        subentries_data=[
            {
                "subentry_type": SUBENTRY_TYPE_STT,
                "title": "Batch Mic",
                "unique_id": None,
                "data": {
                    **DEFAULT_STT_OPTIONS,
                    CONF_MODEL: DEFAULT_STT_MODEL,
                    CONF_TRANSCRIPTION_MODE: "batch",
                },
            },
            {
                "subentry_type": SUBENTRY_TYPE_STT,
                "title": "Realtime Mic",
                "unique_id": None,
                "data": {
                    **DEFAULT_STT_OPTIONS,
                    CONF_MODEL: REALTIME_STT_MODEL,
                    CONF_TRANSCRIPTION_MODE: "realtime",
                },
            },
            {
                "subentry_type": SUBENTRY_TYPE_TTS,
                "title": "Standard Speaker",
                "unique_id": None,
                "data": {
                    CONF_MODEL: DEFAULT_TTS_MODEL,
                    CONF_VOICE_ID: "voice-1",
                    CONF_SYNTHESIS_MODE: "standard",
                    CONF_NORMALIZE_AUDIO: False,
                    CONF_TARGET_LOUDNESS: -16,
                },
            },
        ],
    )
    entry.add_to_hass(hass)
    with patch(
        "custom_components.mistral_conversation.tts.async_get_voices",
        new_callable=AsyncMock,
        return_value=[MistralVoice(id="voice-1", name="Voice 1")],
    ):
        assert await async_setup_component(hass, DOMAIN, {})
        await hass.async_block_till_done()

    # Batch STT: complete prompt + audio tokens -> 388 in, 90 out.
    batch_entity = hass.data[stt.DOMAIN].get_entity("stt.batch_mic")
    mock_provider.audio.transcriptions.complete_async.return_value = (
        TranscriptionResponse(
            model=DEFAULT_STT_MODEL,
            text="Hello world",
            language="en",
            usage=UsageInfo(
                prompt_tokens=13,
                completion_tokens=90,
                prompt_tokens_details=PromptTokensDetails(audio_tokens=375),
            ),
        )
    )
    res = await batch_entity.async_process_audio_stream(
        _metadata(), _audio(b"\x01\x02")
    )
    assert res.result is stt.SpeechResultState.SUCCESS
    assert _usage_attrs(hass, "stt.batch_mic") == {
        ATTR_LAST_INPUT_TOKENS: 388,
        ATTR_LAST_OUTPUT_TOKENS: 90,
        ATTR_TOTAL_INPUT_TOKENS: 388,
        ATTR_TOTAL_OUTPUT_TOKENS: 90,
    }

    # Batch STT partial (prompt_tokens only) -> last_input=None, total+=10.
    mock_provider.audio.transcriptions.complete_async.return_value = (
        TranscriptionResponse(
            model=DEFAULT_STT_MODEL,
            text="Hi",
            language="en",
            usage=UsageInfo(prompt_tokens=10, completion_tokens=5),
        )
    )
    await batch_entity.async_process_audio_stream(_metadata(), _audio(b"\x01\x02"))
    assert _usage_attrs(hass, "stt.batch_mic") == {
        ATTR_LAST_INPUT_TOKENS: None,
        ATTR_LAST_OUTPUT_TOKENS: 5,
        ATTR_TOTAL_INPUT_TOKENS: 398,
        ATTR_TOTAL_OUTPUT_TOKENS: 95,
    }

    # Realtime STT: sibling keeps independent counters and records at done event.
    rt_entity = hass.data[stt.DOMAIN].get_entity("stt.realtime_mic")
    socket = Socket(
        final_events=[
            {
                "type": "transcription.done",
                "model": REALTIME_STT_MODEL,
                "text": "Bonjour",
                "language": "fr",
                "usage": {
                    "prompt_tokens": 2,
                    "completion_tokens": 8,
                    "prompt_tokens_details": {"audio_tokens": 120},
                },
            }
        ]
    )
    mock_provider.audio.realtime.connect = AsyncMock(return_value=connection(socket))
    rt_res = await rt_entity.async_process_audio_stream(
        _metadata("fr-FR"), _audio(b"ab")
    )
    assert rt_res.result is stt.SpeechResultState.SUCCESS
    assert _usage_attrs(hass, "stt.realtime_mic") == {
        ATTR_LAST_INPUT_TOKENS: 122,
        ATTR_LAST_OUTPUT_TOKENS: 8,
        ATTR_TOTAL_INPUT_TOKENS: 122,
        ATTR_TOTAL_OUTPUT_TOKENS: 8,
    }
    assert _usage_attrs(hass, "stt.batch_mic")[ATTR_TOTAL_INPUT_TOKENS] == 398

    # Standard TTS: SpeechStreamDone audio samples (48000) never count as tokens.
    tts_entity = hass.data[tts.DOMAIN].get_entity("tts.standard_speaker")
    events = [
        SpeechStreamEvents(
            event="speech.audio.delta",
            data=SpeechStreamAudioDelta(audio_data=base64.b64encode(b"mp3").decode()),
        ),
        SpeechStreamEvents(
            event="speech.audio.done",
            data=SpeechStreamDone(
                usage=UsageInfo(prompt_tokens=15, completion_tokens=48000)
            ),
        ),
    ]
    stream = MagicMock()
    stream.__aenter__ = AsyncMock(return_value=stream)
    stream.__aexit__ = AsyncMock(return_value=None)
    stream.__aiter__.return_value = events
    mock_provider.audio.speech.complete_async.return_value = stream

    ext, audio_bytes = await tts_entity.async_get_tts_audio("Hello", "en-US", {})
    assert ext == "mp3"
    assert audio_bytes == b"mp3"
    assert _usage_attrs(hass, "tts.standard_speaker") == {
        ATTR_LAST_INPUT_TOKENS: None,
        ATTR_LAST_OUTPUT_TOKENS: None,
        ATTR_TOTAL_INPUT_TOKENS: None,
        ATTR_TOTAL_OUTPUT_TOKENS: None,
    }


async def test_persistence_reload_restart_shutdown_subentry_and_entry_removal(
    hass: HomeAssistant,
    mock_provider: MagicMock,
    entity_registry: er.EntityRegistry,
    hass_storage: dict[str, Any],
) -> None:
    """Totals survive reload/shutdown, prune on subentry removal, delete on removal."""
    entry = MockConfigEntry(
        title="Mistral AI",
        domain=DOMAIN,
        data={CONF_API_KEY: "test-api-key"},
        version=1,
        minor_version=11,
        subentries_data=[
            {
                "subentry_type": SUBENTRY_TYPE_CONVERSATION,
                "title": "Agent A",
                "unique_id": None,
                "data": {
                    k: v
                    for k, v in DEFAULT_CONVERSATION_OPTIONS.items()
                    if k != "llm_hass_api"
                },
            },
            {
                "subentry_type": SUBENTRY_TYPE_CONVERSATION,
                "title": "Agent B",
                "unique_id": None,
                "data": {
                    k: v
                    for k, v in DEFAULT_CONVERSATION_OPTIONS.items()
                    if k != "llm_hass_api"
                },
            },
        ],
    )
    entry.add_to_hass(hass)
    assert await async_setup_component(hass, DOMAIN, {})
    await hass.async_block_till_done()

    sub_a, sub_b = list(entry.subentries.values())
    storage_key = f"{DOMAIN}.{entry.entry_id}.usage"

    mock_provider.chat.stream_async.side_effect = [
        event_stream(
            [
                completion_event(
                    content="A",
                    finish_reason="stop",
                    usage=UsageInfo(prompt_tokens=100, completion_tokens=20),
                )
            ]
        ),
        event_stream(
            [
                completion_event(
                    content="B",
                    finish_reason="stop",
                    usage=UsageInfo(prompt_tokens=300, completion_tokens=40),
                )
            ]
        ),
    ]
    await conversation.async_converse(
        hass,
        text="hi",
        conversation_id=None,
        context=Context(),
        agent_id="conversation.agent_a",
    )
    await conversation.async_converse(
        hass,
        text="hi",
        conversation_id=None,
        context=Context(),
        agent_id="conversation.agent_b",
    )

    # Disabling Agent B keeps its subentry, so totals survive reload.
    entity_registry.async_update_entity(
        "conversation.agent_b", disabled_by=er.RegistryEntryDisabler.USER
    )

    # Rename Agent A and reload -> totals restored, last_* unknown after reload.
    hass.config_entries.async_update_subentry(entry, sub_a, title="Agent A Renamed")
    await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()

    assert _usage_attrs(hass, "conversation.agent_a") == {
        ATTR_LAST_INPUT_TOKENS: None,
        ATTR_LAST_OUTPUT_TOKENS: None,
        ATTR_TOTAL_INPUT_TOKENS: 100,
        ATTR_TOTAL_OUTPUT_TOKENS: 20,
    }
    stored = hass_storage[storage_key]
    assert stored["data"]["entry_id"] == entry.entry_id
    assert stored["data"]["subentries"] == {
        sub_a.subentry_id: {
            ATTR_TOTAL_INPUT_TOKENS: 100,
            ATTR_TOTAL_OUTPUT_TOKENS: 20,
        },
        sub_b.subentry_id: {
            ATTR_TOTAL_INPUT_TOKENS: 300,
            ATTR_TOTAL_OUTPUT_TOKENS: 40,
        },
    }
    assert "test-api-key" not in json.dumps(stored)

    # Shutdown during a pending coalesced write flushes on FINAL_WRITE.
    mock_provider.chat.stream_async.side_effect = [
        event_stream(
            [
                completion_event(
                    content="A2",
                    finish_reason="stop",
                    usage=UsageInfo(prompt_tokens=50, completion_tokens=10),
                )
            ]
        )
    ]
    await conversation.async_converse(
        hass,
        text="hi2",
        conversation_id=None,
        context=Context(),
        agent_id="conversation.agent_a",
    )
    prev_state = hass.state
    hass.state = CoreState.stopping
    try:
        await entry.runtime_data.usage.async_close()
        hass.bus.async_fire(EVENT_HOMEASSISTANT_FINAL_WRITE)
        await hass.async_block_till_done()
    finally:
        hass.state = prev_state

    assert hass_storage[storage_key]["data"]["subentries"][sub_a.subentry_id] == {
        ATTR_TOTAL_INPUT_TOKENS: 150,
        ATTR_TOTAL_OUTPUT_TOKENS: 30,
    }

    # Reload, then delete subentry B -> only B is removed from storage.
    await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()
    hass.config_entries.async_remove_subentry(entry, sub_b.subentry_id)
    await hass.async_block_till_done()

    assert list(hass_storage[storage_key]["data"]["subentries"]) == [sub_a.subentry_id]

    # Removing the config entry deletes the storage file.
    await hass.config_entries.async_remove(entry.entry_id)
    await hass.async_block_till_done()
    assert storage_key not in hass_storage


async def test_corrupted_and_future_version_storage_handled_safely(
    hass: HomeAssistant,
    mock_provider: MagicMock,
    hass_storage: dict[str, Any],
) -> None:
    """Corrupted JSON recovers cleanly; newer storage versions stay untouched."""
    entry = MockConfigEntry(
        title="Mistral AI",
        domain=DOMAIN,
        data={CONF_API_KEY: "test-api-key"},
        version=1,
        minor_version=11,
        subentries_data=[
            {
                "subentry_type": SUBENTRY_TYPE_CONVERSATION,
                "title": "Agent",
                "unique_id": None,
                "data": {
                    k: v
                    for k, v in DEFAULT_CONVERSATION_OPTIONS.items()
                    if k != "llm_hass_api"
                },
            }
        ],
    )
    entry.add_to_hass(hass)
    storage_key = f"{DOMAIN}.{entry.entry_id}.usage"

    # 1. Corrupt JSON error on usage store load -> setup succeeds with unknown totals.
    original_load = Store.async_load

    async def failing_load(self: Store[Any]) -> Any:
        if self.key == storage_key:
            raise json.JSONDecodeError("bad json", "{", 1)
        return await original_load(self)

    with patch.object(Store, "async_load", failing_load):
        assert await async_setup_component(hass, DOMAIN, {})
        await hass.async_block_till_done()
    assert _usage_attrs(hass, "conversation.agent") == {
        ATTR_LAST_INPUT_TOKENS: None,
        ATTR_LAST_OUTPUT_TOKENS: None,
        ATTR_TOTAL_INPUT_TOKENS: None,
        ATTR_TOTAL_OUTPUT_TOKENS: None,
    }
    await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()

    # 2. Unsupported future schema version 2 -> stays read-only on disk.
    future_envelope = {
        "version": 2,
        "minor_version": 1,
        "key": storage_key,
        "data": {"future": True},
    }
    hass_storage[storage_key] = deepcopy(future_envelope)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()

    mock_provider.chat.stream_async.side_effect = [
        event_stream(
            [
                completion_event(
                    content="ok",
                    finish_reason="stop",
                    usage=UsageInfo(prompt_tokens=10, completion_tokens=5),
                )
            ]
        )
    ]
    await conversation.async_converse(
        hass,
        text="hi",
        conversation_id=None,
        context=Context(),
        agent_id="conversation.agent",
    )
    await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()
    assert hass_storage[storage_key] == future_envelope


async def test_realtime_tts_usage_callback_invoked_with_discarded_samples(
    speech_transport: tuple[
        MagicMock, SpeechSocket, list[tuple[str, dict[str, object]]]
    ],
) -> None:
    """Realtime TTS calls on_usage with discarded audio-sample counts before closing."""
    client, socket, _calls = speech_transport
    socket.on_append = [delta(b"abc")]
    socket.final = [
        {
            "type": "speech.audio.done",
            "usage": {"prompt_tokens": 12, "completion_tokens": 24000},
        }
    ]
    seen: list[UsageSnapshot] = []

    chunks = [
        c
        async for c in async_stream_speech_request(
            client,
            RealtimeSpeechRequest(
                "voxtral-mini-tts-3-1",
                "voice-1",
                "mp3",
                text("Hello"),
                on_usage=seen.append,
            ),
        )
    ]
    assert chunks == [b"abc"]
    assert seen == [UsageSnapshot()]


async def test_ai_task_evaluate_usage_tracking(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
) -> None:
    """AI Task evaluation records input and output tokens on HA 2026.11+."""
    if not hasattr(ai_task, "async_evaluate"):
        pytest.skip("Evaluation requires HA 2026.11")

    mock_init_component.chat.stream_async.return_value = aclosing(
        event_stream(
            [
                completion_event(
                    content=json.dumps({"warm": 0.9}),
                    finish_reason="stop",
                    usage=UsageInfo(prompt_tokens=180, completion_tokens=24),
                )
            ]
        )
    )

    result = await ai_task.async_evaluate(
        hass,
        entity_id="ai_task.mistral_ai_task",
        task_name="Room warmth",
        state="27 C",
        questions={"warm": {"type": "noul", "instructions": "Is it warm?"}},
    )
    assert result.answers["warm"].noul == 0.9
    assert _usage_attrs(hass, "ai_task.mistral_ai_task") == {
        ATTR_LAST_INPUT_TOKENS: 180,
        ATTR_LAST_OUTPUT_TOKENS: 24,
        ATTR_TOTAL_INPUT_TOKENS: 180,
        ATTR_TOTAL_OUTPUT_TOKENS: 24,
    }


async def test_pre_call_validation_error_and_cancellation_and_stale_writer(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
) -> None:
    """Local errors keep last_*; cancel propagates; closed tracker ignores late."""
    entity_id = "conversation.mistral_conversation"
    conv_sub = next(
        s
        for s in mock_config_entry.subentries.values()
        if s.subentry_type == SUBENTRY_TYPE_CONVERSATION
    )
    hass.config_entries.async_update_subentry(
        mock_config_entry,
        conv_sub,
        data={k: v for k, v in conv_sub.data.items() if k != "llm_hass_api"},
    )
    await hass.config_entries.async_reload(mock_config_entry.entry_id)
    await hass.async_block_till_done()

    mock_init_component.chat.stream_async.side_effect = [
        event_stream(
            [
                completion_event(
                    content="Initial reply",
                    finish_reason="stop",
                    usage=UsageInfo(prompt_tokens=120, completion_tokens=15),
                )
            ]
        )
    ]
    await conversation.async_converse(
        hass,
        text="hello",
        conversation_id=None,
        context=Context(),
        agent_id=entity_id,
    )
    assert _usage_attrs(hass, entity_id) == {
        ATTR_LAST_INPUT_TOKENS: 120,
        ATTR_LAST_OUTPUT_TOKENS: 15,
        ATTR_TOTAL_INPUT_TOKENS: 120,
        ATTR_TOTAL_OUTPUT_TOKENS: 15,
    }

    ai_entity = hass.data[ai_task.DOMAIN].get_entity("ai_task.mistral_ai_task")
    assert ai_entity is not None
    mock_init_component.chat.stream_async.side_effect = [
        event_stream(
            [
                completion_event(
                    content="Result 1",
                    finish_reason="stop",
                    usage=UsageInfo(prompt_tokens=60, completion_tokens=8),
                )
            ]
        )
    ]
    await ai_task.async_generate_data(
        hass,
        task_name="t1",
        entity_id="ai_task.mistral_ai_task",
        instructions="Say ok",
    )
    assert _usage_attrs(hass, "ai_task.mistral_ai_task") == {
        ATTR_LAST_INPUT_TOKENS: 60,
        ATTR_LAST_OUTPUT_TOKENS: 8,
        ATTR_TOTAL_INPUT_TOKENS: 60,
        ATTR_TOTAL_OUTPUT_TOKENS: 8,
    }

    # Pre-call failure: unsupported attachment fails before any provider call.
    bad_chat_log = conversation.ChatLog(
        hass,
        "bad-att",
        content=[
            conversation.UserContent(
                content="Inspect",
                attachments=[
                    conversation.Attachment(
                        media_content_id="media-source://media_source/local/x.txt",
                        mime_type="text/plain",
                        path=Path("x.txt"),
                    )
                ],
            )
        ],
    )
    with pytest.raises(HomeAssistantError):
        await ai_entity._async_generate_data(
            ai_task.GenDataTask(name="bad", instructions="Inspect"),
            bad_chat_log,
        )
    assert _usage_attrs(hass, "ai_task.mistral_ai_task") == {
        ATTR_LAST_INPUT_TOKENS: 60,
        ATTR_LAST_OUTPUT_TOKENS: 8,
        ATTR_TOTAL_INPUT_TOKENS: 60,
        ATTR_TOTAL_OUTPUT_TOKENS: 8,
    }

    # Mid-stream cancellation propagates CancelledError and keeps confirmed totals.
    started = asyncio.Event()

    async def hanging_stream():
        yield completion_event(content="partial")
        started.set()
        await asyncio.Future()

    mock_init_component.chat.stream_async.side_effect = [hanging_stream()]
    task = asyncio.create_task(
        conversation.async_converse(
            hass,
            text="cancel me",
            conversation_id=None,
            context=Context(),
            agent_id=entity_id,
        )
    )
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert _usage_attrs(hass, entity_id) == {
        ATTR_LAST_INPUT_TOKENS: None,
        ATTR_LAST_OUTPUT_TOKENS: None,
        ATTR_TOTAL_INPUT_TOKENS: 120,
        ATTR_TOTAL_OUTPUT_TOKENS: 15,
    }

    # Late commit after async_close() (e.g. during reload) is safely ignored.
    tracker = mock_config_entry.runtime_data.usage
    await tracker.async_close()

    acc = RequestUsageAccumulator()
    acc.record_call(
        UsageSnapshot(
            input_tokens=999,
            input_complete=True,
            output_tokens=999,
            output_complete=True,
        )
    )
    assert tracker.record_request(conv_sub.subentry_id, acc) is False
    assert tracker.get_attributes(conv_sub.subentry_id)[ATTR_TOTAL_INPUT_TOKENS] == 120


async def test_tts_cache_hit_does_not_call_provider_or_change_usage(
    hass: HomeAssistant,
    mock_provider: MagicMock,
) -> None:
    """Repeated identical TTS requests served from HA cache leave usage untouched."""
    entry = MockConfigEntry(
        title="Mistral AI",
        domain=DOMAIN,
        data={CONF_API_KEY: "test-api-key"},
        version=1,
        minor_version=11,
        subentries_data=[
            {
                "subentry_type": SUBENTRY_TYPE_TTS,
                "title": "Cached Speaker",
                "unique_id": None,
                "data": {
                    CONF_MODEL: DEFAULT_TTS_MODEL,
                    CONF_VOICE_ID: "voice-1",
                    CONF_SYNTHESIS_MODE: "standard",
                    CONF_NORMALIZE_AUDIO: False,
                    CONF_TARGET_LOUDNESS: -16,
                },
            }
        ],
    )
    entry.add_to_hass(hass)
    events = [
        SpeechStreamEvents(
            event="speech.audio.delta",
            data=SpeechStreamAudioDelta(audio_data=base64.b64encode(b"mp3").decode()),
        ),
        SpeechStreamEvents(
            event="speech.audio.done",
            data=SpeechStreamDone(
                usage=UsageInfo(prompt_tokens=10, completion_tokens=16000)
            ),
        ),
    ]
    stream = MagicMock()
    stream.__aenter__ = AsyncMock(return_value=stream)
    stream.__aexit__ = AsyncMock(return_value=None)
    stream.__aiter__.return_value = events
    mock_provider.audio.speech.complete_async.return_value = stream

    with patch(
        "custom_components.mistral_conversation.tts.async_get_voices",
        new_callable=AsyncMock,
        return_value=[MistralVoice(id="voice-1", name="Voice 1")],
    ):
        assert await async_setup_component(hass, DOMAIN, {})
        await hass.async_block_till_done()

    first = await tts.async_get_media_source_audio(
        hass,
        tts.generate_media_source_id(
            hass,
            message="Cache check",
            engine="tts.cached_speaker",
            language="en-US",
            cache=True,
        ),
    )
    second = await tts.async_get_media_source_audio(
        hass,
        tts.generate_media_source_id(
            hass,
            message="Cache check",
            engine="tts.cached_speaker",
            language="en-US",
            cache=True,
        ),
    )
    assert first == ("mp3", b"mp3")
    assert second == ("mp3", b"mp3")
    assert mock_provider.audio.speech.complete_async.await_count == 1
    assert _usage_attrs(hass, "tts.cached_speaker") == {
        ATTR_LAST_INPUT_TOKENS: None,
        ATTR_LAST_OUTPUT_TOKENS: None,
        ATTR_TOTAL_INPUT_TOKENS: None,
        ATTR_TOTAL_OUTPUT_TOKENS: None,
    }


async def test_concurrent_subentry_deletion_preserves_new_tokens_and_remove_flushes(
    hass: HomeAssistant,
    hass_storage: dict[str, Any],
) -> None:
    """Concurrent writes during subentry deletion are never dropped on close."""
    entry_id = "entry-race-1"
    storage_key = f"{DOMAIN}.{entry_id}.usage"
    tracker = MistralUsageTracker(hass, entry_id)
    await tracker.async_load(("sub-keep", "sub-drop"))

    acc1 = RequestUsageAccumulator()
    acc1.record_call(
        UsageSnapshot(
            input_tokens=10,
            input_complete=True,
            output_tokens=2,
            output_complete=True,
        )
    )
    assert tracker.record_request("sub-keep", acc1)

    save_started = asyncio.Event()
    release_save = asyncio.Event()
    original_save = tracker._store.async_save
    save_calls = 0

    async def gated_save(data: dict[str, Any]) -> None:
        nonlocal save_calls
        save_calls += 1
        if save_calls == 1:
            save_started.set()
            await release_save.wait()
        await original_save(data)

    with patch.object(tracker._store, "async_save", side_effect=gated_save):
        delete_task = asyncio.create_task(
            tracker.async_remove_subentries(("sub-drop",))
        )
        await save_started.wait()
        # Surviving entity receives +20 while deletion save is awaiting I/O.
        acc2 = RequestUsageAccumulator()
        acc2.record_call(
            UsageSnapshot(
                input_tokens=20,
                input_complete=True,
                output_tokens=3,
                output_complete=True,
            )
        )
        assert tracker.record_request("sub-keep", acc2)
        release_save.set()
        await delete_task
        await tracker.async_close()

    assert hass_storage[storage_key]["data"]["subentries"] == {
        "sub-keep": {
            ATTR_TOTAL_INPUT_TOKENS: 30,
            ATTR_TOTAL_OUTPUT_TOKENS: 5,
        }
    }

    # Verify async_remove_storage flushes pending dirty writes before async_remove.
    tracker2 = MistralUsageTracker(hass, "entry-race-2")
    await tracker2.async_load(("sub-1",))
    acc3 = RequestUsageAccumulator()
    acc3.record_call(
        UsageSnapshot(
            input_tokens=7,
            input_complete=True,
            output_tokens=1,
            output_complete=True,
        )
    )
    tracker2.record_request("sub-1", acc3)
    order: list[str] = []
    orig_save2 = tracker2._store.async_save
    orig_remove2 = tracker2._store.async_remove

    async def spy_save(data: dict[str, Any]) -> None:
        order.append("save")
        await orig_save2(data)

    async def spy_remove() -> None:
        order.append("remove")
        await orig_remove2()

    with (
        patch.object(tracker2._store, "async_save", side_effect=spy_save),
        patch.object(tracker2._store, "async_remove", side_effect=spy_remove),
    ):
        await tracker2.async_remove_storage()
    assert order == ["save", "remove"]


async def test_malformed_envelopes_future_minor_version_and_normal_shutdown(
    hass: HomeAssistant,
    mock_provider: MagicMock,
    hass_storage: dict[str, Any],
) -> None:
    """Malformed envelopes and future minor versions never break setup or clobber."""
    entry = MockConfigEntry(
        title="Mistral AI",
        domain=DOMAIN,
        data={CONF_API_KEY: "test-api-key"},
        version=1,
        minor_version=11,
        subentries_data=[
            {
                "subentry_type": SUBENTRY_TYPE_CONVERSATION,
                "title": "Agent",
                "unique_id": None,
                "data": {
                    k: v
                    for k, v in DEFAULT_CONVERSATION_OPTIONS.items()
                    if k != "llm_hass_api"
                },
            }
        ],
    )
    entry.add_to_hass(hass)
    storage_key = f"{DOMAIN}.{entry.entry_id}.usage"

    # 1. Envelope missing "data" key -> HA Store raises ValueError/KeyError; setup OK.
    bad_envelope = {"version": 1, "minor_version": 1, "key": storage_key}
    hass_storage[storage_key] = deepcopy(bad_envelope)
    assert await async_setup_component(hass, DOMAIN, {})
    await hass.async_block_till_done()
    assert _usage_attrs(hass, "conversation.agent")[ATTR_TOTAL_INPUT_TOKENS] is None
    await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()
    assert hass_storage[storage_key] == bad_envelope

    # 2. Future minor version 1.2 with unknown field -> read-only, never downgraded.
    future_minor = {
        "version": 1,
        "minor_version": 2,
        "key": storage_key,
        "data": {
            "entry_id": entry.entry_id,
            "subentries": {},
            "future_field": "preserve-me",
        },
    }
    hass_storage[storage_key] = deepcopy(future_minor)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    mock_provider.chat.stream_async.side_effect = [
        event_stream(
            [
                completion_event(
                    content="ok",
                    finish_reason="stop",
                    usage=UsageInfo(prompt_tokens=11, completion_tokens=3),
                )
            ]
        )
    ]
    await conversation.async_converse(
        hass,
        text="hi",
        conversation_id=None,
        context=Context(),
        agent_id="conversation.agent",
    )
    await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()
    assert hass_storage[storage_key] == future_minor

    # 3. Normal HA shutdown (stopping + FINAL_WRITE) without manually closing tracker.
    hass_storage.pop(storage_key, None)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    sub = next(iter(entry.subentries.values()))
    mock_provider.chat.stream_async.side_effect = [
        event_stream(
            [
                completion_event(
                    content="shutdown ok",
                    finish_reason="stop",
                    usage=UsageInfo(prompt_tokens=44, completion_tokens=9),
                )
            ]
        )
    ]
    await conversation.async_converse(
        hass,
        text="hi",
        conversation_id=None,
        context=Context(),
        agent_id="conversation.agent",
    )
    prev_state = hass.state
    hass.state = CoreState.stopping
    try:
        hass.bus.async_fire(EVENT_HOMEASSISTANT_FINAL_WRITE)
        await hass.async_block_till_done()
    finally:
        hass.state = prev_state
    assert hass_storage[storage_key]["data"]["subentries"][sub.subentry_id] == {
        ATTR_TOTAL_INPUT_TOKENS: 44,
        ATTR_TOTAL_OUTPUT_TOKENS: 9,
    }


async def test_reload_during_active_multi_round_preserves_round_one_and_partial_rounds(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
) -> None:
    """Reload drains active tool loop preserving round 1; partial rounds count right."""
    entity_id = "conversation.mistral_conversation"
    mock_tool = AsyncMock()
    mock_tool.name = "read_state"
    mock_tool.description = "Read state"
    mock_tool.parameters = vol.Schema({})
    mock_tool.async_call.return_value = (
        llm.ToolResult(data={"ok": True})
        if hasattr(llm, "ToolResult")
        else {"ok": True}
    )

    # 1. Partial multi-round: round 1 has (400, 20), round 2 omits prompt_tokens.
    mock_init_component.chat.stream_async.side_effect = [
        event_stream(
            [
                completion_event(
                    tool_calls=[
                        ToolCall(
                            index=0,
                            id="c1",
                            function=FunctionCall(name="read_state", arguments="{}"),
                        )
                    ],
                    finish_reason="tool_calls",
                    usage=UsageInfo(prompt_tokens=400, completion_tokens=20),
                )
            ]
        ),
        event_stream(
            [
                completion_event(
                    content="Done",
                    finish_reason="stop",
                    usage=UsageInfo(completion_tokens=15),
                )
            ]
        ),
    ]
    with mock_llm_tools([mock_tool]):
        await conversation.async_converse(
            hass,
            text="partial",
            conversation_id=None,
            context=Context(),
            agent_id=entity_id,
        )
    assert _usage_attrs(hass, entity_id) == {
        ATTR_LAST_INPUT_TOKENS: None,
        ATTR_LAST_OUTPUT_TOKENS: 35,
        ATTR_TOTAL_INPUT_TOKENS: 400,
        ATTR_TOTAL_OUTPUT_TOKENS: 35,
    }

    # 2. Reload during blocked round 2 preserves round 1's (800, 30) exactly once.
    round2_entered = asyncio.Event()

    async def blocked_round2():
        round2_entered.set()
        await asyncio.Future()
        yield completion_event(content="never", finish_reason="stop")

    mock_init_component.chat.stream_async.side_effect = [
        event_stream(
            [
                completion_event(
                    tool_calls=[
                        ToolCall(
                            index=0,
                            id="c2",
                            function=FunctionCall(name="read_state", arguments="{}"),
                        )
                    ],
                    finish_reason="tool_calls",
                    usage=UsageInfo(prompt_tokens=800, completion_tokens=30),
                )
            ]
        ),
        blocked_round2(),
    ]
    with mock_llm_tools([mock_tool]):
        converse_task = asyncio.create_task(
            conversation.async_converse(
                hass,
                text="reload mid-loop",
                conversation_id=None,
                context=Context(),
                agent_id=entity_id,
            )
        )
        await round2_entered.wait()
        await hass.config_entries.async_reload(mock_config_entry.entry_id)
        await hass.async_block_till_done()
        with pytest.raises(asyncio.CancelledError):
            await converse_task

    assert _usage_attrs(hass, entity_id) == {
        ATTR_LAST_INPUT_TOKENS: None,
        ATTR_LAST_OUTPUT_TOKENS: None,
        ATTR_TOTAL_INPUT_TOKENS: 1200,
        ATTR_TOTAL_OUTPUT_TOKENS: 65,
    }


async def test_raw_non_sse_and_conversations_sse_coercion_rejected(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
) -> None:
    """Coerced JSON usage values are stripped on batch STT, image, realtime and SSE."""

    # 1. Batch STT + Image via real Mistral SDK + MockTransport.
    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path.endswith("/v1/audio/transcriptions"):
            return httpx2.Response(
                200,
                headers={"content-type": "application/json"},
                json={
                    "model": DEFAULT_STT_MODEL,
                    "text": "hello",
                    "language": "en",
                    "usage": {
                        "prompt_tokens": "42",
                        "completion_tokens": True,
                        "prompt_tokens_details": {"audio_tokens": 12.0},
                    },
                },
            )
        if request.url.path.endswith("/v1/conversations"):
            return httpx2.Response(
                200,
                headers={"content-type": "application/json"},
                json={
                    "conversation_id": "conv-1",
                    "outputs": [],
                    "usage": {
                        "prompt_tokens": "50",
                        "completion_tokens": 0,
                        "connector_tokens": 100,
                    },
                },
            )
        raise AssertionError(f"Unexpected URL {request.url}")

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as http:
        sdk_client = Mistral(api_key="test-api-key", async_client=http)
        ensure_usage_sanitization_hook(sdk_client)
        stt_resp = await sdk_client.audio.transcriptions.complete_async(
            model=DEFAULT_STT_MODEL,
            file={
                "file_name": "a.wav",
                "content": b"RIFF",
                "content_type": "audio/wav",
            },
        )
        assert extract_transcription_usage(stt_resp.usage) == UsageSnapshot()

        img_sources = await async_start_image_generation(
            sdk_client, "mistral-large-4", "Draw", []
        )
        assert img_sources.usage == UsageSnapshot(
            input_tokens=None,
            input_complete=False,
            output_tokens=0,
            output_complete=True,
        )

    # 2. Realtime STT via real _connect_realtime WebSocket sanitizer.
    class RawRealtimeSocket:
        def __init__(self) -> None:
            self.frames = iter(
                [
                    json.dumps(
                        {
                            "type": "session.created",
                            "session": {
                                "request_id": "r1",
                                "model": REALTIME_STT_MODEL,
                                "audio_format": {
                                    "encoding": "pcm_s16le",
                                    "sample_rate": 16000,
                                },
                            },
                        }
                    ),
                    json.dumps(
                        {
                            "type": "session.updated",
                            "session": {
                                "request_id": "r1",
                                "model": REALTIME_STT_MODEL,
                                "audio_format": {
                                    "encoding": "pcm_s16le",
                                    "sample_rate": 16000,
                                },
                                "target_streaming_delay_ms": 720,
                            },
                        }
                    ),
                ]
            )
            self.queue: asyncio.Queue[str | None] = asyncio.Queue()

        async def recv(self) -> str:
            return next(self.frames)

        async def send(self, raw: str) -> None:
            msg = json.loads(raw)
            if msg["type"] == "input_audio.end":
                self.queue.put_nowait(
                    json.dumps(
                        {
                            "type": "transcription.done",
                            "model": REALTIME_STT_MODEL,
                            "text": "Clean",
                            "language": "en",
                            "usage": {
                                "prompt_tokens": "42",
                                "completion_tokens": True,
                                "prompt_tokens_details": {"audio_tokens": 12.0},
                            },
                        }
                    )
                )
                self.queue.put_nowait(None)

        async def close(self, **_kwargs: Any) -> None:
            pass

        def __aiter__(self):
            return self

        async def __anext__(self) -> str:
            item = await self.queue.get()
            if item is None:
                raise StopAsyncIteration
            return item

    @asynccontextmanager
    async def fake_ws_connect(_url: str, **_kwargs: Any):
        yield RawRealtimeSocket()

    seen_rt: list[UsageSnapshot] = []
    sdk_for_ws = Mistral(api_key="test-api-key")
    with patch(
        "custom_components.mistral_conversation.api.websocket_connect",
        fake_ws_connect,
    ):
        transcript = await async_transcribe_realtime(
            sdk_for_ws,
            REALTIME_STT_MODEL,
            _audio(b"\x01\x02"),
            options=RealtimeTranscriptionOptions(on_usage=seen_rt.append),
        )
    assert transcript == "Clean"
    assert seen_rt == [UsageSnapshot()]

    # 3. Real Conversations SSE EventStreamAsync with coerced usage & explicit zero.
    conv_sub = next(
        s
        for s in mock_config_entry.subentries.values()
        if s.subentry_type == SUBENTRY_TYPE_CONVERSATION
    )
    hass.config_entries.async_update_subentry(
        mock_config_entry,
        conv_sub,
        data={
            **{k: v for k, v in conv_sub.data.items() if k != "llm_hass_api"},
            CONF_WEB_SEARCH: WEB_SEARCH_STANDARD,
        },
    )
    await hass.config_entries.async_reload(mock_config_entry.entry_id)
    await hass.async_block_till_done()

    sse_body = (
        "event: message.output.delta\n"
        'data: {"type":"message.output.delta","id":"m1","content":"Web answer"}\n\n'
        "event: conversation.response.done\n"
        'data: {"type":"conversation.response.done","usage":{"prompt_tokens":"99",'
        '"completion_tokens":0,"connector_tokens":300}}\n\n'
        "data: [DONE]\n\n"
    )

    class _ConvByteStream(httpx2.AsyncByteStream):
        async def __aiter__(self):
            yield sse_body.encode("utf-8")

        async def aclose(self) -> None:
            pass

    conv_resp = httpx2.Response(
        200,
        headers={"content-type": "text/event-stream"},
        stream=_ConvByteStream(),
        request=httpx2.Request("POST", "https://api.mistral.ai/v1/conversations"),
    )
    mock_init_component.beta.conversations.start_stream_async.return_value = (
        EventStreamAsync(
            conv_resp,
            ConversationEvents.model_validate_json,
            "[DONE]",
        )
    )
    await conversation.async_converse(
        hass,
        text="Search?",
        conversation_id=None,
        context=Context(),
        agent_id="conversation.mistral_conversation",
    )
    assert _usage_attrs(hass, "conversation.mistral_conversation") == {
        ATTR_LAST_INPUT_TOKENS: None,
        ATTR_LAST_OUTPUT_TOKENS: 0,
        ATTR_TOTAL_INPUT_TOKENS: None,
        ATTR_TOTAL_OUTPUT_TOKENS: 0,
    }


async def test_image_malformed_bytes_and_concurrent_contextvar_isolation(
    hass: HomeAssistant,
    mock_provider: MagicMock,
) -> None:
    """Malformed image bytes keep usage exposed; concurrent tasks isolate callbacks."""
    entry = MockConfigEntry(
        title="Mistral AI",
        domain=DOMAIN,
        data={CONF_API_KEY: "test-api-key"},
        version=1,
        minor_version=11,
        subentries_data=[
            {
                "subentry_type": SUBENTRY_TYPE_AI_TASK,
                "title": "Task A",
                "unique_id": None,
                "data": {CONF_MODEL: "mistral-small-latest"},
            },
            {
                "subentry_type": SUBENTRY_TYPE_AI_TASK,
                "title": "Task B",
                "unique_id": None,
                "data": {CONF_MODEL: "mistral-small-latest"},
            },
        ],
    )
    entry.add_to_hass(hass)
    assert await async_setup_component(hass, DOMAIN, {})
    await hass.async_block_till_done()

    task_a = hass.data[ai_task.DOMAIN].get_entity("ai_task.task_a")
    task_b = hass.data[ai_task.DOMAIN].get_entity("ai_task.task_b")
    assert task_a is not None and task_b is not None

    # 1. Malformed image bytes after billing keep entity available with usage exposed.
    mock_provider.beta.conversations.start_async.return_value = ConversationResponse(
        conversation_id="c-bad",
        outputs=[
            MessageOutputEntry(
                content=[ToolFileChunk(tool="image_generation", file_id="f-bad")]
            )
        ],
        usage=ConversationUsageInfo(prompt_tokens=300, completion_tokens=25),
    )

    class _BadBytes(httpx2.AsyncByteStream):
        async def __aiter__(self):
            yield b"not-a-valid-image"

        async def aclose(self) -> None:
            pass

    mock_provider.files.download_async.return_value = httpx2.Response(
        200, stream=_BadBytes()
    )
    mock_provider.files.delete_async.return_value = SimpleNamespace(
        deleted=True, id="f-bad"
    )
    with pytest.raises(HomeAssistantError):
        await task_a._async_generate_image(
            ai_task.GenImageTask(name="bad", instructions="Draw"),
            conversation.ChatLog(hass, "img-bad"),
        )
    assert _usage_attrs(hass, "ai_task.task_a") == {
        ATTR_LAST_INPUT_TOKENS: 300,
        ATTR_LAST_OUTPUT_TOKENS: 25,
        ATTR_TOTAL_INPUT_TOKENS: 300,
        ATTR_TOTAL_OUTPUT_TOKENS: 25,
    }

    # 2. Two concurrent image generations keep ContextVar callbacks strictly isolated.
    buf = BytesIO()
    Image.new("RGB", (4, 4), color="red").save(buf, format="PNG")
    valid_png = buf.getvalue()
    gate = asyncio.Event()

    async def start_side_effect(**kwargs: Any) -> ConversationResponse:
        prompt_text = kwargs["inputs"][0].content[0].text
        if prompt_text == "A":
            return ConversationResponse(
                conversation_id="c-a",
                outputs=[
                    MessageOutputEntry(
                        content=[ToolFileChunk(tool="image_generation", file_id="fa")]
                    )
                ],
                usage=ConversationUsageInfo(prompt_tokens=111, completion_tokens=11),
            )
        return ConversationResponse(
            conversation_id="c-b",
            outputs=[
                MessageOutputEntry(
                    content=[ToolFileChunk(tool="image_generation", file_id="fb")]
                )
            ],
            usage=ConversationUsageInfo(prompt_tokens=222, completion_tokens=22),
        )

    async def download_side_effect(*, file_id: str, **_kwargs: Any) -> httpx2.Response:
        if file_id == "fa":
            await gate.wait()

        class _PngStream(httpx2.AsyncByteStream):
            async def __aiter__(self):
                yield valid_png

            async def aclose(self) -> None:
                pass

        return httpx2.Response(200, stream=_PngStream())

    mock_provider.beta.conversations.start_async.side_effect = start_side_effect
    mock_provider.files.download_async.side_effect = download_side_effect
    mock_provider.files.delete_async.return_value = SimpleNamespace(
        deleted=True, id="ok"
    )

    t_a = asyncio.create_task(
        task_a._async_generate_image(
            ai_task.GenImageTask(name="a", instructions="A"),
            conversation.ChatLog(hass, "img-a"),
        )
    )
    await asyncio.sleep(0)
    await task_b._async_generate_image(
        ai_task.GenImageTask(name="b", instructions="B"),
        conversation.ChatLog(hass, "img-b"),
    )
    gate.set()
    await t_a

    assert _usage_attrs(hass, "ai_task.task_a") == {
        ATTR_LAST_INPUT_TOKENS: 111,
        ATTR_LAST_OUTPUT_TOKENS: 11,
        ATTR_TOTAL_INPUT_TOKENS: 411,
        ATTR_TOTAL_OUTPUT_TOKENS: 36,
    }
    assert _usage_attrs(hass, "ai_task.task_b") == {
        ATTR_LAST_INPUT_TOKENS: 222,
        ATTR_LAST_OUTPUT_TOKENS: 22,
        ATTR_TOTAL_INPUT_TOKENS: 222,
        ATTR_TOTAL_OUTPUT_TOKENS: 22,
    }


def test_sse_decoders_handle_non_dict_json_without_attribute_error() -> None:
    """Malformed non-object SSE JSON fails via SDK validation, not AttributeError."""
    resp = httpx2.Response(
        200,
        request=httpx2.Request("POST", "https://api.mistral.ai/v1/chat/completions"),
    )
    for raw in ('["usage"]', '"usage"', "{invalid"):
        with pytest.raises(ResponseValidationError):
            _decode_chat_event(resp, raw)
        with pytest.raises(ResponseValidationError):
            _decode_conversation_event(resp, raw)


async def test_late_requests_rejected_while_entity_unloading_drains(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
) -> None:
    """New Conversation and AI Task requests are rejected while unload drains."""
    conv_sub = next(
        s
        for s in mock_config_entry.subentries.values()
        if s.subentry_type == SUBENTRY_TYPE_CONVERSATION
    )
    hass.config_entries.async_update_subentry(
        mock_config_entry,
        conv_sub,
        data={k: v for k, v in conv_sub.data.items() if k != "llm_hass_api"},
    )
    await hass.config_entries.async_reload(mock_config_entry.entry_id)
    await hass.async_block_till_done()

    conv_entity = hass.data[conversation.DOMAIN].get_entity(
        "conversation.mistral_conversation"
    )
    ai_entity = hass.data[ai_task.DOMAIN].get_entity("ai_task.mistral_ai_task")
    assert conv_entity is not None
    assert ai_entity is not None

    cleanup_entered = asyncio.Event()
    release_cleanup = asyncio.Event()

    async def slow_cleanup_stream():
        try:
            yield completion_event(content="partial")
            await asyncio.Future()
        finally:
            cleanup_entered.set()
            await release_cleanup.wait()

    mock_init_component.chat.stream_async.side_effect = [slow_cleanup_stream()]

    first_task = asyncio.create_task(
        conversation.async_converse(
            hass,
            text="first",
            conversation_id=None,
            context=Context(),
            agent_id="conversation.mistral_conversation",
        )
    )
    await asyncio.sleep(0)
    await asyncio.sleep(0)

    remove_task = asyncio.create_task(conv_entity.async_will_remove_from_hass())
    await cleanup_entered.wait()

    # Second Conversation request arriving during drain is rejected cleanly.
    late_conv = await conversation.async_converse(
        hass,
        text="second",
        conversation_id=None,
        context=Context(),
        agent_id="conversation.mistral_conversation",
    )
    assert late_conv.response.error_code is not None
    assert mock_init_component.chat.stream_async.await_count == 1

    release_cleanup.set()
    await remove_task
    with pytest.raises(asyncio.CancelledError):
        await first_task
    assert not conv_entity._active_tasks

    # AI Task data generation also rejects late requests once unloading begins.
    await ai_entity.async_will_remove_from_hass()
    with pytest.raises(HomeAssistantError):
        await ai_entity._async_generate_data(
            ai_task.GenDataTask(name="late", instructions="Late"),
            conversation.ChatLog(hass, "late-data"),
        )
    assert not ai_entity._active_tasks

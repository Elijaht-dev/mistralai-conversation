"""Tests for the Mistral speech-to-text platform."""

from __future__ import annotations

import asyncio
import io
import logging
import wave
from collections.abc import AsyncIterable
from types import MappingProxyType, SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from homeassistant.components import stt
from homeassistant.components.conversation import DOMAIN as CONVERSATION_DOMAIN
from homeassistant.components.homeassistant.exposed_entities import (
    async_expose_entity,
    async_should_expose,
)
from homeassistant.config_entries import ConfigSubentry
from homeassistant.const import CONF_MODEL
from homeassistant.core import HomeAssistant
from homeassistant.helpers import entity_registry as er
from mistralai.client.types import UNSET

from custom_components.mistral_conversation.const import (
    CONF_ASSIST_VOCABULARY,
    CONF_CUSTOM_VOCABULARY,
    CONF_TRANSCRIPTION_LANGUAGE,
    CONF_TRANSCRIPTION_MODE,
    DEFAULT_STT_MODEL,
    REALTIME_STT_MODEL,
    REQUEST_TIMEOUT_MS,
    SUBENTRY_TYPE_STT,
    MistralModel,
)
from custom_components.mistral_conversation.stt import MistralSTTEntity
from tests.ha import MockConfigEntry

from .helpers import mistral_error
from .test_realtime import Socket, _done, connection

ENTITY_ID = "stt.mistral_speech_to_text"

pytestmark = pytest.mark.usefixtures("mock_realtime_connect")


async def _audio_stream(*chunks: bytes) -> AsyncIterable[bytes]:
    """Yield raw Assist audio chunks."""
    for chunk in chunks:
        yield chunk


def _metadata(language: str = "en-US") -> stt.SpeechMetadata:
    """Return the exact audio format advertised by the entity."""
    return stt.SpeechMetadata(
        language=language,
        format=stt.AudioFormats.WAV,
        codec=stt.AudioCodecs.PCM,
        bit_rate=stt.AudioBitRates.BITRATE_16,
        sample_rate=stt.AudioSampleRates.SAMPLERATE_16000,
        channel=stt.AudioChannels.CHANNEL_MONO,
    )


async def test_stt_properties(
    hass: HomeAssistant,
    mock_init_component: MagicMock,
) -> None:
    """The entity advertises a conservative Assist-compatible PCM format."""
    entity = hass.data[stt.DOMAIN].get_entity(ENTITY_ID)

    assert entity is not None
    assert "en-US" in entity.supported_languages
    assert "fr-FR" in entity.supported_languages
    assert not entity.check_metadata(_metadata("xx"))
    assert entity.supported_formats == [stt.AudioFormats.WAV]
    assert entity.supported_codecs == [stt.AudioCodecs.PCM]
    assert entity.supported_bit_rates == [stt.AudioBitRates.BITRATE_16]
    assert entity.supported_sample_rates == [stt.AudioSampleRates.SAMPLERATE_16000]
    assert entity.supported_channels == [stt.AudioChannels.CHANNEL_MONO]


async def test_legacy_stt_without_model_keeps_batch_fallback(
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
) -> None:
    """An old saved STT entry without a model still chooses batch transport."""
    legacy_subentry = ConfigSubentry(
        data=MappingProxyType({}),
        subentry_type=SUBENTRY_TYPE_STT,
        title="Legacy speech-to-text",
        unique_id=None,
    )
    entity = MistralSTTEntity(mock_config_entry, legacy_subentry)
    assert entity.model == DEFAULT_STT_MODEL


async def test_stt_transcribes_wav_with_metadata_language(
    hass: HomeAssistant,
    mock_init_component: MagicMock,
) -> None:
    """Raw Assist frames receive a WAV header and use the requested language."""
    entity = hass.data[stt.DOMAIN].get_entity(ENTITY_ID)
    mock_init_component.audio.transcriptions.complete_async.return_value = (
        SimpleNamespace(text="Bonjour depuis Mistral")
    )

    result = await entity.async_process_audio_stream(
        _metadata("fr-FR"),
        _audio_stream(b"\x01\x02", b"\x03\x04"),
    )

    assert result.result is stt.SpeechResultState.SUCCESS
    assert result.text == "Bonjour depuis Mistral"
    call = mock_init_component.audio.transcriptions.complete_async.await_args
    assert call.kwargs["model"] == DEFAULT_STT_MODEL
    assert call.kwargs["language"] == "fr"
    assert call.kwargs["timeout_ms"] == REQUEST_TIMEOUT_MS
    upload = call.kwargs["file"]
    assert upload["file_name"] == "home-assistant-voice.wav"
    assert upload["content_type"] == "audio/wav"
    with wave.open(io.BytesIO(upload["content"]), "rb") as wav_file:
        assert wav_file.getnchannels() == 1
        assert wav_file.getsampwidth() == 2
        assert wav_file.getframerate() == 16000
        assert wav_file.readframes(wav_file.getnframes()) == b"\x01\x02\x03\x04"


@pytest.mark.parametrize("transport", ["batch", "realtime"])
@pytest.mark.parametrize(
    ("selection", "pipeline_language", "expected"),
    [
        ("pipeline", "fr-FR", "fr"),
        ("pipeline", "de", "de"),
        ("pipeline", "de-DE", "de"),
        ("en", "fr-FR", "en"),
        ("auto", "fr-FR", None),
        ("legacy", "fr-FR", "legacy"),
    ],
)
async def test_stt_language_selection(
    mock_config_entry,
    mock_init_component,
    transport,
    selection,
    pipeline_language,
    expected,
):
    """The same entity setting controls both provider endpoints."""
    subentry = ConfigSubentry(
        data=MappingProxyType(
            {
                CONF_MODEL: "custom-transcription",
                CONF_TRANSCRIPTION_MODE: transport,
                CONF_TRANSCRIPTION_LANGUAGE: selection,
            }
        ),
        subentry_type=SUBENTRY_TYPE_STT,
        title="Test language",
        unique_id=None,
    )
    entity = MistralSTTEntity(mock_config_entry, subentry)
    socket = Socket()
    mock_init_component.audio.realtime.connect = AsyncMock(
        return_value=connection(socket)
    )
    mock_init_component.audio.transcriptions.complete_async.return_value = (
        SimpleNamespace(text="Hello")
    )
    metadata = _metadata(pipeline_language)
    assert entity.check_metadata(metadata)
    result = await entity.async_process_audio_stream(metadata, _audio_stream(b"ab"))
    assert result.result is stt.SpeechResultState.SUCCESS
    if expected == "legacy":
        expected = "fr" if transport == "batch" else None
    if transport == "batch":
        arguments = (
            mock_init_component.audio.transcriptions.complete_async.await_args.kwargs
        )
    else:
        updates = [item for item in socket.sent if item["type"] == "session.update"]
        arguments = updates[0]["session"] if updates else {}
        assert socket.closed
    if expected is None:
        assert arguments.get("language", UNSET) is UNSET
    else:
        assert arguments["language"] == expected


@pytest.mark.parametrize("transport", ["batch", "realtime"])
@pytest.mark.parametrize(
    ("selection", "pipeline_language"),
    [("invalid", "fr-FR"), (None, "fr-FR"), ([], "fr-FR"), ("pipeline", "zz-ZZ")],
)
async def test_stt_invalid_language_never_consumes_audio(
    mock_config_entry, mock_init_component, transport, selection, pipeline_language
):
    """Corrupt saved settings fail locally without sending or reading audio."""
    subentry = ConfigSubentry(
        data=MappingProxyType(
            {
                CONF_MODEL: "custom-transcription",
                CONF_TRANSCRIPTION_MODE: transport,
                CONF_TRANSCRIPTION_LANGUAGE: selection,
            }
        ),
        subentry_type=SUBENTRY_TYPE_STT,
        title="Invalid language",
        unique_id=None,
    )
    entity = MistralSTTEntity(mock_config_entry, subentry)

    async def unexpected_audio():
        pytest.fail("Invalid language must be rejected before reading audio")
        yield b"ab"

    result = await entity.async_process_audio_stream(
        _metadata(pipeline_language), unexpected_audio()
    )
    assert result.result is stt.SpeechResultState.ERROR
    mock_init_component.audio.transcriptions.complete_async.assert_not_awaited()
    mock_init_component.audio.realtime.connect.assert_not_called()


async def test_stt_provider_error_updates_availability(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
) -> None:
    """Provider failures return an STT error and update coordinator health."""
    entity = hass.data[stt.DOMAIN].get_entity(ENTITY_ID)
    mock_init_component.audio.transcriptions.complete_async.side_effect = mistral_error(
        503, "offline"
    )

    result = await entity.async_process_audio_stream(
        _metadata(),
        _audio_stream(b"\x00\x00"),
    )

    assert result == stt.SpeechResult(None, stt.SpeechResultState.ERROR)
    assert mock_config_entry.runtime_data.last_update_success is False


@pytest.mark.parametrize("response_text", ["", None, "  \n"])
async def test_stt_empty_provider_response(
    hass: HomeAssistant,
    mock_init_component: MagicMock,
    response_text: str | None,
) -> None:
    """An absent provider transcript cannot be reported as successful."""
    entity = hass.data[stt.DOMAIN].get_entity(ENTITY_ID)
    mock_init_component.audio.transcriptions.complete_async.return_value = (
        SimpleNamespace(text=response_text)
    )

    result = await entity.async_process_audio_stream(
        _metadata(),
        _audio_stream(b"\x00\x00"),
    )

    assert result.result is stt.SpeechResultState.ERROR
    assert result.text is None


async def test_stt_rejects_empty_and_oversized_audio(
    hass: HomeAssistant,
    mock_init_component: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Local limits reject unusable audio before a provider request."""
    entity = hass.data[stt.DOMAIN].get_entity(ENTITY_ID)

    empty = await entity.async_process_audio_stream(_metadata(), _audio_stream())
    assert empty.result is stt.SpeechResultState.ERROR

    monkeypatch.setattr(
        "custom_components.mistral_conversation.stt.MAX_STT_AUDIO_BYTES",
        3,
    )
    oversized = await entity.async_process_audio_stream(
        _metadata(),
        _audio_stream(b"ab", b"cd"),
    )
    assert oversized.result is stt.SpeechResultState.ERROR
    mock_init_component.audio.transcriptions.complete_async.assert_not_awaited()


@pytest.mark.parametrize(
    "selected_model", [REALTIME_STT_MODEL, "custom-realtime-model"]
)
async def test_stt_routes_exact_realtime_model(
    hass: HomeAssistant, mock_init_component: MagicMock, selected_model: str
) -> None:
    """Only the explicitly supported model changes transport; custom IDs stay valid."""
    entity = hass.data[stt.DOMAIN].get_entity(ENTITY_ID)
    entity.model = selected_model
    socket = Socket()
    mock_init_component.audio.realtime.connect = AsyncMock(
        return_value=connection(socket)
    )
    mock_init_component.audio.transcriptions.complete_async.return_value = (
        SimpleNamespace(text="Hello")
    )
    result = await entity.async_process_audio_stream(_metadata(), _audio_stream(b"ab"))
    assert result == stt.SpeechResult("Hello", stt.SpeechResultState.SUCCESS)
    if selected_model == REALTIME_STT_MODEL:
        assert socket.closed
        mock_init_component.audio.transcriptions.complete_async.assert_not_awaited()
    else:
        mock_init_component.audio.realtime.connect.assert_not_awaited()


@pytest.mark.parametrize(
    ("model", "known", "mode", "expected"),
    [
        (
            MistralModel(id="ft:streaming", audio_transcription_realtime=True),
            True,
            "auto",
            "realtime",
        ),
        (
            MistralModel(id=REALTIME_STT_MODEL, audio_transcription=True),
            True,
            "auto",
            "batch",
        ),
        (MistralModel(id="chat-only"), True, "realtime", "error"),
        (MistralModel(id="custom"), False, "realtime", "realtime"),
        (MistralModel(id=REALTIME_STT_MODEL), False, "batch", "batch"),
    ],
)
async def test_stt_endpoint_routing_through_entity(
    mock_config_entry, mock_init_component, model, known, mode, expected
):
    """Assist receives one final result and incompatible models never leave HA."""
    mock_config_entry.runtime_data.async_set_updated_data([model] if known else [])
    subentry = ConfigSubentry(
        data=MappingProxyType({CONF_MODEL: model.id, CONF_TRANSCRIPTION_MODE: mode}),
        subentry_type=SUBENTRY_TYPE_STT,
        title="Test",
        unique_id=None,
    )
    entity = MistralSTTEntity(mock_config_entry, subentry)
    socket = Socket()
    mock_init_component.audio.realtime.connect = AsyncMock(
        return_value=connection(socket)
    )
    mock_init_component.audio.transcriptions.complete_async.return_value = (
        SimpleNamespace(text="Hello")
    )
    result = await entity.async_process_audio_stream(_metadata(), _audio_stream(b"ab"))
    assert result.result is (
        stt.SpeechResultState.ERROR
        if expected == "error"
        else stt.SpeechResultState.SUCCESS
    )
    assert mock_init_component.audio.realtime.connect.await_count == int(
        expected == "realtime"
    )
    assert mock_init_component.audio.transcriptions.complete_async.await_count == int(
        expected == "batch"
    )


async def test_stt_returns_final_while_unload_drains_and_cancels(
    hass, mock_config_entry, mock_init_component
):
    """A slow close must block neither Assist nor another independent request."""
    entity = hass.data[stt.DOMAIN].get_entity(ENTITY_ID)
    entity.model = REALTIME_STT_MODEL
    closing = asyncio.Event()
    release = asyncio.Event()

    class SlowSocket(Socket):
        async def close(self, **kwargs):
            closing.set()
            await release.wait()
            await super().close(**kwargs)

    first = SlowSocket()
    second = Socket(hold_final=True)
    mock_init_component.audio.realtime.connect = AsyncMock(
        side_effect=[connection(first), connection(second)]
    )
    try:
        async with asyncio.timeout(5):
            result = await entity.async_process_audio_stream(
                _metadata(), _audio_stream(bytes(320), bytes(318))
            )
            assert result == stt.SpeechResult("Hello", stt.SpeechResultState.SUCCESS)
            await closing.wait()
            assert not first.closed
            active = asyncio.create_task(
                entity.async_process_audio_stream(_metadata(), _audio_stream(b"ab"))
            )
            await second.finished.wait()
            unload = asyncio.create_task(
                hass.config_entries.async_unload(mock_config_entry.entry_id)
            )
            with pytest.raises(asyncio.CancelledError):
                await active
            assert second.closed
            assert not unload.done()
    finally:
        release.set()
    assert await unload
    assert first.closed


async def test_stt_close_failure_preserves_final_text(
    hass, mock_config_entry, mock_init_component, caplog
):
    """Failure after a complete transcript is consumed and safely logged."""
    entity = hass.data[stt.DOMAIN].get_entity(ENTITY_ID)
    entity.model = REALTIME_STT_MODEL
    socket = Socket()
    socket.close = AsyncMock(side_effect=OSError("private-data"))
    mock_init_component.audio.realtime.connect = AsyncMock(
        return_value=connection(socket)
    )
    caplog.set_level(logging.DEBUG, logger="custom_components.mistral_conversation")
    result = await entity.async_process_audio_stream(_metadata(), _audio_stream(b"ab"))
    assert result == stt.SpeechResult("Hello", stt.SpeechResultState.SUCCESS)
    assert mock_config_entry.runtime_data.last_update_success
    assert await hass.config_entries.async_unload(mock_config_entry.entry_id)
    assert "connection cleanup failed" in caplog.text
    assert "private-data" not in caplog.text


@pytest.mark.parametrize("final_events", [[], [_done("  ")]])
async def test_stt_never_returns_partial_text(hass, mock_init_component, final_events):
    """The fast path still requires a valid final transcript."""
    entity = hass.data[stt.DOMAIN].get_entity(ENTITY_ID)
    entity.model = REALTIME_STT_MODEL
    socket = Socket(
        [{"type": "transcription.text.delta", "text": "partial"}, *final_events]
    )
    mock_init_component.audio.realtime.connect = AsyncMock(
        return_value=connection(socket)
    )
    result = await entity.async_process_audio_stream(_metadata(), _audio_stream(b"ab"))
    assert result == stt.SpeechResult(None, stt.SpeechResultState.ERROR)
    assert socket.closed


async def test_stt_caller_cancellation_closes_upload(hass, mock_init_component):
    """Cancelling Assist still stops the supervised request and its uploader."""
    entity = hass.data[stt.DOMAIN].get_entity(ENTITY_ID)
    entity.model = REALTIME_STT_MODEL
    socket = Socket()
    mock_init_component.audio.realtime.connect = AsyncMock(
        return_value=connection(socket)
    )
    stopped = asyncio.Event()

    async def stream():
        try:
            yield bytes(3200)
            await asyncio.Event().wait()
        finally:
            stopped.set()

    request = asyncio.create_task(
        entity.async_process_audio_stream(_metadata(), stream())
    )
    async with asyncio.timeout(5):
        await socket.audio_sent.wait()
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
    assert stopped.is_set()
    assert socket.closed


@pytest.mark.parametrize("phase", ["connect", "upload", "final"])
async def test_stt_unload_cancels_active_realtime_requests(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
    phase: str,
) -> None:
    """Entity removal reclaims connecting, uploading and final-waiting requests."""
    entity = hass.data[stt.DOMAIN].get_entity(ENTITY_ID)
    entity.model = REALTIME_STT_MODEL
    socket = Socket(hold_final=phase == "final")
    started = asyncio.Event()
    finish_connect = asyncio.Event()

    async def connect(**kwargs):
        started.set()
        if phase == "connect":
            await finish_connect.wait()
        return connection(socket)

    mock_init_component.audio.realtime.connect = AsyncMock(side_effect=connect)

    async def endless_audio():
        yield bytes(3200)
        if phase != "final":
            await asyncio.Event().wait()

    request = asyncio.create_task(
        entity.async_process_audio_stream(_metadata(), endless_audio())
    )
    await started.wait()
    if phase == "upload":
        await socket.audio_sent.wait()
    elif phase == "final":
        await socket.finished.wait()
        await asyncio.sleep(0)
    unload = asyncio.create_task(
        hass.config_entries.async_unload(mock_config_entry.entry_id)
    )
    assert await unload
    with pytest.raises(asyncio.CancelledError):
        await request
    assert socket.closed is (phase != "connect")
    assert (
        await entity.async_process_audio_stream(_metadata(), _audio_stream(b"ab"))
    ).result is stt.SpeechResultState.ERROR


async def test_stt_realtime_connection_failure_updates_health(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
) -> None:
    entity = hass.data[stt.DOMAIN].get_entity(ENTITY_ID)
    entity.model = REALTIME_STT_MODEL
    mock_init_component.audio.realtime.connect = AsyncMock(
        side_effect=OSError("private-data")
    )
    result = await entity.async_process_audio_stream(_metadata(), _audio_stream(b"ab"))
    assert result.result is stt.SpeechResultState.ERROR
    assert not mock_config_entry.runtime_data.last_update_success


@pytest.mark.parametrize("transport", ["batch", "realtime"])
@pytest.mark.parametrize(
    ("custom_vocab", "assist_vocab", "bias_cap", "expected_terms", "expect_lookup"),
    [
        ("", False, True, None, False),
        ("   \n ", False, True, None, False),
        ("Klara Moreau\nSven", False, True, ["Klara Moreau", "Sven"], False),
        ("", True, True, ["Desk lamp", "Reading lamp"], True),
        (
            "Klara Moreau\ndesk lamp",
            True,
            True,
            ["Klara Moreau", "desk lamp", "Reading lamp"],
            True,
        ),
        ("Klara Moreau", True, False, None, False),
        ("Klara Moreau", True, None, None, False),
        ("", True, "unknown_model", None, False),
    ],
)
async def test_stt_vocabulary_matrix_batch_and_realtime(
    hass: HomeAssistant,
    entity_registry: er.EntityRegistry,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
    transport: str,
    custom_vocab: str,
    assist_vocab: bool,
    bias_cap: bool | str | None,
    expected_terms: list[str] | None,
    expect_lookup: bool,
) -> None:
    """Exercise all vocabulary source and capability combinations on both transports."""
    light = entity_registry.async_get_or_create(
        "light",
        "demo",
        "desk",
        suggested_object_id="desk_lamp",
        original_name="Desk lamp",
    )
    entity_registry.async_update_entity(
        light.entity_id, aliases=[er.COMPUTED_NAME, "Reading lamp"]
    )
    hass.states.async_set(light.entity_id, "on")

    model_id = "voxtral-test-stt"
    if bias_cap == "unknown_model":
        mock_config_entry.runtime_data.async_set_updated_data([])
    else:
        mock_config_entry.runtime_data.async_set_updated_data(
            [
                MistralModel(
                    id=model_id,
                    audio_transcription=transport == "batch",
                    audio_transcription_realtime=transport == "realtime",
                    audio_transcription_modes=(
                        ("offline",) if transport == "batch" else ("realtime",)
                    ),
                    audio_transcription_context_bias=(
                        bias_cap if isinstance(bias_cap, bool) else None
                    ),
                )
            ]
        )

    subentry = ConfigSubentry(
        data=MappingProxyType(
            {
                CONF_MODEL: model_id,
                CONF_TRANSCRIPTION_MODE: transport,
                CONF_TRANSCRIPTION_LANGUAGE: "pipeline",
                CONF_CUSTOM_VOCABULARY: custom_vocab,
                CONF_ASSIST_VOCABULARY: assist_vocab,
            }
        ),
        subentry_type=SUBENTRY_TYPE_STT,
        title="Vocab mic",
        unique_id=None,
    )
    entity = MistralSTTEntity(mock_config_entry, subentry)
    socket = Socket()
    mock_init_component.audio.realtime.connect = AsyncMock(
        return_value=connection(socket)
    )
    mock_init_component.audio.transcriptions.complete_async.return_value = (
        SimpleNamespace(text="Turn on Desk lamp")
    )

    with patch(
        "custom_components.mistral_conversation.vocabulary.async_should_expose",
        wraps=async_should_expose,
    ) as should_expose:
        result = await entity.async_process_audio_stream(
            _metadata("en-US"), _audio_stream(b"ab")
        )

    assert result.result is stt.SpeechResultState.SUCCESS
    assert (should_expose.call_count > 0) is expect_lookup

    if transport == "batch":
        kwargs = (
            mock_init_component.audio.transcriptions.complete_async.await_args.kwargs
        )
        if expected_terms is None:
            assert "context_bias" not in kwargs
        else:
            assert kwargs["context_bias"] == expected_terms
        mock_init_component.audio.realtime.connect.assert_not_awaited()
    else:
        updates = [item for item in socket.sent if item["type"] == "session.update"]
        session = updates[0]["session"] if updates else {}
        if expected_terms is None:
            assert "context_bias" not in session
        else:
            assert session["context_bias"] == expected_terms
        assert socket.closed
        mock_init_component.audio.transcriptions.complete_async.assert_not_awaited()


async def test_stt_vocabulary_omitted_when_assist_yields_no_eligible_entities(
    hass: HomeAssistant,
    entity_registry: er.EntityRegistry,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
) -> None:
    """When Assist is enabled but no exposed names remain, omit context_bias."""
    light = entity_registry.async_get_or_create(
        "light",
        "demo",
        "hidden",
        suggested_object_id="hidden_lamp",
        original_name="Hidden Lamp",
    )
    async_expose_entity(hass, CONVERSATION_DOMAIN, light.entity_id, False)
    hass.states.async_set(light.entity_id, "off")

    mock_config_entry.runtime_data.async_set_updated_data(
        [
            MistralModel(
                id="voxtral-batch-bias",
                audio_transcription=True,
                audio_transcription_modes=("offline",),
                audio_transcription_context_bias=True,
            )
        ]
    )
    subentry = ConfigSubentry(
        data=MappingProxyType(
            {
                CONF_MODEL: "voxtral-batch-bias",
                CONF_TRANSCRIPTION_MODE: "batch",
                CONF_TRANSCRIPTION_LANGUAGE: "pipeline",
                CONF_CUSTOM_VOCABULARY: "",
                CONF_ASSIST_VOCABULARY: True,
            }
        ),
        subentry_type=SUBENTRY_TYPE_STT,
        title="Empty Assist mic",
        unique_id=None,
    )
    entity = MistralSTTEntity(mock_config_entry, subentry)
    mock_init_component.audio.transcriptions.complete_async.return_value = (
        SimpleNamespace(text="Hello")
    )

    result = await entity.async_process_audio_stream(
        _metadata("en-US"), _audio_stream(b"ab")
    )
    assert result.result is stt.SpeechResultState.SUCCESS
    assert (
        "context_bias"
        not in mock_init_component.audio.transcriptions.complete_async.await_args.kwargs
    )


async def test_stt_vocabulary_pauses_and_resumes_with_fresh_assist_state(
    hass: HomeAssistant,
    entity_registry: er.EntityRegistry,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
) -> None:
    """Switching to an unknown model pauses vocabulary; switching back resumes fresh."""
    lamp = entity_registry.async_get_or_create(
        "light",
        "demo",
        "studio",
        suggested_object_id="studio_lamp",
        original_name="Studio lamp",
    )
    async_expose_entity(hass, CONVERSATION_DOMAIN, lamp.entity_id, True)
    hass.states.async_set(lamp.entity_id, "on")

    supported = MistralModel(
        id="voxtral-mini-transcribe-3-1",
        audio_transcription=True,
        audio_transcription_modes=("offline",),
        audio_transcription_context_bias=True,
    )
    subentry = ConfigSubentry(
        data=MappingProxyType(
            {
                CONF_MODEL: "voxtral-mini-transcribe-3-1",
                CONF_TRANSCRIPTION_MODE: "batch",
                CONF_TRANSCRIPTION_LANGUAGE: "pipeline",
                CONF_CUSTOM_VOCABULARY: "Klara Moreau",
                CONF_ASSIST_VOCABULARY: True,
            }
        ),
        subentry_type=SUBENTRY_TYPE_STT,
        title="Recovering mic",
        unique_id=None,
    )
    entity = MistralSTTEntity(mock_config_entry, subentry)
    mock_init_component.audio.transcriptions.complete_async.return_value = (
        SimpleNamespace(text="Done")
    )

    # Pause while model metadata is absent.
    mock_config_entry.runtime_data.async_set_updated_data([])
    await entity.async_process_audio_stream(_metadata("en-US"), _audio_stream(b"ab"))
    assert (
        "context_bias"
        not in mock_init_component.audio.transcriptions.complete_async.await_args.kwargs
    )

    # Unexpose the entity during the pause, then restore model support.
    async_expose_entity(hass, CONVERSATION_DOMAIN, lamp.entity_id, False)
    mock_config_entry.runtime_data.async_set_updated_data([supported])
    await entity.async_process_audio_stream(_metadata("en-US"), _audio_stream(b"ab"))
    assert mock_init_component.audio.transcriptions.complete_async.await_args.kwargs[
        "context_bias"
    ] == ["Klara Moreau"]


@pytest.mark.parametrize(
    ("status_code", "expected_available"),
    [(400, True), (429, True), (503, False), (408, False)],
)
async def test_stt_batch_error_redacts_echoed_vocabulary_and_preserves_classification(
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
    caplog: pytest.LogCaptureFixture,
    status_code: int,
    expected_available: bool,
) -> None:
    """Provider errors echoing vocabulary stay out of logs and never retry."""
    secret_phrase = "Private-Vocal-Token-999"
    mock_config_entry.runtime_data.async_set_updated_data(
        [
            MistralModel(
                id="voxtral-mini-transcribe-3-1",
                audio_transcription=True,
                audio_transcription_modes=("offline",),
                audio_transcription_context_bias=True,
            )
        ]
    )
    subentry = ConfigSubentry(
        data=MappingProxyType(
            {
                CONF_MODEL: "voxtral-mini-transcribe-3-1",
                CONF_TRANSCRIPTION_MODE: "batch",
                CONF_TRANSCRIPTION_LANGUAGE: "pipeline",
                CONF_CUSTOM_VOCABULARY: secret_phrase,
                CONF_ASSIST_VOCABULARY: False,
            }
        ),
        subentry_type=SUBENTRY_TYPE_STT,
        title="Biased mic",
        unique_id=None,
    )
    entity = MistralSTTEntity(mock_config_entry, subentry)
    mock_init_component.audio.transcriptions.complete_async.side_effect = mistral_error(
        status_code, f"Rejected context_bias term '{secret_phrase}'"
    )

    with caplog.at_level(
        logging.DEBUG, logger="custom_components.mistral_conversation"
    ):
        result = await entity.async_process_audio_stream(
            _metadata("en-US"), _audio_stream(b"ab")
        )

    assert result == stt.SpeechResult(None, stt.SpeechResultState.ERROR)
    assert mock_init_component.audio.transcriptions.complete_async.await_count == 1
    mock_init_component.audio.realtime.connect.assert_not_called()
    assert mock_config_entry.runtime_data.last_update_success is expected_available
    assert secret_phrase not in caplog.text
    assert "vocabulary hints" in caplog.text


async def test_stt_batch_checks_removal_and_fresh_capabilities_after_recording(
    hass: HomeAssistant,
    entity_registry: er.EntityRegistry,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
) -> None:
    """Mid-recording removal or capability withdrawal never sends stale vocabulary."""
    lamp = entity_registry.async_get_or_create(
        "light",
        "demo",
        "mid",
        suggested_object_id="mid_lamp",
        original_name="Mid Lamp",
    )
    async_expose_entity(hass, CONVERSATION_DOMAIN, lamp.entity_id, True)
    hass.states.async_set(lamp.entity_id, "on")

    supported = MistralModel(
        id="voxtral-mini-transcribe-3-1",
        audio_transcription=True,
        audio_transcription_modes=("offline",),
        audio_transcription_context_bias=True,
    )
    withdrawn = MistralModel(
        id="voxtral-mini-transcribe-3-1",
        audio_transcription=True,
        audio_transcription_modes=("offline",),
        audio_transcription_context_bias=False,
    )
    subentry = ConfigSubentry(
        data=MappingProxyType(
            {
                CONF_MODEL: "voxtral-mini-transcribe-3-1",
                CONF_TRANSCRIPTION_MODE: "batch",
                CONF_TRANSCRIPTION_LANGUAGE: "pipeline",
                CONF_CUSTOM_VOCABULARY: "Klara Moreau",
                CONF_ASSIST_VOCABULARY: True,
            }
        ),
        subentry_type=SUBENTRY_TYPE_STT,
        title="Batch lifecycle mic",
        unique_id=None,
    )

    # Case 1: capability withdrawn mid-recording -> batch runs without hints or lookup.
    mock_config_entry.runtime_data.async_set_updated_data([supported])
    entity = MistralSTTEntity(mock_config_entry, subentry)
    mock_init_component.audio.transcriptions.complete_async.return_value = (
        SimpleNamespace(text="Done")
    )

    async def recording_with_withdrawal():
        yield b"ab"
        mock_config_entry.runtime_data.async_set_updated_data([withdrawn])
        yield b"cd"

    with patch(
        "custom_components.mistral_conversation.vocabulary.async_should_expose",
        wraps=async_should_expose,
    ) as should_expose:
        result = await entity.async_process_audio_stream(
            _metadata("en-US"), recording_with_withdrawal()
        )
    assert result.result is stt.SpeechResultState.SUCCESS
    assert should_expose.call_count == 0
    assert (
        "context_bias"
        not in mock_init_component.audio.transcriptions.complete_async.await_args.kwargs
    )

    # Case 2: entity removed mid-recording -> aborts with zero lookup or upload.
    mock_config_entry.runtime_data.async_set_updated_data([supported])
    mock_init_component.audio.transcriptions.complete_async.reset_mock()

    async def recording_with_removal():
        yield b"ab"
        await entity.async_will_remove_from_hass()
        yield b"cd"

    with patch(
        "custom_components.mistral_conversation.vocabulary.async_should_expose",
        wraps=async_should_expose,
    ) as should_expose:
        removed = await entity.async_process_audio_stream(
            _metadata("en-US"), recording_with_removal()
        )
    assert removed.result is stt.SpeechResultState.ERROR
    assert should_expose.call_count == 0
    mock_init_component.audio.transcriptions.complete_async.assert_not_awaited()


@pytest.mark.parametrize("chunks", [(), (b"", b"")])
async def test_stt_realtime_empty_audio_skips_vocabulary_and_socket(
    hass: HomeAssistant,
    entity_registry: er.EntityRegistry,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
    chunks: tuple[bytes, ...],
) -> None:
    """Empty or blank-chunk Realtime streams never query Assist or send hints."""
    lamp = entity_registry.async_get_or_create(
        "light",
        "demo",
        "empty_rt",
        suggested_object_id="empty_rt_lamp",
        original_name="Empty RT Lamp",
    )
    async_expose_entity(hass, CONVERSATION_DOMAIN, lamp.entity_id, True)
    hass.states.async_set(lamp.entity_id, "on")

    mock_config_entry.runtime_data.async_set_updated_data(
        [
            MistralModel(
                id=REALTIME_STT_MODEL,
                audio_transcription_realtime=True,
                audio_transcription_modes=("realtime",),
                audio_transcription_context_bias=True,
            )
        ]
    )
    subentry = ConfigSubentry(
        data=MappingProxyType(
            {
                CONF_MODEL: REALTIME_STT_MODEL,
                CONF_TRANSCRIPTION_MODE: "realtime",
                CONF_TRANSCRIPTION_LANGUAGE: "pipeline",
                CONF_CUSTOM_VOCABULARY: "Klara Moreau",
                CONF_ASSIST_VOCABULARY: True,
            }
        ),
        subentry_type=SUBENTRY_TYPE_STT,
        title="Empty RT mic",
        unique_id=None,
    )
    entity = MistralSTTEntity(mock_config_entry, subentry)
    with patch(
        "custom_components.mistral_conversation.vocabulary.async_should_expose",
        wraps=async_should_expose,
    ) as should_expose:
        result = await entity.async_process_audio_stream(
            _metadata("en-US"), _audio_stream(*chunks)
        )
    assert result.result is stt.SpeechResultState.ERROR
    assert should_expose.call_count == 0
    mock_init_component.audio.realtime.connect.assert_not_called()


async def test_stt_batch_real_sdk_multipart_serializes_or_omits_context_bias(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
) -> None:
    """Inspect real SDK multipart request bodies for Batch context_bias."""
    import httpx2  # noqa: PLC0415

    from custom_components.mistral_conversation.api import (  # noqa: PLC0415
        async_close_client,
        async_create_client,
    )

    bodies: list[bytes] = []

    async def respond(request: httpx2.Request) -> httpx2.Response:
        bodies.append(await request.aread())
        return httpx2.Response(
            200,
            json={
                "text": "Klara Moreau",
                "model": "voxtral-mini-transcribe-3-1",
                "language": "fr",
                "usage": {},
            },
        )

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as http:
        with patch(
            "custom_components.mistral_conversation.api.get_async_client",
            return_value=http,
        ):
            resources = await async_create_client(hass, "test-api-key", "global")
        try:
            mock_config_entry.runtime_data._resources = resources
            mock_config_entry.runtime_data.async_set_updated_data(
                [
                    MistralModel(
                        id="voxtral-mini-transcribe-3-1",
                        audio_transcription=True,
                        audio_transcription_modes=("offline",),
                        audio_transcription_context_bias=True,
                    )
                ]
            )
            enabled = ConfigSubentry(
                data=MappingProxyType(
                    {
                        CONF_MODEL: "voxtral-mini-transcribe-3-1",
                        CONF_TRANSCRIPTION_MODE: "batch",
                        CONF_TRANSCRIPTION_LANGUAGE: "fr",
                        CONF_CUSTOM_VOCABULARY: "Klara Moreau\nCafé-Théâtre",
                        CONF_ASSIST_VOCABULARY: False,
                    }
                ),
                subentry_type=SUBENTRY_TYPE_STT,
                title="Real SDK batch",
                unique_id=None,
            )
            entity = MistralSTTEntity(mock_config_entry, enabled)
            result = await entity.async_process_audio_stream(
                _metadata("fr-FR"), _audio_stream(b"\x01\x02")
            )
            assert result == stt.SpeechResult(
                "Klara Moreau", stt.SpeechResultState.SUCCESS
            )

            disabled = ConfigSubentry(
                data=MappingProxyType(
                    {
                        CONF_MODEL: "voxtral-mini-transcribe-3-1",
                        CONF_TRANSCRIPTION_MODE: "batch",
                        CONF_TRANSCRIPTION_LANGUAGE: "fr",
                        CONF_CUSTOM_VOCABULARY: "",
                        CONF_ASSIST_VOCABULARY: False,
                    }
                ),
                subentry_type=SUBENTRY_TYPE_STT,
                title="Real SDK batch plain",
                unique_id=None,
            )
            plain_entity = MistralSTTEntity(mock_config_entry, disabled)
            plain_result = await plain_entity.async_process_audio_stream(
                _metadata("fr-FR"), _audio_stream(b"\x01\x02")
            )
            assert plain_result.result is stt.SpeechResultState.SUCCESS
        finally:
            await async_close_client(hass, resources)

    assert b'name="context_bias"' in bodies[0]
    assert b"Klara Moreau" in bodies[0]
    assert "Café-Théâtre".encode() in bodies[0]
    assert b'name="context_bias"' not in bodies[1]


async def test_stt_batch_aborts_when_automatic_transport_changes_mid_recording(
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
) -> None:
    """Automatic Batch aborts cleanly if discovery moves the model to Realtime-only."""
    batch_model = MistralModel(
        id="ft:dynamic-stt",
        audio_transcription=True,
        audio_transcription_modes=("offline",),
        audio_transcription_context_bias=True,
    )
    realtime_only = MistralModel(
        id="ft:dynamic-stt",
        audio_transcription=False,
        audio_transcription_realtime=True,
        audio_transcription_modes=("realtime",),
        audio_transcription_context_bias=True,
    )
    mock_config_entry.runtime_data.async_set_updated_data([batch_model])
    subentry = ConfigSubentry(
        data=MappingProxyType(
            {
                CONF_MODEL: "ft:dynamic-stt",
                CONF_TRANSCRIPTION_MODE: "auto",
                CONF_TRANSCRIPTION_LANGUAGE: "pipeline",
                CONF_CUSTOM_VOCABULARY: "Klara Moreau",
                CONF_ASSIST_VOCABULARY: False,
            }
        ),
        subentry_type=SUBENTRY_TYPE_STT,
        title="Auto mic",
        unique_id=None,
    )
    entity = MistralSTTEntity(mock_config_entry, subentry)

    async def recording():
        yield b"ab"
        mock_config_entry.runtime_data.async_set_updated_data([realtime_only])
        yield b"cd"

    result = await entity.async_process_audio_stream(_metadata("en-US"), recording())
    assert result == stt.SpeechResult(None, stt.SpeechResultState.ERROR)
    mock_init_component.audio.transcriptions.complete_async.assert_not_awaited()


async def test_stt_realtime_priming_respects_removal_and_timeout(
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stalled priming obeys entity removal and the overall request deadline."""
    mock_config_entry.runtime_data.async_set_updated_data(
        [
            MistralModel(
                id=REALTIME_STT_MODEL,
                audio_transcription_realtime=True,
                audio_transcription_modes=("realtime",),
                audio_transcription_context_bias=True,
            )
        ]
    )
    subentry = ConfigSubentry(
        data=MappingProxyType(
            {
                CONF_MODEL: REALTIME_STT_MODEL,
                CONF_TRANSCRIPTION_MODE: "realtime",
                CONF_TRANSCRIPTION_LANGUAGE: "pipeline",
                CONF_CUSTOM_VOCABULARY: "Klara Moreau",
                CONF_ASSIST_VOCABULARY: False,
            }
        ),
        subentry_type=SUBENTRY_TYPE_STT,
        title="Priming mic",
        unique_id=None,
    )

    # 1) Entity removal cancels a stalled priming stream and closes the iterator.
    entity = MistralSTTEntity(mock_config_entry, subentry)
    started = asyncio.Event()
    closed = asyncio.Event()

    async def stalled_stream():
        started.set()
        try:
            await asyncio.Event().wait()
            yield b""
        finally:
            closed.set()

    req = asyncio.create_task(
        entity.async_process_audio_stream(_metadata("en-US"), stalled_stream())
    )
    await started.wait()
    await entity.async_will_remove_from_hass()
    with pytest.raises(asyncio.CancelledError):
        await req
    assert closed.is_set()
    mock_init_component.audio.realtime.connect.assert_not_called()

    # 2) Overall timeout bounds a stalled priming stream and closes the iterator.
    entity = MistralSTTEntity(mock_config_entry, subentry)
    timed_out_closed = asyncio.Event()

    async def slow_prime():
        try:
            await asyncio.Event().wait()
            yield b""
        finally:
            timed_out_closed.set()

    monkeypatch.setattr(
        "custom_components.mistral_conversation.stt.REQUEST_TIMEOUT_MS", 30
    )
    timed_out = await entity.async_process_audio_stream(
        _metadata("en-US"), slow_prime()
    )
    assert timed_out == stt.SpeechResult(None, stt.SpeechResultState.ERROR)
    assert timed_out_closed.is_set()
    mock_init_component.audio.realtime.connect.assert_not_called()


async def test_stt_realtime_priming_handles_read_and_handshake_errors(
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
) -> None:
    """Priming read errors and handshake failures always close the source iterator."""
    mock_config_entry.runtime_data.async_set_updated_data(
        [
            MistralModel(
                id=REALTIME_STT_MODEL,
                audio_transcription_realtime=True,
                audio_transcription_modes=("realtime",),
                audio_transcription_context_bias=True,
            )
        ]
    )
    subentry = ConfigSubentry(
        data=MappingProxyType(
            {
                CONF_MODEL: REALTIME_STT_MODEL,
                CONF_TRANSCRIPTION_MODE: "realtime",
                CONF_TRANSCRIPTION_LANGUAGE: "pipeline",
                CONF_CUSTOM_VOCABULARY: "Klara Moreau",
                CONF_ASSIST_VOCABULARY: False,
            }
        ),
        subentry_type=SUBENTRY_TYPE_STT,
        title="Priming error mic",
        unique_id=None,
    )

    # 1) Initial OSError during priming returns ERROR and closes the iterator.
    entity = MistralSTTEntity(mock_config_entry, subentry)
    errored_closed = asyncio.Event()

    async def failing_stream():
        try:
            yield b""
            raise OSError("microphone disconnected")
        finally:
            errored_closed.set()

    errored = await entity.async_process_audio_stream(
        _metadata("en-US"), failing_stream()
    )
    assert errored == stt.SpeechResult(None, stt.SpeechResultState.ERROR)
    assert errored_closed.is_set()
    mock_init_component.audio.realtime.connect.assert_not_called()

    # 2) Handshake failure after priming still closes the retained source iterator.
    entity = MistralSTTEntity(mock_config_entry, subentry)
    retained_closed = asyncio.Event()

    async def primed_then_open():
        try:
            yield b"ab"
            await asyncio.Event().wait()
        finally:
            retained_closed.set()

    mock_init_component.audio.realtime.connect = AsyncMock(
        side_effect=OSError("handshake refused")
    )
    handshake_failed = await entity.async_process_audio_stream(
        _metadata("en-US"), primed_then_open()
    )
    assert handshake_failed == stt.SpeechResult(None, stt.SpeechResultState.ERROR)
    assert retained_closed.is_set()


async def test_stt_realtime_rechecks_exposure_and_capability_during_handshake(
    hass: HomeAssistant,
    entity_registry: er.EntityRegistry,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
) -> None:
    """Revoked exposure, withdrawn bias or transport change during handshake apply."""
    lamp = entity_registry.async_get_or_create(
        "light",
        "demo",
        "handshake_lamp",
        suggested_object_id="handshake_lamp",
        original_name="Atelier Lantern",
    )
    hass.states.async_set(lamp.entity_id, "on")
    supported = MistralModel(
        id=REALTIME_STT_MODEL,
        audio_transcription_realtime=True,
        audio_transcription_modes=("realtime",),
        audio_transcription_context_bias=True,
    )
    withdrawn_bias = MistralModel(
        id=REALTIME_STT_MODEL,
        audio_transcription_realtime=True,
        audio_transcription_modes=("realtime",),
        audio_transcription_context_bias=False,
    )
    batch_only = MistralModel(
        id=REALTIME_STT_MODEL,
        audio_transcription=True,
        audio_transcription_realtime=False,
        audio_transcription_modes=("offline",),
        audio_transcription_context_bias=True,
    )
    subentry = ConfigSubentry(
        data=MappingProxyType(
            {
                CONF_MODEL: REALTIME_STT_MODEL,
                CONF_TRANSCRIPTION_MODE: "auto",
                CONF_TRANSCRIPTION_LANGUAGE: "pipeline",
                CONF_CUSTOM_VOCABULARY: "Klara Moreau",
                CONF_ASSIST_VOCABULARY: True,
            }
        ),
        subentry_type=SUBENTRY_TYPE_STT,
        title="Handshake mic",
        unique_id=None,
    )

    # Case 1: Assist exposure revoked during handshake -> omitted from session.update.
    async_expose_entity(hass, CONVERSATION_DOMAIN, lamp.entity_id, True)
    mock_config_entry.runtime_data.async_set_updated_data([supported])
    entity = MistralSTTEntity(mock_config_entry, subentry)
    socket = Socket()

    async def connect_revoke(**kwargs):
        async_expose_entity(hass, CONVERSATION_DOMAIN, lamp.entity_id, False)
        return connection(socket)

    mock_init_component.audio.realtime.connect = AsyncMock(side_effect=connect_revoke)
    result = await entity.async_process_audio_stream(
        _metadata("en-US"), _audio_stream(b"ab")
    )
    assert result.result is stt.SpeechResultState.SUCCESS
    updates = [m for m in socket.sent if m["type"] == "session.update"]
    assert updates[0]["session"]["context_bias"] == ["Klara Moreau"]

    # Case 2: context_bias withdrawn during handshake -> continues without hints.
    async_expose_entity(hass, CONVERSATION_DOMAIN, lamp.entity_id, True)
    mock_config_entry.runtime_data.async_set_updated_data([supported])
    socket = Socket()

    async def connect_withdraw(**kwargs):
        mock_config_entry.runtime_data.async_set_updated_data([withdrawn_bias])
        return connection(socket)

    mock_init_component.audio.realtime.connect = AsyncMock(side_effect=connect_withdraw)
    result = await entity.async_process_audio_stream(
        _metadata("en-US"), _audio_stream(b"ab")
    )
    assert result.result is stt.SpeechResultState.SUCCESS
    updates = [m for m in socket.sent if m["type"] == "session.update"]
    assert "context_bias" not in updates[0]["session"]

    # Case 3: transport switched to batch-only during handshake -> abort early.
    mock_config_entry.runtime_data.async_set_updated_data([supported])
    socket = Socket()
    retained_closed = asyncio.Event()

    async def audio_open():
        try:
            yield b"ab"
            await asyncio.Event().wait()
        finally:
            retained_closed.set()

    async def connect_switch_transport(**kwargs):
        mock_config_entry.runtime_data.async_set_updated_data([batch_only])
        return connection(socket)

    mock_init_component.audio.realtime.connect = AsyncMock(
        side_effect=connect_switch_transport
    )
    aborted = await entity.async_process_audio_stream(_metadata("en-US"), audio_open())
    assert aborted == stt.SpeechResult(None, stt.SpeechResultState.ERROR)
    assert not socket.sent
    assert socket.closed
    assert retained_closed.is_set()

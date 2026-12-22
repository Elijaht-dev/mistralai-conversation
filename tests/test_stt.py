"""Tests for the Mistral speech-to-text platform."""

from __future__ import annotations

import asyncio
import io
import logging
import wave
from collections.abc import AsyncIterable
from types import MappingProxyType, SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from homeassistant.components import stt
from homeassistant.config_entries import ConfigSubentry
from homeassistant.const import CONF_MODEL
from homeassistant.core import HomeAssistant
from mistralai.client.types import UNSET

from custom_components.mistral_conversation.const import (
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

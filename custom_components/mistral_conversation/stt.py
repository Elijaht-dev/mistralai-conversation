"""Speech-to-text platform for Mistral AI."""

from __future__ import annotations

import asyncio
import io
import wave
from collections.abc import AsyncIterable
from typing import override

import httpx2
from homeassistant.components import stt
from homeassistant.config_entries import ConfigSubentry
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback
from mistralai.client.errors import MistralError, NoResponseError
from mistralai.client.types import UNSET

from .api import async_transcribe_realtime
from .const import (
    CONF_TRANSCRIPTION_LANGUAGE,
    CONF_TRANSCRIPTION_MODE,
    LOGGER,
    MAX_STT_AUDIO_BYTES,
    REQUEST_TIMEOUT_MS,
    SUBENTRY_TYPE_STT,
)
from .coordinator import MistralConfigEntry
from .entity import MistralBaseEntity
from .errors import RealtimeError
from .model_catalog import resolve_transcription_transport
from .transcription import SUPPORTED_STT_LANGUAGES, resolve_transcription_language

PARALLEL_UPDATES = 0


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: MistralConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up Mistral speech-to-text entities."""
    for subentry in config_entry.subentries.values():
        if subentry.subentry_type != SUBENTRY_TYPE_STT:
            continue
        async_add_entities(
            [MistralSTTEntity(config_entry, subentry)],
            config_subentry_id=subentry.subentry_id,
        )


class MistralSTTEntity(stt.SpeechToTextEntity, MistralBaseEntity):
    """Transcribe Home Assistant voice audio with Mistral."""

    _attr_translation_key = "stt"

    def __init__(self, entry: MistralConfigEntry, subentry: ConfigSubentry) -> None:
        """Track active WebSockets for deterministic entity removal."""
        super().__init__(entry, subentry)
        self._realtime_tasks: dict[asyncio.Task[str], asyncio.Future[str]] = {}
        self._removing = False

    @override
    async def async_will_remove_from_hass(self) -> None:
        """Stop active requests, including connections still being established."""
        self._removing = True
        tasks = tuple(self._realtime_tasks)
        for task in tasks:
            if not self._realtime_tasks[task].done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await super().async_will_remove_from_hass()

    def _realtime_finished(self, task: asyncio.Task[str]) -> None:
        """Retrieve late failures without invalidating a delivered transcript."""
        final = self._realtime_tasks.pop(task)
        if not task.cancelled() and task.exception() is not None and final.done():
            LOGGER.debug("Mistral STT connection cleanup failed after transcription")

    async def _async_process_realtime(
        self, stream: AsyncIterable[bytes], language: str | None
    ) -> stt.SpeechResult:
        """Convert the typed provider boundary into an Assist result."""
        if self._removing:
            return stt.SpeechResult(None, stt.SpeechResultState.ERROR)
        final = asyncio.get_running_loop().create_future()
        task = asyncio.create_task(
            async_transcribe_realtime(
                self.coordinator.client,
                self.model,
                stream,
                language=language,
                on_final=final.set_result,
            )
        )
        self._realtime_tasks[task] = final
        task.add_done_callback(self._realtime_finished)
        try:
            # Keep ownership of the task through socket shutdown, even when
            # Assist can already start processing the final transcript.
            await asyncio.wait((task, final), return_when=asyncio.FIRST_COMPLETED)
            text = final.result() if final.done() else task.result()
        except asyncio.CancelledError:
            if not final.done() and not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            raise
        except RealtimeError as err:
            translation_key, message = await self._async_process_api_error(err)
            LOGGER.warning("Mistral STT failed (%s): %s", translation_key, message)
            return stt.SpeechResult(None, stt.SpeechResultState.ERROR)
        self.coordinator.async_set_updated_data(self.coordinator.data or [])
        return stt.SpeechResult(text, stt.SpeechResultState.SUCCESS)

    @property
    @override
    def supported_languages(self) -> list[str]:
        """Return languages supported by Voxtral transcription."""
        return list(SUPPORTED_STT_LANGUAGES)

    @property
    @override
    def supported_formats(self) -> list[stt.AudioFormats]:
        """Return supported audio containers."""
        return [stt.AudioFormats.WAV]

    @property
    @override
    def supported_codecs(self) -> list[stt.AudioCodecs]:
        """Return supported audio codecs."""
        return [stt.AudioCodecs.PCM]

    @property
    @override
    def supported_bit_rates(self) -> list[stt.AudioBitRates]:
        """Return supported PCM bit depths."""
        return [stt.AudioBitRates.BITRATE_16]

    @property
    @override
    def supported_sample_rates(self) -> list[stt.AudioSampleRates]:
        """Return supported sample rates."""
        return [stt.AudioSampleRates.SAMPLERATE_16000]

    @property
    @override
    def supported_channels(self) -> list[stt.AudioChannels]:
        """Return supported channel counts."""
        return [stt.AudioChannels.CHANNEL_MONO]

    @override
    async def async_process_audio_stream(
        self,
        metadata: stt.SpeechMetadata,
        stream: AsyncIterable[bytes],
    ) -> stt.SpeechResult:
        """Choose the documented transport for the selected Voxtral model."""
        model, known = self.coordinator.get_model_info(self.model)
        try:
            transport = resolve_transcription_transport(
                model, known, self.subentry.data.get(CONF_TRANSCRIPTION_MODE, "auto")
            )
        except ValueError:
            LOGGER.warning(
                "Mistral STT model does not support the selected transcription mode"
            )
            return stt.SpeechResult(None, stt.SpeechResultState.ERROR)
        try:
            language = resolve_transcription_language(
                self.subentry.data.get(CONF_TRANSCRIPTION_LANGUAGE, "legacy"),
                metadata.language,
                transport,
            )
        except ValueError:
            LOGGER.warning("Mistral STT transcription language is invalid")
            return stt.SpeechResult(None, stt.SpeechResultState.ERROR)
        if transport == "realtime":
            return await self._async_process_realtime(stream, language)
        return await self._async_process_batch(metadata, stream, language)

    async def _async_process_batch(
        self,
        metadata: stt.SpeechMetadata,
        stream: AsyncIterable[bytes],
        language: str | None,
    ) -> stt.SpeechResult:
        """Wrap bounded raw Assist audio in the WAV container used by the file API."""
        audio_bytes = bytearray()
        async for chunk in stream:
            if len(audio_bytes) + len(chunk) > MAX_STT_AUDIO_BYTES:
                LOGGER.warning("Mistral STT audio exceeded the local size limit")
                return stt.SpeechResult(None, stt.SpeechResultState.ERROR)
            audio_bytes.extend(chunk)

        if not audio_bytes:
            return stt.SpeechResult(None, stt.SpeechResultState.ERROR)

        wav_buffer = io.BytesIO()
        with wave.open(wav_buffer, "wb") as wav_file:
            wav_file.setnchannels(metadata.channel.value)
            wav_file.setsampwidth(metadata.bit_rate.value // 8)
            wav_file.setframerate(metadata.sample_rate.value)
            wav_file.writeframes(audio_bytes)

        try:
            response = (
                await self.coordinator.client.audio.transcriptions.complete_async(
                    model=self.model,
                    file={
                        "file_name": "home-assistant-voice.wav",
                        "content": wav_buffer.getvalue(),
                        "content_type": "audio/wav",
                    },
                    language=language if language is not None else UNSET,
                    timeout_ms=REQUEST_TIMEOUT_MS,
                )
            )
        except (
            MistralError,
            NoResponseError,
            httpx2.HTTPError,
            TimeoutError,
        ) as err:
            translation_key, message = await self._async_process_api_error(err)
            LOGGER.warning("Mistral STT failed (%s): %s", translation_key, message)
            return stt.SpeechResult(None, stt.SpeechResultState.ERROR)

        if not response.text or not response.text.strip():
            return stt.SpeechResult(None, stt.SpeechResultState.ERROR)

        self.coordinator.async_set_updated_data(self.coordinator.data or [])
        return stt.SpeechResult(response.text, stt.SpeechResultState.SUCCESS)

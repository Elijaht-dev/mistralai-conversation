"""Speech-to-text platform for Mistral AI."""

from __future__ import annotations

import asyncio
import io
import wave
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator
from contextlib import suppress
from typing import override

import httpx2
from homeassistant.components import stt
from homeassistant.config_entries import ConfigSubentry
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback
from mistralai.client.errors import MistralError, NoResponseError
from mistralai.client.models import FileTypedDict
from mistralai.client.types import UNSET

from .api import (
    RealtimeTranscriptionOptions,
    async_transcribe_realtime,
    ensure_usage_sanitization_hook,
)
from .const import (
    CONF_TRANSCRIPTION_LANGUAGE,
    CONF_TRANSCRIPTION_MODE,
    LOGGER,
    MAX_STT_AUDIO_BYTES,
    REQUEST_TIMEOUT_MS,
    SUBENTRY_TYPE_STT,
    ApiErrorKind,
    MistralModel,
)
from .coordinator import MistralConfigEntry
from .entity import MistralBaseEntity
from .errors import RealtimeError
from .languages import LanguageScope, ResolvedLanguages, resolve_model_languages
from .model_catalog import (
    TranscriptionTransport,
    resolve_transcription_transport,
    resolve_vocabulary_support,
)
from .transcription import (
    is_stt_language_compatible,
    resolve_transcription_language,
)
from .usage import (
    RequestUsageAccumulator,
    UsageSnapshot,
    extract_transcription_usage,
)
from .vocabulary import collect_stt_vocabulary, has_vocabulary_enabled

PARALLEL_UPDATES = 0


class _STTAbortError(Exception):
    """Stop a transcription locally without recording a provider failure."""


async def _close_async_iterator(iterator: AsyncIterator[bytes]) -> None:
    """Close an async audio iterator cleanly when aborted before upload."""
    aclose = getattr(iterator, "aclose", None)
    if callable(aclose):
        with suppress(Exception):
            await aclose()


async def _async_prime_audio(
    stream: AsyncIterable[bytes],
) -> tuple[bytes, AsyncIterator[bytes]]:
    """Consume until the first nonempty PCM chunk so empty audio skips hints."""
    iterator = aiter(stream)
    try:
        async for chunk in iterator:
            if chunk:
                return chunk, iterator
    except BaseException:
        await _close_async_iterator(iterator)
        raise
    await _close_async_iterator(iterator)
    return b"", iterator


async def _prepend_audio(
    first_chunk: bytes, remaining: AsyncIterator[bytes]
) -> AsyncGenerator[bytes]:
    """Replay the primed chunk once before forwarding the rest of the stream."""
    try:
        yield first_chunk
        async for chunk in remaining:
            yield chunk
    finally:
        await _close_async_iterator(remaining)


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
        self._unloading = True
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

    def _resolve_stt_languages(
        self,
        model: MistralModel,
        known: bool,
        transport: TranscriptionTransport,
    ) -> ResolvedLanguages:
        """Resolve effective Assist and provider language support for this entity."""
        return resolve_model_languages(
            model,
            known,
            LanguageScope(
                self.model,
                self.coordinator.region,
                "stt_realtime" if transport == "realtime" else "stt_batch",
            ),
            subentry_data=self.subentry.data,
        )

    def _resolve_fresh_request(
        self,
        transport: TranscriptionTransport,
        pipeline_language: str,
        *,
        collect_vocabulary: bool = True,
    ) -> tuple[str | None, tuple[str, ...]] | None:
        """Re-check entity state, transport, language and vocabulary before sending."""
        if self._removing or self._unloading:
            return None
        model, known = self.coordinator.get_model_info(self.model)
        try:
            current_transport = resolve_transcription_transport(
                model, known, self.subentry.data.get(CONF_TRANSCRIPTION_MODE, "auto")
            )
        except ValueError:
            LOGGER.warning(
                "Mistral STT model does not support the selected transcription mode"
            )
            return None
        if current_transport != transport:
            LOGGER.warning(
                "Mistral STT model no longer supports the active transcription mode"
            )
            return None
        resolved_languages = self._resolve_stt_languages(model, known, transport)
        try:
            language = resolve_transcription_language(
                self.subentry.data.get(CONF_TRANSCRIPTION_LANGUAGE, "legacy"),
                pipeline_language,
                transport,
                resolved_languages,
            )
        except ValueError:
            LOGGER.warning("Mistral STT transcription language is invalid")
            return None
        if (
            not collect_vocabulary
            or not has_vocabulary_enabled(self.subentry.data)
            or resolve_vocabulary_support(
                model, known, transport, self.coordinator.region
            )
            != "supported"
        ):
            return language, ()
        return language, collect_stt_vocabulary(
            self.coordinator.hass, self.subentry.data
        )

    async def _async_run_realtime(
        self,
        stream: AsyncIterable[bytes],
        pipeline_language: str,
        *,
        should_prime: bool,
        final: asyncio.Future[str],
    ) -> str:
        """Prime optional vocabulary audio and run the timed Realtime request."""
        audio_stream = stream
        remaining: AsyncIterator[bytes] | None = None
        fresh_session: tuple[str | None, tuple[str, ...]] | None = None
        accumulator = RequestUsageAccumulator()
        called_provider = False

        def _ensure_fresh_session() -> tuple[str | None, tuple[str, ...]]:
            nonlocal fresh_session
            if fresh_session is None:
                resolved = self._resolve_fresh_request(
                    "realtime",
                    pipeline_language,
                    collect_vocabulary=should_prime,
                )
                if resolved is None:
                    raise _STTAbortError
                fresh_session = resolved
            return fresh_session

        def _resolve_realtime_language() -> str | None:
            return _ensure_fresh_session()[0]

        def _resolve_realtime_bias() -> tuple[str, ...] | None:
            return _ensure_fresh_session()[1] or None

        def _record_realtime_usage(snapshot: UsageSnapshot) -> None:
            accumulator.record_call(snapshot)
            self._commit_request_usage(accumulator)

        try:
            async with asyncio.timeout(REQUEST_TIMEOUT_MS / 1000):
                if should_prime:
                    first_chunk, remaining = await _async_prime_audio(stream)
                    if not first_chunk:
                        raise _STTAbortError
                    if len(first_chunk) > MAX_STT_AUDIO_BYTES:
                        LOGGER.warning(
                            "Mistral STT audio exceeded the local size limit"
                        )
                        raise _STTAbortError
                    if (
                        self._resolve_fresh_request(
                            "realtime",
                            pipeline_language,
                            collect_vocabulary=False,
                        )
                        is None
                    ):
                        raise _STTAbortError
                    audio_stream = _prepend_audio(first_chunk, remaining)
                called_provider = True
                return await async_transcribe_realtime(
                    self.coordinator.client,
                    self.model,
                    audio_stream,
                    options=RealtimeTranscriptionOptions(
                        resolve_language=_resolve_realtime_language,
                        resolve_context_bias=(
                            _resolve_realtime_bias if should_prime else None
                        ),
                        on_usage=_record_realtime_usage,
                    ),
                    on_final=final.set_result,
                )
        except TimeoutError:
            raise RealtimeError(
                "Realtime transcription timed out", ApiErrorKind.TIMEOUT
            ) from None
        except OSError:
            raise RealtimeError(
                "Realtime audio stream failed", ApiErrorKind.CONNECTION
            ) from None
        except ValueError, RuntimeError:
            raise RealtimeError("Realtime audio stream failed") from None
        finally:
            if called_provider and not accumulator.committed:
                if not accumulator.has_activity:
                    accumulator.record_call(None)
                self._commit_request_usage(accumulator)
            if remaining is not None:
                await _close_async_iterator(remaining)

    async def _async_process_realtime(
        self,
        stream: AsyncIterable[bytes],
        pipeline_language: str,
        model: MistralModel,
        known: bool,
    ) -> stt.SpeechResult:
        """Convert the typed provider boundary into an Assist result."""
        if self._removing:
            return stt.SpeechResult(None, stt.SpeechResultState.ERROR)
        should_prime = (
            has_vocabulary_enabled(self.subentry.data)
            and resolve_vocabulary_support(
                model, known, "realtime", self.coordinator.region
            )
            == "supported"
        )
        final = asyncio.get_running_loop().create_future()
        task = asyncio.create_task(
            self._async_run_realtime(
                stream, pipeline_language, should_prime=should_prime, final=final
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
        except _STTAbortError:
            return stt.SpeechResult(None, stt.SpeechResultState.ERROR)
        except RealtimeError as err:
            if self._removing:
                return stt.SpeechResult(None, stt.SpeechResultState.ERROR)
            translation_key, message = await self._async_process_api_error(err)
            LOGGER.warning("Mistral STT failed (%s): %s", translation_key, message)
            return stt.SpeechResult(None, stt.SpeechResultState.ERROR)
        self.coordinator.mark_connected()
        return stt.SpeechResult(text, stt.SpeechResultState.SUCCESS)

    @property
    @override
    def supported_languages(self) -> list[str]:
        """Return languages supported by the selected Voxtral transcription model."""
        model, known = self.coordinator.get_model_info(self.model)
        try:
            transport = resolve_transcription_transport(
                model, known, self.subentry.data.get(CONF_TRANSCRIPTION_MODE, "auto")
            )
        except ValueError:
            return []
        resolved = self._resolve_stt_languages(model, known, transport)
        if not is_stt_language_compatible(
            self.subentry.data.get(CONF_TRANSCRIPTION_LANGUAGE, "legacy"),
            transport,
            resolved,
        ):
            return []
        return list(resolved.supported_tags)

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
        if self._removing or self._unloading:
            return stt.SpeechResult(None, stt.SpeechResultState.ERROR)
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
        resolved_languages = self._resolve_stt_languages(model, known, transport)
        try:
            resolve_transcription_language(
                self.subentry.data.get(CONF_TRANSCRIPTION_LANGUAGE, "legacy"),
                metadata.language,
                transport,
                resolved_languages,
            )
        except ValueError:
            LOGGER.warning("Mistral STT transcription language is invalid")
            return stt.SpeechResult(None, stt.SpeechResultState.ERROR)
        if transport == "realtime":
            return await self._async_process_realtime(
                stream, metadata.language, model, known
            )
        return await self._async_track_request(
            self._async_process_batch(metadata, stream)
        )

    async def _async_read_batch_audio(
        self, stream: AsyncIterable[bytes]
    ) -> bytes | None:
        """Buffer bounded raw PCM while stopping early on entity removal."""
        if self._removing:
            return None
        audio_bytes = bytearray()
        async for chunk in stream:
            if self._removing:
                return None
            if len(audio_bytes) + len(chunk) > MAX_STT_AUDIO_BYTES:
                LOGGER.warning("Mistral STT audio exceeded the local size limit")
                return None
            audio_bytes.extend(chunk)
        if not audio_bytes or self._removing:
            return None
        return bytes(audio_bytes)

    async def _async_process_batch(
        self,
        metadata: stt.SpeechMetadata,
        stream: AsyncIterable[bytes],
    ) -> stt.SpeechResult:
        """Wrap bounded raw Assist audio in the WAV container used by the file API."""
        audio_bytes = await self._async_read_batch_audio(stream)
        if audio_bytes is None:
            return stt.SpeechResult(None, stt.SpeechResultState.ERROR)

        fresh = self._resolve_fresh_request("batch", metadata.language)
        if fresh is None:
            return stt.SpeechResult(None, stt.SpeechResultState.ERROR)
        language, context_bias = fresh

        wav_buffer = io.BytesIO()
        with wave.open(wav_buffer, "wb") as wav_file:
            wav_file.setnchannels(metadata.channel.value)
            wav_file.setsampwidth(metadata.bit_rate.value // 8)
            wav_file.setframerate(metadata.sample_rate.value)
            wav_file.writeframes(audio_bytes)

        accumulator = RequestUsageAccumulator()
        called_provider = False
        try:
            ensure_usage_sanitization_hook(self.coordinator.client)
            file_payload: FileTypedDict = {
                "file_name": "home-assistant-voice.wav",
                "content": wav_buffer.getvalue(),
                "content_type": "audio/wav",
            }
            called_provider = True
            if context_bias:
                response = (
                    await self.coordinator.client.audio.transcriptions.complete_async(
                        model=self.model,
                        file=file_payload,
                        language=language if language is not None else UNSET,
                        context_bias=list(context_bias),
                        timeout_ms=REQUEST_TIMEOUT_MS,
                    )
                )
            else:
                response = (
                    await self.coordinator.client.audio.transcriptions.complete_async(
                        model=self.model,
                        file=file_payload,
                        language=language if language is not None else UNSET,
                        timeout_ms=REQUEST_TIMEOUT_MS,
                    )
                )
            accumulator.record_call(
                extract_transcription_usage(getattr(response, "usage", None))
            )
        except (
            MistralError,
            NoResponseError,
            httpx2.HTTPError,
            TimeoutError,
        ) as err:
            translation_key, message = await self._async_process_api_error(err)
            if context_bias:
                # Provider validation errors can echo submitted vocabulary terms.
                LOGGER.warning(
                    "Mistral STT failed (%s) while using vocabulary hints",
                    translation_key,
                )
            else:
                LOGGER.warning("Mistral STT failed (%s): %s", translation_key, message)
            return stt.SpeechResult(None, stt.SpeechResultState.ERROR)
        finally:
            if called_provider:
                if not accumulator.has_activity:
                    accumulator.record_call(None)
                self._commit_request_usage(accumulator)

        if not response.text or not response.text.strip():
            return stt.SpeechResult(None, stt.SpeechResultState.ERROR)

        self.coordinator.mark_connected()
        return stt.SpeechResult(response.text, stt.SpeechResultState.SUCCESS)

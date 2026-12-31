"""Text-to-speech platform for Mistral AI."""

from __future__ import annotations

import asyncio
import base64
import binascii
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from functools import partial
from typing import Any, override
from weakref import WeakSet

import httpx2
from homeassistant.components.ffmpeg import get_ffmpeg_manager
from homeassistant.components.tts import (
    ATTR_PREFERRED_FORMAT,
    ATTR_VOICE,
    TextToSpeechEntity,
    TTSAudioRequest,
    TTSAudioResponse,
    TtsAudioType,
    Voice,
)
from homeassistant.config_entries import ConfigSubentry
from homeassistant.core import HomeAssistant, callback
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback
from mistralai.client.errors import MistralError, NoResponseError
from mistralai.client.models import (
    SpeechOutputFormat,
    SpeechStreamAudioDelta,
    SpeechStreamDone,
)
from propcache.api import cached_property

from .api import (
    RealtimeSpeechRequest,
    async_get_voices,
    async_stream_speech_request,
)
from .audio import AudioNormalizer, AudioOutputTooLargeError, AudioProcessingError
from .const import (
    CONF_NORMALIZE_AUDIO,
    CONF_SYNTHESIS_MODE,
    CONF_TARGET_LOUDNESS,
    CONF_VOICE_ID,
    DEFAULT_TARGET_LOUDNESS,
    DOMAIN,
    LOGGER,
    MAX_TTS_AUDIO_BYTES,
    MAX_TTS_TEXT_LENGTH,
    REQUEST_TIMEOUT_MS,
    SUBENTRY_TYPE_TTS,
    MistralVoice,
    validate_target_loudness,
)
from .coordinator import MistralConfigEntry
from .entity import MistralBaseEntity
from .errors import RealtimeError, SpeechStreamError, api_error_message
from .languages import (
    LEGACY_TTS_LANGUAGES,
    LanguageOperation,
    LanguageScope,
    ResolvedLanguages,
    expand_language_tags,
    resolve_model_languages,
)
from .model_catalog import speech_model_error
from .usage import (
    RequestUsageAccumulator,
    UsageSnapshot,
    extract_speech_usage,
    merge_stream_usage,
)

PARALLEL_UPDATES = 0

SUPPORTED_LANGUAGES = list(expand_language_tags(LEGACY_TTS_LANGUAGES)[0])

SUPPORTED_FORMATS: tuple[SpeechOutputFormat, ...] = (
    "mp3",
    "opus",
    "flac",
    "wav",
    "pcm",
)


@dataclass(frozen=True, slots=True)
class _SpeechOptions:
    """Validated options shared by buffered and realtime requests."""

    extension: str
    output_format: SpeechOutputFormat
    voice_id: str
    normalize: bool
    target_loudness: int


def _bool_option(value: object) -> bool:
    """Parse service and media-source boolean option values."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().casefold()
        if normalized in ("1", "true", "yes", "on"):
            return True
        if normalized in ("0", "false", "no", "off"):
            return False
    raise HomeAssistantError(
        translation_domain=DOMAIN,
        translation_key="tts_option_invalid",
    )


def _target_loudness_option(value: object) -> int:
    """Parse and validate a whole-LU target from entity or URL options."""
    try:
        return validate_target_loudness(value)
    except ValueError as err:
        raise HomeAssistantError(
            translation_domain=DOMAIN,
            translation_key="tts_option_invalid",
        ) from err


def _voice_label(voice: MistralVoice) -> str:
    """Return a concise Home Assistant label for a Mistral voice."""
    if voice.languages:
        return f"{voice.name} ({', '.join(voice.languages)})"
    return voice.name


def _audio_format(
    preferred_format: object,
) -> tuple[str, SpeechOutputFormat]:
    """Map Home Assistant's preferred format to a Mistral output format."""
    if preferred_format in ("ogg", "oga"):
        return str(preferred_format), "opus"
    if preferred_format == "raw":
        return "pcm", "pcm"
    if preferred_format in SUPPORTED_FORMATS:
        return str(preferred_format), preferred_format
    return "mp3", "mp3"


class _CancelOnceFuture(asyncio.Future[bytes]):
    """Forward caller cancellation synchronously to a single-owner cancel hook."""

    def __init__(
        self,
        on_cancel: Callable[[], None],
        *,
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        """Bind the one-shot cancellation callback to this waiter future."""
        super().__init__(loop=loop)
        self._on_cancel = on_cancel

    @override
    def cancel(self, msg: Any = None) -> bool:
        """Invoke the single-owner cancel hook synchronously on cancellation."""
        self._on_cancel()
        return super().cancel(msg)


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: MistralConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up Mistral text-to-speech entities."""
    subentries = [
        subentry
        for subentry in config_entry.subentries.values()
        if subentry.subentry_type == SUBENTRY_TYPE_TTS
    ]
    if not subentries:
        return

    try:
        voices = await async_get_voices(config_entry.runtime_data.client)
    except (
        MistralError,
        NoResponseError,
        httpx2.HTTPError,
        TimeoutError,
    ) as err:
        LOGGER.warning(
            "Unable to refresh the Mistral TTS voice list: %s",
            api_error_message(err),
        )
        voices = []

    normalizer = config_entry.runtime_data.get_audio_normalizer(
        get_ffmpeg_manager(hass).binary
    )

    for subentry in subentries:
        async_add_entities(
            [MistralTTSEntity(config_entry, subentry, voices, normalizer)],
            config_subentry_id=subentry.subentry_id,
        )


class MistralTTSEntity(TextToSpeechEntity, MistralBaseEntity):
    """Generate speech with a saved Mistral voice."""

    _attr_has_entity_name = False

    def __init__(
        self,
        entry: MistralConfigEntry,
        subentry: ConfigSubentry,
        voices: Sequence[MistralVoice],
        normalizer: AudioNormalizer,
    ) -> None:
        """Initialize the text-to-speech entity."""
        super().__init__(entry, subentry)
        self._attr_name = subentry.title
        self._attr_supported_options = [
            ATTR_VOICE,
            ATTR_PREFERRED_FORMAT,
            CONF_NORMALIZE_AUDIO,
            CONF_TARGET_LOUDNESS,
        ]
        self._normalizer = normalizer
        self._realtime_streams: dict[AsyncGenerator[bytes], Callable[[], None]] = {}
        self._realtime_closes: dict[AsyncGenerator[bytes], asyncio.Task[None]] = {}
        self._realtime_read_tasks: dict[AsyncGenerator[bytes], asyncio.Task[bytes]] = {}
        self._cancelled_realtime_tasks: set[asyncio.Task[bytes]] = set()
        self._realtime_inputs: WeakSet[AsyncGenerator[str]] = WeakSet()
        self._standard_inputs: set[AsyncGenerator[str]] = set()
        self._removing = False

        configured_voice = subentry.data.get(CONF_VOICE_ID)
        configured_key = (
            configured_voice.strip()
            if isinstance(configured_voice, str) and configured_voice.strip()
            else None
        )
        available_voices = {voice.id: voice for voice in voices}
        if configured_key is not None:
            available_voices.setdefault(
                configured_key,
                MistralVoice(id=configured_key, name=configured_key),
            )
        # Keep the explicitly configured voice first so HA default pipeline
        # creation selects it instead of an alphabetically earlier account voice.
        self._supported_voices = [
            Voice(voice.id, _voice_label(voice))
            for voice in sorted(
                available_voices.values(),
                key=lambda voice: (
                    voice.id != configured_key,
                    voice.name.casefold(),
                    voice.id,
                ),
            )
        ]

    def _resolved_languages(self) -> ResolvedLanguages:
        """Resolve Assist-compatible languages for the configured speech model."""
        model, known = self.coordinator.get_model_info(self.model)
        mode = self.subentry.data.get(CONF_SYNTHESIS_MODE, "standard")
        operation: LanguageOperation = (
            "tts_realtime" if mode == "realtime" else "tts_standard"
        )
        return resolve_model_languages(
            model,
            known,
            LanguageScope(self.model, self.coordinator.region, operation),
            subentry_data=self.subentry.data,
        )

    def _speech_capability_error(self) -> str | None:
        """Check whether discovery still allows this entity's synthesis mode."""
        model, known = self.coordinator.get_model_info(self.model)
        mode = self.subentry.data.get(CONF_SYNTHESIS_MODE, "standard")
        return speech_model_error(model, known, mode)

    @property
    @override
    def supported_languages(self) -> list[str]:
        """Return languages supported by the selected speech model."""
        if self._speech_capability_error() is not None:
            return []
        return list(self._resolved_languages().supported_tags)

    @property
    @override
    def default_language(self) -> str:
        """Return a valid default language without altering the saved voice."""
        return self._resolved_languages().default_tts_language()

    @callback
    @override
    def async_supports_streaming_input(self) -> bool:
        """Only advertise incremental input for the explicitly selected mode."""
        mode = self.subentry.data.get(CONF_SYNTHESIS_MODE, "standard")
        return (
            isinstance(mode, str)
            and mode == "realtime"
            and self._speech_capability_error() is None
        )

    @override
    async def async_will_remove_from_hass(self) -> None:
        """Reap requests even while their audio consumer is paused."""
        self._removing = True
        self._unloading = True
        while True:
            streams = tuple(
                dict.fromkeys(
                    (
                        *self._realtime_read_tasks,
                        *self._realtime_streams,
                        *self._realtime_closes,
                    )
                )
            )
            if not streams:
                break
            await asyncio.gather(
                *(self._async_close_realtime_stream(stream) for stream in streams),
                return_exceptions=True,
            )
        await super().async_will_remove_from_hass()
        await asyncio.gather(
            *(
                gen.aclose()
                for gen in (
                    *tuple(self._realtime_inputs),
                    *tuple(self._standard_inputs),
                )
            ),
            return_exceptions=True,
        )
        self._realtime_inputs.clear()
        self._standard_inputs.clear()

    @callback
    @override
    def async_get_supported_voices(self, language: str) -> list[Voice]:
        """Return saved preset and custom voices available to this account."""
        return self._supported_voices

    @cached_property
    @override
    def default_options(self) -> Mapping[str, Any]:
        """Return the configured voice and preferred audio format."""
        options: dict[str, Any] = {
            ATTR_PREFERRED_FORMAT: "mp3",
            CONF_NORMALIZE_AUDIO: self.subentry.data.get(CONF_NORMALIZE_AUDIO, False),
            CONF_TARGET_LOUDNESS: self.subentry.data.get(
                CONF_TARGET_LOUDNESS, DEFAULT_TARGET_LOUDNESS
            ),
        }
        configured_voice = self.subentry.data.get(CONF_VOICE_ID)
        if isinstance(configured_voice, str) and configured_voice.strip():
            options[ATTR_VOICE] = configured_voice.strip()
        return options

    @override
    async def async_get_tts_audio(
        self,
        message: str,
        language: str,
        options: dict[str, Any],
    ) -> TtsAudioType:
        """Generate a bounded audio response with Mistral."""
        if self._removing or self._unloading:
            raise HomeAssistantError(
                translation_domain=DOMAIN,
                translation_key="api_connection_error",
                translation_placeholders={
                    "message": "Integration is unloading or reloading"
                },
            )
        if len(message) > MAX_TTS_TEXT_LENGTH:
            raise HomeAssistantError(
                translation_domain=DOMAIN,
                translation_key="tts_text_too_long",
                translation_placeholders={"maximum": str(MAX_TTS_TEXT_LENGTH)},
            )

        speech = self._speech_options(options)
        if self.async_supports_streaming_input():

            async def text() -> AsyncGenerator[str]:
                yield message

            audio_gen = await self._async_create_realtime_audio_stream(text(), speech)
            return speech.extension, b"".join([chunk async for chunk in audio_gen])
        return await self._async_track_request(
            self._async_standard_audio(message, speech)
        )

    @override
    async def async_stream_tts_audio(
        self, request: TTSAudioRequest
    ) -> TTSAudioResponse:
        """Bridge HA's incremental text and audio interface to Mistral."""
        if self._removing or self._unloading:
            with suppress(Exception):
                await request.message_gen.aclose()
            raise HomeAssistantError(
                translation_domain=DOMAIN,
                translation_key="api_connection_error",
                translation_placeholders={
                    "message": "Integration is unloading or reloading"
                },
            )
        try:
            speech = self._speech_options(request.options)
        except BaseException:
            with suppress(Exception):
                await request.message_gen.aclose()
            raise
        if self.async_supports_streaming_input():
            return TTSAudioResponse(
                speech.extension,
                await self._async_create_realtime_audio_stream(
                    request.message_gen, speech
                ),
            )
        # Also bound direct calls to the streaming method in Standard mode.
        self._standard_inputs.add(request.message_gen)
        try:
            extension, data = await self._async_track_request(
                self._async_standard_stream_audio(request.message_gen, speech)
            )
        finally:
            self._standard_inputs.discard(request.message_gen)
            with suppress(Exception):
                await request.message_gen.aclose()

        async def audio() -> AsyncGenerator[bytes]:
            yield data

        return TTSAudioResponse(extension, audio())

    async def _async_standard_stream_audio(
        self,
        message_gen: AsyncGenerator[str],
        speech: _SpeechOptions,
    ) -> tuple[str, bytes]:
        """Buffer bounded streaming text and run Standard synthesis under tracking."""
        chunks: list[str] = []
        size = 0
        try:
            async for delta in message_gen:
                size += len(delta)
                if size > MAX_TTS_TEXT_LENGTH:
                    raise HomeAssistantError(
                        translation_domain=DOMAIN,
                        translation_key="tts_text_too_long",
                        translation_placeholders={"maximum": str(MAX_TTS_TEXT_LENGTH)},
                    )
                chunks.append(delta)
        finally:
            with suppress(Exception):
                await message_gen.aclose()
        return await self._async_standard_audio("".join(chunks), speech)

    async def _async_create_realtime_audio_stream(
        self, text: AsyncGenerator[str], speech: _SpeechOptions
    ) -> AsyncGenerator[bytes]:
        """Prime the realtime audio generator so cleanup owns text immediately."""
        audio_gen = self._stream_realtime_audio(text, speech)
        await anext(audio_gen)
        return audio_gen

    def _clear_realtime_read_task(
        self, stream: AsyncGenerator[bytes], task: asyncio.Task[bytes]
    ) -> None:
        """Drop finished read-task tracking without disturbing newer reads."""
        if self._realtime_read_tasks.get(stream) is task:
            self._realtime_read_tasks.pop(stream, None)
        self._cancelled_realtime_tasks.discard(task)

    def _cancel_realtime_task_once(self, task: asyncio.Task[bytes]) -> None:
        """Cancel an active read task at most once so teardown cannot be interrupted."""
        if not task.done() and task not in self._cancelled_realtime_tasks:
            self._cancelled_realtime_tasks.add(task)
            task.cancel()

    async def _async_next_realtime_chunk(self, stream: AsyncGenerator[bytes]) -> bytes:
        """Read one audio chunk with single-owner cancellation tracking."""
        task = asyncio.create_task(anext(stream))
        self._realtime_read_tasks[stream] = task
        task.add_done_callback(partial(self._clear_realtime_read_task, stream))
        waiter = _CancelOnceFuture(
            partial(self._cancel_realtime_task_once, task),
            loop=asyncio.get_running_loop(),
        )

        def _forward_result(done: asyncio.Task[bytes]) -> None:
            if waiter.done():
                return
            if done.cancelled():
                waiter.cancel()
            elif (exc := done.exception()) is not None:
                waiter.set_exception(exc)
            else:
                waiter.set_result(done.result())

        task.add_done_callback(_forward_result)
        try:
            return await waiter
        finally:
            if task.done():
                self._clear_realtime_read_task(stream, task)

    async def _async_close_realtime_stream(self, stream: AsyncGenerator[bytes]) -> None:
        """Share one shielded teardown task per provider stream across callers."""
        close_task = self._realtime_closes.get(stream)
        if close_task is None:

            async def _close() -> None:
                try:
                    read_task = self._realtime_read_tasks.get(stream)
                    if read_task is not None and not read_task.done():
                        self._cancel_realtime_task_once(read_task)
                        await asyncio.gather(
                            asyncio.shield(read_task),
                            return_exceptions=True,
                        )
                    with suppress(Exception):
                        await stream.aclose()
                finally:
                    finalize = self._realtime_streams.pop(stream, None)
                    self._realtime_closes.pop(stream, None)
                    if finalize is not None:
                        finalize()

            close_task = asyncio.create_task(_close())
            self._realtime_closes[stream] = close_task
        await asyncio.shield(close_task)

    def _finalize_realtime_usage(
        self, accumulator: RequestUsageAccumulator | None
    ) -> None:
        """Commit one realtime request's usage at most once."""
        if accumulator is not None and not accumulator.committed:
            if not accumulator.has_activity:
                accumulator.record_call(None)
            self._commit_request_usage(accumulator)

    def _check_realtime_allowed(self, output_format: SpeechOutputFormat) -> None:
        """Abort Realtime synthesis on unload or withdrawn model capability."""
        if self._removing or self._unloading:
            raise asyncio.CancelledError
        model, known = self.coordinator.get_model_info(self.model)
        if error := speech_model_error(model, known, "realtime", output_format):
            raise SpeechStreamError(error)

    async def _stream_realtime_audio(
        self, text: AsyncGenerator[str], speech: _SpeechOptions
    ) -> AsyncGenerator[bytes]:
        """Track the provider generator across slow consumers and entity unload."""
        self._realtime_inputs.add(text)
        stream: AsyncGenerator[bytes] | None = None
        accumulator: RequestUsageAccumulator | None = None
        try:
            # Prime cleanup ownership before returning TTSAudioResponse so
            # immediate aclose() or zero-tick cancellation still closes text.
            yield b""
            if self._removing or self._unloading:
                raise asyncio.CancelledError
            self._validate_speech_model("realtime", speech.output_format)
            usage_accumulator = RequestUsageAccumulator()
            accumulator = usage_accumulator

            def _record_realtime_speech_usage(snapshot: UsageSnapshot) -> None:
                usage_accumulator.record_call(snapshot)
                self._commit_request_usage(usage_accumulator)

            stream = async_stream_speech_request(
                self.coordinator.client,
                RealtimeSpeechRequest(
                    self.model,
                    speech.voice_id,
                    speech.output_format,
                    text,
                    on_usage=_record_realtime_speech_usage,
                    check_allowed=lambda: self._check_realtime_allowed(
                        speech.output_format
                    ),
                ),
            )
            self._realtime_streams[stream] = lambda: self._finalize_realtime_usage(
                accumulator
            )
            while True:
                if self._removing or self._unloading:
                    raise asyncio.CancelledError
                try:
                    chunk = await self._async_next_realtime_chunk(stream)
                except StopAsyncIteration:
                    break
                yield chunk
        except SpeechStreamError as err:
            raise HomeAssistantError(
                translation_domain=DOMAIN,
                translation_key=err.translation_key,
                translation_placeholders={
                    "maximum": str(MAX_TTS_TEXT_LENGTH),
                    "maximum_mb": str(MAX_TTS_AUDIO_BYTES // (1024 * 1024)),
                    "model": self.model,
                    "format": speech.output_format,
                },
            ) from None
        except RealtimeError as err:
            await self._async_handle_api_error(err)
        finally:
            try:
                if stream is not None:
                    await self._async_close_realtime_stream(stream)
            finally:
                if stream is not None:
                    self._realtime_streams.pop(stream, None)
                self._realtime_inputs.discard(text)
                self._finalize_realtime_usage(accumulator)
                with suppress(Exception):
                    await text.aclose()
        self.coordinator.mark_connected()

    def _speech_options(self, options: dict[str, Any]) -> _SpeechOptions:
        """Validate voice, mode, normalization and discovered capabilities locally."""
        voice_id = options.get(ATTR_VOICE, self.subentry.data.get(CONF_VOICE_ID))
        if not isinstance(voice_id, str) or not voice_id.strip():
            raise HomeAssistantError(
                translation_domain=DOMAIN,
                translation_key="tts_voice_required",
            )
        voice_id = voice_id.strip()

        response_format, provider_format = _audio_format(
            options.get(ATTR_PREFERRED_FORMAT)
        )
        normalize_audio = _bool_option(
            options.get(
                CONF_NORMALIZE_AUDIO,
                self.subentry.data.get(CONF_NORMALIZE_AUDIO, False),
            )
        )
        target_loudness = _target_loudness_option(
            options.get(
                CONF_TARGET_LOUDNESS,
                self.subentry.data.get(CONF_TARGET_LOUDNESS, DEFAULT_TARGET_LOUDNESS),
            )
        )
        mode = self.subentry.data.get(CONF_SYNTHESIS_MODE, "standard")
        if mode == "realtime" and normalize_audio:
            raise HomeAssistantError(
                translation_domain=DOMAIN,
                translation_key="tts_realtime_normalization",
            )
        self._validate_speech_model(mode, "wav" if normalize_audio else provider_format)
        return _SpeechOptions(
            response_format, provider_format, voice_id, normalize_audio, target_loudness
        )

    async def _async_normalize_standard_audio(
        self, raw_audio: bytes, speech: _SpeechOptions
    ) -> bytes:
        """Apply bounded two-pass loudness normalization when enabled."""
        if not speech.normalize:
            return raw_audio
        try:
            return await self._normalizer.async_normalize(
                raw_audio, speech.output_format, speech.target_loudness
            )
        except AudioOutputTooLargeError as err:
            raise HomeAssistantError(
                translation_domain=DOMAIN,
                translation_key="tts_audio_too_large",
                translation_placeholders={
                    "maximum_mb": str(MAX_TTS_AUDIO_BYTES // (1024 * 1024))
                },
            ) from err
        except AudioProcessingError as err:
            raise HomeAssistantError(
                translation_domain=DOMAIN,
                translation_key="tts_processing_failed",
            ) from err

    async def _async_standard_audio(
        self, message: str, speech: _SpeechOptions
    ) -> tuple[str, bytes]:
        """Keep the original HTTP generation and whole-clip normalization path."""
        if self._removing or self._unloading:
            raise asyncio.CancelledError
        provider_format = "wav" if speech.normalize else speech.output_format
        self._validate_speech_model("standard", provider_format)
        response_data = bytearray()
        accumulator = RequestUsageAccumulator()
        stream_usage: UsageSnapshot | None = None
        called_provider = False

        try:
            called_provider = True
            stream = await self.coordinator.client.audio.speech.complete_async(
                input=message,
                model=self.model,
                stream=True,
                voice_id=speech.voice_id,
                response_format=provider_format,
                timeout_ms=REQUEST_TIMEOUT_MS,
            )
            async with stream:
                async for event in stream:
                    if isinstance(event.data, SpeechStreamDone):
                        stream_usage = merge_stream_usage(
                            stream_usage, extract_speech_usage(event.data.usage)
                        )
                        continue
                    if not isinstance(event.data, SpeechStreamAudioDelta):
                        continue
                    chunk = base64.b64decode(
                        event.data.audio_data,
                        validate=True,
                    )
                    if len(response_data) + len(chunk) > MAX_TTS_AUDIO_BYTES:
                        raise HomeAssistantError(
                            translation_domain=DOMAIN,
                            translation_key="tts_audio_too_large",
                            translation_placeholders={
                                "maximum_mb": str(MAX_TTS_AUDIO_BYTES // (1024 * 1024))
                            },
                        )
                    response_data.extend(chunk)
        except (
            MistralError,
            NoResponseError,
            httpx2.HTTPError,
            TimeoutError,
        ) as err:
            await self._async_handle_api_error(err)
        except (binascii.Error, ValueError) as err:
            LOGGER.debug(
                "Mistral Standard TTS audio decode failed for model %s (error=%s)",
                self.model,
                type(err).__name__,
            )
            raise HomeAssistantError(
                translation_domain=DOMAIN,
                translation_key="tts_response_invalid",
            ) from err
        finally:
            if called_provider:
                accumulator.record_call(stream_usage)
                self._commit_request_usage(accumulator)

        if not response_data:
            LOGGER.debug(
                "Mistral Standard TTS returned no audio for model %s", self.model
            )
            raise HomeAssistantError(
                translation_domain=DOMAIN,
                translation_key="tts_response_empty",
            )

        processed_audio = await self._async_normalize_standard_audio(
            bytes(response_data), speech
        )
        self.coordinator.mark_connected()
        return speech.extension, processed_audio

    def _validate_speech_model(self, mode: str, output_format: str) -> None:
        """Reject known incompatible models before sending any text to Mistral."""
        model, known = self.coordinator.get_model_info(self.model)
        if error := speech_model_error(model, known, mode, output_format):
            raise HomeAssistantError(
                translation_domain=DOMAIN,
                translation_key=error,
                translation_placeholders={"model": self.model, "format": output_format},
            )

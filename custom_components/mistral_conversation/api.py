"""Helpers for interacting with the Mistral SDK."""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import re
from collections.abc import (
    AsyncGenerator,
    AsyncIterable,
    AsyncIterator,
    Callable,
    Sequence,
)
from contextlib import aclosing, asynccontextmanager, suppress
from dataclasses import dataclass, field, replace
from datetime import datetime
from types import TracebackType
from typing import Any, Protocol, cast
from urllib.parse import parse_qs, urlencode, urlparse, urlsplit, urlunparse

import httpcore2  # noqa: F401 -- HTTPX2 loads its transport lazily.
import httpx2
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ConfigEntryError
from homeassistant.helpers.httpx_client import get_async_client
from homeassistant.util.ssl import get_default_context
from mistralai.client import Mistral, errors, models, utils
from mistralai.client._hooks.sdkhooks import SDKHooks
from mistralai.client._hooks.types import AfterSuccessContext, AfterSuccessHook

# Load lazy SDK services through HA's integration import executor, before setup.
from mistralai.client.audio import Audio  # noqa: F401
from mistralai.client.beta import Beta  # noqa: F401
from mistralai.client.chat import Chat  # noqa: F401
from mistralai.client.conversations import Conversations  # noqa: F401
from mistralai.client.files import Files  # noqa: F401
from mistralai.client.models import BaseModelCard, FTModelCard, UnknownModelListData
from mistralai.client.models_ import Models  # noqa: F401
from mistralai.client.types.basemodel import Unset
from mistralai.extra.exceptions import RealtimeTranscriptionException
from mistralai.extra.realtime.connection import (
    RealtimeConnection,
    RealtimeEvent,
    UnknownRealtimeEvent,
    parse_realtime_event,
)
from mistralai.extra.realtime.speech import (
    RealtimeSpeechConnection,
    RealtimeSpeechEvent,
    parse_realtime_speech_event,
)
from websockets.asyncio.client import connect as websocket_connect
from websockets.exceptions import ConnectionClosed, InvalidStatus, WebSocketException

from .const import (
    API_REGIONS,
    DOMAIN,
    IMAGE_MAX_TOKENS,
    LOGGER,
    MAX_STT_AUDIO_BYTES,
    MAX_TTS_AUDIO_BYTES,
    MAX_TTS_TEXT_LENGTH,
    MAX_VOICES,
    REALTIME_STT_MODELS,
    REALTIME_STT_STREAMING_DELAY_MS,
    REQUEST_TIMEOUT_MS,
    SETUP_TIMEOUT_MS,
    VOICE_LIST_PAGE_SIZE,
    ApiErrorKind,
    MistralModel,
    MistralVoice,
)
from .errors import (
    ImageDownloadError,
    MalformedModelListError,
    RealtimeError,
    SpeechStreamError,
    classify_api_error,
)
from .languages import parse_provider_language_list
from .usage import (
    UsageSnapshot,
    extract_chat_usage,
    extract_speech_usage,
    extract_transcription_usage,
    sanitize_raw_usage_payload,
)

# The SDK's lazy exports do not cache resolved attributes. Merely importing
# their modules still calls import_module (with relative names) on every access.
# Bind the original public objects once while HA imports this integration in its
# import executor. No SDK function is replaced and no blocking warning is muted.
# Limit model loading to the request/response types used by our endpoints.
for _name in (
    "Security",
    "ListModelsV1ModelsGetRequest",
    "ModelList",
    "ChatCompletionStreamRequest",
    "ChatCompletionStreamRequestStop",
    "ChatCompletionStreamRequestMessage",
    "ChatCompletionStreamRequestTool",
    "ChatCompletionStreamRequestToolChoice",
    "ResponseFormat",
    "Prediction",
    "GuardrailConfig",
    "CompletionEvent",
    "AudioTranscriptionCapabilities",
    "AudioTranscriptionRequest",
    "File",
    "TimestampGranularity",
    "TranscriptionResponse",
    "SpeechRequest",
    "IPAPhoneme",
    "ConversationHistoryUnion",
    "ConversationHistoryUnionTypedDict",
    "SpeechResponse",
    "SpeechStreamEvents",
    "SpeechStreamAudioDelta",
    "SpeechStreamDone",
    "AudioSpeechCapabilities",
    "RealtimeSpeechSessionCreated",
    "RealtimeSpeechError",
    "RealtimeSpeechSessionUpdated",
    "RealtimeSpeechSessionUpdatePayload",
    "RealtimeSpeechSessionUpdateMessage",
    "RealtimeSpeechInputTextAppend",
    "RealtimeSpeechInputTextEnd",
    "AudioV2VoicesListRequest",
    "AudioV2VoicesListResponse",
    "VoiceListPage",
    "GetVoiceV1AudioVoicesVoiceIDGetRequest",
    "VoiceResponse",
    "VoiceGender",
    "VoiceKind",
    "AudioFormat",
    "RealtimeTranscriptionError",
    "RealtimeTranscriptionSession",
    "RealtimeTranscriptionSessionCreated",
    "RealtimeTranscriptionSessionUpdated",
    "RealtimeTranscriptionSessionUpdatePayload",
    "RealtimeTranscriptionSessionUpdateMessage",
    "TranscriptionStreamDone",
    "CompletionArgs",
    "ConversationResponse",
    "ConversationEvents",
    "ConversationUsageInfo",
    "ResponseStartedEvent",
    "ResponseDoneEvent",
    "ResponseErrorEvent",
    "MessageOutputEvent",
    "FunctionCallEvent",
    "FunctionCallEntry",
    "FunctionResultEntry",
    "FunctionTool",
    "Function",
    "WebSearchTool",
    "WebSearchPremiumTool",
    "ToolExecutionStartedEvent",
    "ToolExecutionDeltaEvent",
    "ToolExecutionDoneEvent",
    "AgentHandoffStartedEvent",
    "AgentHandoffDoneEvent",
    "MessageInputEntry",
    "MessageOutputEntry",
    "TextChunk",
    "ThinkChunk",
    "ImageURLChunk",
    "DocumentURLChunk",
    "ReferenceChunk",
    "ToolReferenceChunk",
    "ImageGenerationTool",
    "ToolFileChunk",
    "ToolExecutionEntry",
    "DeleteFileResponse",
    "ConversationInputs",
    "ConversationRequest",
    "ConversationRequestTool",
    "ConversationStreamRequest",
    "ConversationStreamRequestTool",
    "FilesAPIRoutesDownloadFileRequest",
    "FilesAPIRoutesDeleteFileRequest",
):
    setattr(models, _name, getattr(models, _name))
for _module in (errors, utils):
    for _name in _module.__all__:
        setattr(_module, _name, getattr(_module, _name))


class _ClosableMistralClient(Protocol):
    """Typed context-manager surface missing from the generated SDK hints."""

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> object:
        """Close synchronous SDK-owned resources."""
        ...

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> object:
        """Close asynchronous SDK-owned resources."""
        ...


@dataclass(slots=True)
class MistralClientResources:
    """Keep ownership of the legacy transport separate from HA's shared one."""

    client: Mistral
    owned_http_client: httpx2.AsyncClient | None = None


@dataclass(frozen=True, slots=True)
class ImageGenerationSources:
    """Generated Files API IDs, storage URLs and confirmed usage."""

    file_ids: tuple[str, ...] = field(default=(), repr=False)
    urls: tuple[str, ...] = field(default=(), repr=False)
    usage: UsageSnapshot = field(default_factory=UsageSnapshot, repr=False)


@dataclass(frozen=True, slots=True)
class RealtimeTranscriptionOptions:
    """Per-request Realtime STT options kept out of representations."""

    language: str | None = None
    resolve_language: Callable[[], str | None] | None = field(default=None, repr=False)
    context_bias: Sequence[str] | None = field(default=None, repr=False)
    resolve_context_bias: Callable[[], Sequence[str] | None] | None = field(
        default=None, repr=False
    )
    on_usage: Callable[[UsageSnapshot], None] | None = field(default=None, repr=False)


_USAGE_SANITIZED_OPERATIONS: frozenset[str] = frozenset(
    {
        "audio_api_v1_transcriptions_post",
        "agents_api_v1_conversations_start",
    }
)


class _UsageSanitizingAfterSuccessHook(AfterSuccessHook):
    """Strip non-integer raw JSON usage fields before SDK Pydantic coercion."""

    def after_success(
        self, hook_ctx: AfterSuccessContext, response: httpx2.Response
    ) -> httpx2.Response:
        if (
            hook_ctx.operation_id not in _USAGE_SANITIZED_OPERATIONS
            or response.status_code != 200
        ):
            return response
        content_type = response.headers.get("content-type", "")
        if "application/json" not in content_type.casefold():
            return response
        text = response.text
        if '"usage"' not in text:
            return response
        try:
            payload = json.loads(text)
        except ValueError:
            return response
        if not sanitize_raw_usage_payload(payload):
            return response
        headers = response.headers.copy()
        headers.pop("content-length", None)
        headers.pop("content-encoding", None)
        return httpx2.Response(
            status_code=response.status_code,
            headers=headers,
            content=json.dumps(payload).encode("utf-8"),
            request=getattr(response, "_request", None),
        )


def ensure_usage_sanitization_hook(client: Mistral) -> None:
    """Attach the raw-usage sanitization hook idempotently on real SDK clients."""
    sdk_config = getattr(client, "sdk_configuration", None)
    if sdk_config is None or not hasattr(sdk_config, "__dict__"):
        return
    hooks = sdk_config.__dict__.get("_hooks")
    if not isinstance(hooks, SDKHooks):
        return
    if any(
        isinstance(hook, _UsageSanitizingAfterSuccessHook)
        for hook in hooks.after_success_hooks
    ):
        return
    hooks.register_after_success_hook(_UsageSanitizingAfterSuccessHook())


class _SanitizingRealtimeWebsocket:
    """Strip malformed raw JSON usage fields on incoming Realtime STT frames."""

    def __init__(self, websocket: Any) -> None:
        self._websocket = websocket

    async def send(self, message: Any) -> Any:
        return await self._websocket.send(message)

    async def recv(self) -> Any:
        return await self._websocket.recv()

    async def close(self, *args: Any, **kwargs: Any) -> Any:
        return await self._websocket.close(*args, **kwargs)

    async def __aiter__(self) -> AsyncIterator[Any]:
        async for msg in self._websocket:
            text = (
                msg.decode("utf-8", errors="replace")
                if isinstance(msg, bytes | bytearray)
                else msg
            )
            if isinstance(text, str) and '"usage"' in text:
                try:
                    payload = json.loads(text)
                except ValueError:
                    yield msg
                    continue
                if sanitize_raw_usage_payload(payload):
                    yield json.dumps(payload)
                    continue
            yield msg

    def __getattr__(self, name: str) -> Any:
        return getattr(self._websocket, name)


def _create_client(
    api_key: str, region: str, http_client: httpx2.AsyncClient
) -> Mistral:
    """Construct and prime the SDK in an executor without making requests."""
    client = Mistral(
        api_key=api_key,
        server=region,
        async_client=http_client,
    )
    ensure_usage_sanitization_hook(client)
    try:
        # Mistral also creates a sync HTTP client and lazily initializes services.
        # Do both here, including the audio service's speech/transcription/voices.
        _ = (
            client.models,
            client.chat,
            client.audio.realtime,
            client.audio.realtime_speech,
            client.beta.conversations,
            client.files,
        )
        # Populate HA's cached, verified TLS context in this executor as well.
        get_default_context()
        LOGGER.debug(
            "Mistral client configured for region %s at %s",
            region,
            client.sdk_configuration.get_server_details()[0],
        )
    except BaseException:
        with suppress(Exception):
            cast(_ClosableMistralClient, client).__exit__(None, None, None)
        raise
    return client


def _create_http_client() -> httpx2.AsyncClient:
    """Construct a verified HTTPX2 transport for older HA releases off the loop."""
    return httpx2.AsyncClient(verify=get_default_context(), follow_redirects=True)


async def async_create_client(
    hass: HomeAssistant, api_key: str, region: str
) -> MistralClientResources:
    """Keep HA transport access on the loop and blocking SDK setup off it."""
    # The SDK silently treats an empty server name as Global.
    if region not in API_REGIONS:
        raise ConfigEntryError(
            translation_domain=DOMAIN, translation_key="invalid_region"
        )
    shared_client = get_async_client(hass)

    async def create() -> MistralClientResources:
        owned_http_client: httpx2.AsyncClient | None = None
        if isinstance(shared_client, httpx2.AsyncClient):
            http_client = shared_client
        else:
            owned_http_client = await hass.async_add_executor_job(_create_http_client)
            http_client = owned_http_client
        try:
            client = await hass.async_add_executor_job(
                _create_client, api_key, region, http_client
            )
        except BaseException:
            if owned_http_client is not None:
                with suppress(Exception):
                    await owned_http_client.aclose()
            raise
        return MistralClientResources(client, owned_http_client)

    future = asyncio.create_task(create())
    try:
        return await asyncio.shield(future)
    except asyncio.CancelledError:
        # Cancelling the await cannot stop the worker; reclaim its eventual client.
        with suppress(Exception):
            resources = await future
            await async_close_client(hass, resources)
        raise


async def async_close_client(
    hass: HomeAssistant, resources: MistralClientResources
) -> None:
    """Release resources owned by a Mistral client.

    The SDK detaches from supplied transports. Close only the compatibility
    transport owned by this integration, never Home Assistant's shared client.
    """
    closable_client = cast(_ClosableMistralClient, resources.client)
    with suppress(Exception):
        await hass.async_add_executor_job(closable_client.__exit__, None, None, None)
    with suppress(Exception):
        await closable_client.__aexit__(None, None, None)
    if resources.owned_http_client is not None:
        with suppress(Exception):
            await resources.owned_http_client.aclose()


def _realtime_error(err: Exception) -> RealtimeError:
    """Classify structured transport failures without exposing provider content."""
    kind = ApiErrorKind.API
    cause: BaseException | None = err
    while cause is not None:
        if isinstance(cause, InvalidStatus):
            status = cause.response.status_code
            if status in (401, 403):
                kind = ApiErrorKind.AUTHENTICATION
            elif status == 429:
                kind = ApiErrorKind.RATE_LIMIT
            elif status in (408, 504):
                kind = ApiErrorKind.TIMEOUT
            elif status >= 500:
                kind = ApiErrorKind.CONNECTION
            break
        if isinstance(cause, TimeoutError):
            kind = ApiErrorKind.TIMEOUT
            break
        if isinstance(cause, OSError | WebSocketException):
            kind = ApiErrorKind.CONNECTION
            break
        cause = cause.__cause__
    return RealtimeError("Realtime transcription failed", kind)


def _realtime_url(client: Mistral, model: str, path: str) -> tuple[str, dict[str, str]]:
    """Resolve the configured secure endpoint and SDK authentication."""
    config = client.sdk_configuration
    base_url, _ = config.get_server_details()
    endpoint = utils.generate_url(base_url, path, None)
    parsed = urlparse(endpoint)
    if parsed.scheme != "https":
        raise RealtimeError("Realtime requires a secure cloud endpoint")
    security = config.security() if callable(config.security) else config.security
    resolved_security = utils.get_security_from_env(security, models.Security)
    headers: dict[str, str] = {}
    query = {"model": model}
    if resolved_security is not None:
        headers, security_query = utils.get_security(resolved_security)
        query.update(
            {key: values[0] for key, values in security_query.items() if values}
        )
    url = urlunparse(parsed._replace(scheme="wss", query=urlencode(query)))
    return url, headers


def _safe_event_type(event: object) -> str | None:
    """Identify unrecognized protocol events without logging provider strings."""
    if isinstance(event, UnknownRealtimeEvent):
        return "<unrecognized>"
    return None


def _safe_error_code(error: object) -> int | None:
    """Return a numeric provider error code without logging error text."""
    code = getattr(error, "code", None)
    return code if isinstance(code, int) and not isinstance(code, bool) else None


def _transport_debug_codes(err: BaseException) -> tuple[int | None, int | None]:
    """Extract HTTP status and WebSocket close code without reason text."""
    status: int | None = None
    close_code: int | None = None
    cause: BaseException | None = err
    while cause is not None:
        if isinstance(cause, InvalidStatus):
            status = cause.response.status_code
            break
        if isinstance(cause, errors.MistralError):
            status = cause.status_code
            break
        if isinstance(cause, ConnectionClosed):
            close_code = cause.rcvd.code if cause.rcvd is not None else None
            break
        cause = cause.__cause__
    return status, close_code


def _validate_realtime_stt_session(
    model: str,
    language: str | None,
    delay_ms: int | None,
    updated: RealtimeEvent,
) -> None:
    """Validate STT session acknowledgement with sanitized debug details."""
    if not isinstance(updated, models.RealtimeTranscriptionSessionUpdated):
        LOGGER.debug(
            "Mistral Realtime STT session update rejected for model %s "
            "(reason=unexpected_event, event=%s, raw_type=%s, error_code=%s)",
            model,
            type(updated).__name__,
            _safe_event_type(updated),
            _safe_error_code(getattr(updated, "error", None)),
        )
        raise RealtimeError("Invalid Realtime session configuration")
    session = updated.session
    if (
        session.audio_format.encoding != "pcm_s16le"
        or session.audio_format.sample_rate != 16000
    ):
        LOGGER.debug(
            "Mistral Realtime STT session update rejected for model %s "
            "(reason=audio_format_mismatch, encoding=%s, sample_rate=%s)",
            model,
            session.audio_format.encoding,
            session.audio_format.sample_rate,
        )
        raise RealtimeError("Invalid Realtime session configuration")
    if language is not None and session.language != language:
        actual_language = (
            "unset"
            if session.language is None or isinstance(session.language, Unset)
            else "other"
        )
        LOGGER.debug(
            "Mistral Realtime STT session update rejected for model %s "
            "(reason=language_mismatch, expected_language=%s, actual_language=%s)",
            model,
            language,
            actual_language,
        )
        raise RealtimeError("Invalid Realtime session configuration")
    if delay_ms is not None and session.target_streaming_delay_ms != delay_ms:
        LOGGER.debug(
            "Mistral Realtime STT session update rejected for model %s "
            "(reason=delay_mismatch, expected_delay_ms=%s, actual_delay_ms=%s)",
            model,
            delay_ms,
            session.target_streaming_delay_ms,
        )
        raise RealtimeError("Invalid Realtime session configuration")


@asynccontextmanager
async def _connect_realtime(
    client: Mistral,
    model: str,
    options: RealtimeTranscriptionOptions | None = None,
) -> AsyncGenerator[RealtimeConnection]:
    """Open a verified HA-safe socket, then use the SDK's protocol objects."""
    # The SDK's connect() cannot accept a prepared SSLContext. Its default
    # websockets transport loads certificates on HA's loop. Keep this narrow
    # connection adapter until that public SDK API can receive HA's context;
    # all audio messages and event parsing remain owned by the official SDK.
    language = options.language if options is not None else None
    raw_bias = options.context_bias if options is not None else None
    url, headers = _realtime_url(client, model, "/v1/audio/transcriptions/realtime")
    setup_deadline = asyncio.get_running_loop().time() + SETUP_TIMEOUT_MS / 1000
    async with websocket_connect(
        url,
        additional_headers=headers,
        user_agent_header=client.sdk_configuration.user_agent,
        ssl=get_default_context(),
        open_timeout=SETUP_TIMEOUT_MS / 1000,
    ) as websocket:
        async with asyncio.timeout_at(setup_deadline):
            event = parse_realtime_event(json.loads(await websocket.recv()))
            if not isinstance(event, models.RealtimeTranscriptionSessionCreated):
                LOGGER.debug(
                    "Mistral Realtime STT handshake rejected for model %s "
                    "(event=%s, raw_type=%s, error_code=%s)",
                    model,
                    type(event).__name__,
                    _safe_event_type(event),
                    _safe_error_code(getattr(event, "error", None)),
                )
                raise RealtimeError("Invalid Realtime session handshake")
            connection = RealtimeConnection(
                cast(Any, _SanitizingRealtimeWebsocket(websocket)), event.session
            )
            # Give documented Voxtral Realtime models more speech context while
            # leaving unknown, custom and future model IDs on provider defaults.
            delay_ms = (
                REALTIME_STT_STREAMING_DELAY_MS
                if model.casefold() in REALTIME_STT_MODELS
                else None
            )
            resolved_language = (
                options.resolve_language()
                if options is not None and options.resolve_language is not None
                else language
            )
            resolved_bias = (
                options.resolve_context_bias()
                if options is not None and options.resolve_context_bias is not None
                else raw_bias
            )
            bias_terms = list(resolved_bias) if resolved_bias else None
            await connection.update_session(
                models.AudioFormat(encoding="pcm_s16le", sample_rate=16000),
                context_bias=bias_terms,
                language=resolved_language,
                target_streaming_delay_ms=delay_ms,
            )
            updated = parse_realtime_event(json.loads(await websocket.recv()))
            _validate_realtime_stt_session(model, resolved_language, delay_ms, updated)
            LOGGER.debug(
                "Mistral Realtime STT session ready for model %s "
                "(delay_ms=%s, language_pinned=%s, vocabulary_count=%d)",
                model,
                delay_ms,
                resolved_language is not None,
                len(bias_terms) if bias_terms else 0,
            )
        try:
            yield connection
        finally:
            await connection.close()


async def _send_realtime_audio(
    connection: RealtimeConnection, stream: AsyncIterable[bytes]
) -> None:
    """Send 100 ms PCM frames, buffering only a partial frame across chunks."""
    frame_size = 3200  # 100 ms of 16 kHz mono signed 16-bit PCM
    pending = bytearray()
    size = 0
    async for chunk in stream:
        chunk_size = len(chunk)
        size += chunk_size
        if size > MAX_STT_AUDIO_BYTES:
            raise RealtimeError("STT audio exceeded the local size limit")

        offset = 0
        if pending:
            offset = min(frame_size - len(pending), chunk_size)
            pending.extend(chunk[:offset])
            if len(pending) < frame_size:
                continue
            await connection.send_audio(bytes(pending))
            pending.clear()

        while offset + frame_size <= chunk_size:
            end = offset + frame_size
            await connection.send_audio(chunk[offset:end])
            offset = end
        pending.extend(chunk[offset:])

    if not size:
        raise RealtimeError("STT audio was empty")
    if pending:
        await connection.send_audio(bytes(pending))
    await connection.flush_audio()
    await connection.end_audio()


async def _receive_realtime_text(
    events: AsyncIterable[RealtimeEvent],
    sender: asyncio.Task[None],
    on_usage: Callable[[UsageSnapshot], None] | None = None,
) -> str:
    """Require a well-formed final response after all audio has been sent."""
    async for event in events:
        if isinstance(event, UnknownRealtimeEvent):
            LOGGER.debug(
                "Mistral Realtime STT unexpected event (raw_type=%s)",
                _safe_event_type(event),
            )
            raise RealtimeError("Invalid Realtime transcription event")
        if isinstance(event, models.RealtimeTranscriptionError):
            # error.code is documented as an internal code, not an HTTP status.
            LOGGER.debug(
                "Mistral Realtime STT rejected by provider (error_code=%s)",
                _safe_error_code(event.error),
            )
            raise RealtimeError("Realtime transcription was rejected")
        if isinstance(event, models.TranscriptionStreamDone):
            if not sender.done():
                LOGGER.debug("Mistral Realtime STT ended before audio input completed")
                raise RealtimeError("Realtime transcription ended before audio input")
            sender.result()
            if on_usage is not None:
                on_usage(extract_transcription_usage(event.usage))
            if not event.text.strip():
                LOGGER.debug("Mistral Realtime STT returned empty transcript")
                raise RealtimeError("Realtime transcription returned empty text")
            return event.text
    LOGGER.debug(
        "Mistral Realtime STT stream ended without transcription.done (sender_done=%s)",
        sender.done(),
    )
    raise RealtimeError("Realtime transcription ended without a final result")


async def _transcribe_realtime(
    client: Mistral,
    model: str,
    stream: AsyncIterable[bytes],
    options: RealtimeTranscriptionOptions | None,
    on_final: Callable[[str], None] | None,
) -> str:
    """Supervise upload and download so neither can mask the other's failure."""
    # The SDK event generator closes the socket in its finally block. Own its
    # lifetime here so the supervisor also waits for the closing handshake.
    on_usage = options.on_usage if options is not None else None
    async with (
        _connect_realtime(client, model, options) as connection,
        aclosing(cast(AsyncGenerator[RealtimeEvent], connection.events())) as events,
    ):
        sender = asyncio.create_task(_send_realtime_audio(connection, stream))
        receiver = asyncio.create_task(_receive_realtime_text(events, sender, on_usage))
        try:
            done, _ = await asyncio.wait(
                (sender, receiver), return_when=asyncio.FIRST_COMPLETED
            )
            if sender in done:
                sender.result()
            # SDK event iteration consumes CancelledError. Waiting without
            # forwarding cancellation keeps it on this supervisor; finally
            # explicitly cancels and retrieves both tasks' outcomes.
            await asyncio.wait((receiver,))
            text = receiver.result()
            if on_final is not None:
                on_final(text)
            return text
        finally:
            sender.cancel()
            receiver.cancel()
            await asyncio.gather(sender, receiver, return_exceptions=True)


async def async_transcribe_realtime(
    client: Mistral,
    model: str,
    stream: AsyncIterable[bytes],
    *,
    options: RealtimeTranscriptionOptions | None = None,
    on_final: Callable[[str], None] | None = None,
) -> str:
    """Notify Assist of validated final text before waiting for socket closure."""
    try:
        async with asyncio.timeout(REQUEST_TIMEOUT_MS / 1000):
            return await _transcribe_realtime(client, model, stream, options, on_final)
    except (
        RealtimeTranscriptionException,
        WebSocketException,
        OSError,
        ValueError,
        RuntimeError,
    ) as err:
        classified = _realtime_error(err)
        status, close_code = _transport_debug_codes(err)
        LOGGER.debug(
            "Mistral Realtime STT transport failed for model %s "
            "(kind=%s, error=%s, status=%s, close_code=%s)",
            model,
            classified.kind.value,
            type(err).__name__,
            status,
            close_code,
        )
        raise classified from None


def _optional_string(value: object) -> str | None:
    """Return a non-empty SDK string value, ignoring its UNSET sentinel."""
    return value if isinstance(value, str) and value else None


async def _speech_voice_matches(
    client: Mistral, requested: str, acknowledged: str
) -> bool:
    """Accept an ID/slug pair only when the official voice record links them."""
    if requested == acknowledged:
        return True
    voice = await client.audio.voices.get_async(
        voice_id=requested, timeout_ms=SETUP_TIMEOUT_MS
    )
    aliases = {voice.id}
    if isinstance(voice.slug, str) and voice.slug:
        aliases.add(voice.slug)
    return requested in aliases and acknowledged in aliases


async def _validate_realtime_speech_session(
    client: Mistral,
    model: str,
    voice_id: str,
    output_format: models.SpeechOutputFormat,
    updated: RealtimeSpeechEvent,
) -> str:
    """Validate TTS session acknowledgement and return the safe voice ack mode."""
    if not isinstance(updated, models.RealtimeSpeechSessionUpdated):
        LOGGER.debug(
            "Mistral Realtime TTS session update rejected for model %s "
            "(reason=unexpected_event, event=%s, raw_type=%s, error_code=%s)",
            model,
            type(updated).__name__,
            _safe_event_type(updated),
            _safe_error_code(getattr(updated, "error", None)),
        )
        raise SpeechStreamError("tts_response_invalid")

    session = updated.session
    if session.response_format != output_format:
        LOGGER.debug(
            "Mistral Realtime TTS session update rejected for model %s "
            "(reason=format_mismatch, expected_format=%s, actual_format=%s)",
            model,
            output_format,
            session.response_format,
        )
        raise SpeechStreamError("tts_response_invalid")

    if session.streaming_mode != "responsive":
        LOGGER.debug(
            "Mistral Realtime TTS session update rejected for model %s "
            "(reason=streaming_mode_mismatch, actual_mode=%s)",
            model,
            session.streaming_mode,
        )
        raise SpeechStreamError("tts_response_invalid")

    ack_voice = session.voice
    if session.is_ref_audio:
        # Mistral resolves named-slug presets and saved voices internally into
        # reference audio, returning is_ref_audio=True with no voice string.
        if ack_voice is not None and not isinstance(ack_voice, Unset):
            LOGGER.debug(
                "Mistral Realtime TTS session update rejected for model %s "
                "(reason=ref_audio_voice_conflict, is_ref_audio=True, "
                "voice_present=True)",
                model,
            )
            raise SpeechStreamError("tts_response_invalid")
        return "ref_audio"

    if not isinstance(ack_voice, str) or not ack_voice:
        LOGGER.debug(
            "Mistral Realtime TTS session update rejected for model %s "
            "(reason=voice_missing, is_ref_audio=False, voice_is_null=%s)",
            model,
            ack_voice is None,
        )
        raise SpeechStreamError("tts_response_invalid")

    if not await _speech_voice_matches(client, voice_id, ack_voice):
        LOGGER.debug(
            "Mistral Realtime TTS session update rejected for model %s "
            "(reason=voice_mismatch, is_ref_audio=False)",
            model,
        )
        raise SpeechStreamError("tts_response_invalid")

    return "exact" if ack_voice == voice_id else "alias"


@asynccontextmanager
async def _connect_realtime_speech(
    client: Mistral, model: str, voice_id: str, output_format: models.SpeechOutputFormat
) -> AsyncGenerator[RealtimeSpeechConnection]:
    """Use HA's verified TLS context with the official SDK speech protocol."""
    url, headers = _realtime_url(client, model, "/v1/audio/speech/realtime")
    deadline = asyncio.get_running_loop().time() + SETUP_TIMEOUT_MS / 1000
    async with websocket_connect(
        url,
        additional_headers=headers,
        user_agent_header=client.sdk_configuration.user_agent,
        ssl=get_default_context(),
        open_timeout=SETUP_TIMEOUT_MS / 1000,
        max_queue=1,
    ) as websocket:
        async with asyncio.timeout_at(deadline):
            created = parse_realtime_speech_event(json.loads(await websocket.recv()))
            if not isinstance(created, models.RealtimeSpeechSessionCreated):
                LOGGER.debug(
                    "Mistral Realtime TTS handshake rejected for model %s "
                    "(event=%s, raw_type=%s, error_code=%s)",
                    model,
                    type(created).__name__,
                    _safe_event_type(created),
                    _safe_error_code(getattr(created, "error", None)),
                )
                raise SpeechStreamError("tts_response_invalid")
            connection = RealtimeSpeechConnection(websocket, created.session)
            await connection.update_session(
                voice_id=voice_id,
                response_format=output_format,
                streaming_mode="responsive",
            )
            updated = parse_realtime_speech_event(json.loads(await websocket.recv()))
            voice_ack = await _validate_realtime_speech_session(
                client, model, voice_id, output_format, updated
            )
            LOGGER.debug(
                "Mistral Realtime TTS session ready for model %s "
                "(format=%s, voice_ack=%s)",
                model,
                output_format,
                voice_ack,
            )
        try:
            yield connection
        finally:
            await connection.close()


async def _send_speech_text(
    connection: RealtimeSpeechConnection,
    text: AsyncGenerator[str],
    check_allowed: Callable[[], None] | None = None,
) -> None:
    """Forward bounded deltas verbatim and end exactly one generation."""
    size = 0
    async for delta in text:
        if not isinstance(delta, str):
            LOGGER.debug(
                "Mistral Realtime TTS text delta invalid (type=%s)",
                type(delta).__name__,
            )
            raise SpeechStreamError("tts_response_invalid")
        size += len(delta)
        if size > MAX_TTS_TEXT_LENGTH:
            LOGGER.debug(
                "Mistral Realtime TTS text exceeded limit (%d > %d chars)",
                size,
                MAX_TTS_TEXT_LENGTH,
            )
            raise SpeechStreamError("tts_text_too_long")
        if delta:
            if check_allowed is not None:
                check_allowed()
            await connection.send_text(delta)
    if not size:
        LOGGER.debug("Mistral Realtime TTS text stream was empty")
        raise SpeechStreamError("tts_response_empty")
    if check_allowed is not None:
        check_allowed()
    await connection.end()


@dataclass(slots=True)
class _SpeechAudioBuffer:
    """Coalesce bounded audio without pausing WebSocket control frames.

    The receiver enforces the cumulative 25 MiB output limit before every
    append. A slow HA converter may retain that much audio, but never an
    unbounded queue of provider deltas. Fast readers receive bytes immediately.
    """

    _data: bytearray = field(default_factory=bytearray, repr=False)
    _ready: asyncio.Event = field(default_factory=asyncio.Event, repr=False)

    def put(self, chunk: bytes) -> None:
        """Append already validated audio without blocking protocol reads."""
        self._data.extend(chunk)
        self._ready.set()

    def empty(self) -> bool:
        """Return whether all received bytes have been consumed."""
        return not self._data

    def get_nowait(self) -> bytes:
        """Transfer buffered bytes atomically on the event loop."""
        data, self._data = self._data, bytearray()
        self._ready.clear()
        return bytes(data)

    async def get(self) -> bytes:
        """Wait until the network receiver has audio for Home Assistant."""
        await self._ready.wait()
        return self.get_nowait()


async def _receive_speech_audio(
    connection: RealtimeSpeechConnection,
    sender: asyncio.Task[None],
    queue: _SpeechAudioBuffer,
    on_usage: Callable[[UsageSnapshot], None] | None = None,
) -> None:
    """Require the provider's final event, then close this one-generation socket."""
    size = 0
    deltas = 0
    # The SDK annotates events() as AsyncIterator, but implements an async
    # generator. Own its closure explicitly when we stop at the terminal event.
    events_generator = cast(AsyncGenerator[RealtimeSpeechEvent], connection.events())
    async with aclosing(events_generator) as events:
        async for event in events:
            if isinstance(event, models.RealtimeSpeechError):
                # Internal provider error codes are not HTTP authentication statuses.
                LOGGER.debug(
                    "Mistral Realtime TTS rejected by provider "
                    "(error_code=%s, deltas=%d, bytes=%d)",
                    _safe_error_code(event.error),
                    deltas,
                    size,
                )
                raise RealtimeError("Realtime speech was rejected")
            if isinstance(event, models.SpeechStreamAudioDelta):
                deltas += 1
                chunk = base64.b64decode(event.audio_data, validate=True)
                size += len(chunk)
                if size > MAX_TTS_AUDIO_BYTES:
                    LOGGER.debug(
                        "Mistral Realtime TTS audio exceeded limit "
                        "(%d > %d bytes, deltas=%d)",
                        size,
                        MAX_TTS_AUDIO_BYTES,
                        deltas,
                    )
                    raise SpeechStreamError("tts_audio_too_large")
                if chunk:
                    queue.put(chunk)
            elif isinstance(event, models.SpeechStreamDone):
                if not sender.done():
                    LOGGER.debug(
                        "Mistral Realtime TTS ended before text input finished "
                        "(deltas=%d, bytes=%d)",
                        deltas,
                        size,
                    )
                    raise SpeechStreamError("tts_response_invalid")
                sender.result()
                if on_usage is not None:
                    on_usage(extract_speech_usage(event.usage))
                if not size:
                    LOGGER.debug(
                        "Mistral Realtime TTS finished without audio (deltas=%d)",
                        deltas,
                    )
                    raise SpeechStreamError("tts_response_empty")
                # Match the SDK's speak_stream terminal-event contract. The live
                # endpoint can close TCP after done without a WS close frame.
                # Close from our side, rather than reading beyond the generation.
                await connection.close()
                return
            else:
                LOGGER.debug(
                    "Mistral Realtime TTS unexpected event "
                    "(event=%s, raw_type=%s, deltas=%d, bytes=%d)",
                    type(event).__name__,
                    _safe_event_type(event),
                    deltas,
                    size,
                )
                raise SpeechStreamError("tts_response_invalid")
    # SDK 3.7's event iterator consumes CancelledError. Restore cancellation so
    # the owning request deadline cannot be mistaken for an invalid response.
    current_task = asyncio.current_task()
    if current_task is not None and current_task.cancelling():
        raise asyncio.CancelledError
    LOGGER.debug(
        "Mistral Realtime TTS stream ended without speech.audio.done "
        "(sender_done=%s, deltas=%d, bytes=%d)",
        sender.done(),
        deltas,
        size,
    )
    raise SpeechStreamError("tts_response_invalid")


def _speech_transport_error(err: Exception) -> RealtimeError:
    """Keep close-frame reasons, provider content and credentials private."""
    if isinstance(err, errors.MistralError | errors.NoResponseError | httpx2.HTTPError):
        return RealtimeError("Realtime speech failed", classify_api_error(err))
    cause: BaseException | None = err
    while cause is not None:
        if (
            isinstance(cause, ConnectionClosed)
            and cause.rcvd is not None
            and cause.rcvd.code in (1003, 1007, 1008)
        ):
            return RealtimeError("Realtime speech request was rejected")
        cause = cause.__cause__
    classified = _realtime_error(err)
    return RealtimeError("Realtime speech failed", classified.kind)


@dataclass(frozen=True, slots=True)
class RealtimeSpeechRequest:
    """Validated provider settings and the owned incremental text input."""

    model: str
    voice_id: str
    output_format: models.SpeechOutputFormat
    text: AsyncGenerator[str]
    on_usage: Callable[[UsageSnapshot], None] | None = field(default=None, repr=False)
    check_allowed: Callable[[], None] | None = field(default=None, repr=False)


async def _run_realtime_speech(
    client: Mistral,
    request: RealtimeSpeechRequest,
    queue: _SpeechAudioBuffer,
) -> None:
    """Supervise both directions under a deadline independent of the consumer."""
    try:
        async with asyncio.timeout(REQUEST_TIMEOUT_MS / 1000):
            if request.check_allowed is not None:
                request.check_allowed()
            async with _connect_realtime_speech(
                client, request.model, request.voice_id, request.output_format
            ) as connection:
                sender = asyncio.create_task(
                    _send_speech_text(connection, request.text, request.check_allowed)
                )
                receiver = asyncio.create_task(
                    _receive_speech_audio(connection, sender, queue, request.on_usage)
                )
                try:
                    await asyncio.gather(sender, receiver)
                finally:
                    sender.cancel()
                    receiver.cancel()
                    await asyncio.gather(sender, receiver, return_exceptions=True)
    except RealtimeError:
        raise
    except (binascii.Error, ValueError, TypeError) as err:
        LOGGER.debug(
            "Mistral Realtime TTS payload parse/decode failed for model %s (error=%s)",
            request.model,
            type(err).__name__,
        )
        raise SpeechStreamError("tts_response_invalid") from None
    except Exception as err:
        classified = _speech_transport_error(err)
        status, close_code = _transport_debug_codes(err)
        LOGGER.debug(
            "Mistral Realtime TTS transport failed for model %s "
            "(kind=%s, error=%s, status=%s, close_code=%s)",
            request.model,
            classified.kind.value,
            type(err).__name__,
            status,
            close_code,
        )
        raise classified from None
    finally:
        with suppress(Exception):
            await request.text.aclose()


async def async_stream_speech_request(
    client: Mistral,
    request: RealtimeSpeechRequest,
) -> AsyncGenerator[bytes]:
    """Start bounded speech before the complete text or audio is available."""
    queue = _SpeechAudioBuffer()
    producer = asyncio.create_task(_run_realtime_speech(client, request, queue))
    pending: asyncio.Task[bytes] | None = None
    try:
        while True:
            if producer.done():
                producer.result()
                while not queue.empty():
                    yield queue.get_nowait()
                return
            pending = asyncio.create_task(queue.get())
            await asyncio.wait((producer, pending), return_when=asyncio.FIRST_COMPLETED)
            if producer.done():
                producer.result()
            if pending.done():
                chunk = pending.result()
                pending = None
                yield chunk
            else:
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)
                pending = None
    finally:
        producer.cancel()
        if pending is not None:
            pending.cancel()
        cleanup = asyncio.gather(
            producer,
            *((pending,) if pending is not None else ()),
            return_exceptions=True,
        )
        try:
            await asyncio.shield(cleanup)
        finally:
            # A task cancelled before its first step never enters its own finally.
            with suppress(Exception):
                await request.text.aclose()


def async_stream_speech(
    client: Mistral,
    model: str,
    voice_id: str,
    output_format: models.SpeechOutputFormat,
    text: AsyncGenerator[str],
) -> AsyncGenerator[bytes]:
    """Stream bounded speech using the 5-argument public helper."""
    return async_stream_speech_request(
        client, RealtimeSpeechRequest(model, voice_id, output_format, text)
    )


def _optional_datetime(value: object) -> datetime | None:
    """Return an SDK datetime value, ignoring its UNSET sentinel."""
    return value if isinstance(value, datetime) else None


def _parse_model(
    model: BaseModelCard | FTModelCard,
    *,
    previous_model: MistralModel | None = None,
) -> MistralModel | None:
    """Convert a generated SDK model card into stable integration metadata."""
    if isinstance(model, FTModelCard) and model.archived:
        return None

    capabilities = model.capabilities
    transcription = (
        model.audio_transcription_capabilities
        if isinstance(model, BaseModelCard)
        else None
    )
    speech = (
        model.audio_speech_capabilities if isinstance(model, BaseModelCard) else None
    )

    transcription_modes: tuple[str, ...] | None = None
    transcription_context_bias: bool | None = None
    transcription_languages: tuple[str, ...] | None = None
    if isinstance(transcription, models.AudioTranscriptionCapabilities):
        if transcription.modes is not None:
            transcription_modes = tuple(transcription.modes)
        # The SDK defaults omitted context_bias to False; inspect fields set by
        # the provider so an omitted or null value remains unknown.
        if "context_bias" in transcription.model_fields_set and isinstance(
            transcription.context_bias, bool
        ):
            transcription_context_bias = transcription.context_bias
        # Distinguish omitted/null (unknown) from explicit [] (cannot set language)
        # and malformed non-empty lists (preserve prior restrictions or fail closed).
        if "languages" in transcription.model_fields_set:
            parsed_languages, malformed = parse_provider_language_list(
                transcription.languages
            )
            if malformed:
                LOGGER.debug(
                    "Ignoring malformed Mistral transcription language list "
                    "for model %s",
                    model.id,
                )
                transcription_languages = (
                    previous_model.audio_transcription_languages
                    if previous_model is not None
                    else ()
                )
            else:
                transcription_languages = parsed_languages

    return MistralModel(
        id=model.id,
        name=_optional_string(model.name),
        description=_optional_string(model.description),
        aliases=tuple(alias for alias in model.aliases or [] if alias),
        completion_chat=bool(capabilities.completion_chat),
        audio_transcription=bool(capabilities.audio_transcription),
        audio_transcription_realtime=bool(capabilities.audio_transcription_realtime),
        audio_transcription_modes=transcription_modes,
        audio_transcription_context_bias=transcription_context_bias,
        audio_transcription_languages=transcription_languages,
        audio_speech=bool(capabilities.audio_speech),
        audio_speech_modes=(
            tuple(speech.modes)
            if isinstance(speech, models.AudioSpeechCapabilities)
            and speech.modes is not None
            else None
        ),
        audio_speech_formats=(
            tuple(speech.response_formats)
            if isinstance(speech, models.AudioSpeechCapabilities)
            and speech.response_formats is not None
            else None
        ),
        function_calling=bool(capabilities.function_calling),
        reasoning=bool(capabilities.reasoning),
        vision=bool(capabilities.vision),
        ocr=bool(capabilities.ocr),
        max_context_length=model.max_context_length,
        default_temperature=(
            model.default_model_temperature
            if isinstance(model.default_model_temperature, float | int)
            else None
        ),
        deprecation=_optional_datetime(model.deprecation),
        replacement_model=_optional_string(model.deprecation_replacement_model),
    )


async def async_get_models(
    client: Mistral,
    *,
    previous_models: Sequence[MistralModel] | None = None,
) -> list[MistralModel]:
    """Return non-archived models with their authoritative usage capabilities."""
    response = await client.models.list_async(timeout_ms=SETUP_TIMEOUT_MS)
    if response is None or not isinstance(response.data, list):
        raise MalformedModelListError("Mistral model list response omitted data")
    parsed_models: list[MistralModel] = []
    parsed_ids: set[str] = set()
    previous_by_id = {model.id.casefold(): model for model in (previous_models or ())}
    malformed_ids: list[str] = []
    unrecognized_cards = 0

    for provider_model in response.data:
        if not isinstance(provider_model, BaseModelCard | FTModelCard):
            unrecognized_cards += 1
            if isinstance(provider_model, UnknownModelListData) and isinstance(
                provider_model.raw, dict
            ):
                raw_id = provider_model.raw.get("id")
                if isinstance(raw_id, str) and raw_id.strip():
                    malformed_ids.append(raw_id.strip())
            LOGGER.debug(
                "Ignoring an unsupported Mistral model-card variant: %s",
                type(provider_model).__name__,
            )
            continue
        previous_model = previous_by_id.get(provider_model.id.casefold())
        if previous_model is not None and previous_model.superseded_id:
            previous_model = None
        if (
            model := _parse_model(provider_model, previous_model=previous_model)
        ) is not None:
            parsed_models.append(model)
            parsed_ids.add(model.id.casefold())

    if unrecognized_cards > 0 and not parsed_models:
        raise MalformedModelListError(
            "Mistral model list contained unsupported model cards and no usable models"
        )

    # Freshly parsed model IDs and aliases always take precedence over retained
    # metadata from malformed cards, and stale positive context_bias flags are
    # downgraded to unknown so vocabulary hints are never sent unconfirmed.
    fresh_claimed = parsed_ids | {
        alias.casefold() for model in parsed_models for alias in model.aliases
    }
    retained_ids: set[str] = set()
    for malformed_id in malformed_ids:
        folded = malformed_id.casefold()
        if folded in parsed_ids or folded in retained_ids:
            continue
        previous = previous_by_id.get(folded)
        if previous is not None:
            retained_aliases = tuple(
                alias
                for alias in previous.aliases
                if alias.casefold() not in fresh_claimed
            )
            id_superseded = previous.superseded_id or folded in fresh_claimed
            if id_superseded and not retained_aliases:
                continue
            retained_context_bias = (
                False if previous.audio_transcription_context_bias is False else None
            )
            parsed_models.append(
                replace(
                    previous,
                    aliases=retained_aliases,
                    audio_transcription_context_bias=retained_context_bias,
                    retained_from_malformed=True,
                    superseded_id=id_superseded,
                )
            )
            retained_ids.add(folded)

    return sorted(parsed_models, key=lambda model: model.id.casefold())


async def async_get_voices(client: Mistral) -> list[MistralVoice]:
    """Return preset and custom TTS voices available to the account."""
    voices: dict[str, MistralVoice] = {}
    page_token: str | None = None
    seen_tokens: set[str] = set()
    received = 0
    while received < MAX_VOICES:
        response = await client.audio.voices.search_async(
            page_size=min(VOICE_LIST_PAGE_SIZE, MAX_VOICES - received),
            page_token=page_token,
            type_="all",
            timeout_ms=SETUP_TIMEOUT_MS,
        )
        if response is None or not response.result.data:
            break
        for voice in response.result.data[: MAX_VOICES - received]:
            if voice.id and voice.name:
                voices.setdefault(
                    voice.id,
                    MistralVoice(
                        id=voice.id,
                        name=voice.name,
                        languages=tuple(voice.languages or []),
                    ),
                )
        received += len(response.result.data)
        page_token = _optional_string(response.result.next_page_token)
        if page_token is None or page_token in seen_tokens:
            break
        seen_tokens.add(page_token)

    return sorted(voices.values(), key=lambda voice: (voice.name.casefold(), voice.id))


async def async_start_image_generation(
    client: Mistral, model: str, prompt: str, image_urls: list[str]
) -> ImageGenerationSources:
    """Return only generated files and structured image-tool result URLs."""
    ensure_usage_sanitization_hook(client)
    content: list[models.MessageInputContentChunks] = [models.TextChunk(text=prompt)]
    content.extend(models.ImageURLChunk(image_url=url) for url in image_urls)
    inputs: list[models.InputEntries] = [
        models.MessageInputEntry(role="user", content=content)
    ]
    response = await client.beta.conversations.start_async(
        inputs=inputs,
        instructions=(
            "Generate exactly one image with the image_generation tool from the "
            "user's request. Use supplied images as visual references."
        ),
        model=model,
        tools=[models.ImageGenerationTool()],
        completion_args=models.CompletionArgs(max_tokens=IMAGE_MAX_TOKENS),
        store=False,
        retries=None,
        timeout_ms=REQUEST_TIMEOUT_MS,
    )

    file_ids: list[str] = []
    seen: set[str] = set()
    urls: dict[str, None] = {}
    for output in response.outputs:
        if isinstance(output, models.ToolExecutionEntry):
            url = _image_tool_result_url(output)
            if url is not None:
                urls[url] = None
            continue
        if not isinstance(output, models.MessageOutputEntry) or not isinstance(
            output.content, list
        ):
            continue
        for chunk in output.content:
            if (
                isinstance(chunk, models.ToolFileChunk)
                and chunk.tool == "image_generation"
                and chunk.file_id
                and chunk.file_id not in seen
            ):
                seen.add(chunk.file_id)
                file_ids.append(chunk.file_id)
    return ImageGenerationSources(
        file_ids=tuple(file_ids),
        urls=tuple(urls),
        usage=extract_chat_usage(getattr(response, "usage", None)),
    )


def _image_tool_result_url(output: models.ToolExecutionEntry) -> str | None:
    """Ignore assistant links, other tools and malformed result metadata."""
    if output.name != "image_generation" or not output.info:
        return None
    result = output.info.get("result")
    if isinstance(result, str):
        try:
            result = json.loads(result)
        except ValueError:
            return None
    if isinstance(result, dict):
        url = result.get("url")
        if isinstance(url, str) and url:
            return url
    return None


def _image_download_url(value: str) -> httpx2.URL:
    """Restrict tool URLs to HTTPS provider storage with no embedded identity."""
    if any(char.isspace() or ord(char) < 32 for char in value) or "\\" in value:
        raise ImageDownloadError
    try:
        parsed = urlsplit(value)
        if (
            parsed.scheme != "https"
            or parsed.username is not None
            or parsed.password is not None
            or parsed.port not in (None, 443)
            or parsed.fragment
            or not parsed.path.startswith("/")
        ):
            raise ImageDownloadError
        host = parsed.hostname or ""
        azure_blob = re.fullmatch(r"[a-z0-9]{3,24}\.blob\.core\.windows\.net", host)
        if host != "files.mistral.ai" and not (
            azure_blob and parse_qs(parsed.query).get("sig")
        ):
            raise ImageDownloadError
        return httpx2.URL(value)
    except ValueError, httpx2.InvalidURL:
        raise ImageDownloadError from None


async def async_download_image_url(client: Mistral, url: str) -> httpx2.Response:
    """Stream approved storage without SDK auth, default headers or cookies."""
    request = httpx2.Request(
        "GET",
        _image_download_url(url),
        headers={"Accept-Encoding": "identity"},
        extensions={"timeout": httpx2.Timeout(REQUEST_TIMEOUT_MS / 1000).as_dict()},
    )
    # Every integration client uses HA's HTTPX2 transport or the account-owned
    # compatibility transport. A standalone Request avoids merging credentials
    # and cookies; auth=None also disables client-level authentication.
    transport = cast(httpx2.AsyncClient, client.sdk_configuration.async_client)
    try:
        return await transport.send(
            request, stream=True, auth=None, follow_redirects=False
        )
    except httpx2.TimeoutException:
        raise ImageDownloadError(ApiErrorKind.TIMEOUT) from None
    except httpx2.RequestError:
        raise ImageDownloadError(ApiErrorKind.CONNECTION) from None


async def async_download_image_file(client: Mistral, file_id: str) -> httpx2.Response:
    """Open a streaming response for one generated image file."""
    return await client.files.download_async(
        file_id=file_id,
        http_headers={"Accept-Encoding": "identity"},
        timeout_ms=REQUEST_TIMEOUT_MS,
    )


async def async_delete_generated_file(client: Mistral, file_id: str) -> bool:
    """Attempt provider deletion and report its explicit confirmation."""
    response = await client.files.delete_async(
        file_id=file_id, timeout_ms=SETUP_TIMEOUT_MS
    )
    return response.deleted and response.id == file_id


async def async_validate_api_key(
    hass: HomeAssistant, api_key: str, region: str
) -> list[MistralModel]:
    """Validate an API key and return available model metadata."""
    resources = await async_create_client(hass, api_key, region)
    try:
        return await async_get_models(resources.client)
    finally:
        await async_close_client(hass, resources)

"""Exercise the connection adapter with the socket as the only mocked boundary."""

import asyncio
import base64
import json
import logging
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock

import pytest
from mistralai.client.models import Security

from custom_components.mistral_conversation.api import (
    RealtimeTranscriptionOptions,
    async_transcribe_realtime,
)
from custom_components.mistral_conversation.const import (
    REALTIME_STT_MODEL,
    ApiErrorKind,
)
from custom_components.mistral_conversation.errors import RealtimeError

from .test_realtime import Socket, audio


@pytest.fixture
def transport(monkeypatch):
    """Provide a real configuration and a mocked, context-managed WebSocket."""
    socket = Socket()
    socket.connect_delay = 0
    socket.recv = AsyncMock(
        return_value=json.dumps(
            {
                "type": "session.created",
                "session": {
                    "request_id": "test-request",
                    "model": REALTIME_STT_MODEL,
                    "audio_format": {"encoding": "pcm_s16le", "sample_rate": 16000},
                },
            }
        )
    )
    created = socket.recv.return_value
    updated = json.loads(created)
    updated["type"] = "session.updated"
    updated["session"]["target_streaming_delay_ms"] = 720
    socket.recv.side_effect = [created, json.dumps(updated)]
    client = MagicMock()
    client.sdk_configuration.get_server_details.return_value = (
        "https://api.mistral.ai",
        {},
    )
    client.sdk_configuration.security = Security(api_key="test-api-key")
    client.sdk_configuration.user_agent = "test-agent"
    calls = []

    @asynccontextmanager
    async def connect(url, **kwargs):
        calls.append((url, kwargs))
        await asyncio.sleep(socket.connect_delay)
        try:
            yield socket
        finally:
            await socket.close()

    monkeypatch.setattr(
        "custom_components.mistral_conversation.api.websocket_connect", connect
    )
    return client, socket, calls


async def test_transport_uses_verified_tls_and_sdk_messages(transport):
    client, socket, calls = transport
    result = await async_transcribe_realtime(client, REALTIME_STT_MODEL, audio(b"ab"))
    assert result == "Hello"
    url, kwargs = calls[0]
    assert (
        url
        == f"wss://api.mistral.ai/v1/audio/transcriptions/realtime?model={REALTIME_STT_MODEL}"
    )
    assert kwargs["ssl"].check_hostname
    assert kwargs["additional_headers"]["Authorization"] == "Bearer test-api-key"
    assert socket.sent[0]["type"] == "session.update"
    assert socket.sent[0]["session"]["audio_format"] == {
        "encoding": "pcm_s16le",
        "sample_rate": 16000,
    }
    assert "language" not in socket.sent[0]["session"]
    assert socket.sent[0]["session"]["target_streaming_delay_ms"] == 720
    assert socket.closed


@pytest.mark.parametrize(
    "model",
    [
        "voxtral-mini-transcribe-realtime-3-1",
        "voxtral-mini-transcribe-realtime-3-0",
        "voxtral-mini-transcribe-realtime-3",
        "voxtral-mini-transcribe-realtime-2602",
        "voxtral-mini-realtime-2602",
        "voxtral-mini-realtime-latest",
        "voxtral-mini-transcribe-realtime-latest",
        "VOXTRAL-MINI-TRANSCRIBE-REALTIME-3-0",
    ],
)
async def test_known_voxtral_models_request_streaming_delay(transport, model):
    """Documented Voxtral Realtime models opt into the 720 ms streaming delay."""
    client, socket, _ = transport
    handshake = json.loads(socket.recv.return_value)
    handshake["session"]["model"] = model
    updated = {
        **handshake,
        "type": "session.updated",
        "session": {**handshake["session"], "target_streaming_delay_ms": 720},
    }
    socket.recv.side_effect = [json.dumps(handshake), json.dumps(updated)]
    assert await async_transcribe_realtime(client, model, audio(b"ab")) == "Hello"
    assert socket.sent[0]["session"]["target_streaming_delay_ms"] == 720
    assert socket.closed


@pytest.mark.parametrize(
    "model",
    [
        "custom-realtime-model",
        "ft:custom-realtime",
    ],
)
async def test_other_models_keep_provider_streaming_delay(transport, model):
    """Unknown and custom models keep their provider streaming delay defaults."""
    client, socket, _ = transport
    handshake = json.loads(socket.recv.return_value)
    handshake["session"]["model"] = model
    updated = {**handshake, "type": "session.updated"}
    socket.recv.side_effect = [json.dumps(handshake), json.dumps(updated)]
    assert await async_transcribe_realtime(client, model, audio(b"ab")) == "Hello"
    assert "target_streaming_delay_ms" not in socket.sent[0]["session"]
    assert socket.closed


@pytest.mark.parametrize("delay", [480, None, "missing"])
async def test_unconfirmed_streaming_delay_rejects_audio(transport, delay):
    """Validate the requested session configuration before sending PCM."""
    client, socket, _ = transport
    created = socket.recv.return_value
    updated = json.loads(created)
    updated["type"] = "session.updated"
    if delay != "missing":
        updated["session"]["target_streaming_delay_ms"] = delay
    socket.recv.side_effect = [created, json.dumps(updated)]
    with pytest.raises(RealtimeError, match="configuration"):
        await async_transcribe_realtime(client, REALTIME_STT_MODEL, audio(b"ab"))
    assert [message["type"] for message in socket.sent] == ["session.update"]
    assert socket.closed


@pytest.mark.parametrize("remainder_size", [0, 378])
async def test_realtime_coalesces_pcm_during_capture(transport, remainder_size):
    """Full frames reach the wire during capture and any tail precedes flush."""
    client, socket, _ = transport
    first = b"a" * 800
    second = b"b" * 2400
    partial = b"c" * 250
    oversized = b"d" * (6400 - len(partial) + remainder_size)
    pcm = first + second + partial + oversized

    def appends():
        return [
            base64.b64decode(message["audio"])
            for message in socket.sent
            if message["type"] == "input_audio.append"
        ]

    async def captured_audio():
        yield first
        yield b""
        assert not appends()
        yield second
        assert appends() == [pcm[:3200]]
        yield partial
        yield oversized
        assert appends() == [pcm[:3200], pcm[3200:6400], pcm[6400:9600]]
        assert not socket.finished.is_set()

    assert (
        await async_transcribe_realtime(client, REALTIME_STT_MODEL, captured_audio())
        == "Hello"
    )
    expected_frames = [pcm[index : index + 3200] for index in range(0, len(pcm), 3200)]
    assert [message["type"] for message in socket.sent] == [
        "session.update",
        *(["input_audio.append"] * len(expected_frames)),
        "input_audio.flush",
        "input_audio.end",
    ]
    assert appends() == expected_frames


async def test_realtime_checks_input_limit_before_sending_overflow(
    transport, monkeypatch
):
    """A chunk that would complete a frame past the limit is rejected in full."""
    client, socket, _ = transport
    monkeypatch.setattr(
        "custom_components.mistral_conversation.api.MAX_STT_AUDIO_BYTES", 6400
    )
    frame = b"a" * 3200

    with pytest.raises(RealtimeError, match="local size limit"):
        await async_transcribe_realtime(
            client, REALTIME_STT_MODEL, audio(frame + b"ab", b"c" * 3199)
        )

    assert [message["type"] for message in socket.sent] == [
        "session.update",
        "input_audio.append",
    ]
    assert base64.b64decode(socket.sent[1]["audio"]) == frame
    assert socket.closed


@pytest.mark.parametrize("acknowledged", ["fr", "en", None, "missing"])
async def test_realtime_language_acknowledged_before_audio(transport, acknowledged):
    """SDK serialization pins the language; missing or changed settings fail closed."""
    client, socket, _ = transport
    created = socket.recv.return_value
    updated = json.loads(created)
    updated["type"] = "session.updated"
    updated["session"]["target_streaming_delay_ms"] = 720
    if acknowledged != "missing":
        updated["session"]["language"] = acknowledged
    socket.recv.side_effect = [created, json.dumps(updated)]
    if acknowledged == "fr":
        assert (
            await async_transcribe_realtime(
                client,
                REALTIME_STT_MODEL,
                audio(b"ab"),
                options=RealtimeTranscriptionOptions(language="fr"),
            )
            == "Hello"
        )
        assert socket.audio_sent.is_set()
    else:
        with pytest.raises(RealtimeError, match="configuration"):
            await async_transcribe_realtime(
                client,
                REALTIME_STT_MODEL,
                audio(b"ab"),
                options=RealtimeTranscriptionOptions(language="fr"),
            )
        assert [message["type"] for message in socket.sent] == ["session.update"]
        assert not socket.audio_sent.is_set()
    assert socket.sent[0]["session"]["language"] == "fr"
    assert socket.sent[0]["session"]["target_streaming_delay_ms"] == 720
    assert socket.closed


async def test_realtime_context_bias_sent_before_audio_and_never_logged(
    transport, caplog
):
    """Vocabulary hints serialize via the SDK before audio and never appear in logs."""
    client, socket, _ = transport
    secret_terms = ("Klara Moreau", "Café-Théâtre")
    created = socket.recv.return_value
    updated = json.loads(created)
    updated["type"] = "session.updated"
    updated["session"]["target_streaming_delay_ms"] = 720
    updated["session"]["language"] = "fr"
    socket.recv.side_effect = [created, json.dumps(updated)]

    with caplog.at_level(
        logging.DEBUG, logger="custom_components.mistral_conversation"
    ):
        result = await async_transcribe_realtime(
            client,
            REALTIME_STT_MODEL,
            audio(b"ab"),
            options=RealtimeTranscriptionOptions(
                language="fr", context_bias=secret_terms
            ),
        )

    assert result == "Hello"
    assert [message["type"] for message in socket.sent] == [
        "session.update",
        "input_audio.append",
        "input_audio.flush",
        "input_audio.end",
    ]
    assert socket.sent[0]["session"]["context_bias"] == list(secret_terms)
    assert socket.sent[0]["session"]["language"] == "fr"
    assert socket.sent[0]["session"]["target_streaming_delay_ms"] == 720
    assert "vocabulary_count=2" in caplog.text
    for term in secret_terms:
        assert term not in caplog.text
    assert socket.closed


async def test_realtime_omits_context_bias_when_empty(transport, caplog):
    """Empty or absent context_bias is omitted from the session.update payload."""
    client, socket, _ = transport
    with caplog.at_level(
        logging.DEBUG, logger="custom_components.mistral_conversation"
    ):
        assert (
            await async_transcribe_realtime(
                client,
                REALTIME_STT_MODEL,
                audio(b"ab"),
                options=RealtimeTranscriptionOptions(context_bias=()),
            )
            == "Hello"
        )
    assert "context_bias" not in socket.sent[0]["session"]
    assert "vocabulary_count=0" in caplog.text
    assert socket.closed


async def test_realtime_provider_error_never_leaks_echoed_vocabulary(transport, caplog):
    """Rejected biased Realtime sessions keep echoed vocabulary out of logs/errors."""
    client, socket, _ = transport
    secret = "Secret-Realtime-Phrase-42"
    created = socket.recv.return_value
    socket.recv.side_effect = [
        created,
        json.dumps(
            {
                "type": "error",
                "error": {"code": 422, "message": f"Invalid bias term {secret}"},
            }
        ),
    ]
    with (
        caplog.at_level(logging.DEBUG, logger="custom_components.mistral_conversation"),
        pytest.raises(RealtimeError) as caught,
    ):
        await async_transcribe_realtime(
            client,
            REALTIME_STT_MODEL,
            audio(b"ab"),
            options=RealtimeTranscriptionOptions(context_bias=(secret,)),
        )
    assert secret not in str(caught.value)
    assert secret not in caplog.text
    assert [message["type"] for message in socket.sent] == ["session.update"]
    assert socket.closed


async def test_realtime_unrecognized_event_type_never_logged_verbatim(
    transport, caplog
):
    """Unrecognized lowercase event type names are redacted as <unrecognized>."""
    client, socket, _ = transport
    secret_event_type = "secret_household_term"
    created = socket.recv.return_value
    socket.recv.side_effect = [
        created,
        json.dumps({"type": secret_event_type}),
    ]
    with (
        caplog.at_level(logging.DEBUG, logger="custom_components.mistral_conversation"),
        pytest.raises(RealtimeError, match="configuration"),
    ):
        await async_transcribe_realtime(client, REALTIME_STT_MODEL, audio(b"ab"))
    assert "raw_type=<unrecognized>" in caplog.text
    assert secret_event_type not in caplog.text


@pytest.mark.parametrize(
    "handshake", ["broken-json", "[]", '{"type":"transcription.done"}']
)
async def test_invalid_handshake_closes_socket(transport, handshake):
    client, socket, _ = transport
    socket.recv.side_effect = None
    socket.recv.return_value = handshake
    with pytest.raises(RealtimeError):
        await async_transcribe_realtime(client, REALTIME_STT_MODEL, audio(b"ab"))
    assert socket.closed
    assert not socket.sent


@pytest.mark.parametrize("cancel", [False, True])
async def test_handshake_timeout_or_cancel_closes_socket(
    transport, monkeypatch, cancel
):
    client, socket, _ = transport
    started = asyncio.Event()

    async def stalled():
        started.set()
        await asyncio.Event().wait()

    socket.recv.side_effect = stalled
    monkeypatch.setattr(
        "custom_components.mistral_conversation.api.SETUP_TIMEOUT_MS", 20
    )
    task = asyncio.create_task(
        async_transcribe_realtime(client, REALTIME_STT_MODEL, audio(b"ab"))
    )
    await started.wait()
    if cancel:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        with pytest.raises(RealtimeError) as caught:
            await task
        assert caught.value.kind is ApiErrorKind.TIMEOUT
    assert socket.closed
    assert not socket.sent


async def test_reject_insecure_endpoint(transport):
    client, socket, calls = transport
    client.sdk_configuration.get_server_details.return_value = (
        "http://api.mistral.ai",
        {},
    )
    with pytest.raises(RealtimeError, match="secure"):
        await async_transcribe_realtime(client, REALTIME_STT_MODEL, audio(b"ab"))
    assert not calls
    assert not socket.sent


async def test_opening_and_handshake_share_timeout(transport, monkeypatch):
    client, socket, _ = transport
    socket.connect_delay = 0.03
    original_handshake = socket.recv.return_value

    async def delayed_handshake():
        await asyncio.sleep(0.03)
        return original_handshake

    socket.recv.side_effect = delayed_handshake
    monkeypatch.setattr(
        "custom_components.mistral_conversation.api.SETUP_TIMEOUT_MS", 50
    )
    with pytest.raises(RealtimeError) as caught:
        await async_transcribe_realtime(client, REALTIME_STT_MODEL, audio(b"ab"))
    assert caught.value.kind is ApiErrorKind.TIMEOUT
    assert socket.closed
    assert not socket.sent


@pytest.mark.parametrize(
    "ack",
    [
        {
            "type": "session.updated",
            "session": {
                "request_id": "test-request",
                "model": REALTIME_STT_MODEL,
                "audio_format": {"encoding": "pcm_s16le", "sample_rate": 24000},
            },
        },
        {"type": "error", "error": {"code": 422, "message": "invalid configuration"}},
    ],
)
async def test_session_configuration_must_be_acknowledged_before_audio(transport, ack):
    client, socket, _ = transport
    created = socket.recv.return_value
    socket.recv.side_effect = [created, json.dumps(ack)]
    with pytest.raises(RealtimeError, match="configuration"):
        await async_transcribe_realtime(client, REALTIME_STT_MODEL, audio(b"ab"))
    assert [message["type"] for message in socket.sent] == ["session.update"]
    assert socket.closed


async def test_session_configuration_ack_has_setup_deadline(transport, monkeypatch):
    client, socket, _ = transport
    created = socket.recv.return_value
    calls = 0

    async def recv():
        nonlocal calls
        calls += 1
        if calls == 1:
            return created
        await asyncio.Event().wait()

    socket.recv.side_effect = recv
    monkeypatch.setattr(
        "custom_components.mistral_conversation.api.SETUP_TIMEOUT_MS", 20
    )
    with pytest.raises(RealtimeError) as error:
        await async_transcribe_realtime(client, REALTIME_STT_MODEL, audio(b"ab"))
    assert error.value.kind is ApiErrorKind.TIMEOUT
    assert [message["type"] for message in socket.sent] == ["session.update"]
    assert socket.closed


async def test_stt_debug_logs_record_safe_failure_metadata(transport, caplog):
    """STT session rejections log safe metadata without provider error text."""
    client, socket, _ = transport
    created = socket.recv.return_value
    socket.recv.side_effect = [
        created,
        json.dumps(
            {"type": "error", "error": {"code": 422, "message": "private-detail"}}
        ),
    ]
    with (
        caplog.at_level(logging.DEBUG, logger="custom_components.mistral_conversation"),
        pytest.raises(RealtimeError, match="configuration"),
    ):
        await async_transcribe_realtime(client, REALTIME_STT_MODEL, audio(b"ab"))
    assert "reason=unexpected_event" in caplog.text
    assert "error_code=422" in caplog.text
    assert "private-detail" not in caplog.text


async def test_realtime_stt_resolves_context_bias_after_session_created(transport):
    """Dynamic bias callback runs after session.created and before session.update."""
    client, socket, _ = transport
    created = socket.recv.return_value
    handshake = json.loads(created)
    updated = json.dumps(
        {
            **handshake,
            "type": "session.updated",
            "session": {
                **handshake["session"],
                "language": "fr",
                "target_streaming_delay_ms": 720,
            },
        }
    )
    events: list[str] = []
    calls = 0

    async def recv():
        nonlocal calls
        calls += 1
        if calls == 1:
            events.append("session.created")
            return created
        return updated

    socket.recv.side_effect = recv

    def resolve_bias():
        events.append("resolve_bias")
        return ("Klara Moreau",)

    text = await async_transcribe_realtime(
        client,
        REALTIME_STT_MODEL,
        audio(b"ab"),
        options=RealtimeTranscriptionOptions(
            language="fr",
            resolve_context_bias=resolve_bias,
        ),
    )
    assert text == "Hello"
    assert events == ["session.created", "resolve_bias"]
    updates = [m for m in socket.sent if m["type"] == "session.update"]
    assert updates[0]["session"]["context_bias"] == ["Klara Moreau"]

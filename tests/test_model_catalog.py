"""Model endpoint decisions with discovered, legacy and custom identifiers."""

from dataclasses import replace

import pytest

from custom_components.mistral_conversation.const import (
    LEGACY_REALTIME_STT_MODEL,
    REALTIME_STT_MODEL,
    MistralModel,
)
from custom_components.mistral_conversation.model_catalog import (
    resolve_transcription_transport,
    resolve_vocabulary_support,
    speech_model_error,
)


@pytest.mark.parametrize(
    ("known", "mode", "modes", "formats", "expected"),
    [
        (False, "realtime", (), (), None),
        (True, "standard", ("offline", "realtime"), ("mp3", "wav"), None),
        (True, "realtime", ("realtime",), None, None),
        (True, "realtime", None, None, None),
        (True, "standard", ("realtime",), None, "model_no_synthesis_mode"),
        (True, "realtime", ("offline",), None, "model_no_synthesis_mode"),
        (True, "realtime", (), None, "model_no_synthesis_mode"),
        (True, "realtime", None, (), "tts_format_unsupported"),
        (True, "realtime", None, ("wav",), "tts_format_unsupported"),
        (False, "invalid", None, None, "tts_option_invalid"),
    ],
)
def test_speech_mode_and_format_metadata(known, mode, modes, formats, expected):
    """Only explicit metadata restricts a discovered speech model."""
    model = MistralModel(
        id="test-speech",
        audio_speech=True,
        audio_speech_modes=modes,
        audio_speech_formats=formats,
    )
    assert speech_model_error(model, known, mode, "mp3") == expected


@pytest.mark.parametrize(
    ("model_id", "expected"),
    [
        (REALTIME_STT_MODEL, "realtime"),
        (LEGACY_REALTIME_STT_MODEL, "realtime"),
        ("voxtral-mini-realtime-2602", "realtime"),
        ("voxtral-mini-realtime-latest", "realtime"),
        ("voxtral-mini-transcribe-realtime-3-0", "realtime"),
        ("voxtral-mini-transcribe-3-1", "batch"),
        ("voxtral-small-transcribe-3-1", "batch"),
        ("voxtral-mini-transcribe-realtime-3", "realtime"),
        ("voxtral-mini-transcribe-realtime-latest", "realtime"),
        ("VOXTRAL-MINI-TRANSCRIBE-REALTIME-3", "realtime"),
        ("voxtral-mini-transcribe-3-0", "batch"),
        ("voxtral-small-transcribe-3", "batch"),
        ("voxtral-mini-latest", "batch"),
        ("custom-realtime-model", "batch"),
        ("ft:custom-model", "batch"),
    ],
)
def test_automatic_undiscovered_model_transport(model_id, expected):
    """Only documented Realtime IDs change the legacy batch fallback."""
    assert (
        resolve_transcription_transport(MistralModel(id=model_id), False, "auto")
        == expected
    )


@pytest.mark.parametrize("mode", ["batch", "realtime"])
def test_custom_model_can_select_transport(mode):
    """A custom ID does not have to follow Mistral's naming convention."""
    assert (
        resolve_transcription_transport(MistralModel(id="ft:voice"), False, mode)
        == mode
    )


@pytest.mark.parametrize(
    ("batch", "realtime", "mode", "expected"),
    [
        (True, False, "auto", "batch"),
        (False, True, "auto", "realtime"),
        (True, True, "auto", "realtime"),
        (True, True, "batch", "batch"),
        (True, True, "realtime", "realtime"),
    ],
)
def test_discovered_capabilities_take_precedence(batch, realtime, mode, expected):
    """Provider capabilities override even a documented ID's transport hint."""
    model = replace(
        MistralModel(id=REALTIME_STT_MODEL),
        audio_transcription=batch,
        audio_transcription_realtime=realtime,
    )
    assert resolve_transcription_transport(model, True, mode) == expected


@pytest.mark.parametrize(
    ("batch", "realtime", "mode"),
    [
        (False, False, "auto"),
        (True, False, "realtime"),
        (False, True, "batch"),
        (False, False, "batch"),
        (True, True, "invalid"),
    ],
)
def test_known_incompatible_models_and_invalid_modes_fail_closed(batch, realtime, mode):
    model = MistralModel(
        id="known", audio_transcription=batch, audio_transcription_realtime=realtime
    )
    with pytest.raises(ValueError):
        resolve_transcription_transport(model, True, mode)


@pytest.mark.parametrize("region", ["global", "eu", "us"])
@pytest.mark.parametrize(
    ("model", "known", "transport", "expected"),
    [
        (
            MistralModel(
                id="voxtral-mini-transcribe-3-1",
                audio_transcription=True,
                audio_transcription_modes=("offline",),
                audio_transcription_context_bias=True,
            ),
            True,
            "batch",
            "supported",
        ),
        (
            MistralModel(
                id="voxtral-mini-transcribe-realtime-3-1",
                audio_transcription_realtime=True,
                audio_transcription_modes=("realtime",),
                audio_transcription_context_bias=True,
            ),
            True,
            "realtime",
            "supported",
        ),
        (
            MistralModel(
                id="voxtral-both",
                audio_transcription=True,
                audio_transcription_realtime=True,
                audio_transcription_modes=None,
                audio_transcription_context_bias=True,
            ),
            True,
            "batch",
            "supported",
        ),
        (
            MistralModel(
                id="voxtral-offline-only",
                audio_transcription=True,
                audio_transcription_realtime=True,
                audio_transcription_modes=("offline",),
                audio_transcription_context_bias=True,
            ),
            True,
            "realtime",
            "unsupported",
        ),
        (
            MistralModel(
                id="voxtral-no-rt-flag",
                audio_transcription=True,
                audio_transcription_realtime=False,
                audio_transcription_context_bias=True,
            ),
            True,
            "realtime",
            "unsupported",
        ),
        (
            MistralModel(
                id="voxtral-explicit-false",
                audio_transcription=True,
                audio_transcription_modes=("offline",),
                audio_transcription_context_bias=False,
            ),
            True,
            "batch",
            "unsupported",
        ),
        (
            MistralModel(
                id="voxtral-omitted",
                audio_transcription=True,
                audio_transcription_modes=("offline",),
                audio_transcription_context_bias=None,
            ),
            True,
            "batch",
            "unknown",
        ),
        (
            MistralModel(id="voxtral-mini-transcribe-realtime-3-1"),
            False,
            "realtime",
            "unknown",
        ),
        (
            MistralModel(id="ft:custom-stt"),
            False,
            "batch",
            "unknown",
        ),
    ],
)
def test_vocabulary_support_tri_state(model, known, transport, region, expected):
    """Discovered context_bias governs support on Global, EU and US endpoints."""
    assert resolve_vocabulary_support(model, known, transport, region) == expected


def test_vocabulary_support_fallbacks_respect_explicit_negative_mode_and_region():
    """Verified fallbacks never override explicit refusal or cross modes/regions."""
    fallbacks = frozenset({("voxtral-alias", "batch", "global")})

    explicit_false = MistralModel(
        id="voxtral-exact",
        aliases=("voxtral-alias",),
        audio_transcription=True,
        audio_transcription_context_bias=False,
    )
    assert (
        resolve_vocabulary_support(
            explicit_false, True, "batch", "global", verified_fallbacks=fallbacks
        )
        == "unsupported"
    )

    missing_meta = MistralModel(
        id="voxtral-exact",
        aliases=("voxtral-alias",),
        audio_transcription=True,
        audio_transcription_realtime=True,
        audio_transcription_context_bias=None,
    )
    assert (
        resolve_vocabulary_support(
            missing_meta, True, "batch", "global", verified_fallbacks=fallbacks
        )
        == "supported"
    )
    assert (
        resolve_vocabulary_support(
            missing_meta, True, "realtime", "global", verified_fallbacks=fallbacks
        )
        == "unknown"
    )
    assert (
        resolve_vocabulary_support(
            missing_meta, True, "batch", "eu", verified_fallbacks=fallbacks
        )
        == "unknown"
    )
    assert (
        resolve_vocabulary_support(
            missing_meta, True, "batch", "us", verified_fallbacks=fallbacks
        )
        == "unknown"
    )
    assert (
        resolve_vocabulary_support(
            MistralModel(id="VOXTRAL-ALIAS"),
            False,
            "batch",
            "global",
            verified_fallbacks=fallbacks,
        )
        == "supported"
    )
    assert (
        resolve_vocabulary_support(
            missing_meta, True, "batch", "invalid-region", verified_fallbacks=fallbacks
        )
        == "unsupported"
    )

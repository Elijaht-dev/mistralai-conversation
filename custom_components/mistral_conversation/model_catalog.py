"""Curated model choices and endpoint selection, independent of SDK objects."""

from collections.abc import Mapping
from typing import Any, Literal

from homeassistant.const import CONF_LLM_HASS_API, CONF_MODEL

from .const import (
    CONF_MAX_TOKENS,
    CONF_REASONING_EFFORT,
    CONF_SAFE_PROMPT,
    CONF_TEMPERATURE,
    CONF_WEB_SEARCH,
    DEFAULT_NEW_TTS_MODEL,
    MISTRAL_5_FLASH,
    MISTRAL_5_NANO,
    REALTIME_STT_MODEL,
    REALTIME_STT_MODELS,
    REASONING_EFFORT_NONE,
    UNSUPPORTED_WEB_SEARCH_MODELS,
    WEB_SEARCH_MODES,
    WEB_SEARCH_OFF,
    MistralModel,
)
from .reasoning import invalid_temperature, reasoning_error

type TranscriptionMode = Literal["auto", "batch", "realtime"]
type TranscriptionTransport = Literal["batch", "realtime"]
type SynthesisMode = Literal["standard", "realtime"]
type ModelUsage = Literal["chat", "image", "stt", "tts"]

MODEL_PRESETS: dict[ModelUsage, tuple[tuple[str, str], ...]] = {
    "chat": (
        (MISTRAL_5_NANO, "Mistral 5 Nano (Preview)"),
        (MISTRAL_5_FLASH, "Mistral 5 Flash (Preview)"),
        ("mistral-small-latest", "Mistral Small 4"),
        ("mistral-large-4", "Mistral Large 4"),
        ("ministral-3b-2512", "Ministral 3 3B"),
        ("ministral-8b-2512", "Ministral 3 8B"),
        ("ministral-14b-2512", "Ministral 3 14B"),
    ),
    "image": (
        ("mistral-large-4", "Mistral Large 4"),
        ("mistral-small-latest", "Mistral Small 4"),
    ),
    "stt": (
        (REALTIME_STT_MODEL, "Voxtral Mini Transcribe Realtime 3.1"),
        ("voxtral-mini-transcribe-3-1", "Voxtral Mini Transcribe 3.1"),
        ("voxtral-small-transcribe-3-1", "Voxtral Small Transcribe 3.1"),
        (
            "voxtral-mini-transcribe-realtime-3-0",
            "Voxtral Mini Transcribe Realtime 3.0",
        ),
        ("voxtral-mini-transcribe-3-0", "Voxtral Mini Transcribe 3.0"),
        ("voxtral-small-transcribe-3", "Voxtral Small Transcribe 3.0"),
    ),
    "tts": (
        (DEFAULT_NEW_TTS_MODEL, "Voxtral Mini TTS 3.1"),
        ("voxtral-mini-tts-3-0", "Voxtral Mini TTS 3.0"),
    ),
}


def web_search_model_unsupported(model: MistralModel) -> bool:
    """Return whether a model is known to reject Mistral built-in connectors."""
    return any(
        model.matches(unsupported) for unsupported in UNSUPPORTED_WEB_SEARCH_MODELS
    )


def validate_model_options(
    model: MistralModel,
    known: bool,
    options: Mapping[str, Any],
    *,
    supports_web_search: bool = True,
) -> dict[str, str]:
    """Validate options against advertised model capabilities."""
    errors: dict[str, str] = {}
    if known and not model.completion_chat:
        errors[CONF_MODEL] = "model_no_chat"
    if error := reasoning_error(
        model, known, options.get(CONF_REASONING_EFFORT, REASONING_EFFORT_NONE)
    ):
        errors[CONF_REASONING_EFFORT] = error
    if invalid_temperature(model, options.get(CONF_TEMPERATURE)):
        errors[CONF_TEMPERATURE] = "model_temperature"

    web_search = options.get(CONF_WEB_SEARCH, WEB_SEARCH_OFF)
    if supports_web_search and web_search != WEB_SEARCH_OFF:
        if web_search not in WEB_SEARCH_MODES:
            errors[CONF_WEB_SEARCH] = "web_search_invalid"
        else:
            if options.get(CONF_SAFE_PROMPT, False):
                errors[CONF_SAFE_PROMPT] = "web_search_safe_prompt"
            if web_search_model_unsupported(model) and CONF_MODEL not in errors:
                errors[CONF_MODEL] = "model_no_web_search"

    if not known:
        return errors
    if options.get(CONF_LLM_HASS_API) and not model.function_calling:
        errors[CONF_MODEL] = "model_no_tools"

    max_tokens = options.get(CONF_MAX_TOKENS)
    if (
        isinstance(max_tokens, int)
        and model.max_context_length is not None
        and max_tokens > model.max_context_length
    ):
        errors[CONF_MAX_TOKENS] = "max_tokens_context"

    return errors


def speech_model_error(
    model: MistralModel, known: bool, mode: str, output_format: str | None = None
) -> str | None:
    """Validate speech settings without guessing missing provider metadata."""
    if mode not in ("standard", "realtime"):
        return "tts_option_invalid"
    if not known:
        return None
    if not model.audio_speech:
        return "model_no_speech"
    provider_mode = "offline" if mode == "standard" else "realtime"
    if (
        model.audio_speech_modes is not None
        and provider_mode not in model.audio_speech_modes
    ):
        return "model_no_synthesis_mode"
    if (
        output_format is not None
        and model.audio_speech_formats is not None
        and output_format not in model.audio_speech_formats
    ):
        return "tts_format_unsupported"
    return None


def resolve_transcription_transport(
    model: MistralModel, known: bool, mode: str
) -> TranscriptionTransport:
    """Respect discovered capabilities before documented IDs and manual choices."""
    if mode not in ("auto", "batch", "realtime"):
        raise ValueError("Invalid transcription mode")
    if mode == "auto":
        if known:
            if model.audio_transcription_realtime:
                return "realtime"
            if model.audio_transcription:
                return "batch"
            raise ValueError("Model does not support transcription")
        return "realtime" if model.id.casefold() in REALTIME_STT_MODELS else "batch"
    if known and not (
        model.audio_transcription_realtime
        if mode == "realtime"
        else model.audio_transcription
    ):
        raise ValueError("Model does not support the selected transcription mode")
    return "realtime" if mode == "realtime" else "batch"

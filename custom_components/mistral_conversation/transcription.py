"""Shared language choices and resolution for Voxtral transcription."""

from __future__ import annotations

from typing import Final

from .languages import (
    LEGACY_STT_LANGUAGES,
    ResolvedLanguages,
    expand_language_tags,
)

_FALLBACK_SUPPORTED_TAGS, _ = expand_language_tags(LEGACY_STT_LANGUAGES)
SUPPORTED_STT_LANGUAGES: Final = _FALLBACK_SUPPORTED_TAGS
TRANSCRIPTION_LANGUAGES: Final = ("pipeline", "auto", *LEGACY_STT_LANGUAGES)


def _resolve_fallback_language(selection: str, pipeline_language: str) -> str | None:
    """Resolve against the conservative legacy list when no resolver is supplied."""
    if selection not in TRANSCRIPTION_LANGUAGES:
        raise ValueError("Invalid transcription language")
    if selection == "auto":
        return None
    if selection == "pipeline":
        language = pipeline_language.partition("-")[0].lower()
        if language not in LEGACY_STT_LANGUAGES:
            raise ValueError("Unsupported pipeline language")
        return language
    return selection


def is_stt_language_compatible(
    selection: object,
    transport: str,
    resolved: ResolvedLanguages,
) -> bool:
    """Return whether a saved STT language setting can execute on ``resolved``."""
    if selection == "legacy":
        selection = "pipeline" if transport == "batch" else "auto"
    if not isinstance(selection, str) or not selection:
        return False
    if selection == "auto":
        return True
    if not resolved.can_pin_language:
        return False
    if selection == "pipeline":
        return True
    return resolved.match_selectable_code(selection) is not None


def resolve_transcription_language(
    selection: object,
    pipeline_language: str,
    transport: str,
    resolved: ResolvedLanguages | None = None,
) -> str | None:
    """Resolve a saved selection against model capabilities and Assist metadata."""
    if selection == "legacy":
        selection = "pipeline" if transport == "batch" else "auto"
    if not isinstance(selection, str) or not selection:
        raise ValueError("Invalid transcription language")
    if resolved is None:
        return _resolve_fallback_language(selection, pipeline_language)

    if selection == "auto":
        if not resolved.accepts_assist_tag(pipeline_language):
            raise ValueError("Unsupported pipeline language")
        return None
    if not resolved.can_pin_language:
        raise ValueError("Model does not accept a transcription language parameter")
    if selection == "pipeline":
        provider_code = resolved.provider_code_for_tag(pipeline_language)
        if provider_code is None:
            raise ValueError("Unsupported pipeline language")
        return provider_code

    matched = resolved.match_selectable_code(selection)
    if matched is None:
        raise ValueError("Unsupported transcription language")
    return matched

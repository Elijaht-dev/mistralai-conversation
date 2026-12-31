"""Constants for the Mistral AI Conversation integration."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Final, Literal

from homeassistant.const import CONF_LLM_HASS_API, CONF_MODEL, CONF_PROMPT
from homeassistant.helpers import llm

DOMAIN: Final = "mistral_conversation"
LOGGER = logging.getLogger(__package__)

ATTR_LAST_INPUT_TOKENS: Final = "last_input_tokens"
ATTR_LAST_OUTPUT_TOKENS: Final = "last_output_tokens"
ATTR_TOTAL_INPUT_TOKENS: Final = "total_input_tokens"
ATTR_TOTAL_OUTPUT_TOKENS: Final = "total_output_tokens"
USAGE_STORAGE_VERSION: Final = 1
USAGE_SAVE_DELAY_SECONDS: Final = 15.0

DEFAULT_REGION: Final = "global"
API_REGIONS: Final = (DEFAULT_REGION, "eu", "us")

DEFAULT_TITLE: Final = "Mistral AI"
DEFAULT_CONVERSATION_NAME: Final = "Mistral conversation"
DEFAULT_AI_TASK_NAME: Final = "Mistral AI task"
DEFAULT_STT_NAME: Final = "Mistral speech-to-text"
DEFAULT_TTS_NAME: Final = "Mistral text-to-speech"
DEFAULT_MODEL: Final = "mistral-small-latest"
MISTRAL_5_NANO: Final = "mistral-5-nano"
MISTRAL_5_FLASH: Final = "mistral-5-flash"
MISTRAL_5_TEMPERATURE: Final = 1.0
DEFAULT_IMAGE_MODEL: Final = "mistral-medium-latest"
DEFAULT_NEW_IMAGE_MODEL: Final = "mistral-large-4"
# Keep this fallback for saved STT subentries without a model and legacy migrations.
DEFAULT_STT_MODEL: Final = "voxtral-mini-latest"
LEGACY_REALTIME_STT_MODEL: Final = "voxtral-mini-transcribe-realtime-2602"
VOXTRAL_REALTIME_3_1: Final = "voxtral-mini-transcribe-realtime-3-1"
REALTIME_STT_MODEL: Final = VOXTRAL_REALTIME_3_1
REALTIME_STT_STREAMING_DELAY_MS: Final = 720
REALTIME_STT_MODELS: Final[frozenset[str]] = frozenset(
    {
        LEGACY_REALTIME_STT_MODEL,
        "voxtral-mini-realtime-2602",
        "voxtral-mini-realtime-latest",
        "voxtral-mini-transcribe-realtime-3-0",
        "voxtral-mini-transcribe-realtime-3",
        VOXTRAL_REALTIME_3_1,
        "voxtral-mini-transcribe-realtime-latest",
    }
)
DEFAULT_TTS_MODEL: Final = "voxtral-mini-tts-2603"
DEFAULT_NEW_TTS_MODEL: Final = "voxtral-mini-tts-3-1"

SUBENTRY_TYPE_CONVERSATION: Final = "conversation"
SUBENTRY_TYPE_AI_TASK: Final = "ai_task_data"
SUBENTRY_TYPE_STT: Final = "stt"
SUBENTRY_TYPE_TTS: Final = "tts"

CONF_MAX_TOKENS: Final = "max_tokens"
CONF_IMAGE_MODEL: Final = "image_model"
CONF_REASONING_EFFORT: Final = "reasoning_effort"
CONF_SAFE_PROMPT: Final = "safe_prompt"
CONF_TEMPERATURE: Final = "temperature"
CONF_VOICE_ID: Final = "voice_id"
CONF_TRANSCRIPTION_LANGUAGE: Final = "transcription_language"
CONF_TRANSCRIPTION_MODE: Final = "transcription_mode"
CONF_ADDITIONAL_LANGUAGES: Final = "additional_languages"
CONF_ADDITIONAL_LANGUAGES_SCOPE: Final = "additional_languages_scope"
CONF_APPLY_ADDITIONAL_LANGUAGES: Final = "apply_additional_languages"
CONF_CUSTOM_VOCABULARY: Final = "custom_vocabulary"
CONF_ASSIST_VOCABULARY: Final = "assist_vocabulary"
CONF_SYNTHESIS_MODE: Final = "synthesis_mode"
CONF_NORMALIZE_AUDIO: Final = "normalize_audio"
CONF_TARGET_LOUDNESS: Final = "target_loudness"
CONF_WEB_SEARCH: Final = "web_search"

type WebSearchMode = Literal["off", "standard", "premium"]

WEB_SEARCH_OFF: Final[WebSearchMode] = "off"
WEB_SEARCH_STANDARD: Final[WebSearchMode] = "standard"
WEB_SEARCH_PREMIUM: Final[WebSearchMode] = "premium"
WEB_SEARCH_MODES: Final[tuple[WebSearchMode, ...]] = (
    WEB_SEARCH_OFF,
    WEB_SEARCH_STANDARD,
    WEB_SEARCH_PREMIUM,
)

# Curated Ministral 3 models reject Mistral's built-in connectors (HTTP 400
# code 3004). Unknown and custom model IDs remain configurable.
UNSUPPORTED_WEB_SEARCH_MODELS: Final[frozenset[str]] = frozenset(
    {
        "ministral-3b-2512",
        "ministral-8b-2512",
        "ministral-14b-2512",
    }
)

type ReasoningEffort = Literal[
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
]

REASONING_EFFORT_NONE: Final[ReasoningEffort] = "none"
REASONING_EFFORTS: Final[tuple[ReasoningEffort, ...]] = (
    REASONING_EFFORT_NONE,
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
)

type ReasoningSetting = ReasoningEffort | Literal["auto"]

REASONING_MODEL_DEFAULT: Final = "auto"
REASONING_SETTINGS: Final[tuple[ReasoningSetting, ...]] = (
    REASONING_MODEL_DEFAULT,
    *REASONING_EFFORTS,
)

DEFAULT_MAX_TOKENS: Final = 2048
DEFAULT_TEMPERATURE: Final = 0.2
MAX_CONFIGURED_TOKENS: Final = 32768

DEFAULT_CONVERSATION_OPTIONS = {
    CONF_LLM_HASS_API: [llm.LLM_API_ASSIST],
    CONF_MAX_TOKENS: DEFAULT_MAX_TOKENS,
    CONF_MODEL: DEFAULT_MODEL,
    CONF_PROMPT: llm.DEFAULT_INSTRUCTIONS_PROMPT,
    CONF_REASONING_EFFORT: REASONING_EFFORT_NONE,
    CONF_SAFE_PROMPT: False,
    CONF_TEMPERATURE: DEFAULT_TEMPERATURE,
    CONF_WEB_SEARCH: WEB_SEARCH_OFF,
}

DEFAULT_AI_TASK_OPTIONS = {
    CONF_MAX_TOKENS: DEFAULT_MAX_TOKENS,
    CONF_MODEL: DEFAULT_MODEL,
    CONF_REASONING_EFFORT: REASONING_EFFORT_NONE,
    CONF_SAFE_PROMPT: False,
    CONF_TEMPERATURE: DEFAULT_TEMPERATURE,
}
# Keep legacy defaults above for migration and incomplete saved subentries.
_NEW_CHAT_OPTIONS = {
    CONF_MODEL: MISTRAL_5_NANO,
    CONF_REASONING_EFFORT: "low",
    CONF_TEMPERATURE: MISTRAL_5_TEMPERATURE,
}
DEFAULT_NEW_CONVERSATION_OPTIONS = {
    **DEFAULT_CONVERSATION_OPTIONS,
    **_NEW_CHAT_OPTIONS,
}
DEFAULT_NEW_AI_TASK_OPTIONS = {
    **DEFAULT_AI_TASK_OPTIONS,
    **_NEW_CHAT_OPTIONS,
    CONF_IMAGE_MODEL: DEFAULT_NEW_IMAGE_MODEL,
}

DEFAULT_STT_OPTIONS = {
    CONF_MODEL: DEFAULT_STT_MODEL,
    CONF_TRANSCRIPTION_MODE: "auto",
    CONF_TRANSCRIPTION_LANGUAGE: "legacy",
    CONF_ADDITIONAL_LANGUAGES: "",
    CONF_CUSTOM_VOCABULARY: "",
    CONF_ASSIST_VOCABULARY: False,
}
DEFAULT_NEW_STT_OPTIONS = {
    CONF_MODEL: REALTIME_STT_MODEL,
    CONF_TRANSCRIPTION_MODE: "auto",
    CONF_TRANSCRIPTION_LANGUAGE: "pipeline",
    CONF_ADDITIONAL_LANGUAGES: "",
    CONF_CUSTOM_VOCABULARY: "",
    CONF_ASSIST_VOCABULARY: False,
}

DEFAULT_TTS_OPTIONS = {
    CONF_MODEL: DEFAULT_NEW_TTS_MODEL,
    CONF_SYNTHESIS_MODE: "standard",
    CONF_ADDITIONAL_LANGUAGES: "",
    CONF_NORMALIZE_AUDIO: True,
    CONF_TARGET_LOUDNESS: -16,
}

DEFAULT_TARGET_LOUDNESS: Final = -16
MIN_TARGET_LOUDNESS: Final = -24
MAX_TARGET_LOUDNESS: Final = -12


def validate_target_loudness(value: object) -> int:
    """Return a finite whole-LU target inside the supported range."""
    if isinstance(value, bool) or not isinstance(value, str | int | float):
        raise ValueError("target loudness must be a number")
    try:
        numeric = float(value)
    except (OverflowError, ValueError) as err:
        raise ValueError("target loudness must be a number") from err
    if not math.isfinite(numeric) or not numeric.is_integer():
        raise ValueError("target loudness must be a finite whole number")
    target = int(numeric)
    if not MIN_TARGET_LOUDNESS <= target <= MAX_TARGET_LOUDNESS:
        raise ValueError("target loudness is outside the supported range")
    return target


MAX_ATTACHMENT_BYTES: Final = 20 * 1024 * 1024
MAX_GENERATED_IMAGE_BYTES: Final = 20 * 1024 * 1024
IMAGE_CLEANUP_TIMEOUT: Final = 10
IMAGE_MAX_TOKENS: Final = 2048
MAX_ATTACHMENTS: Final = 10
MAX_STT_AUDIO_BYTES: Final = 25 * 1024 * 1024
MAX_STT_VOCABULARY_PHRASES: Final = 256
MAX_STT_VOCABULARY_PHRASE_BYTES: Final = 256
MAX_STT_VOCABULARY_TOTAL_BYTES: Final = 8 * 1024
MAX_ADDITIONAL_LANGUAGES: Final = 64
MAX_TTS_AUDIO_BYTES: Final = 25 * 1024 * 1024
MAX_TTS_TEXT_LENGTH: Final = 5000
MAX_TOOLS: Final = 128
MAX_TOOL_ITERATIONS: Final = 10
MAX_VOICES: Final = 1000
REQUEST_TIMEOUT_MS: Final = 300_000
SETUP_TIMEOUT_MS: Final = 10_000
VOICE_LIST_PAGE_SIZE: Final = 100

SUPPORTED_IMAGE_MIME_TYPES: Final[frozenset[str]] = frozenset(
    {
        "image/gif",
        "image/jpeg",
        "image/png",
        "image/webp",
    }
)
SUPPORTED_DOCUMENT_MIME_TYPES: Final[frozenset[str]] = frozenset({"application/pdf"})


class ApiErrorKind(StrEnum):
    """Normalized categories for errors raised by the Mistral SDK."""

    AUTHENTICATION = "authentication"
    CONNECTION = "connection"
    RATE_LIMIT = "rate_limit"
    TIMEOUT = "timeout"
    API = "api"


@dataclass(frozen=True, slots=True)
class MistralModel:
    """Stable model metadata exposed to the integration."""

    id: str
    name: str | None = None
    description: str | None = None
    aliases: tuple[str, ...] = ()
    completion_chat: bool = True
    audio_transcription: bool = False
    audio_transcription_realtime: bool = False
    audio_transcription_modes: tuple[str, ...] | None = None
    audio_transcription_context_bias: bool | None = None
    audio_transcription_languages: tuple[str, ...] | None = None
    audio_speech: bool = False
    audio_speech_modes: tuple[str, ...] | None = None
    audio_speech_formats: tuple[str, ...] | None = None
    function_calling: bool = False
    reasoning: bool = False
    vision: bool = False
    ocr: bool = False
    max_context_length: int | None = None
    default_temperature: float | None = None
    deprecation: datetime | None = None
    replacement_model: str | None = None
    retained_from_malformed: bool = False
    superseded_id: bool = False

    @property
    def label(self) -> str:
        """Return a human-readable selector label."""
        if self.name and self.name.casefold() != self.id.casefold():
            return f"{self.name} ({self.id})"
        return self.id

    @property
    def supports_documents(self) -> bool:
        """Return whether model metadata advertises document input support."""
        return self.ocr or self.vision

    def matches(self, model_id: str) -> bool:
        """Return whether an ID or alias resolves to this model."""
        folded_id = model_id.casefold()
        return (not self.superseded_id and self.id.casefold() == folded_id) or any(
            alias.casefold() == folded_id for alias in self.aliases
        )


@dataclass(frozen=True, slots=True)
class MistralVoice:
    """Stable voice metadata exposed by the Mistral audio API."""

    id: str
    name: str
    languages: tuple[str, ...] = ()

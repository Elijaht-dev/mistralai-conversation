"""Adaptive language resolution and Unicode CLDR regional expansion."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from types import MappingProxyType
from typing import Any, Final, Literal

from .cldr_locales import CLDR_LOCALES_BY_LANGUAGE
from .const import (
    CONF_ADDITIONAL_LANGUAGES,
    CONF_ADDITIONAL_LANGUAGES_SCOPE,
    MAX_ADDITIONAL_LANGUAGES,
    MistralModel,
)

type LanguageOperation = Literal[
    "stt_batch", "stt_realtime", "tts_standard", "tts_realtime"
]
type LanguageSource = Literal[
    "discovery", "discovery_unpinnable", "documented", "fallback"
]

_EXCLUDED_BASE_CODES: Final[frozenset[str]] = frozenset({"root", "und"})
_SPLIT_ADDITIONAL_RE: Final = re.compile(r"[\s,;]+")

# Conservative fallback lists preserve pre-1.8 language support when both
# discovery metadata and documented model lists are absent.
LEGACY_STT_LANGUAGES: Final[tuple[str, ...]] = (
    "ar",
    "de",
    "en",
    "es",
    "fr",
    "hi",
    "it",
    "ja",
    "ko",
    "nl",
    "pt",
    "ru",
    "zh",
)

LEGACY_TTS_LANGUAGES: Final[tuple[str, ...]] = (
    "ar",
    "de",
    "en",
    "es",
    "fr",
    "hi",
    "it",
    "nl",
    "pt",
)

# Documented 54 languages for Voxtral 3 file (batch) transcription.
VOXTRAL_3_BATCH_STT_LANGUAGES: Final[tuple[str, ...]] = (
    "ar",
    "bg",
    "bn",
    "ca",
    "cs",
    "da",
    "de",
    "el",
    "en",
    "es",
    "et",
    "fa",
    "fi",
    "fr",
    "gu",
    "hi",
    "hu",
    "id",
    "is",
    "it",
    "ja",
    "km",
    "kn",
    "ko",
    "lb",
    "lt",
    "lv",
    "mk",
    "ml",
    "mr",
    "ms",
    "mt",
    "my",
    "nl",
    "no",
    "or",
    "pa",
    "pl",
    "pt",
    "ro",
    "ru",
    "sk",
    "sl",
    "sr",
    "sv",
    "ta",
    "te",
    "th",
    "tl",
    "tr",
    "uk",
    "vi",
    "yue",
    "zh",
)

# Documented 39 base languages for Voxtral 3 speech synthesis.
VOXTRAL_3_TTS_LANGUAGES: Final[tuple[str, ...]] = (
    "ar",
    "bg",
    "ca",
    "cs",
    "da",
    "de",
    "el",
    "en",
    "es",
    "fi",
    "fil",
    "fr",
    "hi",
    "hr",
    "hu",
    "id",
    "is",
    "it",
    "ja",
    "ko",
    "lb",
    "lv",
    "nl",
    "no",
    "pl",
    "pt",
    "ro",
    "ru",
    "sk",
    "sl",
    "sv",
    "ta",
    "th",
    "tr",
    "uk",
    "ur",
    "vi",
    "yue",
    "zh",
)

_VOXTRAL_3_BATCH_STT_MODELS: Final[frozenset[str]] = frozenset(
    {
        "voxtral-mini-transcribe-3-0",
        "voxtral-mini-transcribe-3",
        "voxtral-mini-transcribe-3-1",
        "voxtral-mini-transcribe-latest",
        "voxtral-small-transcribe-3-0",
        "voxtral-small-transcribe-3",
        "voxtral-small-transcribe-3-1",
        "voxtral-small-transcribe-latest",
    }
)

_LEGACY_BATCH_STT_MODELS: Final[frozenset[str]] = frozenset(
    {
        "voxtral-mini-latest",
        "voxtral-mini-2507",
        "voxtral-mini-2602",
        "voxtral-mini-transcribe-2507",
        "voxtral-mini-transcribe-2602",
    }
)

_LEGACY_REALTIME_STT_MODELS: Final[frozenset[str]] = frozenset(
    {
        "voxtral-mini-transcribe-realtime-2602",
        "voxtral-mini-realtime-2602",
        "voxtral-mini-realtime-latest",
    }
)

_VOXTRAL_3_TTS_MODELS: Final[frozenset[str]] = frozenset(
    {
        "voxtral-mini-tts-3-0",
        "voxtral-mini-tts-3",
        "voxtral-mini-tts-3-1",
        "voxtral-mini-tts-latest",
    }
)

_LEGACY_TTS_MODELS: Final[frozenset[str]] = frozenset(
    {
        "voxtral-mini-tts-2603",
    }
)

# Explicit macrolanguage / code aliases for Assist compatibility.
# - Norwegian ("no") maps to Bokmål ("nb") regional CLDR tags and "no-NO"
#   without implicitly adding Nynorsk ("nn").
# - Filipino is documented as "tl" on STT and "fil" on TTS; allow either
#   Assist pipeline tag while sending the model's declared parameter.
# Cantonese ("yue") and Mandarin ("zh") remain strictly separate.
_MACROLANGUAGE_EXPANSIONS: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {
        "no": ("no-NO", "nb"),
        "tl": ("tl-PH", "fil"),
        "fil": ("tl", "tl-PH"),
    }
)


class AdditionalLanguagesValidationError(ValueError):
    """A translated validation failure for Advanced language additions."""

    def __init__(
        self, error_key: str, placeholders: dict[str, str] | None = None
    ) -> None:
        """Store only safe translation keys and numeric limits."""
        super().__init__(error_key)
        self.error_key = error_key
        self.placeholders = placeholders or {}


@dataclass(frozen=True, slots=True)
class ParsedLocaleTag:
    """Normalized BCP-47 components for specificity-preserving expansion."""

    language: str
    script: str | None = None
    region: str | None = None
    variants: tuple[str, ...] = ()

    @property
    def canonical(self) -> str:
        """Return the canonical BCP-47 string."""
        parts = [self.language]
        if self.script is not None:
            parts.append(self.script)
        if self.region is not None:
            parts.append(self.region)
        parts.extend(self.variants)
        return "-".join(parts)

    @property
    def is_bare_language(self) -> bool:
        """Return whether the tag specifies only a base language code."""
        return self.script is None and self.region is None and not self.variants

    @property
    def is_script_only(self) -> bool:
        """Return whether the tag restricts script without a region or variant."""
        return self.script is not None and self.region is None and not self.variants


def parse_locale_tag(raw: str) -> ParsedLocaleTag | None:
    """Parse and canonicalize a BCP-47 language tag, or return None."""
    cleaned = raw.strip().replace("_", "-")
    if not cleaned:
        return None
    parts = cleaned.split("-")
    language = parts[0].lower()
    if (
        not language.isascii()
        or not language.isalpha()
        or not 2 <= len(language) <= 3
        or language in _EXCLUDED_BASE_CODES
    ):
        return None

    script: str | None = None
    region: str | None = None
    variants: list[str] = []
    index = 1

    if (
        index < len(parts)
        and len(parts[index]) == 4
        and parts[index].isascii()
        and parts[index].isalpha()
    ):
        script = parts[index].title()
        index += 1

    if index < len(parts):
        subtag = parts[index]
        if subtag.isascii() and (
            (len(subtag) == 2 and subtag.isalpha())
            or (len(subtag) == 3 and subtag.isdigit())
        ):
            region = subtag.upper()
            index += 1

    while index < len(parts):
        variant = parts[index].lower()
        if (
            not variant.isascii()
            or not variant.isalnum()
            or not (
                (5 <= len(variant) <= 8) or (len(variant) == 4 and variant[0].isdigit())
            )
        ):
            return None
        variants.append(variant)
        index += 1

    return ParsedLocaleTag(
        language=language,
        script=script,
        region=region,
        variants=tuple(variants),
    )


def parse_provider_language_list(
    raw_languages: object,
) -> tuple[tuple[str, ...] | None, bool]:
    """Parse provider language metadata and flag malformed non-empty payloads.

    Returns ``(languages, malformed)``:
        ``(None, False)`` when genuinely omitted or ``None``.
        ``((), False)`` when explicitly empty ``[]`` (cannot pin language).
        ``(tags, False)`` when one or more valid BCP-47 tags were extracted.
        ``(None, True)`` when non-None metadata was not a list or contained only
        invalid entries (so refreshes can preserve previous restrictions).
    """
    if raw_languages is None:
        return None, False
    if not isinstance(raw_languages, list):
        return None, True
    if not raw_languages:
        return (), False

    normalized: list[str] = []
    seen: set[str] = set()
    for item in raw_languages:
        if not isinstance(item, str):
            continue
        parsed = parse_locale_tag(item)
        if parsed is None:
            continue
        tag = parsed.canonical
        folded = tag.casefold()
        if folded in seen:
            continue
        seen.add(folded)
        normalized.append(tag)

    if not normalized:
        return None, True
    return tuple(normalized), False


def normalize_provider_language_list(
    raw_languages: object,
) -> tuple[str, ...] | None:
    """Normalize provider language metadata while keeping [] distinct from None."""
    parsed, _ = parse_provider_language_list(raw_languages)
    return parsed


def parse_additional_languages(raw: object) -> tuple[str, ...]:
    """Parse stored base language codes without raising on malformed data."""
    if not isinstance(raw, str) or not raw.strip():
        return ()
    codes: list[str] = []
    seen: set[str] = set()
    for token in _SPLIT_ADDITIONAL_RE.split(raw.strip()):
        if not token:
            continue
        parsed = parse_locale_tag(token)
        if parsed is None or not parsed.is_bare_language:
            continue
        if parsed.language in seen:
            continue
        seen.add(parsed.language)
        codes.append(parsed.language)
        if len(codes) >= MAX_ADDITIONAL_LANGUAGES:
            break
    return tuple(codes)


def validate_additional_languages(raw: object) -> str:
    """Validate and normalize user-entered Advanced base language codes."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return ""
    if not isinstance(raw, str):
        raise AdditionalLanguagesValidationError("invalid_additional_languages")

    codes: list[str] = []
    seen: set[str] = set()
    for token in _SPLIT_ADDITIONAL_RE.split(raw.strip()):
        if not token:
            continue
        parsed = parse_locale_tag(token)
        if parsed is None or not parsed.is_bare_language:
            raise AdditionalLanguagesValidationError("invalid_additional_languages")
        if parsed.language in seen:
            continue
        if len(codes) >= MAX_ADDITIONAL_LANGUAGES:
            raise AdditionalLanguagesValidationError(
                "too_many_additional_languages",
                {"max_languages": str(MAX_ADDITIONAL_LANGUAGES)},
            )
        seen.add(parsed.language)
        codes.append(parsed.language)

    return ", ".join(codes)


@dataclass(frozen=True, slots=True)
class LanguageScope:
    """Target binding for Advanced unverified language additions."""

    model_id: str
    region: str
    operation: LanguageOperation

    def as_dict(self) -> dict[str, str]:
        """Serialize the scope into config-entry storage."""
        return {
            "model": self.model_id.strip().casefold(),
            "region": self.region,
            "operation": self.operation,
        }


def additional_languages_scope(
    model_id: str,
    region: str,
    operation: LanguageOperation,
) -> dict[str, str]:
    """Build the immutable scope dictionary binding unverified additions."""
    return LanguageScope(model_id, region, operation).as_dict()


def scope_matches(
    saved_scope: object,
    model_id: str,
    region: str,
    operation: LanguageOperation,
) -> bool:
    """Return whether saved additions are bound to the active target."""
    if not isinstance(saved_scope, Mapping):
        return False
    saved_model = saved_scope.get("model")
    saved_region = saved_scope.get("region")
    saved_operation = saved_scope.get("operation")
    return (
        isinstance(saved_model, str)
        and saved_model.casefold() == model_id.strip().casefold()
        and saved_region == region
        and saved_operation == operation
    )


def _expand_bare_language_cldr(base: str) -> tuple[list[str], list[str]]:
    """Return (direct CLDR tags, scriptless compatibility aliases) for a base code."""
    direct: list[str] = []
    derived: list[str] = []
    for cldr_tag in CLDR_LOCALES_BY_LANGUAGE.get(base, ()):
        direct.append(cldr_tag)
        parsed = parse_locale_tag(cldr_tag)
        if (
            parsed is not None
            and parsed.script is not None
            and parsed.region is not None
            and not parsed.variants
        ):
            derived.append(f"{parsed.language}-{parsed.region}")
    return direct, derived


def _register_bare_language(
    base: str,
    provider_param: str,
    register: Any,
) -> None:
    """Expand a bare language code via CLDR and explicit macrolanguage aliases."""
    direct, derived = _expand_bare_language_cldr(base)
    for tag in direct:
        register(tag, provider_param, 1)
    for alias_tag in derived:
        register(alias_tag, provider_param, 2)
    for expansion in _MACROLANGUAGE_EXPANSIONS.get(base, ()):
        exp_parsed = parse_locale_tag(expansion)
        if exp_parsed is None:
            continue
        register(exp_parsed.canonical, provider_param, 2)
        if exp_parsed.is_bare_language:
            exp_direct, exp_derived = _expand_bare_language_cldr(exp_parsed.language)
            for tag in exp_direct:
                register(tag, provider_param, 2)
            for alias_tag in exp_derived:
                register(alias_tag, provider_param, 2)


@lru_cache(maxsize=64)
def _expand_language_tags_cached(
    provider_tags: tuple[str, ...],
) -> tuple[tuple[str, ...], Mapping[str, str]]:
    """Expand and cache immutable Assist tags and provider-parameter mappings."""
    best: dict[str, tuple[int, str, str]] = {}

    def register(assist_tag: str, provider_param: str, priority: int) -> None:
        folded = assist_tag.casefold()
        existing = best.get(folded)
        if existing is None or priority < existing[0]:
            best[folded] = (priority, assist_tag, provider_param)

    for raw_tag in provider_tags:
        parsed = parse_locale_tag(raw_tag)
        if parsed is None:
            continue
        provider_param = parsed.canonical
        # Level 0: the provider's own exact declaration always wins.
        register(provider_param, provider_param, 0)

        if parsed.is_bare_language:
            _register_bare_language(parsed.language, provider_param, register)
        elif parsed.is_script_only:
            # Expand strictly within the declared script; never emit scriptless tags.
            for cldr_tag in CLDR_LOCALES_BY_LANGUAGE.get(parsed.language, ()):
                cldr_parsed = parse_locale_tag(cldr_tag)
                if cldr_parsed is not None and cldr_parsed.script == parsed.script:
                    register(cldr_tag, provider_param, 1)
        # Region-only, script+region, and variant tags stay exact (level 0 only).

    ordered_items = sorted(best.items(), key=lambda item: item[1][1].casefold())
    supported_tags = tuple(item[1][1] for item in ordered_items)
    provider_map = MappingProxyType(
        {folded: entry[2] for folded, entry in ordered_items}
    )
    return supported_tags, provider_map


def expand_language_tags(
    provider_tags: Iterable[str],
) -> tuple[tuple[str, ...], Mapping[str, str]]:
    """Expand provider tags into Assist tags plus exact provider-parameter mapping.

    Explicitly declared tags always outrank CLDR expansions, which outrank
    derived compatibility aliases (e.g. ``zh-CN``, ``nb-NO`` for ``no``,
    ``fil-PH`` for ``tl``). Region- and script-restricted declarations never
    broaden outside their constraint.
    """
    return _expand_language_tags_cached(tuple(provider_tags))


@dataclass(frozen=True, slots=True)
class ResolvedLanguages:
    """Resolved Assist language acceptance and provider parameter mapping."""

    source: LanguageSource
    supported_tags: tuple[str, ...]
    provider_map: Mapping[str, str]
    selectable_codes: tuple[str, ...]
    can_pin_language: bool
    allows_override: bool
    override_active: bool

    def accepts_assist_tag(self, assist_tag: str) -> bool:
        """Return whether an Assist locale tag is accepted by this model."""
        parsed = parse_locale_tag(assist_tag)
        if parsed is None:
            return False
        folded = parsed.canonical.casefold()
        return any(tag.casefold() == folded for tag in self.supported_tags)

    def provider_code_for_tag(self, assist_tag: str) -> str | None:
        """Return the exact provider language code for an Assist tag, or None."""
        parsed = parse_locale_tag(assist_tag)
        if parsed is None:
            return None
        return self.provider_map.get(parsed.canonical.casefold())

    def match_selectable_code(self, raw_code: str) -> str | None:
        """Return the canonical selectable provider code if supported, else None."""
        parsed = parse_locale_tag(raw_code)
        if parsed is None:
            return None
        folded = parsed.canonical.casefold()
        for code in self.selectable_codes:
            if code.casefold() == folded:
                return code
        return None

    def default_tts_language(self) -> str:
        """Return a valid default TTS language from the resolved list."""
        for preferred in ("en-US", "en"):
            if preferred in self.supported_tags:
                return preferred
        if self.supported_tags:
            return self.supported_tags[0]
        return "en-US"


_DOCUMENTED_TABLES: Final[
    Mapping[LanguageOperation, tuple[tuple[frozenset[str], tuple[str, ...]], ...]]
] = MappingProxyType(
    {
        "stt_batch": (
            (_VOXTRAL_3_BATCH_STT_MODELS, VOXTRAL_3_BATCH_STT_LANGUAGES),
            (_LEGACY_BATCH_STT_MODELS, LEGACY_STT_LANGUAGES),
        ),
        "stt_realtime": ((_LEGACY_REALTIME_STT_MODELS, LEGACY_STT_LANGUAGES),),
        "tts_standard": (
            (_VOXTRAL_3_TTS_MODELS, VOXTRAL_3_TTS_LANGUAGES),
            (_LEGACY_TTS_MODELS, LEGACY_TTS_LANGUAGES),
        ),
        "tts_realtime": (
            (_VOXTRAL_3_TTS_MODELS, VOXTRAL_3_TTS_LANGUAGES),
            (_LEGACY_TTS_MODELS, LEGACY_TTS_LANGUAGES),
        ),
    }
)


def _documented_languages(
    model: MistralModel,
    operation: LanguageOperation,
) -> tuple[str, ...] | None:
    """Return documented languages for known model IDs (exact ID before alias)."""
    tables = _DOCUMENTED_TABLES[operation]
    for candidate in (model.id, *model.aliases):
        folded = candidate.casefold()
        for model_ids, languages in tables:
            if folded in model_ids:
                return languages
    return None


def resolve_model_languages(
    model: MistralModel,
    known: bool,
    scope: LanguageScope,
    *,
    subentry_data: Mapping[str, Any] | None = None,
    additional_languages_override: Iterable[str] | None = None,
) -> ResolvedLanguages:
    """Resolve effective language support for one model, region and operation.

    Precedence:
    1. Authoritative provider discovery metadata (STT only; TTS capabilities
       have no provider language list). Explicit ``()`` means language forcing
       is unavailable (auto-detect only).
    2. Documented model capabilities for the specific operation.
    3. Conservative fallback preserving existing support, optionally extended
       by scoped Advanced additions bound to (model, region, operation).
    """
    is_stt = scope.operation in ("stt_batch", "stt_realtime")

    if is_stt and known and model.audio_transcription_languages is not None:
        if not model.audio_transcription_languages:
            # Model explicitly forbids setting the `language` parameter.
            # Keep Assist automatic-mode locales conservative without allowing pinning.
            assist_base = (
                _documented_languages(model, scope.operation) or LEGACY_STT_LANGUAGES
            )
            supported_tags, _ = expand_language_tags(assist_base)
            return ResolvedLanguages(
                source="discovery_unpinnable",
                supported_tags=supported_tags,
                provider_map=MappingProxyType({}),
                selectable_codes=(),
                can_pin_language=False,
                allows_override=False,
                override_active=False,
            )
        supported_tags, provider_map = expand_language_tags(
            model.audio_transcription_languages
        )
        return ResolvedLanguages(
            source="discovery",
            supported_tags=supported_tags,
            provider_map=provider_map,
            selectable_codes=model.audio_transcription_languages,
            can_pin_language=True,
            allows_override=False,
            override_active=False,
        )

    documented = _documented_languages(model, scope.operation)
    if documented is not None:
        supported_tags, provider_map = expand_language_tags(documented)
        return ResolvedLanguages(
            source="documented",
            supported_tags=supported_tags,
            provider_map=provider_map,
            selectable_codes=documented,
            can_pin_language=True,
            allows_override=False,
            override_active=False,
        )

    fallback = LEGACY_STT_LANGUAGES if is_stt else LEGACY_TTS_LANGUAGES
    extras: tuple[str, ...] = ()
    if additional_languages_override is not None:
        extras = tuple(additional_languages_override)
    elif subentry_data is not None and scope_matches(
        subentry_data.get(CONF_ADDITIONAL_LANGUAGES_SCOPE),
        scope.model_id,
        scope.region,
        scope.operation,
    ):
        extras = parse_additional_languages(
            subentry_data.get(CONF_ADDITIONAL_LANGUAGES)
        )

    combined: list[str] = list(fallback)
    seen = {code.casefold() for code in combined}
    added_any = False
    for code in extras:
        parsed = parse_locale_tag(code)
        if parsed is None or not parsed.is_bare_language:
            continue
        if parsed.language not in seen:
            seen.add(parsed.language)
            combined.append(parsed.language)
            added_any = True

    selectable = tuple(combined)
    supported_tags, provider_map = expand_language_tags(selectable)
    return ResolvedLanguages(
        source="fallback",
        supported_tags=supported_tags,
        provider_map=provider_map,
        selectable_codes=selectable,
        can_pin_language=True,
        allows_override=True,
        override_active=added_any or bool(extras),
    )

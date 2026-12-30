"""STT vocabulary parsing, Assist collection and local safety bounds."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping
from typing import Any

from homeassistant.components.conversation import DOMAIN as CONVERSATION_DOMAIN
from homeassistant.components.homeassistant.exposed_entities import async_should_expose
from homeassistant.const import ATTR_FRIENDLY_NAME
from homeassistant.core import HomeAssistant
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers import intent

from .const import (
    CONF_ASSIST_VOCABULARY,
    CONF_CUSTOM_VOCABULARY,
    MAX_STT_VOCABULARY_PHRASE_BYTES,
    MAX_STT_VOCABULARY_PHRASES,
    MAX_STT_VOCABULARY_TOTAL_BYTES,
)

_WHITESPACE = re.compile(r"\s+")


class VocabularyValidationError(ValueError):
    """A translated local bound violation for typed custom phrases."""

    def __init__(self, error_key: str, placeholders: dict[str, str]) -> None:
        """Store only safe translation keys and numeric limits."""
        super().__init__(error_key)
        self.error_key = error_key
        self.placeholders = placeholders


def _clean_phrase(raw: str) -> str:
    """Collapse internal whitespace and trim edges while preserving spelling."""
    return _WHITESPACE.sub(" ", raw).strip()


def _dedup_key(phrase: str) -> str:
    """Normalize Unicode and case for deduplication without changing spelling."""
    return unicodedata.normalize("NFKC", phrase).casefold()


def parse_custom_vocabulary(raw: object) -> tuple[str, ...]:
    """Extract unique non-empty lines while preserving order and spelling."""
    if not isinstance(raw, str) or not raw:
        return ()
    phrases: list[str] = []
    seen: set[str] = set()
    for line in raw.splitlines():
        phrase = _clean_phrase(line)
        if not phrase:
            continue
        key = _dedup_key(phrase)
        if key in seen:
            continue
        seen.add(key)
        phrases.append(phrase)
    return tuple(phrases)


def validate_custom_vocabulary(raw: object) -> str:
    """Validate and normalize typed phrases against local safety bounds."""
    if raw is None or raw == "":
        return ""
    if not isinstance(raw, str):
        raise VocabularyValidationError(
            "vocabulary_phrase_too_long",
            {"maximum_bytes": str(MAX_STT_VOCABULARY_PHRASE_BYTES)},
        )

    phrases: list[str] = []
    seen: set[str] = set()
    total_bytes = 0
    for line in raw.splitlines():
        phrase = _clean_phrase(line)
        if not phrase:
            continue
        key = _dedup_key(phrase)
        if key in seen:
            continue
        phrase_bytes = len(phrase.encode("utf-8"))
        if phrase_bytes > MAX_STT_VOCABULARY_PHRASE_BYTES:
            raise VocabularyValidationError(
                "vocabulary_phrase_too_long",
                {"maximum_bytes": str(MAX_STT_VOCABULARY_PHRASE_BYTES)},
            )
        if len(phrases) + 1 > MAX_STT_VOCABULARY_PHRASES:
            raise VocabularyValidationError(
                "vocabulary_too_many_phrases",
                {"maximum": str(MAX_STT_VOCABULARY_PHRASES)},
            )
        if total_bytes + phrase_bytes > MAX_STT_VOCABULARY_TOTAL_BYTES:
            raise VocabularyValidationError(
                "vocabulary_too_large",
                {"maximum_bytes": str(MAX_STT_VOCABULARY_TOTAL_BYTES)},
            )
        seen.add(key)
        phrases.append(phrase)
        total_bytes += phrase_bytes
    return "\n".join(phrases)


def has_vocabulary_enabled(data: Mapping[str, Any]) -> bool:
    """Return whether custom phrases or Assist vocabulary are enabled."""
    if bool(data.get(CONF_ASSIST_VOCABULARY, False)):
        return True
    raw_custom = data.get(CONF_CUSTOM_VOCABULARY)
    return isinstance(raw_custom, str) and any(
        _clean_phrase(line) for line in raw_custom.splitlines()
    )


def _collect_assist_candidates(
    hass: HomeAssistant,
) -> tuple[list[str], list[str]]:
    """Collect preferred entity names first, then additional Assist aliases."""
    entity_registry = er.async_get(hass)
    preferred: list[tuple[str, str, str]] = []
    aliases: list[tuple[int, str, str, str]] = []

    for state in hass.states.async_all():
        entity_id = state.entity_id
        entity_entry = entity_registry.async_get(entity_id)
        if entity_entry is not None and entity_entry.disabled:
            continue
        if not async_should_expose(hass, CONVERSATION_DOMAIN, entity_id):
            continue

        if entity_entry is None:
            # Registry-less states have no alias list and fall back to object_id
            # in state.name; only include them when friendly_name is explicit.
            friendly_name = state.attributes.get(ATTR_FRIENDLY_NAME)
            if not isinstance(friendly_name, str) or not friendly_name.strip():
                continue
            raw_aliases = intent.async_get_entity_aliases(hass, None, state=state)
        else:
            # Preserve intentionally cleared alias lists on registry entries.
            raw_aliases = intent.async_get_entity_aliases(
                hass, entity_entry, state=state, allow_empty=True
            )

        entity_terms: list[str] = []
        entity_seen: set[str] = set()
        for raw_alias in raw_aliases:
            cleaned = _clean_phrase(raw_alias)
            if not cleaned:
                continue
            key = _dedup_key(cleaned)
            if key in entity_seen:
                continue
            entity_seen.add(key)
            entity_terms.append(cleaned)

        if not entity_terms:
            continue

        folded_id = entity_id.casefold()
        first = entity_terms[0]
        preferred.append((_dedup_key(first), first, folded_id))
        for alias_index, extra in enumerate(entity_terms[1:]):
            aliases.append((alias_index, _dedup_key(extra), extra, folded_id))

    preferred.sort(key=lambda item: (item[0], item[2], item[1]))
    aliases.sort(key=lambda item: (item[0], item[1], item[3], item[2]))
    return (
        [item[1] for item in preferred],
        [item[2] for item in aliases],
    )


def collect_stt_vocabulary(
    hass: HomeAssistant, data: Mapping[str, Any]
) -> tuple[str, ...]:
    """Assemble a fresh, bounded, deduplicated phrase list for one STT request."""
    selected: list[str] = []
    seen: set[str] = set()
    total_bytes = 0

    def try_add(phrase: str) -> None:
        nonlocal total_bytes
        if len(selected) >= MAX_STT_VOCABULARY_PHRASES:
            return
        key = _dedup_key(phrase)
        if key in seen:
            return
        phrase_bytes = len(phrase.encode("utf-8"))
        if (
            phrase_bytes > MAX_STT_VOCABULARY_PHRASE_BYTES
            or total_bytes + phrase_bytes > MAX_STT_VOCABULARY_TOTAL_BYTES
        ):
            return
        seen.add(key)
        selected.append(phrase)
        total_bytes += phrase_bytes

    for phrase in parse_custom_vocabulary(data.get(CONF_CUSTOM_VOCABULARY)):
        try_add(phrase)

    if (
        bool(data.get(CONF_ASSIST_VOCABULARY, False))
        and len(selected) < MAX_STT_VOCABULARY_PHRASES
        and total_bytes < MAX_STT_VOCABULARY_TOTAL_BYTES
    ):
        preferred, extra_aliases = _collect_assist_candidates(hass)
        for phrase in preferred:
            if len(selected) >= MAX_STT_VOCABULARY_PHRASES:
                break
            try_add(phrase)
        for phrase in extra_aliases:
            if len(selected) >= MAX_STT_VOCABULARY_PHRASES:
                break
            try_add(phrase)

    return tuple(selected)

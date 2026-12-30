"""Tests for STT vocabulary normalization, bounds and Assist collection."""

from __future__ import annotations

import random
from unittest.mock import patch

import pytest
from homeassistant.components.conversation import DOMAIN as CONVERSATION_DOMAIN
from homeassistant.components.homeassistant.exposed_entities import async_expose_entity
from homeassistant.core import HomeAssistant
from homeassistant.helpers import entity_registry as er

from custom_components.mistral_conversation.const import (
    CONF_ASSIST_VOCABULARY,
    CONF_CUSTOM_VOCABULARY,
    MAX_STT_VOCABULARY_PHRASE_BYTES,
    MAX_STT_VOCABULARY_PHRASES,
    MAX_STT_VOCABULARY_TOTAL_BYTES,
)
from custom_components.mistral_conversation.vocabulary import (
    VocabularyValidationError,
    collect_stt_vocabulary,
    has_vocabulary_enabled,
    parse_custom_vocabulary,
    validate_custom_vocabulary,
)


def test_validate_custom_vocabulary_normalizes_and_preserves_spelling() -> None:
    """Whitespace, blanks and Unicode/case duplicates normalize cleanly."""
    raw = (
        "  Klara   Moreau \r\n"
        "\n"
        "   \t  \n"
        "klara moreau\n"
        "Café-Théâtre d'Élodie\n"
        "Cafe\u0301-The\u0301a\u0302tre d'E\u0301lodie\n"
        "Wi-Fi 6E\n"
    )
    assert (
        validate_custom_vocabulary(raw)
        == "Klara Moreau\nCafé-Théâtre d'Élodie\nWi-Fi 6E"
    )
    assert validate_custom_vocabulary("") == ""
    assert validate_custom_vocabulary("   \n\t\n  ") == ""
    assert validate_custom_vocabulary(None) == ""
    assert parse_custom_vocabulary(123) == ()


def test_validate_custom_vocabulary_phrase_byte_bounds() -> None:
    """Per-phrase UTF-8 bounds accept 256 bytes and reject 257+ bytes."""
    assert validate_custom_vocabulary("a" * (MAX_STT_VOCABULARY_PHRASE_BYTES - 1))
    assert validate_custom_vocabulary("a" * MAX_STT_VOCABULARY_PHRASE_BYTES)
    # 128 two-byte accented characters = 256 UTF-8 bytes.
    assert validate_custom_vocabulary("é" * (MAX_STT_VOCABULARY_PHRASE_BYTES // 2))

    with pytest.raises(VocabularyValidationError) as ascii_err:
        validate_custom_vocabulary("a" * (MAX_STT_VOCABULARY_PHRASE_BYTES + 1))
    assert ascii_err.value.error_key == "vocabulary_phrase_too_long"
    assert ascii_err.value.placeholders == {
        "maximum_bytes": str(MAX_STT_VOCABULARY_PHRASE_BYTES)
    }

    with pytest.raises(VocabularyValidationError) as utf8_err:
        validate_custom_vocabulary("é" * (MAX_STT_VOCABULARY_PHRASE_BYTES // 2 + 1))
    assert utf8_err.value.error_key == "vocabulary_phrase_too_long"

    with pytest.raises(VocabularyValidationError) as type_err:
        validate_custom_vocabulary(["not", "a", "string"])
    assert type_err.value.error_key == "vocabulary_phrase_too_long"


def test_validate_custom_vocabulary_phrase_count_bounds() -> None:
    """Count bounds allow 256 unique phrases (plus duplicates) and reject 257."""
    at_limit = [f"term-{idx}" for idx in range(MAX_STT_VOCABULARY_PHRASES)]
    # Duplicates of accepted phrases do not count toward the unique limit.
    with_dupes = "\n".join([*at_limit, "TERM-0", "term-1"])
    validated = validate_custom_vocabulary(with_dupes)
    assert len(validated.splitlines()) == MAX_STT_VOCABULARY_PHRASES

    over_limit = "\n".join([*at_limit, "term-extra"])
    with pytest.raises(VocabularyValidationError) as err:
        validate_custom_vocabulary(over_limit)
    assert err.value.error_key == "vocabulary_too_many_phrases"
    assert err.value.placeholders == {"maximum": str(MAX_STT_VOCABULARY_PHRASES)}


def test_validate_custom_vocabulary_total_byte_bounds() -> None:
    """Combined UTF-8 bytes allow 8 KiB exactly and reject 8 KiB + 1 byte."""
    # 64 phrases * 128 bytes = 8192 bytes exactly.
    exact = "\n".join(f"{idx:02d}" + ("x" * 126) for idx in range(64))
    assert (
        sum(len(line.encode("utf-8")) for line in exact.splitlines())
        == MAX_STT_VOCABULARY_TOTAL_BYTES
    )
    assert len(validate_custom_vocabulary(exact).splitlines()) == 64

    one_below = "\n".join(
        [*(f"{idx:02d}" + ("x" * 126) for idx in range(63)), "63" + ("x" * 125)]
    )
    assert len(validate_custom_vocabulary(one_below).splitlines()) == 64

    one_over = exact + "\na"
    with pytest.raises(VocabularyValidationError) as err:
        validate_custom_vocabulary(one_over)
    assert err.value.error_key == "vocabulary_too_large"
    assert err.value.placeholders == {
        "maximum_bytes": str(MAX_STT_VOCABULARY_TOTAL_BYTES)
    }


def test_has_vocabulary_enabled_modes() -> None:
    """Only non-blank custom phrases or an enabled Assist switch activate hints."""
    assert not has_vocabulary_enabled({})
    assert not has_vocabulary_enabled(
        {CONF_CUSTOM_VOCABULARY: "  \n ", CONF_ASSIST_VOCABULARY: False}
    )
    assert has_vocabulary_enabled(
        {CONF_CUSTOM_VOCABULARY: "Klara", CONF_ASSIST_VOCABULARY: False}
    )
    assert has_vocabulary_enabled(
        {CONF_CUSTOM_VOCABULARY: "", CONF_ASSIST_VOCABULARY: True}
    )
    assert has_vocabulary_enabled(
        {CONF_CUSTOM_VOCABULARY: "Klara", CONF_ASSIST_VOCABULARY: True}
    )


async def test_manual_only_and_disabled_skip_assist_lookup(
    hass: HomeAssistant,
) -> None:
    """Disabling Assist skips Home Assistant's exposure helper completely."""
    with patch(
        "custom_components.mistral_conversation.vocabulary.async_should_expose"
    ) as should_expose:
        assert (
            collect_stt_vocabulary(
                hass, {CONF_CUSTOM_VOCABULARY: "", CONF_ASSIST_VOCABULARY: False}
            )
            == ()
        )
        assert collect_stt_vocabulary(
            hass,
            {
                CONF_CUSTOM_VOCABULARY: "Klara Moreau\nSven's lamp",
                CONF_ASSIST_VOCABULARY: False,
            },
        ) == ("Klara Moreau", "Sven's lamp")

    should_expose.assert_not_called()


async def test_assist_collection_rules_exposure_aliases_and_live_updates(
    hass: HomeAssistant,
    entity_registry: er.EntityRegistry,
) -> None:
    """Follow Assist exposure, preserve alias priority and reflect live edits."""
    # Automatically exposed light with computed name and two extra aliases.
    auto_light = entity_registry.async_get_or_create(
        "light",
        "demo",
        "desk",
        suggested_object_id="desk_lamp",
        original_name="Desk lamp",
    )
    entity_registry.async_update_entity(
        auto_light.entity_id,
        aliases=[er.COMPUTED_NAME, "Reading lamp", "desk lamp", "Study light"],
    )
    hass.states.async_set(auto_light.entity_id, "on", {"brightness": 255})

    # Explicitly exposed sensor (sensors are not exposed by default).
    manual_sensor = entity_registry.async_get_or_create(
        "sensor",
        "demo",
        "cellar",
        suggested_object_id="cellar_temp",
        original_name="Cave à vin",
    )
    async_expose_entity(hass, CONVERSATION_DOMAIN, manual_sensor.entity_id, True)
    hass.states.async_set(manual_sensor.entity_id, "13.5", {"unit": "°C"})

    # Explicitly hidden light must never appear.
    hidden_light = entity_registry.async_get_or_create(
        "light",
        "demo",
        "hidden",
        suggested_object_id="hidden_lamp",
        original_name="Secret Lamp",
    )
    async_expose_entity(hass, CONVERSATION_DOMAIN, hidden_light.entity_id, False)
    hass.states.async_set(hidden_light.entity_id, "off")

    # Disabled entity with lingering state must be skipped.
    disabled_light = entity_registry.async_get_or_create(
        "light",
        "demo",
        "disabled",
        suggested_object_id="disabled_lamp",
        original_name="Disabled Lamp",
        disabled_by=er.RegistryEntryDisabler.USER,
    )
    hass.states.async_set(disabled_light.entity_id, "off")

    # Stale registry entity without state must be skipped.
    stale_light = entity_registry.async_get_or_create(
        "light",
        "demo",
        "stale",
        suggested_object_id="stale_lamp",
        original_name="Stale Lamp",
    )
    async_expose_entity(hass, CONVERSATION_DOMAIN, stale_light.entity_id, True)

    # Exposed entity with cleared aliases must not fall back to state.name.
    cleared_light = entity_registry.async_get_or_create(
        "light",
        "demo",
        "cleared",
        suggested_object_id="cleared_lamp",
        original_name="Cleared Lamp",
    )
    entity_registry.async_update_entity(cleared_light.entity_id, aliases=[])
    async_expose_entity(hass, CONVERSATION_DOMAIN, cleared_light.entity_id, True)
    hass.states.async_set(
        cleared_light.entity_id, "on", {"friendly_name": "Cleared Lamp"}
    )

    # Registry-less exposed state with explicit friendly_name vs ID-only state.
    hass.states.async_set("light.hall_explicit", "on", {"friendly_name": "Hall light"})
    hass.states.async_set("light.raw_object_only", "on")

    result = collect_stt_vocabulary(
        hass,
        {
            CONF_CUSTOM_VOCABULARY: "Klara Moreau\ncave a\u0300 vin",
            CONF_ASSIST_VOCABULARY: True,
        },
    )
    assert result == (
        "Klara Moreau",
        "cave a\u0300 vin",
        "Desk lamp",
        "Hall light",
        "Reading lamp",
        "Study light",
    )
    assert "Secret Lamp" not in result
    assert "Disabled Lamp" not in result
    assert "Stale Lamp" not in result
    assert "Cleared Lamp" not in result
    assert "raw object only" not in result
    assert "13.5" not in result

    # Live rename and unexpose immediately affect the next collection.
    entity_registry.async_update_entity(auto_light.entity_id, name="Atelier lamp")
    async_expose_entity(hass, CONVERSATION_DOMAIN, "light.hall_explicit", False)
    updated = collect_stt_vocabulary(
        hass,
        {CONF_CUSTOM_VOCABULARY: "", CONF_ASSIST_VOCABULARY: True},
    )
    assert updated == (
        "Atelier lamp",
        "Cave à vin",
        "Reading lamp",
        "desk lamp",
        "Study light",
    )


async def test_assist_selection_respects_priority_bounds_and_skips_oversized(
    hass: HomeAssistant,
    entity_registry: er.EntityRegistry,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Custom phrases win, preferred names precede aliases and oversized terms skip."""
    monkeypatch.setattr(
        "custom_components.mistral_conversation.vocabulary.MAX_STT_VOCABULARY_PHRASES",
        4,
    )
    for object_id, name, extra in (
        ("desk", "Desk lamp", ["Reading lamp"]),
        ("hall", "Hall light", ["Entryway"]),
        ("kitchen", "Kitchen spot", ["Counter"]),
    ):
        entry = entity_registry.async_get_or_create(
            "light",
            "demo",
            object_id,
            suggested_object_id=object_id,
            original_name=name,
        )
        entity_registry.async_update_entity(
            entry.entity_id, aliases=[er.COMPUTED_NAME, *extra]
        )
        hass.states.async_set(entry.entity_id, "on")

    # 1 custom + 3 preferred names fill the 4-phrase cap before any extra alias.
    assert collect_stt_vocabulary(
        hass,
        {CONF_CUSTOM_VOCABULARY: "Custom one", CONF_ASSIST_VOCABULARY: True},
    ) == ("Custom one", "Desk lamp", "Hall light", "Kitchen spot")

    # Adding an alias to custom phrases gives it priority.
    assert collect_stt_vocabulary(
        hass,
        {
            CONF_CUSTOM_VOCABULARY: "Custom one\nReading lamp",
            CONF_ASSIST_VOCABULARY: True,
        },
    ) == ("Custom one", "Reading lamp", "Desk lamp", "Hall light")

    # Total byte budget skips an automatic phrase that cannot fit whole and
    # continues with the next eligible shorter phrase.
    monkeypatch.setattr(
        "custom_components.mistral_conversation.vocabulary.MAX_STT_VOCABULARY_PHRASES",
        10,
    )
    monkeypatch.setattr(
        "custom_components.mistral_conversation.vocabulary.MAX_STT_VOCABULARY_TOTAL_BYTES",
        25,
    )
    long_entity = entity_registry.async_get_or_create(
        "light",
        "demo",
        "long",
        suggested_object_id="long_name",
        original_name="A" * 40,
    )
    hass.states.async_set(long_entity.entity_id, "on")
    short_entity = entity_registry.async_get_or_create(
        "light",
        "demo",
        "zz_short",
        suggested_object_id="zz_short",
        original_name="Zed",
    )
    hass.states.async_set(short_entity.entity_id, "on")

    bounded = collect_stt_vocabulary(
        hass,
        {CONF_CUSTOM_VOCABULARY: "1234567890", CONF_ASSIST_VOCABULARY: True},
    )
    assert "A" * 40 not in bounded
    # 10 + 9 ("Desk lamp") + 3 ("Zed") = 22 <= 25; longer names are skipped.
    assert bounded == ("1234567890", "Desk lamp", "Zed")


async def test_assist_collection_is_stable_across_registry_shuffling(
    hass: HomeAssistant,
    entity_registry: er.EntityRegistry,
) -> None:
    """Large shuffled registries produce the exact same bounded vocabulary."""
    specs = [
        (f"ent_{idx:03d}", f"Device {idx:03d}", f"Alias {idx:03d}")
        for idx in range(300)
    ]
    rng = random.Random(42)
    rng.shuffle(specs)
    for object_id, name, alias in specs:
        entry = entity_registry.async_get_or_create(
            "light",
            "demo",
            object_id,
            suggested_object_id=object_id,
            original_name=name,
        )
        entity_registry.async_update_entity(
            entry.entity_id, aliases=[er.COMPUTED_NAME, alias]
        )
        hass.states.async_set(entry.entity_id, "on")

    first = collect_stt_vocabulary(
        hass,
        {CONF_CUSTOM_VOCABULARY: "Priority term", CONF_ASSIST_VOCABULARY: True},
    )
    assert len(first) == MAX_STT_VOCABULARY_PHRASES
    assert first[0] == "Priority term"
    assert first[1:] == tuple(f"Device {idx:03d}" for idx in range(255))

    # Remove and re-add states in reverse order so StateMachine iteration flips.
    for object_id, _name, _alias in reversed(specs):
        hass.states.async_remove(f"light.{object_id}")
    for object_id, _name, _alias in reversed(specs):
        hass.states.async_set(f"light.{object_id}", "on")
    second = collect_stt_vocabulary(
        hass,
        {CONF_CUSTOM_VOCABULARY: "Priority term", CONF_ASSIST_VOCABULARY: True},
    )
    assert second == first


async def test_full_custom_vocabulary_skips_assist_lookup(
    hass: HomeAssistant,
) -> None:
    """When custom phrases already fill the cap, Assist exposure is not queried."""
    full_custom = "\n".join(f"p{idx}" for idx in range(MAX_STT_VOCABULARY_PHRASES))
    with patch(
        "custom_components.mistral_conversation.vocabulary.async_should_expose"
    ) as should_expose:
        result = collect_stt_vocabulary(
            hass,
            {CONF_CUSTOM_VOCABULARY: full_custom, CONF_ASSIST_VOCABULARY: True},
        )
    assert len(result) == MAX_STT_VOCABULARY_PHRASES
    should_expose.assert_not_called()

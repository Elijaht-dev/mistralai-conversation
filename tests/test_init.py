"""Tests for integration setup, unload, migration, and repair issues."""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from homeassistant.components import conversation
from homeassistant.config_entries import ConfigEntryState
from homeassistant.const import (
    CONF_API_KEY,
    CONF_LLM_HASS_API,
    CONF_MODEL,
    CONF_PROMPT,
    CONF_REGION,
)
from homeassistant.core import HomeAssistant
from homeassistant.helpers import (
    device_registry as dr,
)
from homeassistant.helpers import (
    entity_registry as er,
)
from homeassistant.helpers import (
    issue_registry as ir,
)
from homeassistant.setup import async_setup_component

from custom_components.mistral_conversation import (
    async_migrate_entry,
    async_remove_entry,
)
from custom_components.mistral_conversation.api import MistralClientResources
from custom_components.mistral_conversation.const import (
    CONF_ADDITIONAL_LANGUAGES,
    CONF_ASSIST_VOCABULARY,
    CONF_CUSTOM_VOCABULARY,
    CONF_IMAGE_MODEL,
    CONF_MAX_TOKENS,
    CONF_NORMALIZE_AUDIO,
    CONF_REASONING_EFFORT,
    CONF_SAFE_PROMPT,
    CONF_SYNTHESIS_MODE,
    CONF_TARGET_LOUDNESS,
    CONF_TEMPERATURE,
    CONF_TRANSCRIPTION_LANGUAGE,
    CONF_TRANSCRIPTION_MODE,
    CONF_VOICE_ID,
    CONF_WEB_SEARCH,
    DEFAULT_AI_TASK_OPTIONS,
    DEFAULT_CONVERSATION_OPTIONS,
    DEFAULT_IMAGE_MODEL,
    DEFAULT_STT_MODEL,
    DEFAULT_STT_OPTIONS,
    DEFAULT_TARGET_LOUDNESS,
    DEFAULT_TTS_MODEL,
    DOMAIN,
    SUBENTRY_TYPE_AI_TASK,
    SUBENTRY_TYPE_CONVERSATION,
    SUBENTRY_TYPE_STT,
    SUBENTRY_TYPE_TTS,
    MistralModel,
)
from tests.ha import MockConfigEntry

from .helpers import mistral_error


async def test_setup_creates_entity_and_service_device(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
    entity_registry: er.EntityRegistry,
    device_registry: dr.DeviceRegistry,
) -> None:
    """A loaded subentry creates one registered conversation service."""
    state = hass.states.get("conversation.mistral_conversation")
    assert state is not None
    subentry = next(iter(mock_config_entry.subentries.values()))

    entity = entity_registry.async_get("conversation.mistral_conversation")
    assert entity is not None
    assert entity.unique_id == subentry.subentry_id
    assert entity.config_entry_id == mock_config_entry.entry_id
    assert entity.config_subentry_id == subentry.subentry_id
    assert entity.translation_key == "conversation"

    device = (
        device_registry.async_get_device_by_identifier(
            (DOMAIN, subentry.subentry_id), mock_config_entry.entry_id
        )
        if hasattr(device_registry, "async_get_device_by_identifier")
        else device_registry.async_get_device(
            identifiers={(DOMAIN, subentry.subentry_id)}
        )
    )
    assert device is not None
    assert device.name == "Mistral conversation"
    assert device.manufacturer == "Mistral AI"
    assert device.model == "Mistral Small"
    assert device.model_id == "mistral-small-latest"
    assert device.entry_type is dr.DeviceEntryType.SERVICE


async def test_unload_closes_client(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
) -> None:
    """Unloading removes entities and closes SDK resources."""
    assert await hass.config_entries.async_unload(mock_config_entry.entry_id)
    await hass.async_block_till_done()

    assert mock_config_entry.state is ConfigEntryState.NOT_LOADED
    assert (
        conversation.async_get_agent(hass, "conversation.mistral_conversation") is None
    )
    mock_init_component.__exit__.assert_called_once_with(None, None, None)
    mock_init_component.__aexit__.assert_awaited_once_with(None, None, None)


async def test_platform_setup_failure_closes_client(
    hass, mock_config_entry, mock_provider
):
    """Failure after discovery still releases SDK and compatibility resources."""
    with patch.object(
        hass.config_entries,
        "async_forward_entry_setups",
        side_effect=RuntimeError("platform setup"),
    ):
        assert await async_setup_component(hass, DOMAIN, {})
        await hass.async_block_till_done()
    assert mock_config_entry.state is ConfigEntryState.SETUP_ERROR
    mock_provider.__exit__.assert_called_once()
    mock_provider.__aexit__.assert_awaited_once()


async def test_setup_auth_failure_closes_client(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_mistral_client: MagicMock,
) -> None:
    """A first-refresh auth failure starts reauth and releases resources."""
    with (
        patch(
            "custom_components.mistral_conversation.coordinator.async_create_client",
            return_value=MistralClientResources(mock_mistral_client),
        ),
        patch(
            "custom_components.mistral_conversation.coordinator.async_get_models",
            new_callable=AsyncMock,
            side_effect=mistral_error(401, "bad key"),
        ),
    ):
        assert await async_setup_component(hass, DOMAIN, {})
        await hass.async_block_till_done()

    assert mock_config_entry.state is ConfigEntryState.SETUP_ERROR
    mock_mistral_client.__exit__.assert_called_once()
    mock_mistral_client.__aexit__.assert_awaited_once()


async def test_setup_connection_failure_enters_retry(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_mistral_client: MagicMock,
) -> None:
    """Transient first-refresh failures leave the entry retryable."""
    with (
        patch(
            "custom_components.mistral_conversation.coordinator.async_create_client",
            return_value=MistralClientResources(mock_mistral_client),
        ),
        patch(
            "custom_components.mistral_conversation.coordinator.async_get_models",
            new_callable=AsyncMock,
            side_effect=mistral_error(503, "offline"),
        ),
    ):
        assert await async_setup_component(hass, DOMAIN, {})
        await hass.async_block_till_done()

    assert mock_config_entry.state is ConfigEntryState.SETUP_RETRY
    mock_mistral_client.__aexit__.assert_awaited_once()


async def test_deprecation_issue_created_and_cleared(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
    issue_registry: ir.IssueRegistry,
) -> None:
    """Coordinator refreshes keep model-retirement issues current."""
    subentry = next(iter(mock_config_entry.subentries.values()))
    issue_id = f"model_deprecated_{subentry.subentry_id}"
    deprecated = MistralModel(
        id="mistral-small-latest",
        deprecation=datetime(2027, 1, 2, tzinfo=UTC),
        replacement_model="mistral-small-next",
    )

    mock_config_entry.runtime_data.async_set_updated_data([deprecated])
    assert issue_registry.async_get_issue(DOMAIN, issue_id) is not None

    mock_config_entry.runtime_data.async_set_updated_data(
        [MistralModel(id="mistral-small-latest")]
    )
    assert issue_registry.async_get_issue(DOMAIN, issue_id) is None


async def test_remove_entry_clears_deprecation_issue(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    issue_registry: ir.IssueRegistry,
) -> None:
    """Deleting an entry removes its nonpersistent repair records."""
    subentry = next(iter(mock_config_entry.subentries.values()))
    issue_id = f"model_deprecated_{subentry.subentry_id}"
    ir.async_create_issue(
        hass,
        DOMAIN,
        issue_id,
        is_fixable=True,
        is_persistent=False,
        severity=ir.IssueSeverity.WARNING,
        translation_key="model_deprecated",
    )

    await async_remove_entry(hass, mock_config_entry)

    assert issue_registry.async_get_issue(DOMAIN, issue_id) is None


@pytest.mark.parametrize(
    "effort", ["auto", "none", "minimal", "low", "medium", "high", "xhigh", "max"]
)
async def test_migration_preserves_reasoning_selection(
    hass: HomeAssistant,
    effort: str,
) -> None:
    """Migration preserves reasoning settings for explicit later reconfiguration."""
    entry = MockConfigEntry(
        domain=DOMAIN,
        data={CONF_API_KEY: "test-api-key"},
        version=1,
        minor_version=1,
        subentries_data=[
            {
                "data": {
                    **DEFAULT_CONVERSATION_OPTIONS,
                    CONF_REASONING_EFFORT: effort,
                },
                "subentry_type": SUBENTRY_TYPE_CONVERSATION,
                "title": "Test assistant",
                "unique_id": None,
            }
        ],
    )
    entry.add_to_hass(hass)
    subentry = next(iter(entry.subentries.values()))

    assert await async_migrate_entry(hass, entry)
    assert subentry.data[CONF_REASONING_EFFORT] == effort


async def test_migration_normalizes_preview_data(
    hass: HomeAssistant,
) -> None:
    """Version 1.1 values are normalized without enabling removed APIs."""
    entry = MockConfigEntry(
        title="Mistral AI",
        domain=DOMAIN,
        data={CONF_API_KEY: "test-api-key"},
        version=1,
        minor_version=1,
        subentries_data=[
            {
                "data": {
                    CONF_MODEL: "custom",
                    CONF_PROMPT: "Custom prompt",
                    CONF_MAX_TOKENS: -1,
                    CONF_TEMPERATURE: 4,
                    CONF_REASONING_EFFORT: "unsupported",
                    CONF_SAFE_PROMPT: "yes",
                },
                "subentry_type": SUBENTRY_TYPE_CONVERSATION,
                "title": "Chat only",
                "unique_id": None,
            },
            {
                "data": {
                    **DEFAULT_CONVERSATION_OPTIONS,
                    CONF_LLM_HASS_API: "assist",
                },
                "subentry_type": SUBENTRY_TYPE_CONVERSATION,
                "title": "Legacy API",
                "unique_id": None,
            },
        ],
    )
    entry.add_to_hass(hass)

    assert await async_migrate_entry(hass, entry)

    assert entry.minor_version == 11
    chat_only, legacy = [
        subentry
        for subentry in entry.subentries.values()
        if subentry.subentry_type == SUBENTRY_TYPE_CONVERSATION
    ]
    assert CONF_LLM_HASS_API not in chat_only.data
    assert chat_only.data[CONF_MODEL] == "custom"
    assert chat_only.data[CONF_PROMPT] == "Custom prompt"
    assert chat_only.data[CONF_MAX_TOKENS] == 2048
    assert chat_only.data[CONF_TEMPERATURE] == 0.2
    assert chat_only.data[CONF_REASONING_EFFORT] == "none"
    assert chat_only.data[CONF_SAFE_PROMPT] is False
    assert legacy.data[CONF_LLM_HASS_API] == ["assist"]
    assert legacy.data[CONF_MODEL] == "mistral-small-latest"
    ai_task_entry = next(
        subentry
        for subentry in entry.subentries.values()
        if subentry.subentry_type == SUBENTRY_TYPE_AI_TASK
    )
    stt_entry = next(
        subentry
        for subentry in entry.subentries.values()
        if subentry.subentry_type == SUBENTRY_TYPE_STT
    )
    assert ai_task_entry.data == {
        **DEFAULT_AI_TASK_OPTIONS,
        CONF_IMAGE_MODEL: DEFAULT_IMAGE_MODEL,
    }
    assert ai_task_entry.data[CONF_MODEL] == "mistral-small-latest"
    assert stt_entry.data == DEFAULT_STT_OPTIONS


async def test_migration_does_not_duplicate_voice_platform_subentries(
    hass: HomeAssistant,
) -> None:
    """Version 1.2 accounts keep existing AI Task and STT subentries."""
    entry = MockConfigEntry(
        title="Mistral AI",
        domain=DOMAIN,
        data={CONF_API_KEY: "test-api-key"},
        version=1,
        minor_version=2,
        subentries_data=[
            {
                "data": DEFAULT_CONVERSATION_OPTIONS,
                "subentry_type": SUBENTRY_TYPE_CONVERSATION,
                "title": "Conversation",
                "unique_id": None,
            },
            {
                "data": DEFAULT_AI_TASK_OPTIONS,
                "subentry_type": SUBENTRY_TYPE_AI_TASK,
                "title": "AI Task",
                "unique_id": None,
            },
            {
                "data": DEFAULT_STT_OPTIONS,
                "subentry_type": SUBENTRY_TYPE_STT,
                "title": "STT",
                "unique_id": None,
            },
        ],
    )
    entry.add_to_hass(hass)

    assert await async_migrate_entry(hass, entry)

    assert entry.minor_version == 11
    assert [subentry.subentry_type for subentry in entry.subentries.values()].count(
        SUBENTRY_TYPE_AI_TASK
    ) == 1
    assert [subentry.subentry_type for subentry in entry.subentries.values()].count(
        SUBENTRY_TYPE_STT
    ) == 1


async def test_migration_rejects_unknown_major_version(
    hass: HomeAssistant,
) -> None:
    """Future major entry formats are not modified speculatively."""
    entry = MockConfigEntry(
        title="Future",
        domain=DOMAIN,
        data={CONF_API_KEY: "test-api-key"},
        version=2,
        minor_version=1,
    )
    entry.add_to_hass(hass)

    assert not await async_migrate_entry(hass, entry)
    assert entry.version == 2
    assert entry.minor_version == 1


@pytest.mark.parametrize("saved", [{}, {CONF_REGION: "us"}])
async def test_migration_preserves_account_region(hass, saved):
    """Migration 1.8 makes the previous endpoint explicit without changing a key."""
    entry = MockConfigEntry(
        domain=DOMAIN,
        version=1,
        minor_version=7,
        data={CONF_API_KEY: "test-api-key", **saved},
    )
    entry.add_to_hass(hass)
    assert await async_migrate_entry(hass, entry)
    assert entry.minor_version == 11
    assert entry.data == {CONF_API_KEY: "test-api-key", CONF_REGION: "global", **saved}
    before = entry.as_dict()
    assert await async_migrate_entry(hass, entry)
    assert entry.as_dict() == before


@pytest.mark.parametrize("minor_version", [1, 3, 4, 5, 6])
@pytest.mark.parametrize("selection", [None, "pipeline", "auto", "fr", "legacy"])
async def test_migration_preserves_transcription_language(
    hass, minor_version, selection
):
    """Migration 1.7 materializes legacy behavior without replacing saved choices."""
    original = {
        CONF_MODEL: "ft:transcription",
        CONF_TRANSCRIPTION_MODE: "realtime",
        **({CONF_TRANSCRIPTION_LANGUAGE: selection} if selection is not None else {}),
    }
    entry = MockConfigEntry(
        domain=DOMAIN,
        version=1,
        minor_version=minor_version,
        data={CONF_API_KEY: "test-api-key"},
        subentries_data=[
            {
                "subentry_type": SUBENTRY_TYPE_STT,
                "data": original,
                "title": "Existing microphone",
                "unique_id": "test-microphone",
            }
        ],
    )
    entry.add_to_hass(hass)
    subentry = next(iter(entry.subentries.values()))
    subentry_id = subentry.subentry_id
    assert await async_migrate_entry(hass, entry)
    assert entry.minor_version == 11
    assert entry.subentries[subentry_id] is subentry
    assert subentry.title == "Existing microphone"
    assert subentry.unique_id == "test-microphone"
    assert subentry.data == {
        **original,
        CONF_TRANSCRIPTION_LANGUAGE: selection or "legacy",
        CONF_ADDITIONAL_LANGUAGES: "",
        CONF_CUSTOM_VOCABULARY: "",
        CONF_ASSIST_VOCABULARY: False,
    }
    before = entry.as_dict()
    assert await async_migrate_entry(hass, entry)
    assert entry.as_dict() == before


async def test_migration_keeps_existing_tts_audio_unchanged(
    hass: HomeAssistant,
) -> None:
    """Version 1.3 TTS settings retain their voice and opt out of normalization."""
    entry = MockConfigEntry(
        title="Mistral AI",
        domain=DOMAIN,
        data={CONF_API_KEY: "test-api-key"},
        version=1,
        minor_version=3,
        subentries_data=[
            {
                "data": {CONF_MODEL: DEFAULT_TTS_MODEL, CONF_VOICE_ID: "voice-1"},
                "subentry_type": SUBENTRY_TYPE_TTS,
                "title": "Existing speaker",
                "unique_id": None,
            }
        ],
    )
    entry.add_to_hass(hass)
    subentry = next(iter(entry.subentries.values()))

    assert await async_migrate_entry(hass, entry)
    assert entry.minor_version == 11
    assert subentry.data == {
        CONF_MODEL: DEFAULT_TTS_MODEL,
        CONF_VOICE_ID: "voice-1",
        CONF_SYNTHESIS_MODE: "standard",
        CONF_ADDITIONAL_LANGUAGES: "",
        CONF_NORMALIZE_AUDIO: False,
        CONF_TARGET_LOUDNESS: DEFAULT_TARGET_LOUDNESS,
    }
    assert await async_migrate_entry(hass, entry)
    assert entry.minor_version == 11
    assert len(entry.subentries) == 1


@pytest.mark.parametrize("saved_mode", [None, "realtime"])
async def test_migration_preserves_speech_settings_and_subentry_ids(hass, saved_mode):
    """Version 1.6 materializes Standard while preserving explicit choices."""
    original = {
        CONF_MODEL: "ft:voice",
        CONF_VOICE_ID: "test-custom-voice",
        CONF_NORMALIZE_AUDIO: False,
        CONF_TARGET_LOUDNESS: -18,
        **({CONF_SYNTHESIS_MODE: saved_mode} if saved_mode else {}),
    }
    entry = MockConfigEntry(
        domain=DOMAIN,
        version=1,
        minor_version=5,
        data={CONF_API_KEY: "test-api-key"},
        subentries_data=[
            {
                "subentry_type": SUBENTRY_TYPE_TTS,
                "data": original,
                "title": "Existing voice",
                "unique_id": None,
            }
        ],
    )
    entry.add_to_hass(hass)
    before = tuple(entry.subentries)
    assert await async_migrate_entry(hass, entry)
    assert tuple(entry.subentries) == before
    subentry = next(iter(entry.subentries.values()))
    assert subentry.data == {
        **original,
        CONF_SYNTHESIS_MODE: saved_mode or "standard",
        CONF_ADDITIONAL_LANGUAGES: "",
    }
    assert entry.minor_version == 11
    assert await async_migrate_entry(hass, entry)
    assert subentry.data == {
        **original,
        CONF_SYNTHESIS_MODE: saved_mode or "standard",
        CONF_ADDITIONAL_LANGUAGES: "",
    }


@pytest.mark.parametrize("explicit", [False, True])
async def test_migration_materializes_old_defaults_and_preserves_settings(
    hass, explicit
):
    """Configuration 1.5 never replaces an existing voice, model or audio option."""
    original = {
        SUBENTRY_TYPE_AI_TASK: {CONF_IMAGE_MODEL: "ft:image"} if explicit else {},
        SUBENTRY_TYPE_STT: {
            CONF_MODEL: "voxtral-mini-transcribe-realtime-2602",
            CONF_TRANSCRIPTION_MODE: "realtime",
        }
        if explicit
        else {},
        SUBENTRY_TYPE_TTS: {
            CONF_VOICE_ID: "test-voice",
            CONF_NORMALIZE_AUDIO: False,
            CONF_TARGET_LOUDNESS: -20,
            **({CONF_MODEL: "ft:speech"} if explicit else {}),
        },
    }
    entry = MockConfigEntry(
        domain=DOMAIN,
        data={CONF_API_KEY: "test-api-key"},
        version=1,
        minor_version=4,
        subentries_data=[
            {"subentry_type": kind, "data": data, "title": kind, "unique_id": None}
            for kind, data in original.items()
        ],
    )
    entry.add_to_hass(hass)
    assert await async_migrate_entry(hass, entry)
    assert entry.minor_version == 11
    by_type = {
        subentry.subentry_type: dict(subentry.data)
        for subentry in entry.subentries.values()
    }
    for kind, data in original.items():
        assert by_type[kind].items() >= data.items()
    if not explicit:
        assert by_type[SUBENTRY_TYPE_AI_TASK][CONF_IMAGE_MODEL] == DEFAULT_IMAGE_MODEL
        assert by_type[SUBENTRY_TYPE_STT] == {
            CONF_MODEL: DEFAULT_STT_MODEL,
            CONF_TRANSCRIPTION_MODE: "auto",
            CONF_TRANSCRIPTION_LANGUAGE: "legacy",
            CONF_ADDITIONAL_LANGUAGES: "",
            CONF_CUSTOM_VOCABULARY: "",
            CONF_ASSIST_VOCABULARY: False,
        }
        assert by_type[SUBENTRY_TYPE_TTS][CONF_MODEL] == DEFAULT_TTS_MODEL
    assert await async_migrate_entry(hass, entry)
    assert by_type == {
        subentry.subentry_type: dict(subentry.data)
        for subentry in entry.subentries.values()
    }


@pytest.mark.parametrize("saved_mode", [None, "standard", "premium"])
async def test_migration_preserves_web_search_setting(
    hass: HomeAssistant, saved_mode: str | None
) -> None:
    """Migration 1.9 keeps web search disabled by default and preserves choices."""
    original = {
        CONF_MODEL: "mistral-5-nano",
        CONF_SAFE_PROMPT: False,
        **({CONF_WEB_SEARCH: saved_mode} if saved_mode is not None else {}),
    }
    entry = MockConfigEntry(
        domain=DOMAIN,
        version=1,
        minor_version=8,
        data={CONF_API_KEY: "test-api-key", CONF_REGION: "global"},
        subentries_data=[
            {
                "subentry_type": SUBENTRY_TYPE_CONVERSATION,
                "data": original,
                "title": "Existing conversation",
                "unique_id": "conv-1",
            },
            {
                "subentry_type": SUBENTRY_TYPE_AI_TASK,
                "data": DEFAULT_AI_TASK_OPTIONS.copy(),
                "title": "AI Task",
                "unique_id": None,
            },
        ],
    )
    entry.add_to_hass(hass)
    conv_subentry = next(
        sub
        for sub in entry.subentries.values()
        if sub.subentry_type == SUBENTRY_TYPE_CONVERSATION
    )
    ai_task_subentry = next(
        sub
        for sub in entry.subentries.values()
        if sub.subentry_type == SUBENTRY_TYPE_AI_TASK
    )
    assert await async_migrate_entry(hass, entry)
    assert entry.minor_version == 11
    assert conv_subentry.data == {**original, CONF_WEB_SEARCH: saved_mode or "off"}
    assert CONF_WEB_SEARCH not in ai_task_subentry.data
    before = entry.as_dict()
    assert await async_migrate_entry(hass, entry)
    assert entry.as_dict() == before


async def test_migration_1_10_adds_stt_vocabulary_defaults_and_preserves_explicit(
    hass: HomeAssistant,
) -> None:
    """Migration 1.10 updates STT subentries only and preserves independent settings."""
    entry = MockConfigEntry(
        domain=DOMAIN,
        version=1,
        minor_version=9,
        data={CONF_API_KEY: "test-api-key", CONF_REGION: "eu"},
        subentries_data=[
            {
                "subentry_type": SUBENTRY_TYPE_STT,
                "data": {
                    CONF_MODEL: "voxtral-mini-transcribe-3-1",
                    CONF_TRANSCRIPTION_MODE: "batch",
                    CONF_TRANSCRIPTION_LANGUAGE: "fr",
                },
                "title": "Kitchen mic",
                "unique_id": "stt-1",
            },
            {
                "subentry_type": SUBENTRY_TYPE_STT,
                "data": {
                    CONF_MODEL: "voxtral-mini-transcribe-realtime-3-1",
                    CONF_TRANSCRIPTION_MODE: "realtime",
                    CONF_TRANSCRIPTION_LANGUAGE: "pipeline",
                    CONF_CUSTOM_VOCABULARY: "Klara Moreau",
                    CONF_ASSIST_VOCABULARY: True,
                },
                "title": "Office mic",
                "unique_id": "stt-2",
            },
            {
                "subentry_type": SUBENTRY_TYPE_CONVERSATION,
                "data": DEFAULT_CONVERSATION_OPTIONS.copy(),
                "title": "Conversation",
                "unique_id": None,
            },
            {
                "subentry_type": SUBENTRY_TYPE_AI_TASK,
                "data": DEFAULT_AI_TASK_OPTIONS.copy(),
                "title": "AI Task",
                "unique_id": None,
            },
            {
                "subentry_type": SUBENTRY_TYPE_TTS,
                "data": {CONF_MODEL: DEFAULT_TTS_MODEL, CONF_VOICE_ID: "voice-1"},
                "title": "Speaker",
                "unique_id": None,
            },
        ],
    )
    entry.add_to_hass(hass)
    before_ids = tuple(entry.subentries)

    assert await async_migrate_entry(hass, entry)
    assert entry.minor_version == 11
    assert tuple(entry.subentries) == before_ids

    by_title = {sub.title: sub for sub in entry.subentries.values()}
    assert by_title["Kitchen mic"].data == {
        CONF_MODEL: "voxtral-mini-transcribe-3-1",
        CONF_TRANSCRIPTION_MODE: "batch",
        CONF_TRANSCRIPTION_LANGUAGE: "fr",
        CONF_ADDITIONAL_LANGUAGES: "",
        CONF_CUSTOM_VOCABULARY: "",
        CONF_ASSIST_VOCABULARY: False,
    }
    assert by_title["Office mic"].data == {
        CONF_MODEL: "voxtral-mini-transcribe-realtime-3-1",
        CONF_TRANSCRIPTION_MODE: "realtime",
        CONF_TRANSCRIPTION_LANGUAGE: "pipeline",
        CONF_ADDITIONAL_LANGUAGES: "",
        CONF_CUSTOM_VOCABULARY: "Klara Moreau",
        CONF_ASSIST_VOCABULARY: True,
    }
    for non_stt in ("Conversation", "AI Task", "Speaker"):
        assert CONF_CUSTOM_VOCABULARY not in by_title[non_stt].data
        assert CONF_ASSIST_VOCABULARY not in by_title[non_stt].data

    snapshot = entry.as_dict()
    assert await async_migrate_entry(hass, entry)
    assert entry.as_dict() == snapshot


async def test_stt_vocabulary_paused_warning_lifecycle_and_independence(
    hass: HomeAssistant,
    mock_provider: MagicMock,
    issue_registry: ir.IssueRegistry,
) -> None:
    """One warning per paused STT entity updates on refresh, opt-out and removal."""
    entry = MockConfigEntry(
        title="Mistral AI",
        domain=DOMAIN,
        data={CONF_API_KEY: "test-api-key", CONF_REGION: "global"},
        version=1,
        minor_version=10,
        subentries_data=[
            {
                "subentry_type": SUBENTRY_TYPE_STT,
                "data": {
                    CONF_MODEL: "voxtral-mini-transcribe-3-1",
                    CONF_TRANSCRIPTION_MODE: "auto",
                    CONF_TRANSCRIPTION_LANGUAGE: "pipeline",
                    CONF_CUSTOM_VOCABULARY: "Secret-Term-Alpha",
                    CONF_ASSIST_VOCABULARY: False,
                },
                "title": "Kitchen mic",
                "unique_id": None,
            },
            {
                "subentry_type": SUBENTRY_TYPE_STT,
                "data": {
                    CONF_MODEL: "voxtral-unsupported",
                    CONF_TRANSCRIPTION_MODE: "auto",
                    CONF_TRANSCRIPTION_LANGUAGE: "pipeline",
                    CONF_CUSTOM_VOCABULARY: "",
                    CONF_ASSIST_VOCABULARY: True,
                },
                "title": "Hall mic",
                "unique_id": None,
            },
            {
                "subentry_type": SUBENTRY_TYPE_STT,
                "data": {
                    CONF_MODEL: "voxtral-unsupported",
                    CONF_TRANSCRIPTION_MODE: "auto",
                    CONF_TRANSCRIPTION_LANGUAGE: "pipeline",
                    CONF_CUSTOM_VOCABULARY: "",
                    CONF_ASSIST_VOCABULARY: False,
                },
                "title": "Plain mic",
                "unique_id": None,
            },
        ],
    )
    entry.add_to_hass(hass)
    assert await async_setup_component(hass, DOMAIN, {})
    await hass.async_block_till_done()

    by_title = {sub.title: sub for sub in entry.subentries.values()}
    kitchen = by_title["Kitchen mic"]
    hall = by_title["Hall mic"]
    plain = by_title["Plain mic"]
    kitchen_issue_id = f"stt_vocabulary_paused_{kitchen.subentry_id}"
    hall_issue_id = f"stt_vocabulary_paused_{hall.subentry_id}"
    plain_issue_id = f"stt_vocabulary_paused_{plain.subentry_id}"

    # Initial discovery has no STT models: enabled entities warn, disabled stays silent.
    kitchen_issue = issue_registry.async_get_issue(DOMAIN, kitchen_issue_id)
    assert kitchen_issue is not None
    assert not kitchen_issue.is_fixable
    assert kitchen_issue.severity is ir.IssueSeverity.WARNING
    assert kitchen_issue.translation_key == "stt_vocabulary_paused"
    assert kitchen_issue.translation_placeholders == {
        "model": "voxtral-mini-transcribe-3-1",
        "subentry_name": "Kitchen mic",
    }
    assert "Secret-Term-Alpha" not in repr(kitchen_issue)
    assert issue_registry.async_get_issue(DOMAIN, hall_issue_id) is not None
    assert issue_registry.async_get_issue(DOMAIN, plain_issue_id) is None

    # Discovery confirms context_bias on Kitchen's model and explicitly refuses Hall's,
    # while also deprecating Hall's model to prove both issues remain independent.
    entry.runtime_data.async_set_updated_data(
        [
            MistralModel(
                id="voxtral-mini-transcribe-3-1",
                audio_transcription=True,
                audio_transcription_modes=("offline",),
                audio_transcription_context_bias=True,
            ),
            MistralModel(
                id="voxtral-unsupported",
                audio_transcription=True,
                audio_transcription_modes=("offline",),
                audio_transcription_context_bias=False,
                deprecation=datetime(2027, 3, 1, tzinfo=UTC),
                replacement_model="voxtral-mini-transcribe-3-1",
            ),
        ]
    )
    assert issue_registry.async_get_issue(DOMAIN, kitchen_issue_id) is None
    assert issue_registry.async_get_issue(DOMAIN, hall_issue_id) is not None
    assert (
        issue_registry.async_get_issue(DOMAIN, f"model_deprecated_{hall.subentry_id}")
        is not None
    )

    # Disabling vocabulary clears Hall's warning while keeping its deprecation repair.
    hass.config_entries.async_update_subentry(
        entry,
        hall,
        data={**hall.data, CONF_ASSIST_VOCABULARY: False},
    )
    await hass.async_block_till_done()
    assert issue_registry.async_get_issue(DOMAIN, hall_issue_id) is None

    # Re-enabling on an unknown model recreates the warning; removal clears it.
    hass.config_entries.async_update_subentry(
        entry,
        hall,
        data={**hall.data, CONF_ASSIST_VOCABULARY: True},
    )
    await hass.async_block_till_done()
    assert issue_registry.async_get_issue(DOMAIN, hall_issue_id) is not None
    assert hass.config_entries.async_remove_subentry(entry, hall.subentry_id)
    await hass.async_block_till_done()
    assert issue_registry.async_get_issue(DOMAIN, hall_issue_id) is None

    # Removing the entry cleans up any remaining paused-vocabulary warnings.
    entry.runtime_data.async_set_updated_data([])
    assert issue_registry.async_get_issue(DOMAIN, kitchen_issue_id) is not None
    await async_remove_entry(hass, entry)
    assert issue_registry.async_get_issue(DOMAIN, kitchen_issue_id) is None


async def test_unload_and_remove_stt_subentry_never_orphans_vocabulary_warning(
    hass: HomeAssistant,
    mock_provider: MagicMock,
    issue_registry: ir.IssueRegistry,
) -> None:
    """Removing a paused STT subentry while unloaded leaves no stale warning."""
    entry = MockConfigEntry(
        title="Mistral AI",
        domain=DOMAIN,
        data={CONF_API_KEY: "test-api-key", CONF_REGION: "global"},
        version=1,
        minor_version=10,
        subentries_data=[
            {
                "subentry_type": SUBENTRY_TYPE_STT,
                "data": {
                    CONF_MODEL: "ft:custom-stt",
                    CONF_TRANSCRIPTION_MODE: "auto",
                    CONF_TRANSCRIPTION_LANGUAGE: "pipeline",
                    CONF_CUSTOM_VOCABULARY: "Klara Moreau",
                    CONF_ASSIST_VOCABULARY: False,
                },
                "title": "Temporary mic",
                "unique_id": None,
            }
        ],
    )
    entry.add_to_hass(hass)
    assert await async_setup_component(hass, DOMAIN, {})
    await hass.async_block_till_done()

    subentry = next(iter(entry.subentries.values()))
    issue_id = f"stt_vocabulary_paused_{subentry.subentry_id}"
    assert issue_registry.async_get_issue(DOMAIN, issue_id) is not None

    # Unload clears the warning; removing the subentry while unloaded and
    # reloading must not resurrect it.
    assert await hass.config_entries.async_unload(entry.entry_id)
    assert issue_registry.async_get_issue(DOMAIN, issue_id) is None
    assert hass.config_entries.async_remove_subentry(entry, subentry.subentry_id)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    assert issue_registry.async_get_issue(DOMAIN, issue_id) is None


async def test_unload_detaches_issue_listener_before_close(
    hass: HomeAssistant,
    mock_provider: MagicMock,
    issue_registry: ir.IssueRegistry,
) -> None:
    """A coordinator notification during async_close cannot recreate paused warnings."""
    entry = MockConfigEntry(
        title="Mistral AI",
        domain=DOMAIN,
        data={CONF_API_KEY: "test-api-key", CONF_REGION: "global"},
        version=1,
        minor_version=10,
        subentries_data=[
            {
                "subentry_type": SUBENTRY_TYPE_STT,
                "data": {
                    CONF_MODEL: "ft:custom-stt",
                    CONF_TRANSCRIPTION_MODE: "auto",
                    CONF_TRANSCRIPTION_LANGUAGE: "pipeline",
                    CONF_CUSTOM_VOCABULARY: "Klara Moreau",
                    CONF_ASSIST_VOCABULARY: False,
                },
                "title": "Closing mic",
                "unique_id": None,
            }
        ],
    )
    entry.add_to_hass(hass)
    assert await async_setup_component(hass, DOMAIN, {})
    await hass.async_block_till_done()

    subentry = next(iter(entry.subentries.values()))
    issue_id = f"stt_vocabulary_paused_{subentry.subentry_id}"
    assert issue_registry.async_get_issue(DOMAIN, issue_id) is not None

    async def close_with_notification(_hass: HomeAssistant, _resources: object) -> None:
        entry.runtime_data.async_set_updated_data([])

    with patch(
        "custom_components.mistral_conversation.coordinator.async_close_client",
        side_effect=close_with_notification,
    ):
        assert await hass.config_entries.async_unload(entry.entry_id)

    assert issue_registry.async_get_issue(DOMAIN, issue_id) is None

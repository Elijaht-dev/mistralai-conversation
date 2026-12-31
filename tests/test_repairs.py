"""Tests for Mistral AI Conversation repair flows."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from homeassistant.components import repairs
from homeassistant.const import CONF_MODEL
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import config_validation as cv
from homeassistant.helpers import issue_registry as ir
from homeassistant.setup import async_setup_component

from custom_components.mistral_conversation import async_remove_entry
from custom_components.mistral_conversation.const import (
    CONF_ASSIST_VOCABULARY,
    CONF_CUSTOM_VOCABULARY,
    CONF_IMAGE_MODEL,
    DEFAULT_IMAGE_MODEL,
    DEFAULT_STT_MODEL,
    DOMAIN,
    SUBENTRY_TYPE_AI_TASK,
    SUBENTRY_TYPE_CONVERSATION,
    SUBENTRY_TYPE_STT,
    MistralModel,
)
from custom_components.mistral_conversation.repairs import async_create_fix_flow
from tests.ha import MockConfigEntry, to_field_list

DEPRECATION = datetime(2026, 10, 31, tzinfo=UTC)


async def test_deprecated_model_repair(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
    issue_registry: ir.IssueRegistry,
) -> None:
    """Opening a repair with HA's issue ID must not submit or change a model."""
    subentry = next(iter(mock_config_entry.subentries.values()))
    issue_id = f"model_deprecated_{subentry.subentry_id}"
    mock_config_entry.runtime_data.async_set_updated_data(
        [
            MistralModel(id="mistral-small-latest", deprecation=DEPRECATION),
            MistralModel(id="no-tools"),
            MistralModel(id="supports-tools", function_calling=True),
        ]
    )
    issue = issue_registry.async_get_issue(DOMAIN, issue_id)
    assert issue is not None and issue.is_fixable
    flow = await async_create_fix_flow(hass, issue_id, issue.data)
    flow.hass = hass
    form = await flow.async_step_init({"issue_id": issue_id})

    assert form["type"] is FlowResultType.FORM
    assert form["step_id"] == "init"
    assert form["description_placeholders"] == {
        "model": "mistral-small-latest",
        "subentry_name": "Mistral conversation",
        "deprecation_date": "2026-10-31",
    }
    options = form["data_schema"].schema[CONF_MODEL].config["options"]
    assert [option["value"] for option in options] == ["supports-tools"]
    for invalid in (" ", "mistral-small-latest", "no-tools"):
        result = await flow.async_step_init({CONF_MODEL: invalid})
        assert result["errors"] == {CONF_MODEL: "invalid_replacement"}
        assert subentry.data[CONF_MODEL] == "mistral-small-latest"

    result = await flow.async_step_init({CONF_MODEL: "ft:replacement-model"})
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert subentry.data[CONF_MODEL] == "ft:replacement-model"


async def test_announced_transcription_repair_through_ha(
    hass, mock_config_entry, mock_init_component, issue_registry
):
    """Reproduce #119 with only Voxtral flagged by the account's model list."""
    assert await async_setup_component(hass, repairs.DOMAIN, {})
    manager = repairs.repairs_flow_manager(hass)
    assert manager is not None
    entry = mock_config_entry
    tasks = {item.subentry_type: item for item in entry.subentries.values()}
    stt = tasks[SUBENTRY_TYPE_STT]
    task = tasks[SUBENTRY_TYPE_AI_TASK]
    before = dict(stt.data)
    replacement = "voxtral-mini-transcribe-3"
    entry.runtime_data.async_set_updated_data(
        [
            MistralModel(id="mistral-small-latest"),
            MistralModel(id=DEFAULT_IMAGE_MODEL),
            MistralModel(
                id=DEFAULT_STT_MODEL,
                deprecation=datetime(2027, 2, 28, 12, tzinfo=UTC),
                replacement_model=replacement,
                audio_transcription=True,
                completion_chat=False,
            ),
            MistralModel(
                id=replacement, audio_transcription=True, completion_chat=False
            ),
        ]
    )
    for field in (CONF_MODEL, CONF_IMAGE_MODEL):
        key = f"{field}_deprecated_{task.subentry_id}"
        assert issue_registry.async_get_issue(DOMAIN, key) is None

    issue_id = f"model_deprecated_{stt.subentry_id}"
    form = await manager.async_init(DOMAIN, data={"issue_id": issue_id})
    assert form["type"] is FlowResultType.FORM
    assert form["description_placeholders"]["deprecation_date"] == "2027-02-28"
    assert form["data_schema"]({}) == {CONF_MODEL: replacement}
    assert stt.data == before
    result = await manager.async_configure(form["flow_id"], {CONF_MODEL: replacement})
    assert result["type"] is FlowResultType.CREATE_ENTRY
    await hass.async_block_till_done()
    assert stt.data == {**before, CONF_MODEL: replacement}
    assert issue_registry.async_get_issue(DOMAIN, issue_id) is None


async def test_legacy_voice_and_image_repairs(
    hass, mock_config_entry, mock_init_component, issue_registry, caplog
):
    """Independent voice and image warnings leave the exact Small ID alone."""
    entry = mock_config_entry
    tasks = {item.subentry_type: item for item in entry.subentries.values()}
    stt = tasks[SUBENTRY_TYPE_STT]
    task = tasks[SUBENTRY_TYPE_AI_TASK]
    stt_id = f"model_deprecated_{stt.subentry_id}"
    image_id = f"image_model_deprecated_{task.subentry_id}"
    caplog.set_level(logging.DEBUG, logger="custom_components.mistral_conversation")
    caplog.clear()
    entry.runtime_data.async_set_updated_data(
        [
            MistralModel(
                id="voxtral-mini-2602",
                aliases=(DEFAULT_STT_MODEL,),
                deprecation=DEPRECATION,
                replacement_model="voxtral-mini-transcribe-3-0",
                audio_transcription=True,
                completion_chat=False,
            ),
            MistralModel(
                id=DEFAULT_IMAGE_MODEL,
                aliases=("mistral-small-latest",),
                deprecation=DEPRECATION,
                replacement_model="mistral-large-4",
            ),
            MistralModel(id="mistral-small-latest"),
            MistralModel(id="mistral-large-4"),
            MistralModel(
                id="voxtral-mini-transcribe-3-0",
                audio_transcription=True,
                completion_chat=False,
            ),
        ]
    )
    stt_issue = issue_registry.async_get_issue(DOMAIN, stt_id)
    image_issue = issue_registry.async_get_issue(DOMAIN, image_id)
    assert stt_issue.translation_key == "model_deprecated"
    assert stt_issue.translation_placeholders == {
        "model": DEFAULT_STT_MODEL,
        "subentry_name": stt.title,
    }
    assert image_issue.translation_key == "image_model_deprecated"
    assert image_issue.translation_placeholders == {
        "model": DEFAULT_IMAGE_MODEL,
        "subentry_name": task.title,
    }
    data_id = f"model_deprecated_{task.subentry_id}"
    assert issue_registry.async_get_issue(DOMAIN, data_id) is None
    messages = [
        record.getMessage()
        for record in caplog.records
        if "Deprecated Mistral model" in record.getMessage()
    ]
    assert len(messages) == 2
    assert any(DEFAULT_STT_MODEL in m and "voxtral-mini-2602" in m for m in messages)
    assert any("image_model" in m and "mistral-large-4" in m for m in messages)
    assert all(stt.title not in m and task.title not in m for m in messages)

    stt_flow = await async_create_fix_flow(hass, stt_id, stt_issue.data)
    stt_flow.hass = hass
    form = await stt_flow.async_step_init()
    assert form["data_schema"]({}) == {CONF_MODEL: "voxtral-mini-transcribe-3-0"}
    invalid = await stt_flow.async_step_init({CONF_MODEL: "mistral-large-4"})
    assert invalid["errors"] == {CONF_MODEL: "invalid_replacement"}

    flow = await async_create_fix_flow(hass, image_id, image_issue.data)
    flow.hass = hass
    before = dict(task.data)
    form = await flow.async_step_init({"issue_id": image_id})
    assert form["data_schema"]({}) == {CONF_MODEL: "mistral-large-4"}
    result = await flow.async_step_init({CONF_MODEL: "mistral-large-4"})
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert task.data == {**before, CONF_IMAGE_MODEL: "mistral-large-4"}
    assert stt.data[CONF_MODEL] == DEFAULT_STT_MODEL
    with pytest.raises(HomeAssistantError) as error:
        await flow.async_step_init({CONF_MODEL: "other"})
    assert error.value.translation_key == "invalid_repair_data"

    await async_remove_entry(hass, entry)
    assert issue_registry.async_get_issue(DOMAIN, image_id) is None
    assert issue_registry.async_get_issue(DOMAIN, stt_id) is None


async def test_removed_task_clears_both_repairs(
    hass, mock_config_entry, mock_init_component, issue_registry
):
    """Removing a task must clear both issues even after its subentry is gone."""
    entry = mock_config_entry
    task = next(
        item
        for item in entry.subentries.values()
        if item.subentry_type == SUBENTRY_TYPE_AI_TASK
    )
    entry.runtime_data.async_set_updated_data(
        [
            MistralModel(id=task.data[field], deprecation=DEPRECATION)
            for field in (CONF_MODEL, CONF_IMAGE_MODEL)
        ]
    )
    issues = [
        f"{field}_deprecated_{task.subentry_id}"
        for field in (CONF_MODEL, CONF_IMAGE_MODEL)
    ]
    assert all(issue_registry.async_get_issue(DOMAIN, key) for key in issues)
    assert hass.config_entries.async_remove_subentry(entry, task.subentry_id)
    await hass.async_block_till_done()
    assert not any(issue_registry.async_get_issue(DOMAIN, key) for key in issues)


@pytest.mark.parametrize(
    ("issue_id", "data", "translation_key"),
    [
        ("other_issue", {}, "unknown_issue_id"),
        ("model_deprecated_id", None, "unknown_issue_id"),
        (
            "model_deprecated_id",
            {"entry_id": "", "subentry_id": "id", "model": "old-model"},
            "invalid_repair_data",
        ),
    ],
)
async def test_invalid_repair_metadata(
    hass: HomeAssistant,
    issue_id: str,
    data: dict[str, str] | None,
    translation_key: str,
) -> None:
    """Invalid issue identifiers and metadata are rejected safely."""
    with pytest.raises(HomeAssistantError) as error:
        await async_create_fix_flow(hass, issue_id, data)

    assert error.value.translation_key == translation_key


async def test_repair_target_was_removed(
    hass: HomeAssistant,
) -> None:
    """A stale repair reports that its configured entity no longer exists."""
    flow = await async_create_fix_flow(
        hass,
        "model_deprecated_removed",
        {
            "entry_id": "removed",
            "subentry_id": "removed",
            "model": "old-model",
        },
    )
    flow.hass = hass

    with pytest.raises(HomeAssistantError) as error:
        await flow.async_step_init()

    assert error.value.translation_key == "subentry_not_found"


async def test_stt_deprecation_repair_updates_vocabulary_warning_independently(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
    issue_registry: ir.IssueRegistry,
) -> None:
    """Replacing a deprecated STT model reevaluates paused vocabulary automatically."""
    assert await async_setup_component(hass, repairs.DOMAIN, {})
    manager = repairs.repairs_flow_manager(hass)
    assert manager is not None

    entry = mock_config_entry
    stt_subentry = next(
        item
        for item in entry.subentries.values()
        if item.subentry_type == SUBENTRY_TYPE_STT
    )
    hass.config_entries.async_update_subentry(
        entry,
        stt_subentry,
        data={
            **stt_subentry.data,
            CONF_CUSTOM_VOCABULARY: "Klara Moreau",
            CONF_ASSIST_VOCABULARY: True,
        },
    )
    await hass.async_block_till_done()

    replacement = "voxtral-mini-transcribe-3-1"
    entry.runtime_data.async_set_updated_data(
        [
            MistralModel(
                id=DEFAULT_STT_MODEL,
                deprecation=DEPRECATION,
                replacement_model=replacement,
                audio_transcription=True,
                audio_transcription_modes=("offline",),
                audio_transcription_context_bias=False,
                completion_chat=False,
            ),
            MistralModel(
                id=replacement,
                audio_transcription=True,
                audio_transcription_modes=("offline",),
                audio_transcription_context_bias=True,
                completion_chat=False,
            ),
        ]
    )

    deprecated_id = f"model_deprecated_{stt_subentry.subentry_id}"
    paused_id = f"stt_vocabulary_paused_{stt_subentry.subentry_id}"
    assert issue_registry.async_get_issue(DOMAIN, deprecated_id) is not None
    assert issue_registry.async_get_issue(DOMAIN, paused_id) is not None

    # Paused vocabulary is a warning, not a deprecation fix flow.
    with pytest.raises(HomeAssistantError) as err:
        await async_create_fix_flow(hass, paused_id, {})
    assert err.value.translation_key == "unknown_issue_id"

    # Completing the deprecation repair switches to the supported model and
    # reload discovery clears both issues while retaining vocabulary settings.
    replacement_model = MistralModel(
        id=replacement,
        audio_transcription=True,
        audio_transcription_modes=("offline",),
        audio_transcription_context_bias=True,
        completion_chat=False,
    )
    form = await manager.async_init(DOMAIN, data={"issue_id": deprecated_id})
    with patch(
        "custom_components.mistral_conversation.coordinator.async_get_models",
        new_callable=AsyncMock,
        return_value=[replacement_model],
    ):
        result = await manager.async_configure(
            form["flow_id"], {CONF_MODEL: replacement}
        )
        assert result["type"] is FlowResultType.CREATE_ENTRY
        await hass.async_block_till_done()
    assert stt_subentry.data[CONF_MODEL] == replacement
    assert stt_subentry.data[CONF_CUSTOM_VOCABULARY] == "Klara Moreau"
    assert stt_subentry.data[CONF_ASSIST_VOCABULARY] is True
    assert issue_registry.async_get_issue(DOMAIN, deprecated_id) is None
    assert issue_registry.async_get_issue(DOMAIN, paused_id) is None


async def test_repair_rejects_retained_malformed_replacement_and_allows_custom(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
    issue_registry: ir.IssueRegistry,
) -> None:
    """Retained malformed models are rejected as default or submitted replacements."""
    assert await async_setup_component(hass, repairs.DOMAIN, {})
    manager = repairs.repairs_flow_manager(hass)
    assert manager is not None

    entry = mock_config_entry
    conv_subentry = next(
        item
        for item in entry.subentries.values()
        if item.subentry_type == SUBENTRY_TYPE_CONVERSATION
    )
    deprecated_model = conv_subentry.data[CONF_MODEL]
    entry.runtime_data.async_set_updated_data(
        [
            MistralModel(
                id=deprecated_model,
                deprecation=DEPRECATION,
                replacement_model="retained-replacement",
                completion_chat=True,
                function_calling=True,
            ),
            MistralModel(
                id="retained-replacement",
                completion_chat=True,
                function_calling=True,
                retained_from_malformed=True,
            ),
            MistralModel(
                id="fresh-replacement",
                completion_chat=True,
                function_calling=True,
            ),
        ]
    )

    issue_id = f"model_deprecated_{conv_subentry.subentry_id}"
    assert issue_registry.async_get_issue(DOMAIN, issue_id) is not None

    form = await manager.async_init(DOMAIN, data={"issue_id": issue_id})
    assert form["type"] is FlowResultType.FORM
    schema_fields = to_field_list(
        form["data_schema"], custom_serializer=cv.custom_serializer
    )
    model_field = next(field for field in schema_fields if field["name"] == CONF_MODEL)
    option_values = [
        opt["value"] for opt in model_field["selector"]["select"]["options"]
    ]
    assert "fresh-replacement" in option_values
    assert "retained-replacement" not in option_values
    assert "default" not in model_field

    # Submitting the retained malformed replacement is rejected.
    rejected = await manager.async_configure(
        form["flow_id"], {CONF_MODEL: "retained-replacement"}
    )
    assert rejected["type"] is FlowResultType.FORM
    assert rejected["errors"] == {CONF_MODEL: "invalid_replacement"}

    # Submitting a genuinely unknown custom model ID remains allowed.
    accepted = await manager.async_configure(
        form["flow_id"], {CONF_MODEL: "ft:custom-replacement"}
    )
    assert accepted["type"] is FlowResultType.CREATE_ENTRY
    await hass.async_block_till_done()
    assert conv_subentry.data[CONF_MODEL] == "ft:custom-replacement"

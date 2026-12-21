"""Tests for Mistral config and conversation-subentry flows."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from homeassistant import config_entries
from homeassistant.const import (
    CONF_API_KEY,
    CONF_LLM_HASS_API,
    CONF_MODEL,
    CONF_NAME,
    CONF_PROMPT,
    CONF_REGION,
)
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType, InvalidData
from homeassistant.helpers import config_validation as cv
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers.translation import async_get_translations
from mistralai.client.errors import NoResponseError

from custom_components.mistral_conversation.api import MistralClientResources
from custom_components.mistral_conversation.const import (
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
    DEFAULT_AI_TASK_NAME,
    DEFAULT_AI_TASK_OPTIONS,
    DEFAULT_CONVERSATION_NAME,
    DEFAULT_CONVERSATION_OPTIONS,
    DEFAULT_IMAGE_MODEL,
    DEFAULT_NEW_AI_TASK_OPTIONS,
    DEFAULT_NEW_CONVERSATION_OPTIONS,
    DEFAULT_NEW_IMAGE_MODEL,
    DEFAULT_NEW_STT_OPTIONS,
    DEFAULT_STT_MODEL,
    DEFAULT_STT_NAME,
    DEFAULT_TARGET_LOUDNESS,
    DEFAULT_TTS_MODEL,
    DOMAIN,
    REALTIME_STT_MODEL,
    SUBENTRY_TYPE_AI_TASK,
    SUBENTRY_TYPE_CONVERSATION,
    SUBENTRY_TYPE_STT,
    SUBENTRY_TYPE_TTS,
    MistralModel,
    MistralVoice,
)
from tests.ha import MockConfigEntry, to_field_list

from .helpers import mistral_error


@pytest.mark.parametrize("region", ["global", "eu", "us"])
async def test_user_form_and_create_entry(
    region: str,
    hass: HomeAssistant,
    mock_setup_entry: AsyncMock,
) -> None:
    """A valid key creates an account entry and default conversation agent."""
    result = await hass.config_entries.flow.async_init(
        DOMAIN,
        context={"source": config_entries.SOURCE_USER},
    )
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "user"
    assert result["errors"] is None
    _, advanced = to_field_list(
        result["data_schema"], custom_serializer=cv.custom_serializer
    )
    assert not advanced["expanded"]
    (selector,) = advanced["schema"]
    assert selector["default"] == "global"
    assert selector["selector"]["select"]["options"] == ["global", "eu", "us"]
    user_input: dict[str, object] = {CONF_API_KEY: "new-key"}
    if region != "global":
        user_input["advanced"] = {CONF_REGION: region}

    with patch(
        "custom_components.mistral_conversation.config_flow.async_validate_api_key",
        new_callable=AsyncMock,
        return_value=[],
    ) as validate:
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"],
            user_input,
        )

    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["title"] == "Mistral AI"
    assert result["data"] == {CONF_API_KEY: "new-key", CONF_REGION: region}
    assert result["subentries"] == [
        {
            "subentry_type": SUBENTRY_TYPE_CONVERSATION,
            "data": DEFAULT_NEW_CONVERSATION_OPTIONS,
            "title": DEFAULT_CONVERSATION_NAME,
            "unique_id": None,
        },
        {
            "subentry_type": SUBENTRY_TYPE_AI_TASK,
            "data": DEFAULT_NEW_AI_TASK_OPTIONS,
            "title": DEFAULT_AI_TASK_NAME,
            "unique_id": None,
        },
        {
            "subentry_type": SUBENTRY_TYPE_STT,
            "data": DEFAULT_NEW_STT_OPTIONS,
            "title": DEFAULT_STT_NAME,
            "unique_id": None,
        },
    ]
    assert (
        result["subentries"][2]["data"][CONF_MODEL]
        == "voxtral-mini-transcribe-realtime-3-1"
    )
    for subentry in result["subentries"][:2]:
        assert subentry["data"][CONF_MODEL] == "mistral-5-nano"
        assert subentry["data"][CONF_REASONING_EFFORT] == "low"
        assert subentry["data"][CONF_TEMPERATURE] == 1
    validate.assert_awaited_once_with(hass, "new-key", region)
    mock_setup_entry.assert_awaited_once()


@pytest.mark.parametrize(
    ("language", "price"),
    [("en", "1.1\N{MULTIPLICATION SIGN}"), ("fr", "\N{MULTIPLICATION SIGN}1,1")],
)
async def test_regional_pricing_in_advanced_options(hass, language, price):
    """HA can resolve the price before a user selects either paid region."""
    config = await async_get_translations(hass, language, "config", {DOMAIN})
    selectors = await async_get_translations(hass, language, "selector", {DOMAIN})
    for step in ("user", "reconfigure"):
        prefix = f"component.{DOMAIN}.config.step.{step}.sections.advanced"
        assert config[f"{prefix}.name"]
        assert config[f"{prefix}.data.region"]
    options = f"component.{DOMAIN}.selector.region.options"
    assert selectors[f"{options}.global"] == "Global"
    for region in ("eu", "us"):
        assert price in selectors[f"{options}.{region}"]


async def test_invalid_region_rejected_before_validation(hass):
    """The endpoint selector never accepts an arbitrary server URL."""
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    with (
        patch(
            "custom_components.mistral_conversation.config_flow.async_validate_api_key"
        ) as validate,
        pytest.raises(InvalidData),
    ):
        await hass.config_entries.flow.async_configure(
            result["flow_id"],
            {
                CONF_API_KEY: "test-api-key",
                "advanced": {CONF_REGION: "https://example.org"},
            },
        )
    validate.assert_not_awaited()


async def test_duplicate_entry_aborts(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
) -> None:
    """The same API key cannot be configured twice."""
    result = await hass.config_entries.flow.async_init(
        DOMAIN,
        context={"source": config_entries.SOURCE_USER},
    )
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"],
        {
            CONF_API_KEY: mock_config_entry.data[CONF_API_KEY],
            "advanced": {CONF_REGION: "us"},
        },
    )

    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "already_configured"


@pytest.mark.parametrize(
    "source", [config_entries.SOURCE_USER, config_entries.SOURCE_RECONFIGURE]
)
@pytest.mark.parametrize(
    ("error", "error_key"),
    [
        (mistral_error(401), "invalid_auth"),
        (mistral_error(408), "timeout_connect"),
        (mistral_error(429), "rate_limited"),
        (mistral_error(500), "cannot_connect"),
        (NoResponseError("no response"), "cannot_connect"),
        (RuntimeError("Failed to use test-private-key"), "unknown"),
    ],
)
async def test_api_key_form_errors(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_setup_entry: AsyncMock,
    caplog: pytest.LogCaptureFixture,
    source: str,
    error: BaseException,
    error_key: str,
) -> None:
    """A failed validation keeps the form open without exposing or saving the key."""
    result = await hass.config_entries.flow.async_init(
        DOMAIN,
        context={"source": source, "entry_id": mock_config_entry.entry_id}
        if source == config_entries.SOURCE_RECONFIGURE
        else {"source": source},
    )
    with patch(
        "custom_components.mistral_conversation.config_flow.async_validate_api_key",
        new_callable=AsyncMock,
        side_effect=error,
    ) as validate:
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"],
            {CONF_API_KEY: "test-private-key", "advanced": {CONF_REGION: "eu"}},
        )
    validate.assert_awaited_once_with(hass, "test-private-key", "eu")
    assert CONF_REGION not in mock_config_entry.data

    assert result["type"] is FlowResultType.FORM
    assert result["errors"] == {"base": error_key}
    field, advanced = to_field_list(
        result["data_schema"], custom_serializer=cv.custom_serializer
    )
    assert advanced["name"] == "advanced"
    assert advanced["type"] == "expandable" and not advanced["expanded"]
    assert field["selector"]["text"]["type"] == "password"
    assert "default" not in field and "suggested_value" not in field
    assert mock_config_entry.data[CONF_API_KEY] == "test-api-key"
    assert advanced["schema"][0]["default"] == "eu"
    assert "test-private-key" not in caplog.text
    mock_setup_entry.assert_not_awaited()


async def test_reauthentication_success(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_setup_entry: AsyncMock,
) -> None:
    """Reauthentication uses the saved region without offering a change."""
    hass.config_entries.async_update_entry(
        mock_config_entry, data={**mock_config_entry.data, CONF_REGION: "us"}
    )
    result = await mock_config_entry.start_reauth_flow(hass)
    assert result["step_id"] == "reauth_confirm"
    assert list(result["data_schema"].schema) == [CONF_API_KEY]

    with patch(
        "custom_components.mistral_conversation.config_flow.async_validate_api_key",
        new_callable=AsyncMock,
        return_value=[],
    ) as validate:
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"],
            {CONF_API_KEY: "replacement-key"},
        )
        await hass.async_block_till_done()

    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reauth_successful"
    validate.assert_awaited_once_with(hass, "replacement-key", "us")
    assert mock_config_entry.data == {
        CONF_API_KEY: "replacement-key",
        CONF_REGION: "us",
    }
    mock_setup_entry.assert_awaited_once()


async def test_reauthentication_error(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_setup_entry: AsyncMock,
) -> None:
    """An invalid replacement key leaves the saved credential unchanged."""
    result = await mock_config_entry.start_reauth_flow(hass)
    with patch(
        "custom_components.mistral_conversation.config_flow.async_validate_api_key",
        new_callable=AsyncMock,
        side_effect=mistral_error(401, "bad key"),
    ):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"],
            {CONF_API_KEY: "bad-key"},
        )

    assert result["type"] is FlowResultType.FORM
    assert result["errors"] == {"base": "invalid_auth"}
    assert mock_config_entry.data[CONF_API_KEY] == "test-api-key"


@pytest.mark.parametrize(
    ("changes", "key", "region"),
    [
        ({CONF_API_KEY: "test-other-account-key"}, "test-other-account-key", "global"),
        ({"advanced": {CONF_REGION: "eu"}}, "test-api-key", "eu"),
        ({CONF_API_KEY: "", "advanced": {CONF_REGION: "us"}}, "test-api-key", "us"),
    ],
)
async def test_reconfigure_loaded_account(
    changes: dict[str, object],
    key: str,
    region: str,
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
    entity_registry: er.EntityRegistry,
) -> None:
    """The same registered entities use the new client after exactly one reload."""
    entry_id = mock_config_entry.entry_id
    subentries = dict(mock_config_entry.subentries)
    entities = {
        e.entity_id
        for e in er.async_entries_for_config_entry(entity_registry, entry_id)
    }
    assert entities
    result = await mock_config_entry.start_reconfigure_flow(hass)
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "reconfigure"
    field, advanced = to_field_list(
        result["data_schema"], custom_serializer=cv.custom_serializer
    )
    assert field["name"] == CONF_API_KEY and not field["required"]
    assert advanced["name"] == "advanced"
    assert advanced["type"] == "expandable" and not advanced["expanded"]
    assert field["selector"]["text"]["type"] == "password"
    assert "default" not in field and "suggested_value" not in field

    with (
        patch(
            "custom_components.mistral_conversation.config_flow.async_validate_api_key",
            return_value=[],
        ) as validate,
        patch(
            "custom_components.mistral_conversation.coordinator.async_create_client",
            return_value=MistralClientResources(mock_init_component),
        ) as create_client,
    ):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"], changes
        )
        await hass.async_block_till_done()

    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reconfigure_successful"
    validate.assert_awaited_once_with(hass, key, region)
    create_client.assert_awaited_once_with(hass, key, region)
    mock_init_component.__aexit__.assert_awaited_once()
    assert hass.config_entries.async_get_entry(entry_id) is mock_config_entry
    assert mock_config_entry.state is config_entries.ConfigEntryState.LOADED
    assert mock_config_entry.data == {CONF_API_KEY: key, CONF_REGION: region}
    assert mock_config_entry.subentries == subentries
    assert {
        e.entity_id
        for e in er.async_entries_for_config_entry(entity_registry, entry_id)
    } == entities


async def test_key_rotation_keeps_current_region(
    hass, mock_config_entry, mock_init_component
):
    """Omitting the collapsed section must never reset a regional account."""
    hass.config_entries.async_update_entry(
        mock_config_entry, data={**mock_config_entry.data, CONF_REGION: "eu"}
    )
    await hass.async_block_till_done()
    result = await mock_config_entry.start_reconfigure_flow(hass)
    _, advanced = to_field_list(
        result["data_schema"], custom_serializer=cv.custom_serializer
    )
    assert advanced["schema"][0]["default"] == "eu"
    with patch(
        "custom_components.mistral_conversation.config_flow.async_validate_api_key",
        return_value=[],
    ) as validate:
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"], {CONF_API_KEY: "replacement-key"}
        )
        await hass.async_block_till_done()
    validate.assert_awaited_once_with(hass, "replacement-key", "eu")
    assert result["reason"] == "reconfigure_successful"
    assert mock_config_entry.data[CONF_REGION] == "eu"


@pytest.mark.parametrize("during_validation", [False, True])
async def test_reconfigure_duplicate_key(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    during_validation: bool,
) -> None:
    """A second entry cannot claim the same key, including during validation."""
    other = MockConfigEntry(domain=DOMAIN, data={CONF_API_KEY: "test-other-key"})
    if not during_validation:
        other.add_to_hass(hass)
    result = await mock_config_entry.start_reconfigure_flow(hass)
    with patch(
        "custom_components.mistral_conversation.config_flow.async_validate_api_key",
        side_effect=lambda *_: other.add_to_hass(hass),
    ) as validate:
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"], {CONF_API_KEY: "test-other-key"}
        )

    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "already_configured"
    assert validate.await_count == int(during_validation)
    assert mock_config_entry.data[CONF_API_KEY] == "test-api-key"
    assert other.data[CONF_API_KEY] == "test-other-key"


@pytest.mark.parametrize("reauth", [False, True])
async def test_resubmit_current_key(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
    reauth: bool,
) -> None:
    """The current key is allowed, and reauthentication retries with it."""
    start = (
        mock_config_entry.start_reauth_flow
        if reauth
        else mock_config_entry.start_reconfigure_flow
    )
    result = await start(hass)
    with patch(
        "custom_components.mistral_conversation.config_flow.async_validate_api_key",
        return_value=[],
    ) as validate:
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"], {CONF_API_KEY: " "}
        )
        assert result["errors"] == {"base": "invalid_auth"}
        validate.assert_not_awaited()
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"], {CONF_API_KEY: "test-api-key"}
        )
        await hass.async_block_till_done()

    validate.assert_awaited_once_with(hass, "test-api-key", "global")
    assert result["reason"] == (
        "reauth_successful" if reauth else "reconfigure_successful"
    )
    assert mock_init_component.__aexit__.await_count == int(reauth)


def _conversation_input(**updates: object) -> dict[str, object]:
    """Return complete valid input for a conversation subentry."""
    return {
        CONF_NAME: "Kitchen assistant",
        **DEFAULT_CONVERSATION_OPTIONS,
        **updates,
    }


async def test_create_conversation_subentry(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
) -> None:
    """A loaded account can create additional conversation agents."""
    result = await hass.config_entries.subentries.async_init(
        (mock_config_entry.entry_id, "conversation"),
        context={"source": config_entries.SOURCE_USER},
    )
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "init"

    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"],
        _conversation_input(),
    )

    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["title"] == "Kitchen assistant"
    assert CONF_NAME not in result["data"]
    assert result["data"][CONF_MODEL] == "mistral-small-latest"


async def test_create_chat_only_subentry_removes_empty_api_list(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
) -> None:
    """An empty tool selector is persisted as chat-only configuration."""
    result = await hass.config_entries.subentries.async_init(
        (mock_config_entry.entry_id, "conversation"),
        context={"source": config_entries.SOURCE_USER},
    )
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"],
        _conversation_input(**{CONF_LLM_HASS_API: []}),
    )

    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert CONF_LLM_HASS_API not in result["data"]


@pytest.mark.parametrize(
    ("model", "updates", "field", "error_key"),
    [
        (
            MistralModel(id="limited"),
            {CONF_MODEL: "limited"},
            CONF_MODEL,
            "model_no_tools",
        ),
        (
            MistralModel(
                id="mistral-small-latest", function_calling=True, reasoning=True
            ),
            {
                CONF_MODEL: "mistral-small-latest",
                CONF_REASONING_EFFORT: "low",
            },
            CONF_REASONING_EFFORT,
            "model_reasoning_effort",
        ),
        (
            MistralModel(
                id="limited",
                function_calling=True,
                reasoning=True,
                max_context_length=1024,
            ),
            {
                CONF_MODEL: "limited",
                CONF_MAX_TOKENS: 2048,
            },
            CONF_MAX_TOKENS,
            "max_tokens_context",
        ),
    ],
)
async def test_subentry_capability_validation(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
    model: MistralModel,
    updates: dict[str, object],
    field: str,
    error_key: str,
) -> None:
    """Known model metadata prevents incompatible agent settings."""
    mock_config_entry.runtime_data.async_set_updated_data([model])
    result = await hass.config_entries.subentries.async_init(
        (mock_config_entry.entry_id, "conversation"),
        context={"source": config_entries.SOURCE_USER},
    )
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"],
        _conversation_input(**updates),
    )

    assert result["type"] is FlowResultType.FORM
    assert result["errors"] == {field: error_key}


async def test_custom_model_is_permitted(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
) -> None:
    """Unknown custom and fine-tuned IDs remain available without false gating."""
    result = await hass.config_entries.subentries.async_init(
        (mock_config_entry.entry_id, "conversation"),
        context={"source": config_entries.SOURCE_USER},
    )
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"],
        _conversation_input(
            **{
                CONF_MODEL: "ft:custom-model",
                CONF_REASONING_EFFORT: "xhigh",
            }
        ),
    )

    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["data"][CONF_MODEL] == "ft:custom-model"


async def test_reconfigure_conversation_subentry(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
) -> None:
    """Existing subentry options and title can be updated."""
    subentry = next(iter(mock_config_entry.subentries.values()))
    result = await mock_config_entry.start_subentry_reconfigure_flow(
        hass, subentry.subentry_id
    )
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"],
        _conversation_input(
            **{
                CONF_NAME: "Updated assistant",
                CONF_PROMPT: "Be concise",
                CONF_TEMPERATURE: 0.4,
                CONF_SAFE_PROMPT: True,
            }
        ),
    )

    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reconfigure_successful"
    assert subentry.title == "Updated assistant"
    assert subentry.data[CONF_PROMPT] == "Be concise"
    assert subentry.data[CONF_TEMPERATURE] == 0.4
    assert subentry.data[CONF_SAFE_PROMPT] is True


async def test_subentry_flow_aborts_when_entry_not_loaded(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
) -> None:
    """Subentry editing is unavailable while its account is unloaded."""
    assert await hass.config_entries.async_unload(mock_config_entry.entry_id)

    result = await hass.config_entries.subentries.async_init(
        (mock_config_entry.entry_id, "conversation"),
        context={"source": config_entries.SOURCE_USER},
    )

    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "entry_not_loaded"


async def test_create_ai_task_subentry(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
) -> None:
    """AI Task subentries expose chat-model controls without agent prompts."""
    result = await hass.config_entries.subentries.async_init(
        (mock_config_entry.entry_id, SUBENTRY_TYPE_AI_TASK),
        context={"source": config_entries.SOURCE_USER},
    )
    assert result["type"] is FlowResultType.FORM
    schema_keys = {
        marker.schema
        for marker in result["data_schema"].schema
        if hasattr(marker, "schema")
    }
    assert CONF_PROMPT not in schema_keys
    assert CONF_LLM_HASS_API not in schema_keys
    assert CONF_IMAGE_MODEL in schema_keys
    image_selector = result["data_schema"].schema[CONF_IMAGE_MODEL]
    assert image_selector.config["custom_value"]
    assert any(
        option["value"] == DEFAULT_NEW_IMAGE_MODEL
        for option in image_selector.config["options"]
    )

    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"],
        {
            CONF_NAME: "Event summary",
            **DEFAULT_AI_TASK_OPTIONS,
            CONF_IMAGE_MODEL: DEFAULT_IMAGE_MODEL,
        },
    )

    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["title"] == "Event summary"
    assert result["data"] == {
        **DEFAULT_AI_TASK_OPTIONS,
        CONF_IMAGE_MODEL: DEFAULT_IMAGE_MODEL,
    }


async def test_ai_task_custom_image_model_and_legacy_reconfigure(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
) -> None:
    """A legacy AI Task shows the new default and saves a custom image model."""
    subentry = next(
        subentry
        for subentry in mock_config_entry.subentries.values()
        if subentry.subentry_type == SUBENTRY_TYPE_AI_TASK
    )
    assert dict(subentry.data) == {
        **DEFAULT_AI_TASK_OPTIONS,
        CONF_IMAGE_MODEL: DEFAULT_IMAGE_MODEL,
    }

    result = await mock_config_entry.start_subentry_reconfigure_flow(
        hass, subentry.subentry_id
    )
    assert result["type"] is FlowResultType.FORM
    image_model_field = next(
        marker
        for marker in result["data_schema"].schema
        if getattr(marker, "schema", None) == CONF_IMAGE_MODEL
    )
    assert image_model_field.default() == DEFAULT_IMAGE_MODEL
    assert dict(subentry.data) == {
        **DEFAULT_AI_TASK_OPTIONS,
        CONF_IMAGE_MODEL: DEFAULT_IMAGE_MODEL,
    }

    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"],
        {
            CONF_NAME: subentry.title,
            **DEFAULT_AI_TASK_OPTIONS,
            CONF_IMAGE_MODEL: "ft:custom-image-model",
        },
    )
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reconfigure_successful"
    assert subentry.data == {
        **DEFAULT_AI_TASK_OPTIONS,
        CONF_IMAGE_MODEL: "ft:custom-image-model",
    }

    result = await mock_config_entry.start_subentry_reconfigure_flow(
        hass, subentry.subentry_id
    )
    image_model_field = next(
        marker
        for marker in result["data_schema"].schema
        if getattr(marker, "schema", None) == CONF_IMAGE_MODEL
    )
    assert image_model_field.default() == "ft:custom-image-model"


@pytest.mark.parametrize(
    "selected_model",
    [
        DEFAULT_STT_MODEL,
        REALTIME_STT_MODEL,
        "voxtral-mini-transcribe-realtime-3-0",
        "custom-stt-model",
    ],
)
async def test_create_stt_subentry(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
    selected_model: str,
) -> None:
    """Speech-to-text subentries support the recommended or a custom model."""
    result = await hass.config_entries.subentries.async_init(
        (mock_config_entry.entry_id, SUBENTRY_TYPE_STT),
        context={"source": config_entries.SOURCE_USER},
    )
    selector = result["data_schema"].schema[CONF_MODEL]
    assert {
        "voxtral-mini-transcribe-realtime-3-1",
        "voxtral-mini-transcribe-3-1",
        "voxtral-small-transcribe-3-1",
        "voxtral-mini-transcribe-realtime-3-0",
        "voxtral-mini-transcribe-3-0",
        "voxtral-small-transcribe-3",
    } <= {option["value"] for option in selector.config["options"]}
    assert selector.config["custom_value"]
    model_field = next(
        marker
        for marker in result["data_schema"].schema
        if getattr(marker, "schema", None) == CONF_MODEL
    )
    assert model_field.default() == REALTIME_STT_MODEL
    language_selector = result["data_schema"].schema[CONF_TRANSCRIPTION_LANGUAGE]
    assert "fr" in language_selector.config["options"]
    assert "legacy" not in language_selector.config["options"]
    language_field = next(
        marker
        for marker in result["data_schema"].schema
        if getattr(marker, "schema", None) == CONF_TRANSCRIPTION_LANGUAGE
    )
    assert language_field.default() == "pipeline"
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"],
        {
            CONF_NAME: "Hall microphone",
            CONF_MODEL: selected_model,
        },
    )

    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["title"] == "Hall microphone"
    assert result["data"] == {
        CONF_MODEL: selected_model,
        CONF_TRANSCRIPTION_MODE: "auto",
        CONF_TRANSCRIPTION_LANGUAGE: "pipeline",
    }

    subentry = next(
        subentry
        for subentry in mock_config_entry.subentries.values()
        if subentry.title == "Hall microphone"
    )
    result = await mock_config_entry.start_subentry_reconfigure_flow(
        hass, subentry.subentry_id
    )
    selector = result["data_schema"].schema[CONF_MODEL]
    assert selected_model in {option["value"] for option in selector.config["options"]}
    model_field = next(
        marker
        for marker in result["data_schema"].schema
        if getattr(marker, "schema", None) == CONF_MODEL
    )
    assert model_field.default() == selected_model
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"],
        {CONF_NAME: "Hall microphone", CONF_MODEL: REALTIME_STT_MODEL},
    )
    assert result["reason"] == "reconfigure_successful"
    assert subentry.data[CONF_MODEL] == REALTIME_STT_MODEL


async def test_create_stt_subentry_with_default_model(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
) -> None:
    """An omitted model on a new STT flow persists the Realtime default."""
    result = await hass.config_entries.subentries.async_init(
        (mock_config_entry.entry_id, SUBENTRY_TYPE_STT),
        context={"source": config_entries.SOURCE_USER},
    )
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], {CONF_NAME: "Default microphone"}
    )
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["data"] == {
        CONF_MODEL: REALTIME_STT_MODEL,
        CONF_TRANSCRIPTION_MODE: "auto",
        CONF_TRANSCRIPTION_LANGUAGE: "pipeline",
    }


@pytest.mark.parametrize("language", ["pipeline", "auto", "fr", "en"])
async def test_stt_language_round_trip(
    hass, mock_config_entry, mock_init_component, language
):
    """Language choices persist through creation, changes and omitted updates."""
    result = await hass.config_entries.subentries.async_init(
        (mock_config_entry.entry_id, SUBENTRY_TYPE_STT),
        context={"source": config_entries.SOURCE_USER},
    )
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"],
        {CONF_NAME: "Language test", CONF_TRANSCRIPTION_LANGUAGE: language},
    )
    assert result["data"][CONF_TRANSCRIPTION_LANGUAGE] == language
    subentry = next(
        item
        for item in mock_config_entry.subentries.values()
        if item.title == "Language test"
    )
    for submitted, expected in [
        ({}, language),
        ({CONF_TRANSCRIPTION_LANGUAGE: "de"}, "de"),
    ]:
        result = await mock_config_entry.start_subentry_reconfigure_flow(
            hass, subentry.subentry_id
        )
        assert (
            "legacy"
            not in result["data_schema"]
            .schema[CONF_TRANSCRIPTION_LANGUAGE]
            .config["options"]
        )
        result = await hass.config_entries.subentries.async_configure(
            result["flow_id"], {CONF_NAME: "Language test", **submitted}
        )
        assert result["reason"] == "reconfigure_successful"
        assert subentry.data[CONF_TRANSCRIPTION_LANGUAGE] == expected


async def test_stt_legacy_language_only_offered_while_saved(
    hass, mock_config_entry, mock_init_component
):
    """Existing entities retain mode defaults until explicitly changed."""
    subentry = next(
        item
        for item in mock_config_entry.subentries.values()
        if item.subentry_type == SUBENTRY_TYPE_STT
    )
    for language in ("legacy", "auto"):
        result = await mock_config_entry.start_subentry_reconfigure_flow(
            hass, subentry.subentry_id
        )
        selector = result["data_schema"].schema[CONF_TRANSCRIPTION_LANGUAGE]
        assert "legacy" in selector.config["options"]
        result = await hass.config_entries.subentries.async_configure(
            result["flow_id"],
            {CONF_NAME: subentry.title, CONF_TRANSCRIPTION_LANGUAGE: language},
        )
        assert result["reason"] == "reconfigure_successful"
        assert subentry.data[CONF_TRANSCRIPTION_LANGUAGE] == language
    result = await mock_config_entry.start_subentry_reconfigure_flow(
        hass, subentry.subentry_id
    )
    assert (
        "legacy"
        not in result["data_schema"]
        .schema[CONF_TRANSCRIPTION_LANGUAGE]
        .config["options"]
    )


@pytest.mark.parametrize("language", ["legacy", "xx", "fr-FR", ""])
async def test_stt_invalid_language_selection(
    hass, mock_config_entry, mock_init_component, language
):
    """The public form rejects unsupported language codes and new legacy choices."""
    result = await hass.config_entries.subentries.async_init(
        (mock_config_entry.entry_id, SUBENTRY_TYPE_STT),
        context={"source": config_entries.SOURCE_USER},
    )
    with pytest.raises(InvalidData):
        await hass.config_entries.subentries.async_configure(
            result["flow_id"],
            {CONF_NAME: "Language test", CONF_TRANSCRIPTION_LANGUAGE: language},
        )


async def test_create_and_reconfigure_tts_subentry(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
) -> None:
    """TTS requires an explicit listed or custom saved voice ID."""
    with patch(
        "custom_components.mistral_conversation.config_flow.async_get_voices",
        new_callable=AsyncMock,
        return_value=[
            MistralVoice(
                id="voice-1",
                name="Living room",
                languages=("en", "fr"),
            )
        ],
    ) as get_voices:
        result = await hass.config_entries.subentries.async_init(
            (mock_config_entry.entry_id, SUBENTRY_TYPE_TTS),
            context={"source": config_entries.SOURCE_USER},
        )

    get_voices.assert_awaited_once_with(mock_config_entry.runtime_data.client)
    to_field_list(result["data_schema"], custom_serializer=cv.custom_serializer)
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"],
        {
            CONF_NAME: "Mistral speaker",
            CONF_MODEL: DEFAULT_TTS_MODEL,
            CONF_VOICE_ID: "voice-1",
        },
    )

    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["title"] == "Mistral speaker"
    assert result["data"] == {
        CONF_MODEL: DEFAULT_TTS_MODEL,
        CONF_VOICE_ID: "voice-1",
        CONF_NORMALIZE_AUDIO: True,
        CONF_SYNTHESIS_MODE: "standard",
        CONF_TARGET_LOUDNESS: DEFAULT_TARGET_LOUDNESS,
    }

    tts_subentry = next(
        subentry
        for subentry in mock_config_entry.subentries.values()
        if subentry.subentry_type == SUBENTRY_TYPE_TTS
    )
    with patch(
        "custom_components.mistral_conversation.config_flow.async_get_voices",
        new_callable=AsyncMock,
        return_value=[],
    ):
        result = await mock_config_entry.start_subentry_reconfigure_flow(
            hass, tts_subentry.subentry_id
        )
        result = await hass.config_entries.subentries.async_configure(
            result["flow_id"],
            {
                CONF_NAME: "Updated speaker",
                CONF_MODEL: DEFAULT_TTS_MODEL,
                CONF_VOICE_ID: "custom-voice-id",
                CONF_NORMALIZE_AUDIO: False,
                CONF_TARGET_LOUDNESS: -16.5,
            },
        )
    assert result["type"] is FlowResultType.FORM
    assert result["errors"] == {CONF_TARGET_LOUDNESS: "target_loudness_invalid"}
    to_field_list(result["data_schema"], custom_serializer=cv.custom_serializer)
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"],
        {
            CONF_NAME: "Updated speaker",
            CONF_MODEL: DEFAULT_TTS_MODEL,
            CONF_VOICE_ID: "custom-voice-id",
            CONF_NORMALIZE_AUDIO: False,
            CONF_TARGET_LOUDNESS: -20,
        },
    )

    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reconfigure_successful"
    assert tts_subentry.title == "Updated speaker"
    assert tts_subentry.data[CONF_VOICE_ID] == "custom-voice-id"
    assert tts_subentry.data[CONF_NORMALIZE_AUDIO] is False
    assert tts_subentry.data[CONF_TARGET_LOUDNESS] == -20


@pytest.mark.parametrize("saved", [None, "voxtral-mini-tts-3-0"])
async def test_tts_default_and_saved_model(
    hass, mock_config_entry, mock_init_component, saved
):
    """New speakers use 3.1 while a saved 3.0 speaker keeps its model and voice."""
    result = await hass.config_entries.subentries.async_init(
        (mock_config_entry.entry_id, SUBENTRY_TYPE_TTS),
        context={"source": config_entries.SOURCE_USER},
    )
    selector = result["data_schema"].schema[CONF_MODEL]
    assert {"voxtral-mini-tts-3-0", "voxtral-mini-tts-3-1"} <= {
        option["value"] for option in selector.config["options"]
    }
    values = {CONF_NAME: "Test speaker", CONF_VOICE_ID: "test-voice"}
    if saved:
        values[CONF_MODEL] = saved
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], values
    )
    expected = saved or "voxtral-mini-tts-3-1"
    assert result["data"][CONF_MODEL] == expected
    assert result["data"][CONF_SYNTHESIS_MODE] == "standard"
    speaker = next(
        item
        for item in mock_config_entry.subentries.values()
        if item.subentry_type == SUBENTRY_TYPE_TTS
    )
    form = await mock_config_entry.start_subentry_reconfigure_flow(
        hass, speaker.subentry_id
    )
    result = await hass.config_entries.subentries.async_configure(
        form["flow_id"], {CONF_NAME: "Renamed speaker", CONF_VOICE_ID: "test-voice"}
    )
    assert result["reason"] == "reconfigure_successful"
    assert speaker.data[CONF_MODEL] == expected
    assert speaker.data[CONF_VOICE_ID] == "test-voice"


async def test_realtime_tts_flow_rejects_normalization_and_known_offline_model(
    hass, mock_config_entry, mock_init_component
):
    """Realtime is explicit and never disables normalization silently."""
    result = await hass.config_entries.subentries.async_init(
        (mock_config_entry.entry_id, SUBENTRY_TYPE_TTS),
        context={"source": config_entries.SOURCE_USER},
    )
    settings = {
        CONF_NAME: "Realtime speaker",
        CONF_MODEL: "ft:custom-tts",
        CONF_VOICE_ID: "test-voice",
        CONF_SYNTHESIS_MODE: "realtime",
        CONF_NORMALIZE_AUDIO: True,
    }
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], settings
    )
    assert result["errors"] == {CONF_NORMALIZE_AUDIO: "tts_realtime_normalization"}
    mock_config_entry.runtime_data.async_set_updated_data(
        [
            MistralModel(
                id="ft:custom-tts", audio_speech=True, audio_speech_modes=("offline",)
            )
        ]
    )
    settings[CONF_NORMALIZE_AUDIO] = False
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], settings
    )
    assert result["errors"] == {CONF_MODEL: "model_no_synthesis_mode"}
    settings[CONF_MODEL] = "ft:unknown-tts"
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], settings
    )
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["data"][CONF_SYNTHESIS_MODE] == "realtime"
    assert result["data"][CONF_VOICE_ID] == "test-voice"
    assert result["data"][CONF_NORMALIZE_AUDIO] is False


@pytest.mark.parametrize(
    ("surface", "field", "expected"),
    [
        (SUBENTRY_TYPE_CONVERSATION, CONF_MODEL, "mistral-5-nano"),
        (SUBENTRY_TYPE_AI_TASK, CONF_MODEL, "mistral-5-nano"),
        (SUBENTRY_TYPE_AI_TASK, CONF_IMAGE_MODEL, "mistral-large-4"),
        (SUBENTRY_TYPE_STT, CONF_MODEL, "voxtral-mini-transcribe-realtime-3-1"),
        (SUBENTRY_TYPE_TTS, CONF_MODEL, "voxtral-mini-tts-3-1"),
    ],
)
async def test_model_presets_keep_custom_input_and_new_defaults(
    hass, mock_config_entry, mock_init_component, surface, field, expected
):
    """Every model field presents curated names, without merging discovery."""
    mock_config_entry.runtime_data.async_set_updated_data(
        [MistralModel(id="account-only-model")]
    )
    result = await hass.config_entries.subentries.async_init(
        (mock_config_entry.entry_id, surface),
        context={"source": config_entries.SOURCE_USER},
    )
    selector = result["data_schema"].schema[field]
    options = selector.config["options"]
    assert selector.config["custom_value"]
    assert expected in {option["value"] for option in options}
    assert "account-only-model" not in {option["value"] for option in options}
    assert all(option["label"].endswith(f"({option['value']})") for option in options)
    marker = next(
        marker
        for marker in result["data_schema"].schema
        if getattr(marker, "schema", None) == field
    )
    assert marker.default() == expected
    if expected == "mistral-5-nano":
        assert {"mistral-5-flash", "mistral-small-latest"} <= {
            option["value"] for option in options
        }
        data = result["data_schema"]({})
        assert data[CONF_TEMPERATURE] == 1
        assert data[CONF_REASONING_EFFORT] == "low"


@pytest.mark.parametrize("surface", [SUBENTRY_TYPE_CONVERSATION, SUBENTRY_TYPE_AI_TASK])
async def test_switch_to_flash_requires_compatible_settings(
    hass, mock_config_entry, mock_init_component, surface
):
    """Keep saved Small settings intact until the user corrects both fields."""
    mock_config_entry.runtime_data.async_set_updated_data(
        [MistralModel(id="mistral-5-flash", function_calling=True, reasoning=True)]
    )
    entry = next(
        s for s in mock_config_entry.subentries.values() if s.subentry_type == surface
    )
    original = dict(entry.data)
    result = await mock_config_entry.start_subentry_reconfigure_flow(
        hass, entry.subentry_id
    )
    data = {**original, CONF_NAME: entry.title, CONF_MODEL: "mistral-5-flash"}
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], data
    )
    assert result["errors"] == {
        CONF_TEMPERATURE: "model_temperature",
        CONF_REASONING_EFFORT: "model_reasoning_effort",
    }
    assert entry.data == original
    assert result["data_schema"].schema[CONF_REASONING_EFFORT].config["options"] == [
        "auto",
        "low",
        "high",
        "max",
    ]
    data.update({CONF_TEMPERATURE: 1.0, CONF_REASONING_EFFORT: "low"})
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], data
    )
    assert result["reason"] == "reconfigure_successful"
    assert entry.data[CONF_MODEL] == "mistral-5-flash"


@pytest.mark.parametrize("surface", [SUBENTRY_TYPE_STT, SUBENTRY_TYPE_TTS])
async def test_audio_config_rejects_known_incompatible_models(
    hass, mock_config_entry, mock_init_component, surface
):
    """Manual model entry cannot bypass capabilities advertised by the provider."""
    result = await hass.config_entries.subentries.async_init(
        (mock_config_entry.entry_id, surface),
        context={"source": config_entries.SOURCE_USER},
    )
    values = {CONF_NAME: "Audio", CONF_MODEL: "mistral-small-latest"}
    if surface == SUBENTRY_TYPE_TTS:
        values[CONF_VOICE_ID] = "test-voice"
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], values
    )
    assert result["type"] is FlowResultType.FORM
    assert result["errors"] == {
        CONF_MODEL: "model_no_transcription"
        if surface == SUBENTRY_TYPE_STT
        else "model_no_speech"
    }


async def test_stt_custom_realtime_mode_round_trip(
    hass, mock_config_entry, mock_init_component
):
    result = await hass.config_entries.subentries.async_init(
        (mock_config_entry.entry_id, SUBENTRY_TYPE_STT),
        context={"source": config_entries.SOURCE_USER},
    )
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"],
        {
            CONF_NAME: "Custom STT",
            CONF_MODEL: "ft:custom",
            CONF_TRANSCRIPTION_MODE: "realtime",
        },
    )
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["data"] == {
        CONF_MODEL: "ft:custom",
        CONF_TRANSCRIPTION_MODE: "realtime",
        CONF_TRANSCRIPTION_LANGUAGE: "pipeline",
    }
    subentry = next(
        entry
        for entry in mock_config_entry.subentries.values()
        if entry.title == "Custom STT"
    )
    result = await mock_config_entry.start_subentry_reconfigure_flow(
        hass, subentry.subentry_id
    )
    mode = next(
        marker
        for marker in result["data_schema"].schema
        if getattr(marker, "schema", None) == CONF_TRANSCRIPTION_MODE
    )
    assert mode.default() == "realtime"

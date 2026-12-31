"""Tests for the Mistral model coordinator."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import httpx2
import pytest
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ConfigEntryAuthFailed
from homeassistant.helpers.update_coordinator import UpdateFailed

from custom_components.mistral_conversation.api import MistralClientResources
from custom_components.mistral_conversation.const import MistralModel
from custom_components.mistral_conversation.coordinator import (
    UPDATE_INTERVAL_CONNECTED,
    UPDATE_INTERVAL_DISCONNECTED,
    MistralCoordinator,
)
from tests.ha import MockConfigEntry

from .helpers import mistral_error


async def test_setup_and_refresh_create_client_and_load_models(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_mistral_client: MagicMock,
    model: MistralModel,
) -> None:
    """Coordinator setup initializes the client before model refresh."""
    coordinator = MistralCoordinator(hass, mock_config_entry)
    with (
        patch(
            "custom_components.mistral_conversation.coordinator.async_create_client",
            return_value=MistralClientResources(mock_mistral_client),
        ) as create_client,
        patch(
            "custom_components.mistral_conversation.coordinator.async_get_models",
            new_callable=AsyncMock,
            return_value=[model],
        ) as get_models,
    ):
        await coordinator._async_setup()
        await coordinator.async_refresh()

    assert coordinator.client is mock_mistral_client
    assert coordinator.data == [model]
    assert coordinator.last_update_success
    assert coordinator.update_interval == UPDATE_INTERVAL_CONNECTED
    create_client.assert_awaited_once_with(hass, "test-api-key", "global")
    get_models.assert_awaited_once_with(mock_mistral_client, previous_models=None)


@pytest.mark.parametrize("status_code", [401, 403])
async def test_authentication_failure(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_mistral_client: MagicMock,
    status_code: int,
) -> None:
    """Rejected credentials become Home Assistant auth failures."""
    coordinator = MistralCoordinator(hass, mock_config_entry)
    coordinator._resources = MistralClientResources(mock_mistral_client)
    with (
        patch(
            "custom_components.mistral_conversation.coordinator.async_get_models",
            new_callable=AsyncMock,
            side_effect=mistral_error(status_code, "bad key"),
        ),
        pytest.raises(ConfigEntryAuthFailed),
    ):
        await coordinator.async_update_data()

    assert coordinator.update_interval == UPDATE_INTERVAL_DISCONNECTED


@pytest.mark.parametrize(
    "error",
    [
        TimeoutError("slow"),
        httpx2.ReadTimeout(
            "slow",
            request=httpx2.Request("GET", "https://api.mistral.ai"),
        ),
    ],
)
async def test_timeout_failure(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_mistral_client: MagicMock,
    error: BaseException,
) -> None:
    """Timeout failures retain timeout semantics for coordinator retry handling."""
    coordinator = MistralCoordinator(hass, mock_config_entry)
    coordinator._resources = MistralClientResources(mock_mistral_client)
    with (
        patch(
            "custom_components.mistral_conversation.coordinator.async_get_models",
            new_callable=AsyncMock,
            side_effect=error,
        ),
        pytest.raises(TimeoutError),
    ):
        await coordinator.async_update_data()


@pytest.mark.parametrize(
    "error",
    [
        mistral_error(400, "bad request"),
        mistral_error(500, "server unavailable"),
        httpx2.ConnectError(
            "offline",
            request=httpx2.Request("GET", "https://api.mistral.ai"),
        ),
    ],
)
async def test_update_failure(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_mistral_client: MagicMock,
    error: BaseException,
) -> None:
    """Other expected provider failures become translated update failures."""
    coordinator = MistralCoordinator(hass, mock_config_entry)
    coordinator._resources = MistralClientResources(mock_mistral_client)
    with (
        patch(
            "custom_components.mistral_conversation.coordinator.async_get_models",
            new_callable=AsyncMock,
            side_effect=error,
        ),
        pytest.raises(UpdateFailed),
    ):
        await coordinator.async_update_data()


def test_get_model_info_exact_alias_and_unknown(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    model: MistralModel,
) -> None:
    """Cached metadata resolves exact IDs and aliases with a safe fallback."""
    coordinator = MistralCoordinator(hass, mock_config_entry)
    coordinator.async_set_updated_data([model])

    assert coordinator.get_model_info(model.id) == (model, True)
    assert coordinator.get_model_info("MISTRAL-SMALL-2607") == (model, True)
    unknown, known = coordinator.get_model_info("fine-tuned/custom")
    assert not known
    assert unknown.id == "fine-tuned/custom"
    assert not unknown.function_calling


@pytest.mark.parametrize("reverse", [False, True])
def test_exact_model_id_wins_over_another_models_alias(
    hass: HomeAssistant, mock_config_entry: MockConfigEntry, reverse: bool
) -> None:
    """Model-list ordering cannot redirect an explicit ID to legacy metadata."""
    small = MistralModel(
        id="mistral-small-latest", aliases=("magistral-small-latest",), reasoning=True
    )
    magistral = MistralModel(
        id="magistral-small-latest", aliases=("mistral-small-latest",), reasoning=True
    )
    coordinator = MistralCoordinator(hass, mock_config_entry)
    coordinator.async_set_updated_data(
        [small, magistral] if reverse else [magistral, small]
    )
    assert coordinator.get_model_info("MISTRAL-SMALL-LATEST") == (small, True)
    assert coordinator.get_model_info("magistral-small-latest") == (magistral, True)


def test_coordinator_exposes_region_and_transcription_bias_lookup(
    hass: HomeAssistant,
) -> None:
    """Coordinator exposes the account region and resolves STT bias metadata."""
    entry = MockConfigEntry(
        domain="mistral_conversation",
        data={"api_key": "test-api-key", "region": "eu"},
    )
    coordinator = MistralCoordinator(hass, entry)
    stt_model = MistralModel(
        id="voxtral-mini-transcribe-3-1",
        aliases=("voxtral-mini-transcribe-latest",),
        audio_transcription=True,
        audio_transcription_modes=("offline",),
        audio_transcription_context_bias=True,
    )
    coordinator.async_set_updated_data([stt_model])

    assert coordinator.region == "eu"
    resolved, known = coordinator.get_model_info("VOXTRAL-MINI-TRANSCRIBE-LATEST")
    assert known
    assert resolved.audio_transcription_context_bias is True
    assert resolved.audio_transcription_modes == ("offline",)


def test_mark_connection_error_and_restore(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    model: MistralModel,
) -> None:
    """Runtime transport failures make coordinator entities unavailable."""
    coordinator = MistralCoordinator(hass, mock_config_entry)
    coordinator.async_set_updated_data([model])
    remove_listener = coordinator.async_add_listener(MagicMock())

    with patch.object(coordinator, "_schedule_refresh") as schedule_refresh:
        coordinator.mark_connection_error()

    assert not coordinator.last_update_success
    assert coordinator.update_interval == UPDATE_INTERVAL_DISCONNECTED
    schedule_refresh.assert_called_once()

    coordinator.async_set_updated_data([model])
    assert coordinator.last_update_success
    assert coordinator.update_interval == UPDATE_INTERVAL_CONNECTED
    remove_listener()


def test_mark_connected_does_not_defer_discovery_when_already_healthy(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    model: MistralModel,
) -> None:
    """Ordinary successful requests must not reset the 12-hour discovery timer."""
    coordinator = MistralCoordinator(hass, mock_config_entry)
    coordinator.async_set_updated_data([model])

    with patch.object(coordinator, "async_set_updated_data") as set_updated:
        coordinator.mark_connected()
    set_updated.assert_not_called()

    # After a connection outage, mark_connected restores availability immediately.
    coordinator.mark_connection_error()
    assert not coordinator.last_update_success
    assert coordinator.update_interval == UPDATE_INTERVAL_DISCONNECTED

    coordinator.mark_connected()
    assert coordinator.last_update_success
    assert coordinator.update_interval == UPDATE_INTERVAL_CONNECTED


async def test_close_delegates_to_api_helper(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_mistral_client: MagicMock,
) -> None:
    """Coordinator shutdown releases the SDK client."""
    coordinator = MistralCoordinator(hass, mock_config_entry)
    coordinator._resources = MistralClientResources(mock_mistral_client)

    with patch(
        "custom_components.mistral_conversation.coordinator.async_close_client",
        new_callable=AsyncMock,
    ) as close_client:
        await coordinator.async_close()

    close_client.assert_awaited_once_with(
        hass, MistralClientResources(mock_mistral_client)
    )

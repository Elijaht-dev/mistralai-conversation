"""Shared fixtures for Mistral AI Conversation tests."""

from __future__ import annotations

from collections.abc import AsyncGenerator, Generator
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from homeassistant.const import CONF_API_KEY
from homeassistant.core import HomeAssistant
from homeassistant.setup import async_setup_component

from custom_components.mistral_conversation.api import MistralClientResources
from custom_components.mistral_conversation.const import (
    DEFAULT_AI_TASK_NAME,
    DEFAULT_AI_TASK_OPTIONS,
    DEFAULT_CONVERSATION_NAME,
    DEFAULT_CONVERSATION_OPTIONS,
    DEFAULT_STT_NAME,
    DEFAULT_STT_OPTIONS,
    DOMAIN,
    SUBENTRY_TYPE_AI_TASK,
    SUBENTRY_TYPE_CONVERSATION,
    SUBENTRY_TYPE_STT,
    MistralModel,
)
from tests.ha import MockConfigEntry


@pytest.fixture(autouse=True)
def _enable_custom_integrations(enable_custom_integrations: None) -> None:
    """Enable loading integrations from custom_components."""


@pytest.fixture
def hass_config_dir(tmp_path: Path) -> str:
    """Give each HA instance an existing writable directory, including its TTS cache."""
    return str(tmp_path)


@pytest.fixture(autouse=True)
async def _setup_homeassistant(hass: HomeAssistant) -> None:
    """Set up the core Home Assistant integration."""
    assert await async_setup_component(hass, "homeassistant", {})


@pytest.fixture
def model() -> MistralModel:
    """Return model metadata that supports every conversation feature."""
    return MistralModel(
        id="mistral-small-latest",
        name="Mistral Small",
        aliases=("mistral-small-2607",),
        function_calling=True,
        reasoning=True,
        vision=True,
        ocr=True,
        max_context_length=32768,
        default_temperature=0.2,
    )


@pytest.fixture
def mock_config_entry(
    hass: HomeAssistant,
) -> MockConfigEntry:
    """Add a representative config entry to Home Assistant."""
    entry = MockConfigEntry(
        title="Mistral AI",
        domain=DOMAIN,
        data={CONF_API_KEY: "test-api-key"},
        version=1,
        minor_version=3,
        subentries_data=[
            {
                "data": DEFAULT_CONVERSATION_OPTIONS.copy(),
                "subentry_type": SUBENTRY_TYPE_CONVERSATION,
                "title": DEFAULT_CONVERSATION_NAME,
                "unique_id": None,
            },
            {
                "data": DEFAULT_AI_TASK_OPTIONS.copy(),
                "subentry_type": SUBENTRY_TYPE_AI_TASK,
                "title": DEFAULT_AI_TASK_NAME,
                "unique_id": None,
            },
            {
                "data": DEFAULT_STT_OPTIONS.copy(),
                "subentry_type": SUBENTRY_TYPE_STT,
                "title": DEFAULT_STT_NAME,
                "unique_id": None,
            },
        ],
    )
    entry.add_to_hass(hass)
    return entry


@pytest.fixture
def mock_mistral_client() -> MagicMock:
    """Return a fully asynchronous mock of the SDK client surface used."""
    client = MagicMock()
    client.chat = MagicMock()
    client.chat.stream_async = AsyncMock()
    client.models = MagicMock()
    client.models.list_async = AsyncMock()
    client.beta = MagicMock()
    client.beta.conversations = MagicMock()
    client.beta.conversations.start_async = AsyncMock()
    client.beta.conversations.start_stream_async = AsyncMock()
    client.files = MagicMock()
    client.files.download_async = AsyncMock()
    client.files.delete_async = AsyncMock()
    client.audio = MagicMock()
    client.audio.speech = MagicMock()
    client.audio.speech.complete_async = AsyncMock()
    client.audio.transcriptions = MagicMock()
    client.audio.transcriptions.complete_async = AsyncMock()
    client.audio.voices = MagicMock()
    client.audio.voices.search_async = AsyncMock(return_value=None)
    client.__aexit__ = AsyncMock(return_value=None)
    return client


@pytest.fixture
def mock_provider(
    mock_mistral_client: MagicMock,
    model: MistralModel,
) -> Generator[MagicMock]:
    """Patch coordinator client creation and model discovery."""
    with (
        patch(
            "custom_components.mistral_conversation.coordinator.async_create_client",
            return_value=MistralClientResources(mock_mistral_client),
        ),
        patch(
            "custom_components.mistral_conversation.coordinator.async_get_models",
            new_callable=AsyncMock,
            return_value=[model],
        ),
    ):
        yield mock_mistral_client


@pytest.fixture
async def mock_init_component(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_provider: MagicMock,
) -> AsyncGenerator[MagicMock]:
    """Initialize the integration with provider calls mocked."""
    assert await async_setup_component(hass, DOMAIN, {})
    await hass.async_block_till_done()
    yield mock_provider


@pytest.fixture
def mock_setup_entry() -> Generator[AsyncMock]:
    """Prevent config-flow tests from setting up newly created entries."""
    with patch(
        "custom_components.mistral_conversation.async_setup_entry",
        new_callable=AsyncMock,
        return_value=True,
    ) as setup_entry:
        yield setup_entry


@pytest.fixture
def mock_realtime_connect():
    """Mock socket establishment while keeping SDK audio/event handling real."""

    @asynccontextmanager
    async def connect(client, model, options=None):
        connection = await client.audio.realtime.connect(model=model)
        try:
            language = (
                options.resolve_language()
                if options is not None and options.resolve_language is not None
                else (options.language if options is not None else None)
            )
            raw_bias = (
                options.resolve_context_bias()
                if options is not None and options.resolve_context_bias is not None
                else (options.context_bias if options is not None else None)
            )
            context_bias = list(raw_bias) if raw_bias else None
            if language is not None or context_bias is not None:
                await connection.update_session(
                    language=language,
                    context_bias=context_bias,
                )
            yield connection
        finally:
            await connection.close()

    with patch("custom_components.mistral_conversation.api._connect_realtime", connect):
        yield

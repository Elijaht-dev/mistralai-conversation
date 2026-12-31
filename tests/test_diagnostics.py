"""Tests for redacted config-entry diagnostics."""

from __future__ import annotations

import threading
from importlib.metadata import PackageNotFoundError
from unittest.mock import MagicMock, patch

from homeassistant.const import CONF_API_KEY, CONF_PROMPT
from homeassistant.core import HomeAssistant

from custom_components.mistral_conversation.const import (
    CONF_ADDITIONAL_LANGUAGES,
    CONF_ADDITIONAL_LANGUAGES_SCOPE,
    CONF_ASSIST_VOCABULARY,
    CONF_CUSTOM_VOCABULARY,
    CONF_VOICE_ID,
    SUBENTRY_TYPE_STT,
)
from custom_components.mistral_conversation.diagnostics import (
    TO_REDACT,
    async_get_config_entry_diagnostics,
)
from tests.ha import MockConfigEntry


async def test_diagnostics_read_sdk_metadata_off_loop(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
) -> None:
    """A missing SDK distribution is handled in the executor."""
    loop_thread = threading.get_ident()

    def missing_version(package: str) -> str:
        assert threading.get_ident() != loop_thread
        raise PackageNotFoundError(package)

    with patch(
        "custom_components.mistral_conversation.diagnostics.version",
        side_effect=missing_version,
    ) as version:
        diagnostics = await async_get_config_entry_diagnostics(hass, mock_config_entry)

    version.assert_called_once_with("mistralai")
    assert diagnostics["client"] == "mistralai==unknown"


async def test_entry_diagnostics_are_complete_and_redacted(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
) -> None:
    """Diagnostics include capability state without keys, prompts or vocabulary."""
    stt_subentry = next(
        subentry
        for subentry in mock_config_entry.subentries.values()
        if subentry.subentry_type == SUBENTRY_TYPE_STT
    )
    hass.config_entries.async_update_subentry(
        mock_config_entry,
        stt_subentry,
        data={
            **stt_subentry.data,
            CONF_CUSTOM_VOCABULARY: "Secret-Household-Name\nPrivate-Street-42",
            CONF_ASSIST_VOCABULARY: True,
        },
    )
    diagnostics = await async_get_config_entry_diagnostics(hass, mock_config_entry)

    serialized = repr(diagnostics)
    assert "test-api-key" not in serialized
    assert str(mock_config_entry.data[CONF_API_KEY]) not in serialized
    assert "Secret-Household-Name" not in serialized
    assert "Private-Street-42" not in serialized
    assert mock_config_entry.entry_id in serialized
    assert diagnostics["client"].startswith("mistralai==")
    assert diagnostics["entry_version"] == "1.11"
    assert diagnostics["data"]["region"] == "global"
    assert diagnostics["coordinator"]["last_update_success"]
    assert diagnostics["coordinator"]["models"][0]["function_calling"]
    assert "audio_transcription_modes" in diagnostics["coordinator"]["models"][0]
    assert "audio_transcription_context_bias" in diagnostics["coordinator"]["models"][0]
    assert "audio_transcription_languages" in diagnostics["coordinator"]["models"][0]
    assert diagnostics["entities"]
    assert CONF_VOICE_ID in TO_REDACT
    assert CONF_CUSTOM_VOCABULARY in TO_REDACT
    assert CONF_ADDITIONAL_LANGUAGES in TO_REDACT
    assert CONF_ADDITIONAL_LANGUAGES_SCOPE in TO_REDACT

    stt_diag = diagnostics["subentries"][stt_subentry.subentry_id]["data"]
    assert stt_diag[CONF_CUSTOM_VOCABULARY] != stt_subentry.data[CONF_CUSTOM_VOCABULARY]
    assert stt_diag[CONF_ASSIST_VOCABULARY] is True

    subentry_data = next(iter(diagnostics["subentries"].values()))["data"]
    assert (
        subentry_data[CONF_PROMPT]
        != next(iter(mock_config_entry.subentries.values())).data[CONF_PROMPT]
    )

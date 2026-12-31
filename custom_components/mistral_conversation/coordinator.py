"""Data update coordinator for Mistral AI Conversation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from datetime import timedelta
from typing import override

import httpx2
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import CONF_API_KEY, CONF_REGION
from homeassistant.core import CALLBACK_TYPE, HomeAssistant, callback
from homeassistant.exceptions import ConfigEntryAuthFailed
from homeassistant.helpers.update_coordinator import DataUpdateCoordinator, UpdateFailed
from mistralai.client import Mistral
from mistralai.client.errors import (
    MistralError,
    NoResponseError,
    ResponseValidationError,
)

from .api import (
    MistralClientResources,
    async_close_client,
    async_create_client,
    async_get_models,
)
from .audio import AudioNormalizer
from .const import DEFAULT_REGION, DOMAIN, LOGGER, ApiErrorKind, MistralModel
from .errors import MalformedModelListError, api_error_message, classify_api_error
from .usage import MistralUsageTracker

UPDATE_INTERVAL_CONNECTED = timedelta(hours=12)
UPDATE_INTERVAL_DISCONNECTED = timedelta(minutes=1)

type MistralConfigEntry = ConfigEntry[MistralCoordinator]


def _invalidate_positive_context_bias(
    models: Sequence[MistralModel],
) -> list[MistralModel]:
    """Downgrade cached positive context_bias while keeping restrictions."""
    return [
        (
            replace(model, audio_transcription_context_bias=None)
            if model.audio_transcription_context_bias is True
            else model
        )
        for model in models
    ]


class MistralCoordinator(DataUpdateCoordinator[list[MistralModel]]):
    """Refresh model metadata and expose a shared Mistral client."""

    config_entry: MistralConfigEntry
    _resources: MistralClientResources

    def __init__(self, hass: HomeAssistant, config_entry: MistralConfigEntry) -> None:
        """Initialize the coordinator."""
        super().__init__(
            hass,
            LOGGER,
            config_entry=config_entry,
            name=config_entry.title,
            update_interval=UPDATE_INTERVAL_CONNECTED,
            update_method=self.async_update_data,
            always_update=False,
        )
        self._region: str = config_entry.data.get(CONF_REGION, DEFAULT_REGION)
        self._audio_normalizer: AudioNormalizer | None = None
        self._unsub_issue_listener: CALLBACK_TYPE | None = None
        self._usage = MistralUsageTracker(hass, config_entry.entry_id)

    @property
    def client(self) -> Mistral:
        """Return the shared Mistral client."""
        return self._resources.client

    @property
    def usage(self) -> MistralUsageTracker:
        """Return the account-scoped token usage tracker."""
        return self._usage

    @override
    async def _async_setup(self) -> None:
        """Create the SDK client and restore usage totals before setup."""
        await self._usage.async_load(self.config_entry.subentries)
        self._resources = await async_create_client(
            self.hass,
            self.config_entry.data[CONF_API_KEY],
            self._region,
        )

    @callback
    def attach_issue_listener(self, listener: CALLBACK_TYPE) -> CALLBACK_TYPE:
        """Register the entry issue listener so unload detaches it before closing."""
        self.detach_issue_listener()
        self._unsub_issue_listener = self.async_add_listener(listener)
        return self.detach_issue_listener

    @callback
    def detach_issue_listener(self) -> None:
        """Detach the issue listener if still registered."""
        if self._unsub_issue_listener is not None:
            unsub = self._unsub_issue_listener
            self._unsub_issue_listener = None
            unsub()

    async def async_close(self) -> None:
        """Close resources created by the coordinator."""
        self.detach_issue_listener()
        await self._usage.async_close()
        if self._audio_normalizer is not None:
            await self._audio_normalizer.async_close()
        if hasattr(self, "_resources"):
            await async_close_client(self.hass, self._resources)

    @property
    def region(self) -> str:
        """Return the configured processing region for this account."""
        return self._region

    @property
    def supports_image_generation(self) -> bool:
        """Regional endpoints support function calling but not the image tool."""
        return self._region == DEFAULT_REGION

    @property
    def supports_web_search(self) -> bool:
        """Web search uses the Conversations API, available only on Global."""
        return self._region == DEFAULT_REGION

    def get_audio_normalizer(self, ffmpeg_binary: str) -> AudioNormalizer:
        """Return the account-scoped audio processor."""
        if self._audio_normalizer is None:
            self._audio_normalizer = AudioNormalizer(ffmpeg_binary)
        return self._audio_normalizer

    @callback
    @override
    def async_set_updated_data(self, data: list[MistralModel]) -> None:
        """Update data and restore the normal refresh interval."""
        self.update_interval = UPDATE_INTERVAL_CONNECTED
        super().async_set_updated_data(data)

    @callback
    def mark_connected(self) -> None:
        """Restore availability after recovery without deferring discovery."""
        if (
            not self.last_update_success
            or self.update_interval != UPDATE_INTERVAL_CONNECTED
        ):
            self.async_set_updated_data(self.data or [])

    async def async_update_data(self) -> list[MistralModel]:
        """Fetch current model metadata from Mistral."""
        self.update_interval = UPDATE_INTERVAL_DISCONNECTED
        try:
            models = await async_get_models(self.client, previous_models=self.data)
        except (
            MistralError,
            NoResponseError,
            httpx2.HTTPError,
            TimeoutError,
            ValueError,
        ) as err:
            if (
                isinstance(
                    err, MalformedModelListError | ResponseValidationError | ValueError
                )
                and self.data
            ):
                self.data = _invalidate_positive_context_bias(self.data)
            error_kind = classify_api_error(err)
            message = api_error_message(err)

            if error_kind is ApiErrorKind.AUTHENTICATION:
                raise ConfigEntryAuthFailed(
                    translation_domain=DOMAIN,
                    translation_key="api_authentication_error",
                    translation_placeholders={"message": message},
                ) from err

            if error_kind is ApiErrorKind.TIMEOUT:
                raise TimeoutError(message) from err

            raise UpdateFailed(
                translation_domain=DOMAIN,
                translation_key="api_error",
                translation_placeholders={"message": message},
            ) from err

        self.update_interval = UPDATE_INTERVAL_CONNECTED
        return models

    @callback
    def mark_connection_error(self) -> None:
        """Mark entities unavailable and schedule a short-interval refresh."""
        self.update_interval = UPDATE_INTERVAL_DISCONNECTED
        if self.last_update_success:
            self.last_update_success = False
            self.async_update_listeners()
            if self._listeners and not self.hass.is_stopping:
                self._schedule_refresh()

    @callback
    def get_model_info(self, model_id: str) -> tuple[MistralModel, bool]:
        """Return cached metadata and whether the model was recognized."""
        folded = model_id.casefold()
        models = self.data or []
        for retained in (False, True):
            for model in models:
                if (
                    model.retained_from_malformed is retained
                    and not model.superseded_id
                    and model.id.casefold() == folded
                ):
                    return model, True
            for model in models:
                if model.retained_from_malformed is retained and model.matches(
                    model_id
                ):
                    return model, True
        return MistralModel(id=model_id), False

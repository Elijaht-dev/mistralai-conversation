"""The Mistral AI Conversation integration."""

from __future__ import annotations

from functools import partial
from types import MappingProxyType
from typing import Any

from homeassistant.config_entries import ConfigEntry, ConfigSubentry
from homeassistant.const import CONF_LLM_HASS_API, CONF_MODEL, CONF_REGION, Platform
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers import config_validation as cv
from homeassistant.helpers import issue_registry as ir
from homeassistant.helpers.typing import ConfigType

from .const import (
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
    CONF_WEB_SEARCH,
    DEFAULT_AI_TASK_NAME,
    DEFAULT_AI_TASK_OPTIONS,
    DEFAULT_CONVERSATION_OPTIONS,
    DEFAULT_IMAGE_MODEL,
    DEFAULT_REGION,
    DEFAULT_STT_MODEL,
    DEFAULT_STT_NAME,
    DEFAULT_STT_OPTIONS,
    DEFAULT_TARGET_LOUDNESS,
    DEFAULT_TTS_MODEL,
    DOMAIN,
    LOGGER,
    REASONING_SETTINGS,
    SUBENTRY_TYPE_AI_TASK,
    SUBENTRY_TYPE_CONVERSATION,
    SUBENTRY_TYPE_STT,
    SUBENTRY_TYPE_TTS,
    WEB_SEARCH_OFF,
)
from .coordinator import MistralConfigEntry, MistralCoordinator
from .languages import LanguageScope, resolve_model_languages
from .model_catalog import resolve_transcription_transport, resolve_vocabulary_support
from .transcription import is_stt_language_compatible
from .usage import async_remove_account_usage_storage
from .vocabulary import has_vocabulary_enabled

PLATFORMS = (Platform.AI_TASK, Platform.CONVERSATION, Platform.STT, Platform.TTS)
CONFIG_SCHEMA = cv.config_entry_only_config_schema(DOMAIN)


def _model_fields(subentry: ConfigSubentry) -> tuple[str, ...]:
    """Track AI Task's image tool separately from its data model."""
    if subentry.subentry_type == SUBENTRY_TYPE_AI_TASK:
        return (CONF_MODEL, CONF_IMAGE_MODEL)
    return (CONF_MODEL,)


async def async_setup(hass: HomeAssistant, config: ConfigType) -> bool:
    """Set up Mistral AI Conversation."""
    return True


async def async_setup_entry(hass: HomeAssistant, entry: MistralConfigEntry) -> bool:
    """Set up Mistral AI Conversation from a config entry."""
    coordinator = MistralCoordinator(hass, entry)
    try:
        await coordinator.async_config_entry_first_refresh()
    except BaseException:
        await coordinator.async_close()
        raise

    entry.runtime_data = coordinator
    LOGGER.debug("Discovered %d Mistral models", len(coordinator.data or []))

    try:
        await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
    except BaseException:
        await coordinator.async_close()
        raise
    entry.async_on_unload(
        entry.add_update_listener(
            partial(_async_update_entry, frozenset(entry.subentries))
        )
    )
    entry.async_on_unload(
        coordinator.attach_issue_listener(
            partial(_async_update_deprecation_issues, hass, entry)
        )
    )
    _async_update_deprecation_issues(hass, entry)
    return True


async def async_unload_entry(hass: HomeAssistant, entry: MistralConfigEntry) -> bool:
    """Unload a Mistral AI Conversation config entry."""
    if not await hass.config_entries.async_unload_platforms(entry, PLATFORMS):
        return False

    # Detach the issue listener via async_close() before clearing warnings so a
    # coordinator notification during close cannot recreate them.
    await entry.runtime_data.async_close()
    for subentry in entry.subentries.values():
        if subentry.subentry_type == SUBENTRY_TYPE_STT:
            ir.async_delete_issue(
                hass, DOMAIN, f"stt_vocabulary_paused_{subentry.subentry_id}"
            )
            ir.async_delete_issue(
                hass, DOMAIN, f"stt_language_incompatible_{subentry.subentry_id}"
            )
    return True


async def async_remove_entry(hass: HomeAssistant, entry: MistralConfigEntry) -> None:
    """Remove issues and usage storage owned by a deleted config entry."""
    for subentry in entry.subentries.values():
        for field in _model_fields(subentry):
            ir.async_delete_issue(
                hass, DOMAIN, f"{field}_deprecated_{subentry.subentry_id}"
            )
        if subentry.subentry_type == SUBENTRY_TYPE_STT:
            ir.async_delete_issue(
                hass, DOMAIN, f"stt_vocabulary_paused_{subentry.subentry_id}"
            )
            ir.async_delete_issue(
                hass, DOMAIN, f"stt_language_incompatible_{subentry.subentry_id}"
            )
    coordinator = getattr(entry, "runtime_data", None)
    tracker = coordinator.usage if isinstance(coordinator, MistralCoordinator) else None
    await async_remove_account_usage_storage(hass, entry.entry_id, tracker=tracker)


async def _async_update_entry(
    previous_ids: frozenset[str], hass: HomeAssistant, entry: MistralConfigEntry
) -> None:
    """Clear obsolete repairs and usage counters before reloading."""
    removed_ids = previous_ids.difference(entry.subentries)
    for removed_id in removed_ids:
        for field in (CONF_MODEL, CONF_IMAGE_MODEL):
            ir.async_delete_issue(hass, DOMAIN, f"{field}_deprecated_{removed_id}")
        ir.async_delete_issue(hass, DOMAIN, f"stt_vocabulary_paused_{removed_id}")
        ir.async_delete_issue(hass, DOMAIN, f"stt_language_incompatible_{removed_id}")
    if removed_ids:
        await entry.runtime_data.usage.async_remove_subentries(removed_ids)
    await hass.config_entries.async_reload(entry.entry_id)


@callback
def _async_update_deprecation_issues(
    hass: HomeAssistant, entry: MistralConfigEntry
) -> None:
    """Create or clear repair and STT warning issues for configured models."""
    for subentry in entry.subentries.values():
        for field in _model_fields(subentry):
            _async_update_model_issue(hass, entry, subentry, field)
        if subentry.subentry_type == SUBENTRY_TYPE_STT:
            _async_update_stt_vocabulary_issue(hass, entry, subentry)
            _async_update_stt_language_issue(hass, entry, subentry)


@callback
def _async_update_stt_language_issue(
    hass: HomeAssistant, entry: MistralConfigEntry, subentry: ConfigSubentry
) -> None:
    """Warn when a saved STT language selection conflicts with model metadata."""
    issue_id = f"stt_language_incompatible_{subentry.subentry_id}"
    configured = subentry.data.get(CONF_MODEL, DEFAULT_STT_MODEL)
    if not isinstance(configured, str) or not configured:
        ir.async_delete_issue(hass, DOMAIN, issue_id)
        return

    coordinator = entry.runtime_data
    model, known = coordinator.get_model_info(configured)
    try:
        transport = resolve_transcription_transport(
            model, known, subentry.data.get(CONF_TRANSCRIPTION_MODE, "auto")
        )
    except ValueError:
        ir.async_delete_issue(hass, DOMAIN, issue_id)
        return

    resolved = resolve_model_languages(
        model,
        known,
        LanguageScope(
            configured,
            coordinator.region,
            "stt_realtime" if transport == "realtime" else "stt_batch",
        ),
        subentry_data=subentry.data,
    )
    if is_stt_language_compatible(
        subentry.data.get(CONF_TRANSCRIPTION_LANGUAGE, "legacy"),
        transport,
        resolved,
    ):
        ir.async_delete_issue(hass, DOMAIN, issue_id)
        return

    ir.async_create_issue(
        hass,
        DOMAIN,
        issue_id,
        is_fixable=False,
        is_persistent=False,
        severity=ir.IssueSeverity.WARNING,
        translation_key="stt_language_incompatible",
        translation_placeholders={
            "model": configured,
            "subentry_name": subentry.title,
        },
    )


@callback
def _async_update_stt_vocabulary_issue(
    hass: HomeAssistant, entry: MistralConfigEntry, subentry: ConfigSubentry
) -> None:
    """Show one warning per STT entity whose vocabulary hints are paused."""
    issue_id = f"stt_vocabulary_paused_{subentry.subentry_id}"
    if not has_vocabulary_enabled(subentry.data):
        ir.async_delete_issue(hass, DOMAIN, issue_id)
        return

    configured = subentry.data.get(CONF_MODEL, DEFAULT_STT_MODEL)
    if not isinstance(configured, str) or not configured:
        ir.async_delete_issue(hass, DOMAIN, issue_id)
        return

    coordinator = entry.runtime_data
    model, known = coordinator.get_model_info(configured)
    try:
        transport = resolve_transcription_transport(
            model, known, subentry.data.get(CONF_TRANSCRIPTION_MODE, "auto")
        )
    except ValueError:
        ir.async_delete_issue(hass, DOMAIN, issue_id)
        return

    if (
        resolve_vocabulary_support(model, known, transport, coordinator.region)
        == "supported"
    ):
        ir.async_delete_issue(hass, DOMAIN, issue_id)
        return

    ir.async_create_issue(
        hass,
        DOMAIN,
        issue_id,
        is_fixable=False,
        is_persistent=False,
        learn_more_url="https://docs.mistral.ai/studio/audio/speech-to-text/bias-context-and-vocabulary",
        severity=ir.IssueSeverity.WARNING,
        translation_key="stt_vocabulary_paused",
        translation_placeholders={
            "model": configured,
            "subentry_name": subentry.title,
        },
    )


@callback
def _async_update_model_issue(
    hass: HomeAssistant, entry: MistralConfigEntry, subentry: ConfigSubentry, field: str
) -> None:
    """Identify the exact setting, including when a configured alias matches."""
    issue_key = f"{field}_deprecated"
    issue_id = f"{issue_key}_{subentry.subentry_id}"
    configured = subentry.data.get(field)
    if (
        not isinstance(configured, str)
        or not configured
        or (
            field == CONF_IMAGE_MODEL
            and not entry.runtime_data.supports_image_generation
        )
    ):
        ir.async_delete_issue(hass, DOMAIN, issue_id)
        return

    model, known = entry.runtime_data.get_model_info(configured)
    if not known or model.deprecation is None:
        ir.async_delete_issue(hass, DOMAIN, issue_id)
        return

    date = model.deprecation.date().isoformat()
    LOGGER.debug(
        "Deprecated Mistral model for %s.%s: configured=%.128r resolved=%.128r "
        "deprecation=%s replacement=%.128r",
        subentry.subentry_type,
        field,
        configured,
        model.id,
        date,
        model.replacement_model,
    )
    ir.async_create_issue(
        hass,
        DOMAIN,
        issue_id,
        is_fixable=True,
        is_persistent=False,
        learn_more_url="https://docs.mistral.ai/models",
        severity=ir.IssueSeverity.WARNING,
        translation_key=issue_key,
        translation_placeholders={"model": configured, "subentry_name": subentry.title},
        data={
            "entry_id": entry.entry_id,
            "subentry_id": subentry.subentry_id,
            "model": configured,
        },
    )


def _migrate_subentry_data(data: dict[str, Any]) -> dict[str, Any]:
    """Normalize data stored by the initial private preview."""
    migrated = data.copy()
    for key in (
        CONF_MAX_TOKENS,
        CONF_REASONING_EFFORT,
        CONF_SAFE_PROMPT,
        CONF_TEMPERATURE,
        CONF_MODEL,
    ):
        migrated.setdefault(key, DEFAULT_CONVERSATION_OPTIONS[key])

    if isinstance((api_ids := migrated.get(CONF_LLM_HASS_API)), str):
        migrated[CONF_LLM_HASS_API] = [api_ids]

    reasoning_effort = migrated.get(CONF_REASONING_EFFORT)
    if reasoning_effort not in REASONING_SETTINGS:
        migrated[CONF_REASONING_EFFORT] = DEFAULT_CONVERSATION_OPTIONS[
            CONF_REASONING_EFFORT
        ]

    max_tokens = migrated.get(CONF_MAX_TOKENS)
    if type(max_tokens) is not int or max_tokens < 1:
        migrated[CONF_MAX_TOKENS] = DEFAULT_CONVERSATION_OPTIONS[CONF_MAX_TOKENS]

    temperature = migrated.get(CONF_TEMPERATURE)
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, int | float)
        or not 0 <= temperature <= 1
    ):
        migrated[CONF_TEMPERATURE] = DEFAULT_CONVERSATION_OPTIONS[CONF_TEMPERATURE]

    if not isinstance(migrated.get(CONF_SAFE_PROMPT), bool):
        migrated[CONF_SAFE_PROMPT] = DEFAULT_CONVERSATION_OPTIONS[CONF_SAFE_PROMPT]

    return migrated


def _migrate_model_defaults(hass: HomeAssistant, entry: MistralConfigEntry) -> None:
    """Materialize legacy defaults before new entities adopt newer models."""
    for subentry in entry.subentries.values():
        data = dict(subentry.data)
        if subentry.subentry_type == SUBENTRY_TYPE_STT:
            data.setdefault(CONF_MODEL, DEFAULT_STT_MODEL)
            data.setdefault(CONF_TRANSCRIPTION_MODE, "auto")
        elif subentry.subentry_type == SUBENTRY_TYPE_TTS:
            data.setdefault(CONF_MODEL, DEFAULT_TTS_MODEL)
        elif subentry.subentry_type == SUBENTRY_TYPE_AI_TASK:
            data.setdefault(CONF_IMAGE_MODEL, DEFAULT_IMAGE_MODEL)
        else:
            continue
        hass.config_entries.async_update_subentry(entry, subentry, data=data)


async def async_migrate_entry(
    hass: HomeAssistant, entry: ConfigEntry[MistralCoordinator]
) -> bool:
    """Migrate config entries created by earlier private previews."""
    LOGGER.debug(
        "Migrating Mistral entry from version %s.%s",
        entry.version,
        entry.minor_version,
    )

    if entry.version != 1:
        LOGGER.error(
            "Cannot migrate unsupported Mistral entry version %s", entry.version
        )
        return False

    if entry.minor_version < 2:
        for subentry in entry.subentries.values():
            if subentry.subentry_type != SUBENTRY_TYPE_CONVERSATION:
                continue
            hass.config_entries.async_update_subentry(
                entry,
                subentry,
                data=_migrate_subentry_data(dict(subentry.data)),
            )
        hass.config_entries.async_update_entry(entry, minor_version=2)

    if entry.minor_version < 3:
        subentry_types = {
            subentry.subentry_type for subentry in entry.subentries.values()
        }
        if SUBENTRY_TYPE_AI_TASK not in subentry_types:
            hass.config_entries.async_add_subentry(
                entry,
                ConfigSubentry(
                    data=MappingProxyType(DEFAULT_AI_TASK_OPTIONS),
                    subentry_type=SUBENTRY_TYPE_AI_TASK,
                    title=DEFAULT_AI_TASK_NAME,
                    unique_id=None,
                ),
            )
        if SUBENTRY_TYPE_STT not in subentry_types:
            hass.config_entries.async_add_subentry(
                entry,
                ConfigSubentry(
                    data=MappingProxyType(DEFAULT_STT_OPTIONS),
                    subentry_type=SUBENTRY_TYPE_STT,
                    title=DEFAULT_STT_NAME,
                    unique_id=None,
                ),
            )
        hass.config_entries.async_update_entry(entry, minor_version=3)

    if entry.minor_version < 4:
        for subentry in entry.subentries.values():
            if subentry.subentry_type != SUBENTRY_TYPE_TTS:
                continue
            data = dict(subentry.data)
            data.setdefault(CONF_NORMALIZE_AUDIO, False)
            data.setdefault(CONF_TARGET_LOUDNESS, DEFAULT_TARGET_LOUDNESS)
            hass.config_entries.async_update_subentry(entry, subentry, data=data)
        hass.config_entries.async_update_entry(entry, minor_version=4)

    for minor_version, migrate in (
        (5, _migrate_model_defaults),
        (6, _migrate_synthesis_mode),
        (7, _migrate_transcription_language),
        (8, _migrate_region),
        (9, _migrate_web_search),
        (10, _migrate_stt_vocabulary),
        (11, _migrate_additional_languages),
    ):
        if entry.minor_version < minor_version:
            migrate(hass, entry)
            hass.config_entries.async_update_entry(entry, minor_version=minor_version)

    return True


def _migrate_additional_languages(
    hass: HomeAssistant, entry: MistralConfigEntry
) -> None:
    """Keep Advanced language additions empty on existing speech entities."""
    for subentry in entry.subentries.values():
        if subentry.subentry_type not in (SUBENTRY_TYPE_STT, SUBENTRY_TYPE_TTS):
            continue
        data = dict(subentry.data)
        data.setdefault(CONF_ADDITIONAL_LANGUAGES, "")
        hass.config_entries.async_update_subentry(entry, subentry, data=data)


def _migrate_stt_vocabulary(hass: HomeAssistant, entry: MistralConfigEntry) -> None:
    """Keep STT vocabulary hints disabled on existing STT entities."""
    for subentry in entry.subentries.values():
        if subentry.subentry_type != SUBENTRY_TYPE_STT:
            continue
        data = dict(subentry.data)
        data.setdefault(CONF_CUSTOM_VOCABULARY, "")
        data.setdefault(CONF_ASSIST_VOCABULARY, False)
        hass.config_entries.async_update_subentry(entry, subentry, data=data)


def _migrate_web_search(hass: HomeAssistant, entry: MistralConfigEntry) -> None:
    """Keep web search disabled on existing Conversation entities."""
    for subentry in entry.subentries.values():
        if subentry.subentry_type != SUBENTRY_TYPE_CONVERSATION:
            continue
        data = dict(subentry.data)
        data.setdefault(CONF_WEB_SEARCH, WEB_SEARCH_OFF)
        hass.config_entries.async_update_subentry(entry, subentry, data=data)


def _migrate_region(hass: HomeAssistant, entry: MistralConfigEntry) -> None:
    """Keep the original global endpoint for accounts without a region."""
    data = {CONF_REGION: DEFAULT_REGION, **entry.data}
    hass.config_entries.async_update_entry(entry, data=data)


def _migrate_transcription_language(
    hass: HomeAssistant, entry: MistralConfigEntry
) -> None:
    """Preserve the mode-dependent language behavior of existing STT entities."""
    for subentry in entry.subentries.values():
        if subentry.subentry_type != SUBENTRY_TYPE_STT:
            continue
        data = dict(subentry.data)
        data.setdefault(CONF_TRANSCRIPTION_LANGUAGE, "legacy")
        hass.config_entries.async_update_subentry(entry, subentry, data=data)


def _migrate_synthesis_mode(hass: HomeAssistant, entry: MistralConfigEntry) -> None:
    """Preserve the HTTP speech endpoint for every existing TTS entity."""
    for subentry in entry.subentries.values():
        if subentry.subentry_type != SUBENTRY_TYPE_TTS:
            continue
        data = dict(subentry.data)
        data.setdefault(CONF_SYNTHESIS_MODE, "standard")
        hass.config_entries.async_update_subentry(entry, subentry, data=data)


__all__ = ["MistralConfigEntry", "MistralCoordinator"]

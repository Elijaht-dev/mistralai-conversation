"""Repair flows for Mistral AI Conversation."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from homeassistant.components.repairs import RepairsFlow, RepairsFlowResult
from homeassistant.config_entries import ConfigEntryState, ConfigSubentry
from homeassistant.const import CONF_MODEL
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.selector import (
    SelectOptionDict,
    SelectSelector,
    SelectSelectorConfig,
)

from .const import (
    CONF_IMAGE_MODEL,
    CONF_SYNTHESIS_MODE,
    CONF_TRANSCRIPTION_LANGUAGE,
    CONF_TRANSCRIPTION_MODE,
    DOMAIN,
    SUBENTRY_TYPE_AI_TASK,
    SUBENTRY_TYPE_CONVERSATION,
    SUBENTRY_TYPE_STT,
    SUBENTRY_TYPE_TTS,
    MistralModel,
)
from .coordinator import MistralConfigEntry, MistralCoordinator
from .languages import LanguageScope, resolve_model_languages
from .model_catalog import (
    resolve_transcription_transport,
    speech_model_error,
    validate_model_options,
)

if TYPE_CHECKING:
    import probatio as vol
else:
    # Home Assistant keeps this alias compatible with older releases.
    import voluptuous as vol


def _stt_compatible(
    subentry: ConfigSubentry,
    model: MistralModel,
    known: bool,
    region: str,
) -> bool:
    """Validate transport and saved fixed/pipeline language on a replacement."""
    try:
        transport = resolve_transcription_transport(
            model, known, subentry.data.get(CONF_TRANSCRIPTION_MODE, "auto")
        )
    except ValueError:
        return False
    # Do not carry any saved override bound to the deprecated model onto
    # candidate replacements.
    resolved = resolve_model_languages(
        model,
        known,
        LanguageScope(
            model.id,
            region,
            "stt_realtime" if transport == "realtime" else "stt_batch",
        ),
    )
    selection = subentry.data.get(CONF_TRANSCRIPTION_LANGUAGE, "legacy")
    if selection == "legacy":
        selection = "pipeline" if transport == "batch" else "auto"
    if selection == "auto":
        return True
    if selection == "pipeline":
        return resolved.can_pin_language
    return (
        isinstance(selection, str)
        and resolved.can_pin_language
        and resolved.match_selectable_code(selection) is not None
    )


def _compatible(
    subentry: ConfigSubentry,
    field: str,
    model: MistralModel,
    known: bool,
    coordinator: MistralCoordinator,
) -> bool:
    """Apply the same capability checks to suggestions and submitted IDs."""
    if model.retained_from_malformed or model.deprecation is not None:
        return False
    if field == CONF_IMAGE_MODEL:
        return not known or model.completion_chat
    if subentry.subentry_type == SUBENTRY_TYPE_STT:
        return _stt_compatible(subentry, model, known, coordinator.region)
    if subentry.subentry_type == SUBENTRY_TYPE_TTS:
        mode = subentry.data.get(CONF_SYNTHESIS_MODE, "standard")
        return speech_model_error(model, known, mode) is None
    return not validate_model_options(
        model,
        known,
        subentry.data,
        supports_web_search=(
            subentry.subentry_type == SUBENTRY_TYPE_CONVERSATION
            and coordinator.supports_web_search
        ),
    )


class DeprecatedModelRepairFlow(RepairsFlow):
    """Replace a deprecated model on one configured entity subentry."""

    def __init__(
        self,
        entry_id: str,
        subentry_id: str,
        field: str,
        model: str,
    ) -> None:
        """Initialize the repair flow."""
        super().__init__()
        self._entry_id = entry_id
        self._subentry_id = subentry_id
        self._field = field
        self._model = model

    def _target(self) -> tuple[MistralConfigEntry, ConfigSubentry]:
        """Resolve the target entry and subentry."""
        entry = self.hass.config_entries.async_get_entry(self._entry_id)
        if (
            entry is None
            or (subentry := entry.subentries.get(self._subentry_id)) is None
        ):
            raise HomeAssistantError(
                translation_domain=DOMAIN,
                translation_key="subentry_not_found",
            )
        if (
            entry.state is not ConfigEntryState.LOADED
            or subentry.data.get(self._field) != self._model
            or (
                self._field == CONF_IMAGE_MODEL
                and subentry.subentry_type != SUBENTRY_TYPE_AI_TASK
            )
        ):
            raise HomeAssistantError(
                translation_domain=DOMAIN,
                translation_key="invalid_repair_data",
            )
        return cast(MistralConfigEntry, entry), subentry

    async def async_step_init(
        self, user_input: dict[str, str] | None = None
    ) -> RepairsFlowResult:
        """Select and save a supported replacement model."""
        entry, subentry = self._target()

        coordinator = entry.runtime_data
        current, _ = coordinator.get_model_info(self._model)
        if current.deprecation is None:
            raise HomeAssistantError(
                translation_domain=DOMAIN,
                translation_key="invalid_repair_data",
            )

        def allowed(model_id: str) -> bool:
            return bool(model_id) and _compatible(
                subentry,
                self._field,
                *coordinator.get_model_info(model_id),
                coordinator,
            )

        errors: dict[str, str] = {}
        # HA passes issue_id when opening a repair, before the user submits it.
        if user_input is not None and CONF_MODEL in user_input:
            selected = user_input[CONF_MODEL].strip()
            if allowed(selected):
                self.hass.config_entries.async_update_subentry(
                    entry,
                    subentry,
                    data={**subentry.data, self._field: selected},
                )
                return self.async_create_entry(data={})
            errors[CONF_MODEL] = "invalid_replacement"

        options = [
            SelectOptionDict(value=model.id, label=model.label)
            for model in coordinator.data or []
            if _compatible(
                subentry,
                self._field,
                model,
                True,
                coordinator,
            )
        ]
        field = vol.Required(CONF_MODEL)
        replacement = (current.replacement_model or "").strip()
        if allowed(replacement):
            field = vol.Required(CONF_MODEL, default=replacement)
            if replacement not in {option["value"] for option in options}:
                options.append(SelectOptionDict(value=replacement, label=replacement))

        return self.async_show_form(
            step_id="init",
            errors=errors,
            data_schema=vol.Schema(
                {
                    field: SelectSelector(
                        SelectSelectorConfig(options=options, custom_value=True)
                    )
                }
            ),
            description_placeholders={
                "model": self._model,
                "subentry_name": subentry.title,
                "deprecation_date": current.deprecation.date().isoformat(),
            },
        )


async def async_create_fix_flow(
    hass: HomeAssistant,
    issue_id: str,
    data: dict[str, str | int | float | None] | None,
) -> RepairsFlow:
    """Create a repair flow for an integration issue."""
    field, separator, target_id = issue_id.partition("_deprecated_")
    if (
        not separator
        or not target_id
        or field not in (CONF_MODEL, CONF_IMAGE_MODEL)
        or data is None
    ):
        raise HomeAssistantError(
            translation_domain=DOMAIN,
            translation_key="unknown_issue_id",
        )

    entry_id = data.get("entry_id")
    subentry_id = data.get("subentry_id")
    model = data.get("model")
    if (
        not isinstance(entry_id, str)
        or not entry_id
        or subentry_id != target_id
        or not isinstance(model, str)
        or not model
    ):
        raise HomeAssistantError(
            translation_domain=DOMAIN,
            translation_key="invalid_repair_data",
        )

    return DeprecatedModelRepairFlow(entry_id, target_id, field, model)

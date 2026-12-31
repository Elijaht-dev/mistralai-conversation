"""Config flow for Mistral AI Conversation."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, cast, override

import httpx2
from homeassistant.config_entries import (
    SOURCE_REAUTH,
    SOURCE_USER,
    ConfigEntry,
    ConfigEntryState,
    ConfigFlow,
    ConfigFlowResult,
    ConfigSubentryFlow,
    SubentryFlowResult,
)
from homeassistant.const import (
    CONF_API_KEY,
    CONF_LLM_HASS_API,
    CONF_MODEL,
    CONF_NAME,
    CONF_PROMPT,
    CONF_REGION,
)
from homeassistant.core import callback
from homeassistant.data_entry_flow import section
from homeassistant.helpers import config_validation as cv
from homeassistant.helpers import llm
from homeassistant.helpers.selector import (
    ConstantSelector,
    ConstantSelectorConfig,
    NumberSelector,
    NumberSelectorConfig,
    NumberSelectorMode,
    SelectOptionDict,
    SelectSelector,
    SelectSelectorConfig,
    SelectSelectorMode,
    TemplateSelector,
    TextSelector,
    TextSelectorConfig,
    TextSelectorType,
)
from homeassistant.helpers.typing import VolDictType
from mistralai.client.errors import (
    MistralError,
    NoResponseError,
    ResponseValidationError,
)

from .api import async_get_voices, async_validate_api_key
from .const import (
    API_REGIONS,
    CONF_ADDITIONAL_LANGUAGES,
    CONF_ADDITIONAL_LANGUAGES_SCOPE,
    CONF_APPLY_ADDITIONAL_LANGUAGES,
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
    DEFAULT_AI_TASK_NAME,
    DEFAULT_CONVERSATION_NAME,
    DEFAULT_IMAGE_MODEL,
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL,
    DEFAULT_NEW_AI_TASK_OPTIONS,
    DEFAULT_NEW_CONVERSATION_OPTIONS,
    DEFAULT_NEW_STT_OPTIONS,
    DEFAULT_REGION,
    DEFAULT_STT_MODEL,
    DEFAULT_STT_NAME,
    DEFAULT_TARGET_LOUDNESS,
    DEFAULT_TEMPERATURE,
    DEFAULT_TITLE,
    DEFAULT_TTS_MODEL,
    DEFAULT_TTS_NAME,
    DEFAULT_TTS_OPTIONS,
    DOMAIN,
    MAX_CONFIGURED_TOKENS,
    MAX_TARGET_LOUDNESS,
    MIN_TARGET_LOUDNESS,
    REALTIME_STT_MODEL,
    REASONING_EFFORT_NONE,
    REASONING_MODEL_DEFAULT,
    SUBENTRY_TYPE_AI_TASK,
    SUBENTRY_TYPE_CONVERSATION,
    SUBENTRY_TYPE_STT,
    SUBENTRY_TYPE_TTS,
    WEB_SEARCH_MODES,
    WEB_SEARCH_OFF,
    ApiErrorKind,
    MistralModel,
    MistralVoice,
    validate_target_loudness,
)
from .coordinator import MistralConfigEntry, MistralCoordinator
from .errors import MalformedModelListError, api_error_message, classify_api_error
from .languages import (
    AdditionalLanguagesValidationError,
    LanguageOperation,
    LanguageScope,
    ResolvedLanguages,
    resolve_model_languages,
    scope_matches,
    validate_additional_languages,
)
from .model_catalog import (
    MODEL_PRESETS,
    ModelUsage,
    resolve_transcription_transport,
    speech_model_error,
    validate_model_options,
)
from .reasoning import fixed_reasoning_setting, is_mistral_5, reasoning_options
from .vocabulary import VocabularyValidationError, validate_custom_vocabulary

if TYPE_CHECKING:
    import probatio as vol
else:
    # Home Assistant aliases voluptuous to probatio from 2026.9 onward.
    import voluptuous as vol

_LOGGER = logging.getLogger(__name__)
SECTION_ADVANCED = "advanced"
_API_KEY_SELECTOR = TextSelector(TextSelectorConfig(type=TextSelectorType.PASSWORD))
_CHAT_ADVANCED_FIELDS: Final = (
    CONF_MAX_TOKENS,
    CONF_TEMPERATURE,
    CONF_REASONING_EFFORT,
    CONF_SAFE_PROMPT,
)
_STT_ADVANCED_FIELDS: Final = (
    CONF_TRANSCRIPTION_MODE,
    CONF_TRANSCRIPTION_LANGUAGE,
    CONF_ADDITIONAL_LANGUAGES,
    CONF_CUSTOM_VOCABULARY,
    CONF_ASSIST_VOCABULARY,
)
_TTS_ADVANCED_FIELDS: Final = (
    CONF_SYNTHESIS_MODE,
    CONF_ADDITIONAL_LANGUAGES,
    CONF_NORMALIZE_AUDIO,
    CONF_TARGET_LOUDNESS,
)


def _has_inactive_additional_languages(
    persisted: Mapping[str, Any],
    scope: LanguageScope,
    *,
    allows_override: bool,
) -> bool:
    """Return True when saved additions exist for a different scope and can reapply."""
    if not allows_override:
        return False
    persisted_raw = persisted.get(CONF_ADDITIONAL_LANGUAGES, "")
    if not isinstance(persisted_raw, str) or not persisted_raw.strip():
        return False
    persisted_scope = persisted.get(CONF_ADDITIONAL_LANGUAGES_SCOPE)
    return isinstance(persisted_scope, Mapping) and not scope_matches(
        persisted_scope, scope.model_id, scope.region, scope.operation
    )


def _apply_additional_languages(
    user_input: dict[str, Any],
    data: dict[str, Any],
    persisted: Mapping[str, Any],
    scope: LanguageScope,
    *,
    allows_override: bool,
) -> None:
    """Validate and scope Advanced language additions without silent transfer."""
    data.pop(CONF_APPLY_ADDITIONAL_LANGUAGES, None)
    persisted_raw = persisted.get(CONF_ADDITIONAL_LANGUAGES, "")
    persisted_text = persisted_raw if isinstance(persisted_raw, str) else ""
    persisted_scope = persisted.get(CONF_ADDITIONAL_LANGUAGES_SCOPE)
    raw_advanced = user_input.get(SECTION_ADVANCED)

    if not isinstance(raw_advanced, Mapping):
        data[CONF_ADDITIONAL_LANGUAGES] = persisted_text
        if persisted_text and isinstance(persisted_scope, Mapping):
            data[CONF_ADDITIONAL_LANGUAGES_SCOPE] = dict(persisted_scope)
        else:
            data.pop(CONF_ADDITIONAL_LANGUAGES_SCOPE, None)
        return

    explicitly_reapply = bool(raw_advanced.get(CONF_APPLY_ADDITIONAL_LANGUAGES, False))
    normalized = validate_additional_languages(
        raw_advanced.get(CONF_ADDITIONAL_LANGUAGES, "")
    )
    data[CONF_ADDITIONAL_LANGUAGES] = normalized
    if not normalized:
        data.pop(CONF_ADDITIONAL_LANGUAGES_SCOPE, None)
        return

    try:
        persisted_normalized = validate_additional_languages(persisted_text)
    except AdditionalLanguagesValidationError:
        persisted_normalized = ""
    unchanged_persisted = bool(persisted_normalized) and (
        normalized == persisted_normalized
    )

    if not allows_override:
        if unchanged_persisted and not explicitly_reapply:
            if isinstance(persisted_scope, Mapping):
                data[CONF_ADDITIONAL_LANGUAGES_SCOPE] = dict(persisted_scope)
            else:
                data.pop(CONF_ADDITIONAL_LANGUAGES_SCOPE, None)
            return
        raise AdditionalLanguagesValidationError("additional_languages_not_allowed")

    if (
        unchanged_persisted
        and not explicitly_reapply
        and isinstance(persisted_scope, Mapping)
        and not scope_matches(
            persisted_scope, scope.model_id, scope.region, scope.operation
        )
    ):
        data[CONF_ADDITIONAL_LANGUAGES_SCOPE] = dict(persisted_scope)
        return

    data[CONF_ADDITIONAL_LANGUAGES_SCOPE] = scope.as_dict()


def _validate_stt_language_choice(
    data: dict[str, Any],
    transport: str,
    resolved: ResolvedLanguages,
    *,
    allow_legacy: bool,
) -> str | None:
    """Validate and normalize the selected STT transcription language."""
    raw = data[CONF_TRANSCRIPTION_LANGUAGE]
    if not isinstance(raw, str) or not (selection := raw.strip()):
        return "invalid_transcription_language"
    data[CONF_TRANSCRIPTION_LANGUAGE] = selection

    error: str | None = None
    if selection == "legacy":
        if not allow_legacy:
            error = "invalid_transcription_language"
        elif transport == "batch" and not resolved.can_pin_language:
            error = "language_pinning_unsupported"
    elif selection == "auto":
        error = None
    elif not resolved.can_pin_language:
        error = "language_pinning_unsupported"
    elif selection != "pipeline":
        if (matched := resolved.match_selectable_code(selection)) is None:
            error = "invalid_transcription_language"
        else:
            data[CONF_TRANSCRIPTION_LANGUAGE] = matched
    return error


def _merge_section_input(
    user_input: dict[str, Any],
    existing: Mapping[str, Any],
    advanced_fields: tuple[str, ...],
    *,
    optional_advanced_defaults: Mapping[str, Any] = MappingProxyType({}),
) -> dict[str, Any]:
    """Flatten top-level and Advanced inputs while preserving omitted sections."""
    flattened: dict[str, Any] = {
        key: value for key, value in user_input.items() if key != SECTION_ADVANCED
    }
    raw_advanced = user_input.get(SECTION_ADVANCED)
    if isinstance(raw_advanced, Mapping):
        for field in advanced_fields:
            if field in raw_advanced:
                flattened[field] = raw_advanced[field]
            elif field in optional_advanced_defaults:
                flattened[field] = optional_advanced_defaults[field]
            elif field in existing:
                flattened[field] = existing[field]
    else:
        for field in advanced_fields:
            if field in existing:
                flattened[field] = existing[field]
            elif field in optional_advanced_defaults:
                flattened[field] = optional_advanced_defaults[field]
    return flattened


def _nested_suggested(
    suggested: Mapping[str, Any],
    advanced_fields: tuple[str, ...],
) -> dict[str, Any]:
    """Map flat stored entity options into top-level and Advanced suggestions."""
    advanced_set = set(advanced_fields)
    nested: dict[str, Any] = {
        key: value for key, value in suggested.items() if key not in advanced_set
    }
    nested[SECTION_ADVANCED] = {
        key: suggested[key] for key in advanced_fields if key in suggested
    }
    return nested


def _fold_chat_errors(
    field_errors: dict[str, str],
    *,
    has_web_search_field: bool = False,
) -> tuple[dict[str, str], bool]:
    """Surface all Advanced validation errors visibly and reopen Advanced."""
    form_errors: dict[str, str] = {}
    advanced_errors: dict[str, str] = {}
    for field, error_key in field_errors.items():
        if field in _CHAT_ADVANCED_FIELDS:
            advanced_errors[field] = error_key
        else:
            form_errors[field] = error_key

    if not advanced_errors:
        return form_errors, False

    remaining = advanced_errors.copy()
    # When safe_prompt conflicts with Web search alongside other Advanced
    # errors, show it on the visible Web search selector so nothing is dropped.
    if (
        len(remaining) > 1
        and CONF_SAFE_PROMPT in remaining
        and has_web_search_field
        and CONF_WEB_SEARCH not in form_errors
    ):
        form_errors[CONF_WEB_SEARCH] = remaining.pop(CONF_SAFE_PROMPT)

    if CONF_TEMPERATURE in remaining and CONF_REASONING_EFFORT in remaining:
        form_errors[SECTION_ADVANCED] = "model_temperature_and_reasoning"
        remaining.pop(CONF_TEMPERATURE)
        remaining.pop(CONF_REASONING_EFFORT)
    else:
        for field in (
            CONF_SAFE_PROMPT,
            CONF_TEMPERATURE,
            CONF_REASONING_EFFORT,
            CONF_MAX_TOKENS,
        ):
            if field in remaining:
                form_errors[SECTION_ADVANCED] = remaining.pop(field)
                break

    for field in (
        CONF_MAX_TOKENS,
        CONF_SAFE_PROMPT,
        CONF_TEMPERATURE,
        CONF_REASONING_EFFORT,
    ):
        if field in remaining:
            form_errors.setdefault("base", remaining.pop(field))
            break

    return form_errors, True


def _account_schema(region: str, *, reconfigure: bool = False) -> vol.Schema:
    """Keep region selection out of the way and never prefill a secret."""
    key = vol.Optional(CONF_API_KEY) if reconfigure else vol.Required(CONF_API_KEY)
    return vol.Schema(
        {
            key: _API_KEY_SELECTOR,
            vol.Optional(SECTION_ADVANCED): section(
                vol.Schema(
                    {
                        vol.Required(CONF_REGION, default=region): SelectSelector(
                            SelectSelectorConfig(
                                options=list(API_REGIONS),
                                mode=SelectSelectorMode.DROPDOWN,
                                translation_key=CONF_REGION,
                                sort=False,
                            )
                        )
                    }
                ),
                {"collapsed": True},
            ),
        }
    )


def _connection_error_key(err: BaseException) -> str:
    """Map a provider exception to a config-flow error key."""
    error_kind = classify_api_error(err)
    if error_kind is ApiErrorKind.AUTHENTICATION:
        return "invalid_auth"
    if error_kind is ApiErrorKind.TIMEOUT:
        return "timeout_connect"
    if error_kind is ApiErrorKind.RATE_LIMIT:
        return "rate_limited"
    return "cannot_connect"


def _reasoning_selector(
    model: MistralModel, known: bool, suggested: dict[str, Any], *, reconfigure: bool
) -> tuple[ConstantSelector | SelectSelector, str]:
    """Build a simple control or a fixed state without mutating saved data."""
    default = cast(str, suggested.get(CONF_REASONING_EFFORT, REASONING_EFFORT_NONE))
    if reconfigure and (fixed_setting := fixed_reasoning_setting(model, known)):
        translation_key, fixed_default = fixed_setting
        if default not in reasoning_options(model, known):
            default = fixed_default
        return (
            ConstantSelector(
                ConstantSelectorConfig(
                    value=default,
                    # Constant selectors append ".value" to this path. Nest
                    # the label under options, supported by Hassfest's schema.
                    translation_key=f"{translation_key}.options",
                )
            ),
            default,
        )
    return (
        SelectSelector(
            SelectSelectorConfig(
                options=(
                    list(reasoning_options(model, known))
                    if is_mistral_5(model)
                    else [REASONING_MODEL_DEFAULT, REASONING_EFFORT_NONE, "high"]
                ),
                # Preserve custom-model efforts and show older saved values
                # without promoting unsupported SDK efforts in the list.
                custom_value=True,
                mode=SelectSelectorMode.DROPDOWN,
                translation_key=CONF_REASONING_EFFORT,
            )
        ),
        default,
    )


def _validate_image_model(
    coordinator: MistralCoordinator, subentry_type: str, options: dict[str, Any]
) -> dict[str, str]:
    """Validate the independent image-tool model on AI Task forms."""
    if subentry_type == SUBENTRY_TYPE_AI_TASK and coordinator.supports_image_generation:
        model, known = coordinator.get_model_info(
            options.get(CONF_IMAGE_MODEL, DEFAULT_IMAGE_MODEL)
        )
        if known and not model.completion_chat:
            return {CONF_IMAGE_MODEL: "model_no_chat"}
    return {}


def _image_model_selector(suggested: dict[str, Any]) -> tuple[SelectSelector, str]:
    """Offer image-tool presets and preserve the configured model."""
    configured_model = cast(str, suggested.get(CONF_IMAGE_MODEL, DEFAULT_IMAGE_MODEL))
    options = _model_options("image", configured_model)
    return (
        SelectSelector(
            SelectSelectorConfig(
                options=options,
                custom_value=True,
                mode=SelectSelectorMode.DROPDOWN,
                sort=False,
            )
        ),
        configured_model,
    )


def _model_options(usage: ModelUsage, configured_model: str) -> list[SelectOptionDict]:
    """Show curated choices and retain saved custom or legacy model IDs."""
    options = [
        SelectOptionDict(value=model_id, label=f"{name} ({model_id})")
        for model_id, name in MODEL_PRESETS[usage]
    ]
    if configured_model not in {option["value"] for option in options}:
        options.append(SelectOptionDict(value=configured_model, label=configured_model))
    return options


class MistralConfigFlow(ConfigFlow, domain=DOMAIN):
    """Handle a config flow for Mistral AI Conversation."""

    VERSION = 1
    MINOR_VERSION = 11

    @classmethod
    @callback
    @override
    def async_get_supported_subentry_types(
        cls, config_entry: ConfigEntry
    ) -> dict[str, type[ConfigSubentryFlow]]:
        """Return the supported config subentry types."""
        return {
            SUBENTRY_TYPE_CONVERSATION: ConversationSubentryFlowHandler,
            SUBENTRY_TYPE_AI_TASK: ConversationSubentryFlowHandler,
            SUBENTRY_TYPE_STT: STTSubentryFlowHandler,
            SUBENTRY_TYPE_TTS: TTSSubentryFlowHandler,
        }

    async def _async_validate_key(self, api_key: str, region: str) -> dict[str, str]:
        """Validate a key before saving it to an account entry."""
        if not api_key.strip():
            return {"base": "invalid_auth"}
        match = {CONF_API_KEY: api_key}
        self._async_abort_entries_match(match)
        try:
            await async_validate_api_key(self.hass, api_key, region)
        except MalformedModelListError, ResponseValidationError:
            return {"base": "invalid_model_list"}
        except (MistralError, NoResponseError, httpx2.HTTPError, TimeoutError) as err:
            return {"base": _connection_error_key(err)}
        except Exception as err:
            _LOGGER.error(
                "Unexpected error validating Mistral API key (%s)", type(err).__name__
            )
            return {"base": "unknown"}
        # Another entry may have saved this key during the provider request.
        self._async_abort_entries_match(match)
        return {}

    @override
    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Handle initial setup."""
        errors: dict[str, str] = {}
        region = DEFAULT_REGION

        if user_input is not None:
            api_key = user_input[CONF_API_KEY]
            region = user_input.get(SECTION_ADVANCED, {}).get(CONF_REGION, region)
            errors = await self._async_validate_key(api_key, region)
            if not errors:
                return self.async_create_entry(
                    title=DEFAULT_TITLE,
                    data={CONF_API_KEY: api_key, CONF_REGION: region},
                    subentries=[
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
                    ],
                )

        return self.async_show_form(
            step_id="user",
            data_schema=_account_schema(region),
            errors=errors or None,
            description_placeholders={
                "api_key_url": "https://console.mistral.ai/api-keys/"
            },
        )

    async def async_step_reauth(self, entry_data: dict[str, Any]) -> ConfigFlowResult:
        """Start reauthentication."""
        return await self.async_step_reauth_confirm()

    async def async_step_reauth_confirm(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Replace a key after an authentication failure."""
        return await self._async_update_account(
            self._get_reauth_entry(), "reauth_confirm", user_input
        )

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Change the key or region for all entities in this entry."""
        return await self._async_update_account(
            self._get_reconfigure_entry(), "reconfigure", user_input
        )

    async def _async_update_account(
        self, entry: ConfigEntry, step_id: str, user_input: dict[str, Any] | None
    ) -> ConfigFlowResult:
        """Validate both settings on the target endpoint before a single update."""
        errors: dict[str, str] = {}
        reauth = self.source == SOURCE_REAUTH
        region = entry.data.get(CONF_REGION, DEFAULT_REGION)

        if user_input is not None:
            if reauth:
                api_key = user_input[CONF_API_KEY]
            else:
                api_key = user_input.get(CONF_API_KEY) or entry.data[CONF_API_KEY]
                region = user_input.get(SECTION_ADVANCED, {}).get(CONF_REGION, region)
            errors = await self._async_validate_key(api_key, region)
            if not errors:
                # The update listener reloads a loaded entry when its data changes.
                updates = {CONF_API_KEY: api_key, CONF_REGION: region}
                needs_reload = not entry.update_listeners or (
                    reauth and updates.items() <= entry.data.items()
                )
                result = self.async_update_and_abort(entry, data_updates=updates)
                if needs_reload:
                    self.hass.config_entries.async_schedule_reload(entry.entry_id)
                return result

        return self.async_show_form(
            step_id=step_id,
            data_schema=vol.Schema({vol.Required(CONF_API_KEY): _API_KEY_SELECTOR})
            if reauth
            else _account_schema(region, reconfigure=True),
            errors=errors or None,
            last_step=True,
        )


class ConversationSubentryFlowHandler(ConfigSubentryFlow):
    """Handle conversation and AI Task subentries."""

    options: dict[str, Any]

    @property
    def _is_new(self) -> bool:
        """Return whether a new subentry is being created."""
        return self.source == SOURCE_USER

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Create a conversation or AI Task entity."""
        self.options = (
            DEFAULT_NEW_AI_TASK_OPTIONS.copy()
            if self._subentry_type == SUBENTRY_TYPE_AI_TASK
            else DEFAULT_NEW_CONVERSATION_OPTIONS.copy()
        )
        return await self.async_step_init(user_input)

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Reconfigure a conversation or AI Task entity."""
        self.options = dict(self._get_reconfigure_subentry().data)
        return await self.async_step_init(user_input)

    def _subentry_data(
        self, user_input: dict[str, Any], coordinator: MistralCoordinator
    ) -> tuple[str, dict[str, Any]]:
        """Preserve hidden regional settings and honor cleared Assist APIs."""
        data = user_input.copy()
        name = data.pop(CONF_NAME)
        if self._subentry_type == SUBENTRY_TYPE_CONVERSATION:
            if not data.get(CONF_LLM_HASS_API):
                data.pop(CONF_LLM_HASS_API, None)
            if not coordinator.supports_web_search and CONF_WEB_SEARCH in self.options:
                data[CONF_WEB_SEARCH] = self.options[CONF_WEB_SEARCH]
        elif (
            not coordinator.supports_image_generation
            and CONF_IMAGE_MODEL in self.options
        ):
            data[CONF_IMAGE_MODEL] = self.options[CONF_IMAGE_MODEL]
        return name, data

    def _preserved_hidden(self, coordinator: MistralCoordinator) -> dict[str, Any]:
        """Keep settings hidden by regional restrictions across edits."""
        if (
            self._subentry_type == SUBENTRY_TYPE_CONVERSATION
            and not coordinator.supports_web_search
            and CONF_WEB_SEARCH in self.options
        ):
            return {CONF_WEB_SEARCH: self.options[CONF_WEB_SEARCH]}
        if (
            self._subentry_type == SUBENTRY_TYPE_AI_TASK
            and not coordinator.supports_image_generation
            and CONF_IMAGE_MODEL in self.options
        ):
            return {CONF_IMAGE_MODEL: self.options[CONF_IMAGE_MODEL]}
        return {}

    def _build_schema(
        self,
        coordinator: MistralCoordinator,
        suggested: dict[str, Any],
        *,
        expand_advanced: bool,
    ) -> tuple[vol.Schema, dict[str, Any]]:
        """Build the Conversation or AI Task form with collapsed Advanced options."""
        configured_model = suggested.get(CONF_MODEL, DEFAULT_MODEL)
        model_options = _model_options("chat", configured_model)
        default_name = (
            DEFAULT_AI_TASK_NAME
            if self._subentry_type == SUBENTRY_TYPE_AI_TASK
            else DEFAULT_CONVERSATION_NAME
        )
        subentry_name = (
            suggested.get(CONF_NAME, default_name)
            if self._is_new
            else suggested.get(CONF_NAME, self._get_reconfigure_subentry().title)
        )
        selected_model, selected_model_known = coordinator.get_model_info(
            configured_model
        )
        reasoning_selector, reasoning_default = _reasoning_selector(
            selected_model,
            selected_model_known,
            suggested,
            reconfigure=not self._is_new,
        )
        # A stale suggestion must not override the fixed value in the form.
        updated_suggested = {**suggested, CONF_REASONING_EFFORT: reasoning_default}
        max_token_limit = MAX_CONFIGURED_TOKENS
        if selected_model_known and selected_model.max_context_length:
            max_token_limit = min(
                MAX_CONFIGURED_TOKENS, selected_model.max_context_length
            )

        schema_fields: VolDictType = {
            vol.Required(CONF_NAME, default=subentry_name): cv.string,
            vol.Required(
                CONF_MODEL,
                default=configured_model,
            ): SelectSelector(
                SelectSelectorConfig(
                    options=model_options,
                    custom_value=True,
                    mode=SelectSelectorMode.DROPDOWN,
                    sort=False,
                )
            ),
        }
        if self._subentry_type == SUBENTRY_TYPE_CONVERSATION:
            hass_apis = [
                SelectOptionDict(label=api.name, value=api.id)
                for api in llm.async_get_apis(self.hass)
            ]
            known_api_ids = {api["value"] for api in hass_apis}
            selected_apis = updated_suggested.get(CONF_LLM_HASS_API, [])
            if isinstance(selected_apis, str):
                selected_apis = [selected_apis]
            selected_apis = [
                api_id for api_id in selected_apis if api_id in known_api_ids
            ]
            schema_fields.update(
                {
                    vol.Optional(CONF_PROMPT): TemplateSelector(),
                    vol.Optional(
                        CONF_LLM_HASS_API,
                        default=selected_apis,
                    ): SelectSelector(
                        SelectSelectorConfig(options=hass_apis, multiple=True)
                    ),
                }
            )
            if coordinator.supports_web_search:
                schema_fields[
                    vol.Required(
                        CONF_WEB_SEARCH,
                        default=updated_suggested.get(CONF_WEB_SEARCH, WEB_SEARCH_OFF),
                    )
                ] = SelectSelector(
                    SelectSelectorConfig(
                        options=list(WEB_SEARCH_MODES),
                        mode=SelectSelectorMode.DROPDOWN,
                        translation_key=CONF_WEB_SEARCH,
                        sort=False,
                    )
                )
        elif coordinator.supports_image_generation:
            image_selector, image_default = _image_model_selector(updated_suggested)
            schema_fields[vol.Required(CONF_IMAGE_MODEL, default=image_default)] = (
                image_selector
            )

        advanced_schema = vol.Schema(
            {
                vol.Required(
                    CONF_MAX_TOKENS,
                    default=updated_suggested.get(CONF_MAX_TOKENS, DEFAULT_MAX_TOKENS),
                ): vol.All(
                    NumberSelector(
                        NumberSelectorConfig(
                            min=1,
                            max=max_token_limit,
                            mode=NumberSelectorMode.BOX,
                        )
                    ),
                    vol.Coerce(int),
                ),
                vol.Required(
                    CONF_TEMPERATURE,
                    default=updated_suggested.get(
                        CONF_TEMPERATURE, DEFAULT_TEMPERATURE
                    ),
                ): NumberSelector(
                    NumberSelectorConfig(
                        min=0,
                        max=1,
                        step=0.05,
                        mode=NumberSelectorMode.SLIDER,
                    )
                ),
                vol.Required(
                    CONF_REASONING_EFFORT,
                    default=reasoning_default,
                ): reasoning_selector,
                vol.Required(
                    CONF_SAFE_PROMPT,
                    default=updated_suggested.get(CONF_SAFE_PROMPT, False),
                ): bool,
            }
        )
        schema_fields[vol.Optional(SECTION_ADVANCED)] = section(
            advanced_schema, {"collapsed": not expand_advanced}
        )
        return vol.Schema(schema_fields), updated_suggested

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Configure a conversation or AI Task entity."""
        entry = self._get_entry()
        if entry.state is not ConfigEntryState.LOADED:
            return self.async_abort(reason="entry_not_loaded")

        coordinator = cast(MistralConfigEntry, entry).runtime_data
        errors: dict[str, str] = {}
        description_placeholders: dict[str, str] = {}
        suggested = self.options
        expand_advanced = False

        if user_input is not None:
            flat_input = _merge_section_input(
                user_input, self.options, _CHAT_ADVANCED_FIELDS
            )
            model, known = coordinator.get_model_info(flat_input[CONF_MODEL])
            # A fixed model ignores an inapplicable dropdown choice. Apply its
            # only behavior on this submission; show the fixed label on reopen.
            if (
                fixed_setting := fixed_reasoning_setting(model, known)
            ) and flat_input.get(CONF_REASONING_EFFORT) not in reasoning_options(
                model, known
            ):
                flat_input = {**flat_input, CONF_REASONING_EFFORT: fixed_setting[1]}
            suggested = self._preserved_hidden(coordinator) | flat_input
            has_web_search = (
                self._subentry_type == SUBENTRY_TYPE_CONVERSATION
                and coordinator.supports_web_search
            )
            field_errors = validate_model_options(
                model,
                known,
                flat_input,
                supports_web_search=has_web_search,
            )
            field_errors.update(
                _validate_image_model(coordinator, self._subentry_type, flat_input)
            )
            errors, expand_advanced = _fold_chat_errors(
                field_errors, has_web_search_field=has_web_search
            )
            if model.max_context_length is not None:
                description_placeholders["max_context_length"] = str(
                    model.max_context_length
                )

            if not errors:
                name, data = self._subentry_data(flat_input, coordinator)
                if self._is_new:
                    return self.async_create_entry(title=name, data=data)
                return self.async_update_and_abort(
                    entry,
                    self._get_reconfigure_subentry(),
                    title=name,
                    data=data,
                )

            self.options = suggested

        schema, suggested = self._build_schema(
            coordinator, suggested, expand_advanced=expand_advanced
        )
        return self.async_show_form(
            step_id="init",
            data_schema=self.add_suggested_values_to_schema(
                schema, _nested_suggested(suggested, _CHAT_ADVANCED_FIELDS)
            ),
            errors=errors or None,
            description_placeholders=description_placeholders or None,
            last_step=True,
        )


class STTSubentryFlowHandler(ConfigSubentryFlow):
    """Handle Mistral speech-to-text subentries."""

    options: dict[str, Any]
    _persisted_options: dict[str, Any]

    @property
    def _is_new(self) -> bool:
        """Return whether a new subentry is being created."""
        return self.source == SOURCE_USER

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Create a speech-to-text entity."""
        self.options = DEFAULT_NEW_STT_OPTIONS.copy()
        self._persisted_options = {}
        return await self.async_step_init(user_input)

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Reconfigure a speech-to-text entity."""
        self._persisted_options = dict(self._get_reconfigure_subentry().data)
        self.options = self._persisted_options.copy()
        return await self.async_step_init(user_input)

    def _validate_stt_submission(
        self,
        coordinator: MistralCoordinator,
        user_input: dict[str, Any],
        data: dict[str, Any],
        default_language: str,
    ) -> tuple[dict[str, str], dict[str, str], bool]:
        """Validate submitted STT model, transport, language, override and vocab."""
        errors: dict[str, str] = {}
        description_placeholders: dict[str, str] = {}
        expand_advanced = False

        def add_advanced_error(error_key: str) -> None:
            nonlocal expand_advanced
            expand_advanced = True
            if SECTION_ADVANCED in errors:
                errors.setdefault("base", error_key)
            else:
                errors[SECTION_ADVANCED] = error_key

        data.setdefault(
            CONF_MODEL, REALTIME_STT_MODEL if self._is_new else DEFAULT_STT_MODEL
        )
        data.setdefault(CONF_TRANSCRIPTION_MODE, "auto")
        data.setdefault(
            CONF_TRANSCRIPTION_LANGUAGE,
            self._persisted_options.get(CONF_TRANSCRIPTION_LANGUAGE, default_language),
        )
        data[CONF_ASSIST_VOCABULARY] = bool(data.get(CONF_ASSIST_VOCABULARY, False))

        model, known = coordinator.get_model_info(data[CONF_MODEL])
        transport: str | None = None
        try:
            transport = resolve_transcription_transport(
                model, known, data[CONF_TRANSCRIPTION_MODE]
            )
        except ValueError:
            errors[CONF_MODEL] = "model_no_transcription"
            if data[CONF_TRANSCRIPTION_MODE] != "auto":
                expand_advanced = True

        if transport is not None:
            scope = LanguageScope(
                data[CONF_MODEL],
                coordinator.region,
                "stt_realtime" if transport == "realtime" else "stt_batch",
            )
            base_resolved = resolve_model_languages(
                model, known, scope, additional_languages_override=()
            )
            try:
                _apply_additional_languages(
                    user_input,
                    data,
                    self._persisted_options,
                    scope,
                    allows_override=base_resolved.allows_override,
                )
            except AdditionalLanguagesValidationError as err:
                add_advanced_error(err.error_key)
                description_placeholders.update(err.placeholders)

            resolved = resolve_model_languages(model, known, scope, subentry_data=data)
            allow_legacy = (
                not self._is_new
                and self._persisted_options.get(CONF_TRANSCRIPTION_LANGUAGE, "legacy")
                == "legacy"
            )
            if lang_error := _validate_stt_language_choice(
                data, transport, resolved, allow_legacy=allow_legacy
            ):
                add_advanced_error(lang_error)

        try:
            normalized_vocabulary = validate_custom_vocabulary(
                data.get(CONF_CUSTOM_VOCABULARY, "")
            )
        except VocabularyValidationError as err:
            add_advanced_error(err.error_key)
            description_placeholders.update(err.placeholders)
        else:
            data[CONF_CUSTOM_VOCABULARY] = normalized_vocabulary

        return errors, description_placeholders, expand_advanced

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Configure a speech-to-text entity."""
        entry = self._get_entry()
        if entry.state is not ConfigEntryState.LOADED:
            return self.async_abort(reason="entry_not_loaded")

        coordinator = cast(MistralConfigEntry, entry).runtime_data
        suggested = self.options
        errors: dict[str, str] = {}
        description_placeholders: dict[str, str] = {}
        expand_advanced = False
        default_language = "pipeline" if self._is_new else "legacy"

        if user_input is not None:
            flat_input = _merge_section_input(
                user_input,
                self._persisted_options if not self._is_new else self.options,
                _STT_ADVANCED_FIELDS,
                optional_advanced_defaults={
                    CONF_ADDITIONAL_LANGUAGES: "",
                    CONF_CUSTOM_VOCABULARY: "",
                },
            )
            data = flat_input.copy()
            name = data.pop(CONF_NAME)
            errors, description_placeholders, expand_advanced = (
                self._validate_stt_submission(
                    coordinator, user_input, data, default_language
                )
            )
            if errors:
                suggested = self.options | flat_input
                self.options = suggested
            else:
                if self._is_new:
                    return self.async_create_entry(title=name, data=data)
                return self.async_update_and_abort(
                    entry,
                    self._get_reconfigure_subentry(),
                    title=name,
                    data=data,
                )

        configured_model = suggested.get(CONF_MODEL, DEFAULT_STT_MODEL)
        subentry_name = (
            suggested.get(CONF_NAME, DEFAULT_STT_NAME)
            if self._is_new
            else suggested.get(CONF_NAME, self._get_reconfigure_subentry().title)
        )
        model_info, model_known = coordinator.get_model_info(configured_model)
        try:
            form_transport = resolve_transcription_transport(
                model_info,
                model_known,
                suggested.get(CONF_TRANSCRIPTION_MODE, "auto"),
            )
        except ValueError:
            form_transport = "batch"
        form_operation: LanguageOperation = (
            "stt_realtime" if form_transport == "realtime" else "stt_batch"
        )
        form_scope = LanguageScope(configured_model, coordinator.region, form_operation)
        form_base_resolved = resolve_model_languages(
            model_info,
            model_known,
            form_scope,
            additional_languages_override=(),
        )
        form_resolved = resolve_model_languages(
            model_info,
            model_known,
            form_scope,
            subentry_data=self._persisted_options if not self._is_new else suggested,
        )
        show_apply_override = not self._is_new and _has_inactive_additional_languages(
            self._persisted_options,
            form_scope,
            allows_override=form_base_resolved.allows_override,
        )
        language_options: list[str] = ["pipeline", "auto"]
        if (
            not self._is_new
            and self._persisted_options.get(CONF_TRANSCRIPTION_LANGUAGE, "legacy")
            == "legacy"
        ):
            language_options.append("legacy")
        for code in form_resolved.selectable_codes:
            if code not in language_options:
                language_options.append(code)
        current_language = suggested.get(CONF_TRANSCRIPTION_LANGUAGE, default_language)
        if (
            isinstance(current_language, str)
            and current_language
            and current_language not in language_options
        ):
            language_options.append(current_language)

        model_options = _model_options("stt", configured_model)
        advanced_fields: VolDictType = {
            vol.Required(
                CONF_TRANSCRIPTION_MODE,
                default=suggested.get(CONF_TRANSCRIPTION_MODE, "auto"),
            ): SelectSelector(
                SelectSelectorConfig(
                    options=["auto", "batch", "realtime"],
                    translation_key=CONF_TRANSCRIPTION_MODE,
                    mode=SelectSelectorMode.DROPDOWN,
                )
            ),
            vol.Required(
                CONF_TRANSCRIPTION_LANGUAGE,
                default=current_language,
            ): SelectSelector(
                SelectSelectorConfig(
                    options=language_options,
                    custom_value=True,
                    translation_key=CONF_TRANSCRIPTION_LANGUAGE,
                    mode=SelectSelectorMode.DROPDOWN,
                )
            ),
            vol.Optional(CONF_ADDITIONAL_LANGUAGES): TextSelector(),
        }
        if show_apply_override:
            advanced_fields[
                vol.Optional(CONF_APPLY_ADDITIONAL_LANGUAGES, default=False)
            ] = bool
        advanced_fields[vol.Optional(CONF_CUSTOM_VOCABULARY)] = TextSelector(
            TextSelectorConfig(multiline=True)
        )
        advanced_fields[
            vol.Required(
                CONF_ASSIST_VOCABULARY,
                default=bool(suggested.get(CONF_ASSIST_VOCABULARY, False)),
            )
        ] = bool
        advanced_schema = vol.Schema(advanced_fields)
        schema = vol.Schema(
            {
                vol.Required(CONF_NAME, default=subentry_name): cv.string,
                vol.Required(
                    CONF_MODEL,
                    default=configured_model,
                ): SelectSelector(
                    SelectSelectorConfig(
                        options=model_options,
                        custom_value=True,
                        mode=SelectSelectorMode.DROPDOWN,
                        sort=False,
                    )
                ),
                vol.Optional(SECTION_ADVANCED): section(
                    advanced_schema, {"collapsed": not expand_advanced}
                ),
            }
        )
        return self.async_show_form(
            step_id="init",
            data_schema=self.add_suggested_values_to_schema(
                schema, _nested_suggested(suggested, _STT_ADVANCED_FIELDS)
            ),
            errors=errors or None,
            description_placeholders=description_placeholders or None,
            last_step=True,
        )


class TTSSubentryFlowHandler(ConfigSubentryFlow):
    """Handle Mistral text-to-speech subentries."""

    options: dict[str, Any]
    _persisted_options: dict[str, Any]
    voices: list[MistralVoice] | None

    @property
    def _is_new(self) -> bool:
        """Return whether a new subentry is being created."""
        return self.source == SOURCE_USER

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Create a text-to-speech entity."""
        self.options = DEFAULT_TTS_OPTIONS.copy()
        self._persisted_options = {}
        self.voices = None
        return await self.async_step_init(user_input)

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Reconfigure a text-to-speech entity."""
        self._persisted_options = dict(self._get_reconfigure_subentry().data)
        self.options = self._persisted_options.copy()
        self.voices = None
        return await self.async_step_init(user_input)

    async def _async_get_voices(self, entry: MistralConfigEntry) -> list[MistralVoice]:
        """Fetch and cache voices for this flow without blocking custom IDs."""
        if self.voices is not None:
            return self.voices

        try:
            self.voices = await async_get_voices(entry.runtime_data.client)
        except (
            MistralError,
            NoResponseError,
            httpx2.HTTPError,
            TimeoutError,
        ) as err:
            _LOGGER.warning(
                "Unable to load the Mistral TTS voice list: %s",
                api_error_message(err),
            )
            self.voices = []
        except Exception:
            _LOGGER.exception("Unexpected exception loading Mistral TTS voices")
            self.voices = []
        return self.voices

    def _validate_tts_input(
        self,
        entry: MistralConfigEntry,
        user_input: dict[str, Any],
        flat_input: dict[str, Any],
    ) -> tuple[dict[str, str], dict[str, str], bool]:
        """Validate TTS model, mode, language additions, normalization and loudness."""
        errors: dict[str, str] = {}
        description_placeholders: dict[str, str] = {}
        expand_advanced = False

        def add_advanced_error(error_key: str) -> None:
            nonlocal expand_advanced
            expand_advanced = True
            if SECTION_ADVANCED in errors:
                errors.setdefault("base", error_key)
            else:
                errors[SECTION_ADVANCED] = error_key

        coordinator = entry.runtime_data
        selected, known = coordinator.get_model_info(flat_input[CONF_MODEL])
        mode = flat_input[CONF_SYNTHESIS_MODE]
        if error := speech_model_error(selected, known, mode):
            if error == "tts_option_invalid":
                add_advanced_error(error)
            else:
                errors[CONF_MODEL] = error
                if error == "model_no_synthesis_mode":
                    expand_advanced = True
        else:
            scope = LanguageScope(
                flat_input[CONF_MODEL],
                coordinator.region,
                "tts_realtime" if mode == "realtime" else "tts_standard",
            )
            base_resolved = resolve_model_languages(
                selected, known, scope, additional_languages_override=()
            )
            try:
                _apply_additional_languages(
                    user_input,
                    flat_input,
                    self._persisted_options,
                    scope,
                    allows_override=base_resolved.allows_override,
                )
            except AdditionalLanguagesValidationError as err:
                add_advanced_error(err.error_key)
                description_placeholders.update(err.placeholders)

        if mode == "realtime" and flat_input.get(CONF_NORMALIZE_AUDIO, False):
            add_advanced_error("tts_realtime_normalization")
        try:
            flat_input[CONF_TARGET_LOUDNESS] = validate_target_loudness(
                flat_input[CONF_TARGET_LOUDNESS]
            )
        except KeyError, ValueError:
            add_advanced_error("target_loudness_invalid")
        return errors, description_placeholders, expand_advanced

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Configure a text-to-speech entity."""
        entry = self._get_entry()
        if entry.state is not ConfigEntryState.LOADED:
            return self.async_abort(reason="entry_not_loaded")

        config_entry = cast(MistralConfigEntry, entry)
        errors: dict[str, str] = {}
        description_placeholders: dict[str, str] = {}
        expand_advanced = False
        suggested = self.options
        if user_input is not None:
            flat_input = _merge_section_input(
                user_input,
                self._persisted_options if not self._is_new else self.options,
                _TTS_ADVANCED_FIELDS,
                optional_advanced_defaults={CONF_ADDITIONAL_LANGUAGES: ""},
            )
            flat_input.setdefault(CONF_SYNTHESIS_MODE, "standard")
            flat_input.setdefault(CONF_NORMALIZE_AUDIO, self._is_new)
            flat_input.setdefault(CONF_TARGET_LOUDNESS, DEFAULT_TARGET_LOUDNESS)
            errors, description_placeholders, expand_advanced = (
                self._validate_tts_input(config_entry, user_input, flat_input)
            )
            if not errors:
                data = flat_input.copy()
                name = data.pop(CONF_NAME)
                if self._is_new:
                    return self.async_create_entry(title=name, data=data)
                return self.async_update_and_abort(
                    entry,
                    self._get_reconfigure_subentry(),
                    title=name,
                    data=data,
                )
            suggested = self.options | flat_input
            self.options = suggested

        voices = await self._async_get_voices(config_entry)
        configured_model = suggested.get(CONF_MODEL, DEFAULT_TTS_MODEL)
        configured_voice = suggested.get(CONF_VOICE_ID)
        subentry_name = (
            suggested.get(CONF_NAME, DEFAULT_TTS_NAME)
            if self._is_new
            else suggested.get(CONF_NAME, self._get_reconfigure_subentry().title)
        )

        voice_options = [
            SelectOptionDict(
                value=voice.id,
                label=(
                    f"{voice.name} ({', '.join(voice.languages)})"
                    if voice.languages
                    else voice.name
                ),
            )
            for voice in voices
        ]
        known_voice_ids = {voice["value"] for voice in voice_options}
        if (
            isinstance(configured_voice, str)
            and configured_voice
            and configured_voice not in known_voice_ids
        ):
            voice_options.append(
                SelectOptionDict(value=configured_voice, label=configured_voice)
            )

        model_options = _model_options("tts", configured_model)
        tts_model_info, tts_model_known = config_entry.runtime_data.get_model_info(
            configured_model
        )
        tts_mode = suggested.get(CONF_SYNTHESIS_MODE, "standard")
        tts_scope = LanguageScope(
            configured_model,
            config_entry.runtime_data.region,
            "tts_realtime" if tts_mode == "realtime" else "tts_standard",
        )
        tts_base_resolved = resolve_model_languages(
            tts_model_info,
            tts_model_known,
            tts_scope,
            additional_languages_override=(),
        )
        show_apply_override = not self._is_new and _has_inactive_additional_languages(
            self._persisted_options,
            tts_scope,
            allows_override=tts_base_resolved.allows_override,
        )
        advanced_fields: VolDictType = {
            vol.Required(
                CONF_SYNTHESIS_MODE,
                default=tts_mode,
            ): SelectSelector(
                SelectSelectorConfig(
                    options=["standard", "realtime"],
                    translation_key="synthesis_mode",
                    mode=SelectSelectorMode.DROPDOWN,
                )
            ),
            vol.Optional(CONF_ADDITIONAL_LANGUAGES): TextSelector(),
        }
        if show_apply_override:
            advanced_fields[
                vol.Optional(CONF_APPLY_ADDITIONAL_LANGUAGES, default=False)
            ] = bool
        advanced_fields[
            vol.Required(
                CONF_NORMALIZE_AUDIO,
                default=suggested.get(CONF_NORMALIZE_AUDIO, self._is_new),
            )
        ] = bool
        advanced_fields[
            vol.Required(
                CONF_TARGET_LOUDNESS,
                default=suggested.get(CONF_TARGET_LOUDNESS, DEFAULT_TARGET_LOUDNESS),
            )
        ] = NumberSelector(
            NumberSelectorConfig(
                min=MIN_TARGET_LOUDNESS,
                max=MAX_TARGET_LOUDNESS,
                step=1,
                mode=NumberSelectorMode.SLIDER,
            )
        )
        advanced_schema = vol.Schema(advanced_fields)
        schema = vol.Schema(
            {
                vol.Required(CONF_NAME, default=subentry_name): cv.string,
                vol.Required(
                    CONF_MODEL,
                    default=configured_model,
                ): SelectSelector(
                    SelectSelectorConfig(
                        options=model_options,
                        custom_value=True,
                        mode=SelectSelectorMode.DROPDOWN,
                        sort=False,
                    )
                ),
                vol.Required(CONF_VOICE_ID): SelectSelector(
                    SelectSelectorConfig(
                        options=voice_options,
                        custom_value=True,
                        mode=SelectSelectorMode.DROPDOWN,
                        sort=True,
                    )
                ),
                vol.Optional(SECTION_ADVANCED): section(
                    advanced_schema, {"collapsed": not expand_advanced}
                ),
            }
        )
        return self.async_show_form(
            step_id="init",
            data_schema=self.add_suggested_values_to_schema(
                schema, _nested_suggested(suggested, _TTS_ADVANCED_FIELDS)
            ),
            errors=errors or None,
            description_placeholders=description_placeholders or None,
            last_step=True,
        )

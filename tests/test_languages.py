"""Tests for adaptive language discovery, CLDR expansion, overrides and repairs."""

from __future__ import annotations

import asyncio
import base64
import json
import re
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from unittest.mock import AsyncMock, MagicMock, patch

import httpx2
import pytest
from homeassistant import config_entries
from homeassistant.components import stt, tts
from homeassistant.config_entries import ConfigSubentry
from homeassistant.const import CONF_API_KEY, CONF_MODEL, CONF_NAME, CONF_REGION
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from homeassistant.helpers import issue_registry as ir
from homeassistant.helpers.update_coordinator import UpdateFailed
from homeassistant.setup import async_setup_component
from homeassistant.util import language as language_util
from mistralai.client.errors import ResponseValidationError
from mistralai.client.models import (
    FTModelCard,
    ModelCapabilities,
    ModelList,
    SpeechStreamAudioDelta,
    SpeechStreamEvents,
    TranscriptionResponse,
    UnknownModelListData,
    UsageInfo,
)
from mistralai.client.types import UNSET
from mistralai.client.utils.serializers import ALLOW_UNKNOWN_UNION_VARIANTS

from custom_components.mistral_conversation import async_migrate_entry
from custom_components.mistral_conversation.api import (
    MistralClientResources,
    async_get_models,
    async_transcribe_realtime,
)
from custom_components.mistral_conversation.cldr_locales import (
    CLDR_LOCALES_BY_LANGUAGE,
    CLDR_SOURCE_SHA256,
    CLDR_VERSION,
)
from custom_components.mistral_conversation.cldr_locales import (
    __doc__ as cldr_doc,
)
from custom_components.mistral_conversation.config_flow import SECTION_ADVANCED
from custom_components.mistral_conversation.const import (
    CONF_ADDITIONAL_LANGUAGES,
    CONF_ADDITIONAL_LANGUAGES_SCOPE,
    CONF_APPLY_ADDITIONAL_LANGUAGES,
    CONF_ASSIST_VOCABULARY,
    CONF_CUSTOM_VOCABULARY,
    CONF_NORMALIZE_AUDIO,
    CONF_SYNTHESIS_MODE,
    CONF_TARGET_LOUDNESS,
    CONF_TRANSCRIPTION_LANGUAGE,
    CONF_TRANSCRIPTION_MODE,
    CONF_VOICE_ID,
    DEFAULT_TTS_MODEL,
    DOMAIN,
    REALTIME_STT_MODEL,
    SUBENTRY_TYPE_CONVERSATION,
    SUBENTRY_TYPE_STT,
    SUBENTRY_TYPE_TTS,
    MistralModel,
    MistralVoice,
)
from custom_components.mistral_conversation.diagnostics import (
    async_get_config_entry_diagnostics,
)
from custom_components.mistral_conversation.errors import MalformedModelListError
from custom_components.mistral_conversation.languages import (
    AdditionalLanguagesValidationError,
    LanguageScope,
    ResolvedLanguages,
    additional_languages_scope,
    expand_language_tags,
    normalize_provider_language_list,
    parse_provider_language_list,
    resolve_model_languages,
    validate_additional_languages,
)
from custom_components.mistral_conversation.repairs import async_create_fix_flow
from custom_components.mistral_conversation.stt import MistralSTTEntity
from custom_components.mistral_conversation.tts import MistralTTSEntity
from scripts.generate_cldr_locales import build_cldr_locale_index, render_cldr_module
from tests.ha import MockConfigEntry

from .test_realtime import Socket, _done, connection

TRANSLATIONS_DIR = (
    Path(__file__).resolve().parents[1]
    / "custom_components"
    / "mistral_conversation"
    / "translations"
)


def _metadata(language: str) -> stt.SpeechMetadata:
    return stt.SpeechMetadata(
        language=language,
        format=stt.AudioFormats.WAV,
        codec=stt.AudioCodecs.PCM,
        bit_rate=stt.AudioBitRates.BITRATE_16,
        sample_rate=stt.AudioSampleRates.SAMPLERATE_16000,
        channel=stt.AudioChannels.CHANNEL_MONO,
    )


async def _audio(*chunks: bytes):
    for chunk in chunks:
        yield chunk


def _collect_keys_and_placeholders(
    node: object, prefix: str = ""
) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    if isinstance(node, dict):
        for key, value in node.items():
            full = f"{prefix}.{key}" if prefix else str(key)
            out.update(_collect_keys_and_placeholders(value, full))
    elif isinstance(node, str):
        out[prefix] = set(re.findall(r"\{([a-zA-Z0-9_]+)\}", node))
    return out


def test_cldr_index_metadata_license_and_deterministic_generation() -> None:
    """The CLDR index embeds Unicode License V3 and generates deterministically."""
    assert CLDR_VERSION == "49.0.0"
    assert len(CLDR_SOURCE_SHA256) == 3
    assert cldr_doc is not None
    assert "UNICODE LICENSE V3" in cldr_doc
    assert "SPDX-License-Identifier: Unicode-3.0" in cldr_doc
    assert "pl-PL" in CLDR_LOCALES_BY_LANGUAGE["pl"]
    assert "en-GB" in CLDR_LOCALES_BY_LANGUAGE["en"]
    assert "en-US" in CLDR_LOCALES_BY_LANGUAGE["en"]
    assert not any(tag.startswith("yue") for tag in CLDR_LOCALES_BY_LANGUAGE["zh"])
    assert not any(tag.startswith("zh") for tag in CLDR_LOCALES_BY_LANGUAGE["yue"])

    sample_avail = ["en", "en-GB", "zh-Hans-CN", "yue-Hant-HK", "und", "ca-ES-valencia"]
    sample_default = ["en-US", "pl-PL", "zh-Hant-TW"]
    index_a = build_cldr_locale_index(sample_avail, sample_default)
    index_b = build_cldr_locale_index(reversed(sample_avail), reversed(sample_default))
    assert index_a == index_b
    assert "und" not in index_a
    rendered_a = render_cldr_module(index_a, "UNICODE LICENSE V3\nSPDX: Unicode-3.0")
    rendered_b = render_cldr_module(index_b, "UNICODE LICENSE V3\nSPDX: Unicode-3.0")
    assert rendered_a == rendered_b


def test_cldr_expansion_restrictions_and_macrolanguages() -> None:
    """Expansion respects script/region bounds, zh/yue split and no/tl aliases."""
    tags, mapping = expand_language_tags(["en", "pl", "fr", "pt", "zh", "no", "tl"])
    assert {
        "en",
        "en-GB",
        "en-US",
        "pl",
        "pl-PL",
        "fr-CA",
        "pt-BR",
        "zh-CN",
        "zh-TW",
    } <= set(tags)
    assert mapping["en-gb"] == "en"
    assert mapping["pl-pl"] == "pl"
    assert mapping["fr-ca"] == "fr"
    assert mapping["pt-br"] == "pt"
    assert mapping["zh-cn"] == "zh"
    assert mapping["nb-no"] == "no"
    assert mapping["no-no"] == "no"
    assert "nn" not in mapping
    assert "nn-no" not in mapping
    assert mapping["fil-ph"] == "tl"
    assert mapping["tl"] == "tl"
    assert "yue" not in mapping
    assert "yue-hk" not in mapping

    # Cantonese stays strictly separate from Mandarin.
    yue_tags, yue_map = expand_language_tags(["yue"])
    assert {"yue", "yue-HK", "yue-Hant-HK"} <= set(yue_tags)
    assert yue_map["yue-hk"] == "yue"
    assert not any(tag.startswith("zh") for tag in yue_tags)

    # Explicit region restriction does not broaden to bare base or other regions.
    gb_tags, gb_map = expand_language_tags(["en-GB"])
    assert gb_tags == ("en-GB",)
    assert gb_map["en-gb"] == "en-GB"
    assert "en" not in gb_map
    assert "en-us" not in gb_map

    # Explicit script restriction stays within that script only.
    hans_tags, hans_map = expand_language_tags(["zh-Hans"])
    assert "zh-Hans" in hans_tags
    assert "zh-Hans-CN" in hans_tags
    assert "zh-Hant" not in hans_tags
    assert "zh-Hant-TW" not in hans_tags
    assert "zh-TW" not in hans_tags
    assert "zh-CN" not in hans_tags
    assert hans_map["zh-hans-cn"] == "zh-Hans"

    # Script+region stays exact.
    exact_tags, exact_map = expand_language_tags(["zh-Hans-CN"])
    assert exact_tags == ("zh-Hans-CN",)
    assert exact_map["zh-hans-cn"] == "zh-Hans-CN"
    assert "zh-hans-tw" not in exact_map

    # Explicit tag outranks derived alias when both are declared.
    _, dual_map = expand_language_tags(["en", "en-GB", "no", "nb"])
    assert dual_map["en-gb"] == "en-GB"
    assert dual_map["en-us"] == "en"
    assert dual_map["nb-no"] == "nb"
    assert dual_map["no-no"] == "no"

    # Unknown future language code without CLDR variants remains usable verbatim.
    future_tags, future_map = expand_language_tags(["qaa"])
    assert future_tags == ("qaa",)
    assert future_map["qaa"] == "qaa"


def test_normalize_provider_language_list_three_states() -> None:
    """Distinguish unknown (None), unpinnable ([]) and valid/partially valid lists."""
    assert normalize_provider_language_list(None) is None
    assert normalize_provider_language_list("en") is None
    assert normalize_provider_language_list([]) == ()
    assert normalize_provider_language_list(["en", "PL", "en"]) == ("en", "pl")
    assert normalize_provider_language_list(["en", "", 123, "bad tag!", "pl"]) == (
        "en",
        "pl",
    )
    assert normalize_provider_language_list([123, "not valid!", "und"]) is None


def test_validate_additional_languages_bounds() -> None:
    """Additional languages accept normalized base codes and reject invalid forms."""
    assert validate_additional_languages("") == ""
    assert validate_additional_languages("  ") == ""
    assert validate_additional_languages("PL, uk\npl ; yue") == "pl, uk, yue"
    for bad in ("en-GB", "123", "english", "und", "root", 42):
        with pytest.raises(AdditionalLanguagesValidationError) as exc:
            validate_additional_languages(bad)
        assert exc.value.error_key == "invalid_additional_languages"

    too_many = ", ".join(f"{chr(97 + i // 26)}{chr(97 + i % 26)}" for i in range(65))
    with pytest.raises(AdditionalLanguagesValidationError) as exc:
        validate_additional_languages(too_many)
    assert exc.value.error_key == "too_many_additional_languages"
    assert exc.value.placeholders == {"max_languages": "64"}


async def test_sdk_model_discovery_parses_languages_and_retains_on_malformed_card(
    mock_mistral_client: MagicMock,
) -> None:
    """SDK parsing preserves omitted/null/empty/valid and retains malformed cards."""
    payload = {
        "object": "list",
        "data": [
            {
                "id": "voxtral-mini-transcribe-realtime-3-1",
                "type": "base",
                "capabilities": {
                    "completion_chat": False,
                    "audio_transcription": False,
                    "audio_transcription_realtime": True,
                },
                "audio_transcription_capabilities": {
                    "modes": ["realtime"],
                    "languages": ["en", "pl", "fr"],
                },
            },
            {
                "id": "voxtral-auto-only",
                "type": "base",
                "capabilities": {
                    "completion_chat": False,
                    "audio_transcription": True,
                },
                "audio_transcription_capabilities": {
                    "modes": ["offline"],
                    "languages": [],
                },
            },
            {
                "id": "voxtral-null-langs",
                "type": "base",
                "capabilities": {
                    "completion_chat": False,
                    "audio_transcription": True,
                },
                "audio_transcription_capabilities": {
                    "modes": ["offline"],
                    "languages": None,
                },
            },
            {
                "id": "voxtral-omitted-langs",
                "type": "base",
                "capabilities": {
                    "completion_chat": False,
                    "audio_transcription": True,
                },
                "audio_transcription_capabilities": {
                    "modes": ["offline"],
                },
            },
        ],
    }
    mock_mistral_client.models.list_async.return_value = ModelList.model_validate(
        payload
    )
    first = await async_get_models(mock_mistral_client)
    by_id = {m.id: m for m in first}
    assert by_id[
        "voxtral-mini-transcribe-realtime-3-1"
    ].audio_transcription_languages == ("en", "pl", "fr")
    assert by_id["voxtral-auto-only"].audio_transcription_languages == ()
    assert by_id["voxtral-null-langs"].audio_transcription_languages is None
    assert by_id["voxtral-omitted-langs"].audio_transcription_languages is None

    # A malformed card (UnknownModelListData) preserves previous restrictions.
    malformed_payload = {
        "object": "list",
        "data": [
            {
                "id": "voxtral-mini-transcribe-realtime-3-1",
                "type": "unexpected_variant",
                "capabilities": "corrupt",
            },
            {
                "id": "voxtral-auto-only",
                "type": "base",
                "capabilities": {
                    "completion_chat": False,
                    "audio_transcription": True,
                },
                "audio_transcription_capabilities": {
                    "modes": ["offline"],
                    "languages": [],
                },
            },
        ],
    }
    malformed_model_list = ModelList.model_validate(
        malformed_payload, context={ALLOW_UNKNOWN_UNION_VARIANTS: True}
    )
    assert malformed_model_list.data is not None
    assert isinstance(malformed_model_list.data[0], UnknownModelListData)
    mock_mistral_client.models.list_async.return_value = malformed_model_list
    second = await async_get_models(mock_mistral_client, previous_models=first)
    by_id_second = {m.id: m for m in second}
    assert by_id_second[
        "voxtral-mini-transcribe-realtime-3-1"
    ].audio_transcription_languages == ("en", "pl", "fr")


async def test_assist_language_matching_refresh_and_restrictions_end_to_end(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
    mock_realtime_connect: None,
) -> None:
    """Assist pipeline matching and exact STT validation adapt live on refresh."""
    subentry = ConfigSubentry(
        data=MappingProxyType(
            {
                CONF_MODEL: REALTIME_STT_MODEL,
                CONF_TRANSCRIPTION_MODE: "realtime",
                CONF_TRANSCRIPTION_LANGUAGE: "pipeline",
            }
        ),
        subentry_type=SUBENTRY_TYPE_STT,
        title="Adaptive mic",
        unique_id=None,
    )
    entity = MistralSTTEntity(mock_config_entry, subentry)

    # Before discovery supplies languages, Realtime 3.1 stays conservative (no pl).
    assert not entity.check_metadata(_metadata("pl-PL"))
    assert entity.check_metadata(_metadata("en-GB"))

    # Discovery refresh adds Polish ("pl") and English ("en").
    mock_config_entry.runtime_data.async_set_updated_data(
        [
            MistralModel(
                id=REALTIME_STT_MODEL,
                audio_transcription_realtime=True,
                audio_transcription_languages=("en", "pl"),
            )
        ]
    )
    assert language_util.matches("pl-PL", entity.supported_languages)[0] == "pl-PL"
    assert language_util.matches("en-GB", entity.supported_languages)[0] == "en-GB"
    assert entity.check_metadata(_metadata("pl-PL"))
    assert entity.check_metadata(_metadata("en-GB"))
    assert not entity.check_metadata(_metadata("fr-FR"))

    # Pipeline mode sends "pl" for pl-PL and "en" for en-GB.
    socket = Socket()
    mock_init_component.audio.realtime.connect = AsyncMock(
        return_value=connection(socket)
    )
    result = await entity.async_process_audio_stream(_metadata("pl-PL"), _audio(b"ab"))
    assert result.result is stt.SpeechResultState.SUCCESS
    updates = [msg for msg in socket.sent if msg["type"] == "session.update"]
    assert updates[0]["session"]["language"] == "pl"

    # Removing Polish on next refresh drops pl/pl-PL without rewriting config.
    mock_config_entry.runtime_data.async_set_updated_data(
        [
            MistralModel(
                id=REALTIME_STT_MODEL,
                audio_transcription_realtime=True,
                audio_transcription_languages=("en",),
            )
        ]
    )
    assert not entity.check_metadata(_metadata("pl-PL"))
    assert not entity.check_metadata(_metadata("pl"))
    assert subentry.data[CONF_TRANSCRIPTION_LANGUAGE] == "pipeline"

    # Explicit empty languages ([]) allows auto mode and rejects pinning.
    mock_config_entry.runtime_data.async_set_updated_data(
        [
            MistralModel(
                id=REALTIME_STT_MODEL,
                audio_transcription_realtime=True,
                audio_transcription_languages=(),
            )
        ]
    )
    blocked = await entity.async_process_audio_stream(_metadata("en-GB"), _audio(b"ab"))
    assert blocked.result is stt.SpeechResultState.ERROR

    auto_subentry = ConfigSubentry(
        data=MappingProxyType(
            {
                CONF_MODEL: REALTIME_STT_MODEL,
                CONF_TRANSCRIPTION_MODE: "realtime",
                CONF_TRANSCRIPTION_LANGUAGE: "auto",
            }
        ),
        subentry_type=SUBENTRY_TYPE_STT,
        title="Auto mic",
        unique_id=None,
    )
    auto_entity = MistralSTTEntity(mock_config_entry, auto_subentry)
    socket2 = Socket()
    mock_init_component.audio.realtime.connect = AsyncMock(
        return_value=connection(socket2)
    )
    ok = await auto_entity.async_process_audio_stream(_metadata("en-GB"), _audio(b"ab"))
    assert ok.result is stt.SpeechResultState.SUCCESS
    updates2 = [msg for msg in socket2.sent if msg["type"] == "session.update"]
    assert all(msg["session"].get("language", UNSET) is UNSET for msg in updates2)


async def test_stt_revalidates_language_during_batch_buffering(
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
) -> None:
    """A metadata refresh revoking a language mid-recording aborts before upload."""
    mock_config_entry.runtime_data.async_set_updated_data(
        [
            MistralModel(
                id="ft:adaptive-batch",
                audio_transcription=True,
                audio_transcription_languages=("en", "pl"),
            )
        ]
    )
    subentry = ConfigSubentry(
        data=MappingProxyType(
            {
                CONF_MODEL: "ft:adaptive-batch",
                CONF_TRANSCRIPTION_MODE: "batch",
                CONF_TRANSCRIPTION_LANGUAGE: "pipeline",
            }
        ),
        subentry_type=SUBENTRY_TYPE_STT,
        title="Batch mic",
        unique_id=None,
    )
    entity = MistralSTTEntity(mock_config_entry, subentry)

    async def shifting_audio():
        yield b"\x01\x02"
        mock_config_entry.runtime_data.async_set_updated_data(
            [
                MistralModel(
                    id="ft:adaptive-batch",
                    audio_transcription=True,
                    audio_transcription_languages=("en",),
                )
            ]
        )
        yield b"\x03\x04"

    result = await entity.async_process_audio_stream(
        _metadata("pl-PL"), shifting_audio()
    )
    assert result.result is stt.SpeechResultState.ERROR
    mock_init_component.audio.transcriptions.complete_async.assert_not_awaited()


async def test_sdk_3_12_realtime_flush_done_does_not_complete_transcription(
    mock_realtime_connect: None,
) -> None:
    """SDK 3.12 transcription.flush_done is ignored until final transcription.done."""
    socket = Socket(
        final_events=[
            {"type": "transcription.flush_done"},
            _done("Complete sentence"),
        ]
    )
    client = MagicMock()
    client.audio.realtime.connect = AsyncMock(return_value=connection(socket))

    text = await async_transcribe_realtime(
        client,
        REALTIME_STT_MODEL,
        _audio(b"ab"),
    )
    assert text == "Complete sentence"


async def test_two_accounts_and_regions_keep_language_metadata_isolated(
    hass: HomeAssistant,
    mock_mistral_client: MagicMock,
) -> None:
    """Two accounts in different regions never share model language metadata."""
    global_entry = MockConfigEntry(
        title="Mistral Global",
        domain=DOMAIN,
        data={CONF_API_KEY: "test-key-global", CONF_REGION: "global"},
        version=1,
        minor_version=11,
        subentries_data=[
            {
                "subentry_type": SUBENTRY_TYPE_STT,
                "title": "Global STT",
                "unique_id": None,
                "data": {
                    CONF_MODEL: REALTIME_STT_MODEL,
                    CONF_TRANSCRIPTION_MODE: "realtime",
                    CONF_TRANSCRIPTION_LANGUAGE: "pipeline",
                    CONF_ADDITIONAL_LANGUAGES: "",
                    CONF_CUSTOM_VOCABULARY: "",
                    CONF_ASSIST_VOCABULARY: False,
                },
            }
        ],
    )
    eu_entry = MockConfigEntry(
        title="Mistral EU",
        domain=DOMAIN,
        data={CONF_API_KEY: "test-key-eu", CONF_REGION: "eu"},
        version=1,
        minor_version=11,
        subentries_data=[
            {
                "subentry_type": SUBENTRY_TYPE_STT,
                "title": "EU STT",
                "unique_id": None,
                "data": {
                    CONF_MODEL: REALTIME_STT_MODEL,
                    CONF_TRANSCRIPTION_MODE: "realtime",
                    CONF_TRANSCRIPTION_LANGUAGE: "pipeline",
                    CONF_ADDITIONAL_LANGUAGES: "",
                    CONF_CUSTOM_VOCABULARY: "",
                    CONF_ASSIST_VOCABULARY: False,
                },
            }
        ],
    )
    global_entry.add_to_hass(hass)
    eu_entry.add_to_hass(hass)

    global_client = MagicMock()
    global_client.__aexit__ = AsyncMock(return_value=None)
    eu_client = MagicMock()
    eu_client.__aexit__ = AsyncMock(return_value=None)

    async def create_client(_hass, _key, region):
        return MistralClientResources(
            global_client if region == "global" else eu_client
        )

    async def get_models(client, **_kwargs):
        if client is global_client:
            return [
                MistralModel(
                    id=REALTIME_STT_MODEL,
                    audio_transcription_realtime=True,
                    audio_transcription_languages=("en", "pl"),
                )
            ]
        return [
            MistralModel(
                id=REALTIME_STT_MODEL,
                audio_transcription_realtime=True,
                audio_transcription_languages=("en", "fr"),
            )
        ]

    with (
        patch(
            "custom_components.mistral_conversation.coordinator.async_create_client",
            side_effect=create_client,
        ),
        patch(
            "custom_components.mistral_conversation.coordinator.async_get_models",
            side_effect=get_models,
        ),
    ):
        assert await async_setup_component(hass, DOMAIN, {})
        await hass.async_block_till_done()

    global_stt = hass.data[stt.DOMAIN].get_entity("stt.global_stt")
    eu_stt = hass.data[stt.DOMAIN].get_entity("stt.eu_stt")
    assert global_stt is not None
    assert eu_stt is not None
    assert global_stt.check_metadata(_metadata("pl-PL"))
    assert not eu_stt.check_metadata(_metadata("pl-PL"))
    assert eu_stt.check_metadata(_metadata("fr-CA"))
    assert not global_stt.check_metadata(_metadata("fr-CA"))


async def test_tts_voxtral_3_1_languages_default_fallback_and_voice_preservation(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
) -> None:
    """TTS advertises Voxtral 3.1 languages, expands regions and preserves voice."""
    subentry = ConfigSubentry(
        data=MappingProxyType(
            {
                CONF_MODEL: "voxtral-mini-tts-3-1",
                CONF_VOICE_ID: "voice-z",
                CONF_SYNTHESIS_MODE: "standard",
                CONF_ADDITIONAL_LANGUAGES: "",
                CONF_NORMALIZE_AUDIO: False,
                CONF_TARGET_LOUDNESS: -16,
            }
        ),
        subentry_type=SUBENTRY_TYPE_TTS,
        title="Voxtral 3.1 TTS",
        unique_id=None,
    )
    voices = [
        MistralVoice(id="voice-a", name="Alpha"),
        MistralVoice(id="voice-z", name="Zeta"),
    ]
    entity = MistralTTSEntity(mock_config_entry, subentry, voices, MagicMock())

    assert entity.default_language == "en-US"
    assert "pl" in entity.supported_languages
    assert "pl-PL" in entity.supported_languages
    assert "en-GB" in entity.supported_languages
    assert "yue-HK" in entity.supported_languages
    assert "fil-PH" in entity.supported_languages
    assert language_util.matches("pl-PL", entity.supported_languages)[0] == "pl-PL"
    assert language_util.matches("en-GB", entity.supported_languages)[0] == "en-GB"
    # Configured voice comes first regardless of locale or alphabetical order.
    assert [v.voice_id for v in entity.async_get_supported_voices("pl-PL")] == [
        "voice-z",
        "voice-a",
    ]
    assert [v.voice_id for v in entity.async_get_supported_voices("en-GB")] == [
        "voice-z",
        "voice-a",
    ]

    # When en-US is absent from a narrow list, default_language stays valid.
    narrow = resolve_model_languages(
        MistralModel(
            id="ft:pl-only",
            audio_transcription=True,
            audio_transcription_languages=("pl",),
        ),
        True,
        LanguageScope("ft:pl-only", "global", "stt_batch"),
    )
    assert narrow.default_tts_language() == "pl"


async def test_config_flow_advanced_override_scoping_and_metadata_precedence(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
) -> None:
    """Advanced additions scope to (model, region, operation) and yield to discovery."""
    flow = await hass.config_entries.subentries.async_init(
        (mock_config_entry.entry_id, SUBENTRY_TYPE_STT),
        context={"source": config_entries.SOURCE_USER},
    )
    created = await hass.config_entries.subentries.async_configure(
        flow["flow_id"],
        {
            CONF_NAME: "Custom Polish Mic",
            CONF_MODEL: "ft:custom-rt",
            SECTION_ADVANCED: {
                CONF_TRANSCRIPTION_MODE: "realtime",
                CONF_TRANSCRIPTION_LANGUAGE: "pl",
                CONF_ADDITIONAL_LANGUAGES: "PL, uk, pl",
            },
        },
    )
    assert created["type"] is FlowResultType.CREATE_ENTRY
    assert created["data"][CONF_TRANSCRIPTION_LANGUAGE] == "pl"
    assert created["data"][CONF_ADDITIONAL_LANGUAGES] == "pl, uk"
    assert created["data"][
        CONF_ADDITIONAL_LANGUAGES_SCOPE
    ] == additional_languages_scope("ft:custom-rt", "global", "stt_realtime")

    await hass.async_block_till_done()
    subentry = next(
        s
        for s in mock_config_entry.subentries.values()
        if s.title == "Custom Polish Mic"
    )
    stt_entity = hass.data[stt.DOMAIN].get_entity("stt.custom_polish_mic")
    assert stt_entity is not None
    assert stt_entity.check_metadata(_metadata("pl-PL"))
    assert stt_entity.check_metadata(_metadata("uk-UA"))

    # Diagnostics redacts additional_languages and scope.
    diagnostics = await async_get_config_entry_diagnostics(hass, mock_config_entry)
    sub_diag = diagnostics["subentries"][subentry.subentry_id]["data"]
    assert "pl, uk" not in repr(sub_diag)
    assert "ft:custom-rt" not in repr(sub_diag[CONF_ADDITIONAL_LANGUAGES_SCOPE])

    # Renaming with Advanced collapsed preserves additions and scope untouched.
    rename_flow = await mock_config_entry.start_subentry_reconfigure_flow(
        hass, subentry.subentry_id
    )
    renamed = await hass.config_entries.subentries.async_configure(
        rename_flow["flow_id"],
        {CONF_NAME: "Renamed Custom Mic", CONF_MODEL: "ft:custom-rt"},
    )
    await hass.async_block_till_done()
    assert renamed["reason"] == "reconfigure_successful"
    assert subentry.data[CONF_ADDITIONAL_LANGUAGES] == "pl, uk"
    assert subentry.data[CONF_ADDITIONAL_LANGUAGES_SCOPE] == additional_languages_scope(
        "ft:custom-rt", "global", "stt_realtime"
    )

    # Switching model with Advanced collapsed does NOT rebind scope.
    switch_flow = await mock_config_entry.start_subentry_reconfigure_flow(
        hass, subentry.subentry_id
    )
    switch_res = await hass.config_entries.subentries.async_configure(
        switch_flow["flow_id"],
        {CONF_NAME: "Renamed Custom Mic", CONF_MODEL: "ft:other-rt"},
    )
    assert switch_res["type"] is FlowResultType.FORM
    assert switch_res["errors"] == {SECTION_ADVANCED: "invalid_transcription_language"}
    assert subentry.data[CONF_ADDITIONAL_LANGUAGES_SCOPE] == additional_languages_scope(
        "ft:custom-rt", "global", "stt_realtime"
    )

    # Authoritative discovery arrives excluding Polish; additions become inactive.
    mock_config_entry.runtime_data.async_set_updated_data(
        [
            MistralModel(
                id="ft:custom-rt",
                audio_transcription_realtime=True,
                audio_transcription_languages=("en", "fr"),
            )
        ]
    )
    reloaded_stt = hass.data[stt.DOMAIN].get_entity("stt.custom_polish_mic")
    assert reloaded_stt is not None
    assert not reloaded_stt.check_metadata(_metadata("pl-PL"))
    assert not reloaded_stt.check_metadata(_metadata("uk-UA"))

    # Fixing language while leaving saved additions untouched succeeds.
    fix_flow = await mock_config_entry.start_subentry_reconfigure_flow(
        hass, subentry.subentry_id
    )
    fixed = await hass.config_entries.subentries.async_configure(
        fix_flow["flow_id"],
        {
            CONF_NAME: "Renamed Custom Mic",
            CONF_MODEL: "ft:custom-rt",
            SECTION_ADVANCED: {
                CONF_TRANSCRIPTION_MODE: "realtime",
                CONF_TRANSCRIPTION_LANGUAGE: "pipeline",
                CONF_ADDITIONAL_LANGUAGES: "pl, uk",
            },
        },
    )
    assert fixed["reason"] == "reconfigure_successful"
    await hass.async_block_till_done()

    # Re-apply authoritative discovery after reload; new overrides are rejected.
    mock_config_entry.runtime_data.async_set_updated_data(
        [
            MistralModel(
                id="ft:custom-rt",
                audio_transcription_realtime=True,
                audio_transcription_languages=("en", "fr"),
            )
        ]
    )
    reject_flow = await mock_config_entry.start_subentry_reconfigure_flow(
        hass, subentry.subentry_id
    )
    rejected = await hass.config_entries.subentries.async_configure(
        reject_flow["flow_id"],
        {
            CONF_NAME: "Renamed Custom Mic",
            CONF_MODEL: "ft:custom-rt",
            SECTION_ADVANCED: {
                CONF_TRANSCRIPTION_MODE: "realtime",
                CONF_TRANSCRIPTION_LANGUAGE: "pipeline",
                CONF_ADDITIONAL_LANGUAGES: "pl, uk, sv",
            },
        },
    )
    assert rejected["type"] is FlowResultType.FORM
    assert rejected["errors"] == {SECTION_ADVANCED: "additional_languages_not_allowed"}

    # Explicitly clearing removes both additions and scope.
    cleared = await hass.config_entries.subentries.async_configure(
        reject_flow["flow_id"],
        {
            CONF_NAME: "Renamed Custom Mic",
            CONF_MODEL: "ft:custom-rt",
            SECTION_ADVANCED: {
                CONF_TRANSCRIPTION_MODE: "realtime",
                CONF_TRANSCRIPTION_LANGUAGE: "pipeline",
                CONF_ADDITIONAL_LANGUAGES: "",
            },
        },
    )
    assert cleared["reason"] == "reconfigure_successful"
    assert subentry.data[CONF_ADDITIONAL_LANGUAGES] == ""
    assert CONF_ADDITIONAL_LANGUAGES_SCOPE not in subentry.data


async def test_config_flow_stt_unpinnable_and_tts_override_scope(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
) -> None:
    """Unpinnable STT rejects pinning; TTS overrides bind to synthesis mode."""
    mock_config_entry.runtime_data.async_set_updated_data(
        [
            MistralModel(
                id="voxtral-auto-only",
                audio_transcription=True,
                audio_transcription_languages=(),
            ),
            MistralModel(
                id="ft:custom-tts",
                audio_speech=True,
                audio_speech_modes=("offline", "realtime"),
            ),
        ]
    )
    stt_flow = await hass.config_entries.subentries.async_init(
        (mock_config_entry.entry_id, SUBENTRY_TYPE_STT),
        context={"source": config_entries.SOURCE_USER},
    )
    blocked = await hass.config_entries.subentries.async_configure(
        stt_flow["flow_id"],
        {
            CONF_NAME: "Auto-only mic",
            CONF_MODEL: "voxtral-auto-only",
            SECTION_ADVANCED: {
                CONF_TRANSCRIPTION_MODE: "batch",
                CONF_TRANSCRIPTION_LANGUAGE: "pipeline",
            },
        },
    )
    assert blocked["type"] is FlowResultType.FORM
    assert blocked["errors"] == {SECTION_ADVANCED: "language_pinning_unsupported"}

    # TTS override bound to tts_standard does not carry over to tts_realtime.
    with patch(
        "custom_components.mistral_conversation.config_flow.async_get_voices",
        new_callable=AsyncMock,
        return_value=[MistralVoice(id="v1", name="Voice 1")],
    ):
        tts_flow = await hass.config_entries.subentries.async_init(
            (mock_config_entry.entry_id, SUBENTRY_TYPE_TTS),
            context={"source": config_entries.SOURCE_USER},
        )
        tts_created = await hass.config_entries.subentries.async_configure(
            tts_flow["flow_id"],
            {
                CONF_NAME: "Custom TTS",
                CONF_MODEL: "ft:custom-tts",
                CONF_VOICE_ID: "v1",
                SECTION_ADVANCED: {
                    CONF_SYNTHESIS_MODE: "standard",
                    CONF_ADDITIONAL_LANGUAGES: "pl",
                    CONF_NORMALIZE_AUDIO: False,
                    CONF_TARGET_LOUDNESS: -16,
                },
            },
        )
    assert tts_created["type"] is FlowResultType.CREATE_ENTRY
    assert tts_created["data"][
        CONF_ADDITIONAL_LANGUAGES_SCOPE
    ] == additional_languages_scope("ft:custom-tts", "global", "tts_standard")

    tts_sub = next(
        s for s in mock_config_entry.subentries.values() if s.title == "Custom TTS"
    )
    tts_entity = MistralTTSEntity(
        mock_config_entry,
        tts_sub,
        [MistralVoice(id="v1", name="Voice 1")],
        MagicMock(),
    )
    assert "pl-PL" in tts_entity.supported_languages

    # Switching mode without editing additions leaves standard scope inactive.
    with patch(
        "custom_components.mistral_conversation.config_flow.async_get_voices",
        new_callable=AsyncMock,
        return_value=[MistralVoice(id="v1", name="Voice 1")],
    ):
        reconf = await mock_config_entry.start_subentry_reconfigure_flow(
            hass, tts_sub.subentry_id
        )
        updated = await hass.config_entries.subentries.async_configure(
            reconf["flow_id"],
            {
                CONF_NAME: "Custom TTS",
                CONF_MODEL: "ft:custom-tts",
                CONF_VOICE_ID: "v1",
                SECTION_ADVANCED: {
                    CONF_SYNTHESIS_MODE: "realtime",
                    CONF_ADDITIONAL_LANGUAGES: "pl",
                    CONF_NORMALIZE_AUDIO: False,
                    CONF_TARGET_LOUDNESS: -16,
                },
            },
        )
    assert updated["reason"] == "reconfigure_successful"
    assert tts_sub.data[CONF_ADDITIONAL_LANGUAGES_SCOPE] == additional_languages_scope(
        "ft:custom-tts", "global", "tts_standard"
    )
    assert "pl-PL" not in tts_entity.supported_languages


async def test_repair_rejects_replacement_incompatible_with_fixed_stt_language(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
    issue_registry,
) -> None:
    """Deprecated STT repairs exclude models incompatible with a fixed language."""
    stt_sub = next(
        s
        for s in mock_config_entry.subentries.values()
        if s.subentry_type == SUBENTRY_TYPE_STT
    )
    hass.config_entries.async_update_subentry(
        mock_config_entry,
        stt_sub,
        data={
            **stt_sub.data,
            CONF_MODEL: "old-stt",
            CONF_TRANSCRIPTION_MODE: "batch",
            CONF_TRANSCRIPTION_LANGUAGE: "pl",
            CONF_ADDITIONAL_LANGUAGES: "pl",
            CONF_ADDITIONAL_LANGUAGES_SCOPE: additional_languages_scope(
                "old-stt", "global", "stt_batch"
            ),
        },
    )
    mock_config_entry.runtime_data.async_set_updated_data(
        [
            MistralModel(
                id="old-stt",
                audio_transcription=True,
                audio_transcription_languages=("en", "pl"),
                deprecation=datetime(2026, 12, 31, tzinfo=UTC),
                replacement_model="no-polish-stt",
            ),
            MistralModel(
                id="no-polish-stt",
                audio_transcription=True,
                audio_transcription_languages=("en", "fr"),
            ),
            MistralModel(
                id="auto-only-stt",
                audio_transcription=True,
                audio_transcription_languages=(),
            ),
            MistralModel(
                id="polish-stt",
                audio_transcription=True,
                audio_transcription_languages=("en", "pl"),
            ),
        ]
    )
    issue_id = f"model_deprecated_{stt_sub.subentry_id}"
    issue = issue_registry.async_get_issue(DOMAIN, issue_id)
    assert issue is not None

    flow = await async_create_fix_flow(hass, issue_id, issue.data)
    flow.hass = hass
    form = await flow.async_step_init()
    options = [
        opt["value"] for opt in form["data_schema"].schema[CONF_MODEL].config["options"]
    ]
    assert options == ["polish-stt"]

    bad = await flow.async_step_init({CONF_MODEL: "no-polish-stt"})
    assert bad["errors"] == {CONF_MODEL: "invalid_replacement"}
    bad2 = await flow.async_step_init({CONF_MODEL: "auto-only-stt"})
    assert bad2["errors"] == {CONF_MODEL: "invalid_replacement"}

    ok = await flow.async_step_init({CONF_MODEL: "polish-stt"})
    assert ok["type"] is FlowResultType.CREATE_ENTRY
    assert stt_sub.data[CONF_MODEL] == "polish-stt"
    # Preserved override scope stays bound to old-stt, never silently rebound.
    assert stt_sub.data[CONF_ADDITIONAL_LANGUAGES_SCOPE] == additional_languages_scope(
        "old-stt", "global", "stt_batch"
    )


async def test_migration_1_10_to_1_11_updates_only_speech_and_is_idempotent(
    hass: HomeAssistant,
) -> None:
    """Genuine 1.10 entries migrate cleanly to 1.11 without altering settings."""
    entry = MockConfigEntry(
        domain=DOMAIN,
        version=1,
        minor_version=10,
        data={CONF_API_KEY: "test-api-key", CONF_REGION: "global"},
        subentries_data=[
            {
                "subentry_type": SUBENTRY_TYPE_CONVERSATION,
                "title": "Chat",
                "unique_id": "conv-1",
                "data": {CONF_MODEL: "mistral-5-nano"},
            },
            {
                "subentry_type": SUBENTRY_TYPE_STT,
                "title": "Mic",
                "unique_id": "stt-1",
                "data": {
                    CONF_MODEL: REALTIME_STT_MODEL,
                    CONF_TRANSCRIPTION_MODE: "auto",
                    CONF_TRANSCRIPTION_LANGUAGE: "legacy",
                    CONF_CUSTOM_VOCABULARY: "Term",
                    CONF_ASSIST_VOCABULARY: True,
                },
            },
            {
                "subentry_type": SUBENTRY_TYPE_TTS,
                "title": "Speaker",
                "unique_id": "tts-1",
                "data": {
                    CONF_MODEL: DEFAULT_TTS_MODEL,
                    CONF_VOICE_ID: "voice-1",
                    CONF_SYNTHESIS_MODE: "standard",
                    CONF_NORMALIZE_AUDIO: True,
                    CONF_TARGET_LOUDNESS: -16,
                },
            },
        ],
    )
    entry.add_to_hass(hass)
    before_ids = tuple(entry.subentries)

    assert await async_migrate_entry(hass, entry)
    assert entry.minor_version == 11
    assert tuple(entry.subentries) == before_ids

    by_title = {s.title: s for s in entry.subentries.values()}
    assert CONF_ADDITIONAL_LANGUAGES not in by_title["Chat"].data
    assert by_title["Mic"].data[CONF_ADDITIONAL_LANGUAGES] == ""
    assert by_title["Mic"].data[CONF_TRANSCRIPTION_LANGUAGE] == "legacy"
    assert by_title["Mic"].data[CONF_CUSTOM_VOCABULARY] == "Term"
    assert by_title["Speaker"].data[CONF_ADDITIONAL_LANGUAGES] == ""
    assert by_title["Speaker"].data[CONF_VOICE_ID] == "voice-1"
    assert CONF_ADDITIONAL_LANGUAGES_SCOPE not in by_title["Mic"].data
    assert CONF_ADDITIONAL_LANGUAGES_SCOPE not in by_title["Speaker"].data

    snapshot = entry.as_dict()
    assert await async_migrate_entry(hass, entry)
    assert entry.as_dict() == snapshot


def test_en_and_fr_translations_match_keys_and_placeholders() -> None:
    """English and French translation files keep identical keys and placeholders."""
    en = json.loads((TRANSLATIONS_DIR / "en.json").read_text(encoding="utf-8"))
    fr = json.loads((TRANSLATIONS_DIR / "fr.json").read_text(encoding="utf-8"))
    assert _collect_keys_and_placeholders(en) == _collect_keys_and_placeholders(fr)
    for code in ("pl", "yue", "no", "tl", "fil", "uk", "ur", "hr"):
        assert code in en["selector"]["transcription_language"]["options"]
        assert code in fr["selector"]["transcription_language"]["options"]


async def test_malformed_language_list_and_null_model_list_preserve_restrictions(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
) -> None:
    """Malformed card languages and null ModelList.data never broaden support."""
    assert parse_provider_language_list(None) == (None, False)
    assert parse_provider_language_list([]) == ((), False)
    assert parse_provider_language_list(["bad tag!", 123]) == (None, True)

    restricted = [
        MistralModel(
            id="voxtral-mini-transcribe-3-1",
            audio_transcription=True,
            audio_transcription_languages=("en-GB",),
        )
    ]
    bad_card_payload = {
        "object": "list",
        "data": [
            {
                "id": "voxtral-mini-transcribe-3-1",
                "type": "base",
                "capabilities": {
                    "completion_chat": False,
                    "audio_transcription": True,
                },
                "audio_transcription_capabilities": {
                    "modes": ["offline"],
                    "languages": ["bad tag!"],
                },
            }
        ],
    }
    mock_init_component.models.list_async.return_value = ModelList.model_validate(
        bad_card_payload
    )
    refreshed = await async_get_models(mock_init_component, previous_models=restricted)
    assert refreshed[0].audio_transcription_languages == ("en-GB",)

    # On first fetch with no prior model, malformed non-empty list fails closed.
    first_bad = await async_get_models(mock_init_component, previous_models=None)
    assert first_bad[0].audio_transcription_languages == ()

    # ModelList(data=None) raises ValueError and fails coordinator refresh cleanly.
    mock_init_component.models.list_async.return_value = ModelList(data=None)
    with pytest.raises(ValueError, match="omitted data"):
        await async_get_models(mock_init_component, previous_models=restricted)

    coordinator = mock_config_entry.runtime_data
    coordinator.async_set_updated_data(restricted)
    with (
        patch(
            "custom_components.mistral_conversation.coordinator.async_get_models",
            wraps=async_get_models,
        ),
        pytest.raises(UpdateFailed),
    ):
        await coordinator.async_update_data()
    assert coordinator.data == restricted


async def test_stt_incompatible_language_and_unpinnable_model_create_repair_issue(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
    issue_registry: ir.IssueRegistry,
) -> None:
    """Incompatible saved STT language stops advertising and opens a warning issue."""
    stt_sub = next(
        s
        for s in mock_config_entry.subentries.values()
        if s.subentry_type == SUBENTRY_TYPE_STT
    )
    hass.config_entries.async_update_subentry(
        mock_config_entry,
        stt_sub,
        data={
            **stt_sub.data,
            CONF_MODEL: REALTIME_STT_MODEL,
            CONF_TRANSCRIPTION_MODE: "realtime",
            CONF_TRANSCRIPTION_LANGUAGE: "pipeline",
        },
    )
    await hass.config_entries.async_reload(mock_config_entry.entry_id)
    await hass.async_block_till_done()

    issue_id = f"stt_language_incompatible_{stt_sub.subentry_id}"
    assert issue_registry.async_get_issue(DOMAIN, issue_id) is None

    # Model refreshes to explicit [] (unpinnable): pipeline mode becomes incompatible.
    mock_config_entry.runtime_data.async_set_updated_data(
        [
            MistralModel(
                id=REALTIME_STT_MODEL,
                audio_transcription_realtime=True,
                audio_transcription_languages=(),
            )
        ]
    )
    stt_entity = hass.data[stt.DOMAIN].get_entity("stt.mistral_speech_to_text")
    assert stt_entity is not None
    assert stt_entity.supported_languages == []
    issue = issue_registry.async_get_issue(DOMAIN, issue_id)
    assert issue is not None
    assert issue.severity == ir.IssueSeverity.WARNING
    assert stt_sub.data[CONF_TRANSCRIPTION_LANGUAGE] == "pipeline"

    # Refreshing back to pinnable clears the warning and restores advertised tags.
    mock_config_entry.runtime_data.async_set_updated_data(
        [
            MistralModel(
                id=REALTIME_STT_MODEL,
                audio_transcription_realtime=True,
                audio_transcription_languages=("en", "pl"),
            )
        ]
    )
    assert "pl-PL" in stt_entity.supported_languages
    assert issue_registry.async_get_issue(DOMAIN, issue_id) is None

    # Fixed language becoming unsupported after refresh also stops advertising + warns.
    hass.config_entries.async_update_subentry(
        mock_config_entry,
        stt_sub,
        data={
            **stt_sub.data,
            CONF_MODEL: "ft:custom-rt",
            CONF_TRANSCRIPTION_MODE: "realtime",
            CONF_TRANSCRIPTION_LANGUAGE: "pl",
            CONF_ADDITIONAL_LANGUAGES: "pl",
            CONF_ADDITIONAL_LANGUAGES_SCOPE: additional_languages_scope(
                "ft:custom-rt", "global", "stt_realtime"
            ),
        },
    )
    await hass.config_entries.async_reload(mock_config_entry.entry_id)
    await hass.async_block_till_done()
    assert issue_registry.async_get_issue(DOMAIN, issue_id) is None

    mock_config_entry.runtime_data.async_set_updated_data(
        [
            MistralModel(
                id="ft:custom-rt",
                audio_transcription_realtime=True,
                audio_transcription_languages=("en", "fr"),
            )
        ]
    )
    reloaded_stt = hass.data[stt.DOMAIN].get_entity("stt.mistral_speech_to_text")
    assert reloaded_stt is not None
    assert reloaded_stt.supported_languages == []
    assert issue_registry.async_get_issue(DOMAIN, issue_id) is not None


async def test_tts_capability_downgrade_and_voice_pipeline_selection(
    hass: HomeAssistant,
    mock_provider: MagicMock,
) -> None:
    """TTS respects mode capability on refresh and keeps configured voice first."""
    # Empty resolved tags still produce safe "en-US" default language.
    empty_resolved = ResolvedLanguages(
        source="fallback",
        supported_tags=(),
        provider_map={},
        selectable_codes=(),
        can_pin_language=False,
        allows_override=False,
        override_active=False,
    )
    assert empty_resolved.default_tts_language() == "en-US"

    entry = MockConfigEntry(
        title="Mistral AI",
        domain=DOMAIN,
        data={CONF_API_KEY: "test-api-key"},
        version=1,
        minor_version=11,
        subentries_data=[
            {
                "subentry_type": SUBENTRY_TYPE_TTS,
                "title": "Realtime Speaker",
                "unique_id": None,
                "data": {
                    CONF_MODEL: "voxtral-mini-tts-3-1",
                    CONF_VOICE_ID: "voice-z",
                    CONF_SYNTHESIS_MODE: "realtime",
                    CONF_NORMALIZE_AUDIO: False,
                    CONF_TARGET_LOUDNESS: -16,
                },
            },
            {
                "subentry_type": SUBENTRY_TYPE_TTS,
                "title": "Standard Speaker",
                "unique_id": None,
                "data": {
                    CONF_MODEL: "voxtral-mini-tts-3-1",
                    CONF_VOICE_ID: "voice-z",
                    CONF_SYNTHESIS_MODE: "standard",
                    CONF_NORMALIZE_AUDIO: False,
                    CONF_TARGET_LOUDNESS: -16,
                },
            },
        ],
    )
    entry.add_to_hass(hass)
    with patch(
        "custom_components.mistral_conversation.tts.async_get_voices",
        new_callable=AsyncMock,
        return_value=[
            MistralVoice(id="voice-a", name="Alpha"),
            MistralVoice(id="voice-z", name="Zeta"),
        ],
    ):
        assert await async_setup_component(hass, DOMAIN, {})
        await hass.async_block_till_done()

    rt_entity = hass.data[tts.DOMAIN].get_entity("tts.realtime_speaker")
    std_entity = hass.data[tts.DOMAIN].get_entity("tts.standard_speaker")
    assert rt_entity is not None
    assert std_entity is not None

    # Configured voice-z is selected first for regional tag pl-PL, not voice-a.
    voices = std_entity.async_get_supported_voices("pl-PL")
    assert voices[0].voice_id == "voice-z"
    assert "pl-PL" in std_entity.supported_languages

    # Through HA's TTS media pipeline with regional pl-PL, voice-z reaches Mistral.
    stream = MagicMock()
    stream.__aenter__ = AsyncMock(return_value=stream)
    stream.__aexit__ = AsyncMock(return_value=None)
    stream.__aiter__.return_value = [
        SpeechStreamEvents(
            event="speech.audio.delta",
            data=SpeechStreamAudioDelta(audio_data=base64.b64encode(b"mp3").decode()),
        )
    ]
    mock_provider.audio.speech.complete_async.return_value = stream
    audio = await tts.async_get_media_source_audio(
        hass,
        tts.generate_media_source_id(
            hass,
            message="Czesc",
            engine="tts.standard_speaker",
            language="pl-PL",
        ),
    )
    assert audio == ("mp3", b"mp3")
    assert (
        mock_provider.audio.speech.complete_async.await_args.kwargs["voice_id"]
        == "voice-z"
    )

    # Refresh downgrades model to offline-only -> realtime stops advertising.
    entry.runtime_data.async_set_updated_data(
        [
            MistralModel(
                id="voxtral-mini-tts-3-1",
                audio_speech=True,
                audio_speech_modes=("offline",),
            )
        ]
    )
    assert rt_entity.supported_languages == []
    assert not rt_entity.async_supports_streaming_input()
    assert "pl-PL" in std_entity.supported_languages


async def test_reapply_inactive_additional_languages_and_simultaneous_limit_errors(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
) -> None:
    """Explicit reapply binds unchanged codes to new scope; placeholders don't clash."""
    stt_sub = next(
        s
        for s in mock_config_entry.subentries.values()
        if s.subentry_type == SUBENTRY_TYPE_STT
    )
    hass.config_entries.async_update_subentry(
        mock_config_entry,
        stt_sub,
        data={
            **stt_sub.data,
            CONF_MODEL: "ft:model-b",
            CONF_TRANSCRIPTION_MODE: "realtime",
            CONF_TRANSCRIPTION_LANGUAGE: "pipeline",
            CONF_ADDITIONAL_LANGUAGES: "pl",
            CONF_ADDITIONAL_LANGUAGES_SCOPE: additional_languages_scope(
                "ft:model-a", "global", "stt_realtime"
            ),
        },
    )
    await hass.config_entries.async_reload(mock_config_entry.entry_id)
    await hass.async_block_till_done()

    # Reconfigure on model-b exposes the contextual apply checkbox.
    flow = await mock_config_entry.start_subentry_reconfigure_flow(
        hass, stt_sub.subentry_id
    )
    adv_keys = {
        str(k) for k in flow["data_schema"].schema[SECTION_ADVANCED].schema.schema
    }
    assert CONF_APPLY_ADDITIONAL_LANGUAGES in adv_keys

    # Simultaneous 65 language codes + 257 vocabulary phrases keep distinct limits.
    too_many_langs = ", ".join(
        f"{chr(97 + i // 26)}{chr(97 + i % 26)}" for i in range(65)
    )
    too_many_vocab = "\n".join(f"phrase-{i}" for i in range(257))
    err_res = await hass.config_entries.subentries.async_configure(
        flow["flow_id"],
        {
            CONF_NAME: stt_sub.title,
            CONF_MODEL: "ft:model-b",
            SECTION_ADVANCED: {
                CONF_TRANSCRIPTION_MODE: "realtime",
                CONF_TRANSCRIPTION_LANGUAGE: "pipeline",
                CONF_ADDITIONAL_LANGUAGES: too_many_langs,
                CONF_CUSTOM_VOCABULARY: too_many_vocab,
                CONF_ASSIST_VOCABULARY: False,
            },
        },
    )
    assert err_res["type"] is FlowResultType.FORM
    assert err_res["description_placeholders"]["max_languages"] == "64"
    assert err_res["description_placeholders"]["maximum"] == "256"

    # Submitting unchanged "pl" with apply=True binds scope to ft:model-b.
    applied = await hass.config_entries.subentries.async_configure(
        flow["flow_id"],
        {
            CONF_NAME: stt_sub.title,
            CONF_MODEL: "ft:model-b",
            SECTION_ADVANCED: {
                CONF_TRANSCRIPTION_MODE: "realtime",
                CONF_TRANSCRIPTION_LANGUAGE: "pipeline",
                CONF_ADDITIONAL_LANGUAGES: "pl",
                CONF_APPLY_ADDITIONAL_LANGUAGES: True,
                CONF_CUSTOM_VOCABULARY: "",
                CONF_ASSIST_VOCABULARY: False,
            },
        },
    )
    assert applied["reason"] == "reconfigure_successful"
    assert stt_sub.data[CONF_ADDITIONAL_LANGUAGES_SCOPE] == additional_languages_scope(
        "ft:model-b", "global", "stt_realtime"
    )
    assert CONF_APPLY_ADDITIONAL_LANGUAGES not in stt_sub.data


@pytest.mark.parametrize(
    ("old_id", "current_id"),
    [("a-old", "b-current"), ("z-old", "a-current")],
)
async def test_retained_malformed_card_alias_precedence_vocab_privacy_and_all_malformed(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
    old_id: str,
    current_id: str,
) -> None:
    """Fresh aliases beat retained cards; stale context_bias never stays True."""
    previous = [
        MistralModel(
            id=old_id,
            aliases=("voxtral-shared",),
            audio_transcription=True,
            audio_transcription_modes=("offline",),
            audio_transcription_context_bias=True,
            audio_transcription_languages=("en", "pl"),
        ),
        MistralModel(
            id="c-denied",
            audio_transcription=True,
            audio_transcription_context_bias=False,
            audio_transcription_languages=("en-GB",),
        ),
    ]
    payload = {
        "object": "list",
        "data": [
            {"id": old_id, "type": "unknown_variant"},
            {"id": "c-denied", "type": "unknown_variant"},
            {
                "id": current_id,
                "type": "base",
                "aliases": ["voxtral-shared"],
                "capabilities": {
                    "completion_chat": False,
                    "audio_transcription": True,
                },
                "audio_transcription_capabilities": {
                    "modes": ["offline"],
                    "context_bias": False,
                    "languages": ["en-GB"],
                },
            },
        ],
    }
    mock_init_component.models.list_async.return_value = ModelList.model_validate(
        payload, context={ALLOW_UNKNOWN_UNION_VARIANTS: True}
    )
    refreshed = await async_get_models(mock_init_component, previous_models=previous)
    by_id = {m.id: m for m in refreshed}

    # Retained malformed cards keep False context_bias, downgrade True -> None,
    # and strip aliases now claimed by a freshly parsed model.
    assert by_id[old_id].aliases == ()
    assert by_id[old_id].audio_transcription_context_bias is None
    assert by_id[old_id].audio_transcription_languages == ("en", "pl")
    assert by_id["c-denied"].audio_transcription_context_bias is False

    # Coordinator resolves the alias to the fresh current model in both orders.
    coordinator = mock_config_entry.runtime_data
    coordinator.async_set_updated_data(refreshed)
    resolved_model, known = coordinator.get_model_info("voxtral-shared")
    assert known
    assert resolved_model.id == current_id

    # STT entity using the alias rejects pl-PL, sends en-GB, skips vocabulary.
    subentry = ConfigSubentry(
        data=MappingProxyType(
            {
                CONF_MODEL: "voxtral-shared",
                CONF_TRANSCRIPTION_MODE: "batch",
                CONF_TRANSCRIPTION_LANGUAGE: "pipeline",
                CONF_CUSTOM_VOCABULARY: "Secret Term",
                CONF_ASSIST_VOCABULARY: False,
            }
        ),
        subentry_type=SUBENTRY_TYPE_STT,
        title="Alias mic",
        unique_id=None,
    )
    entity = MistralSTTEntity(mock_config_entry, subentry)
    assert not entity.check_metadata(_metadata("pl-PL"))
    assert entity.check_metadata(_metadata("en-GB"))
    mock_init_component.audio.transcriptions.complete_async.reset_mock()
    mock_init_component.audio.transcriptions.complete_async.return_value = (
        TranscriptionResponse(
            model=current_id, text="Hello", language="en-GB", usage=UsageInfo()
        )
    )
    result = await entity.async_process_audio_stream(
        _metadata("en-GB"), _audio(b"\x01\x02")
    )
    assert result.result is stt.SpeechResultState.SUCCESS
    kwargs = mock_init_component.audio.transcriptions.complete_async.await_args.kwargs
    assert kwargs["language"] == "en-GB"
    assert "context_bias" not in kwargs

    # Non-empty discovery with ONLY unsupported cards fails refresh (no broadening).
    all_malformed = ModelList(data=[UnknownModelListData(raw={"oops": 1})])
    mock_init_component.models.list_async.return_value = all_malformed
    with pytest.raises(ValueError, match="unsupported model cards"):
        await async_get_models(mock_init_component, previous_models=refreshed)

    with (
        patch(
            "custom_components.mistral_conversation.coordinator.async_get_models",
            wraps=async_get_models,
        ),
        pytest.raises(UpdateFailed),
    ):
        await coordinator.async_update_data()
    assert coordinator.data == refreshed

    # Legitimately archived-only fine-tune list succeeds as [] without raising.
    mock_init_component.models.list_async.return_value = ModelList(
        data=[
            FTModelCard(
                id="ft:archived-only",
                job="job-1",
                root="root-1",
                archived=True,
                capabilities=ModelCapabilities(completion_chat=True),
            )
        ]
    )
    assert await async_get_models(mock_init_component, previous_models=refreshed) == []


@pytest.mark.parametrize(
    ("shared_id", "fresh_id"),
    [("a-shared", "b-current"), ("z-shared", "a-current")],
)
@pytest.mark.parametrize("retained_aliases", [(), ("legacy-only",)])
async def test_retained_malformed_id_colliding_with_fresh_alias_uses_fresh_restrictions(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
    shared_id: str,
    fresh_id: str,
    retained_aliases: tuple[str, ...],
) -> None:
    """Fresh aliases beat retained malformed IDs while preserving fresh exact IDs."""
    previous = [
        MistralModel(
            id=shared_id,
            aliases=retained_aliases,
            audio_transcription=True,
            audio_transcription_modes=("offline",),
            audio_transcription_context_bias=True,
            audio_transcription_languages=("en", "pl"),
        )
    ]
    payload = {
        "object": "list",
        "data": [
            {"id": shared_id, "type": "unknown_variant"},
            {
                "id": fresh_id,
                "type": "base",
                "aliases": [shared_id],
                "capabilities": {
                    "completion_chat": False,
                    "audio_transcription": True,
                },
                "audio_transcription_capabilities": {
                    "modes": ["offline"],
                    "context_bias": False,
                    "languages": ["en-GB"],
                },
            },
        ],
    }
    mock_init_component.models.list_async.return_value = ModelList.model_validate(
        payload, context={ALLOW_UNKNOWN_UNION_VARIANTS: True}
    )
    refreshed = await async_get_models(mock_init_component, previous_models=previous)
    by_id = {m.id: m for m in refreshed}

    if retained_aliases:
        assert shared_id in by_id
        assert by_id[shared_id].retained_from_malformed is True
        assert by_id[shared_id].aliases == retained_aliases
        assert by_id[shared_id].audio_transcription_context_bias is None
    else:
        assert shared_id not in by_id

    coordinator = mock_config_entry.runtime_data
    coordinator.async_set_updated_data(refreshed)

    resolved_shared, known = coordinator.get_model_info(shared_id)
    assert known
    assert resolved_shared.id == fresh_id
    assert not resolved_shared.retained_from_malformed

    if retained_aliases:
        resolved_legacy, legacy_known = coordinator.get_model_info("legacy-only")
        assert legacy_known
        assert resolved_legacy.id == shared_id
        assert resolved_legacy.retained_from_malformed is True
        assert resolved_legacy.audio_transcription_languages == ("en", "pl")
        assert resolved_legacy.audio_transcription_context_bias is None

    subentry = ConfigSubentry(
        data=MappingProxyType(
            {
                CONF_MODEL: shared_id,
                CONF_TRANSCRIPTION_MODE: "batch",
                CONF_TRANSCRIPTION_LANGUAGE: "pipeline",
                CONF_CUSTOM_VOCABULARY: "Secret Term",
                CONF_ASSIST_VOCABULARY: False,
            }
        ),
        subentry_type=SUBENTRY_TYPE_STT,
        title="Collision mic",
        unique_id=None,
    )
    entity = MistralSTTEntity(mock_config_entry, subentry)
    assert not entity.check_metadata(_metadata("pl-PL"))
    assert entity.check_metadata(_metadata("en-GB"))

    mock_init_component.audio.transcriptions.complete_async.reset_mock()
    mock_init_component.audio.transcriptions.complete_async.return_value = (
        TranscriptionResponse(
            model=fresh_id, text="Hello", language="en-GB", usage=UsageInfo()
        )
    )
    result = await entity.async_process_audio_stream(
        _metadata("en-GB"), _audio(b"\x01\x02")
    )
    assert result.result is stt.SpeechResultState.SUCCESS
    kwargs = mock_init_component.audio.transcriptions.complete_async.await_args.kwargs
    assert kwargs["language"] == "en-GB"
    assert "context_bias" not in kwargs


async def test_mixed_archived_malformed_discovery_clears_vocab_until_reconfirmed(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
) -> None:
    """Malformed refreshes clear positive context_bias until fresh discovery."""
    coordinator = mock_config_entry.runtime_data
    initial_models = [
        MistralModel(
            id="voxtral-mini-transcribe-3-1",
            audio_transcription=True,
            audio_transcription_modes=("offline",),
            audio_transcription_context_bias=True,
            audio_transcription_languages=("en-GB",),
        ),
        MistralModel(
            id="voxtral-denied",
            audio_transcription=True,
            audio_transcription_modes=("offline",),
            audio_transcription_context_bias=False,
            audio_transcription_languages=("fr",),
        ),
    ]
    coordinator.async_set_updated_data(initial_models)

    archived_card = FTModelCard(
        id="ft:archived-1",
        job="job-1",
        root="root-1",
        archived=True,
        capabilities=ModelCapabilities(completion_chat=True),
    )

    subentry = ConfigSubentry(
        data=MappingProxyType(
            {
                CONF_MODEL: "voxtral-mini-transcribe-3-1",
                CONF_TRANSCRIPTION_MODE: "batch",
                CONF_TRANSCRIPTION_LANGUAGE: "pipeline",
                CONF_CUSTOM_VOCABULARY: "Secret Term",
                CONF_ASSIST_VOCABULARY: False,
            }
        ),
        subentry_type=SUBENTRY_TYPE_STT,
        title="Recording mic",
        unique_id=None,
    )
    entity = MistralSTTEntity(mock_config_entry, subentry)

    first_chunk_sent = asyncio.Event()
    release_audio = asyncio.Event()

    async def buffering_audio() -> AsyncIterator[bytes]:
        yield b"\x01\x02"
        first_chunk_sent.set()
        await release_audio.wait()
        yield b"\x03\x04"

    mock_init_component.audio.transcriptions.complete_async.reset_mock()
    mock_init_component.audio.transcriptions.complete_async.return_value = (
        TranscriptionResponse(
            model="voxtral-mini-transcribe-3-1",
            text="Hello",
            language="en-GB",
            usage=UsageInfo(),
        )
    )
    stt_task = asyncio.create_task(
        entity.async_process_audio_stream(_metadata("en-GB"), buffering_audio())
    )
    await first_chunk_sent.wait()

    mock_init_component.models.list_async.return_value = ModelList(
        data=[archived_card, UnknownModelListData(raw={"oops": 1})]
    )
    with patch(
        "custom_components.mistral_conversation.coordinator.async_get_models",
        wraps=async_get_models,
    ):
        await coordinator.async_refresh()

    assert not coordinator.last_update_success
    cached_by_id = {m.id: m for m in coordinator.data}
    assert (
        cached_by_id["voxtral-mini-transcribe-3-1"].audio_transcription_context_bias
        is None
    )
    assert cached_by_id[
        "voxtral-mini-transcribe-3-1"
    ].audio_transcription_languages == ("en-GB",)
    assert cached_by_id["voxtral-denied"].audio_transcription_context_bias is False
    assert cached_by_id["voxtral-denied"].audio_transcription_languages == ("fr",)

    release_audio.set()
    result = await stt_task
    assert result.result is stt.SpeechResultState.SUCCESS
    kwargs = mock_init_component.audio.transcriptions.complete_async.await_args.kwargs
    assert kwargs["language"] == "en-GB"
    assert "context_bias" not in kwargs
    assert not entity.check_metadata(_metadata("pl-PL"))

    # Recovery via mark_connected() must not restore stale positive approval.
    assert coordinator.last_update_success
    mock_init_component.audio.transcriptions.complete_async.reset_mock()
    after_recovery = await entity.async_process_audio_stream(
        _metadata("en-GB"), _audio(b"\x05\x06")
    )
    assert after_recovery.result is stt.SpeechResultState.SUCCESS
    assert (
        "context_bias"
        not in mock_init_component.audio.transcriptions.complete_async.await_args.kwargs
    )

    # Fresh discovery reconfirming context_bias=True restores vocabulary hints.
    valid_payload = {
        "object": "list",
        "data": [
            {
                "id": "voxtral-mini-transcribe-3-1",
                "type": "base",
                "capabilities": {
                    "completion_chat": False,
                    "audio_transcription": True,
                },
                "audio_transcription_capabilities": {
                    "modes": ["offline"],
                    "context_bias": True,
                    "languages": ["en-GB"],
                },
            }
        ],
    }
    mock_init_component.models.list_async.return_value = ModelList.model_validate(
        valid_payload, context={ALLOW_UNKNOWN_UNION_VARIANTS: True}
    )
    with patch(
        "custom_components.mistral_conversation.coordinator.async_get_models",
        wraps=async_get_models,
    ):
        await coordinator.async_refresh()

    assert coordinator.last_update_success
    mock_init_component.audio.transcriptions.complete_async.reset_mock()
    reconfirmed = await entity.async_process_audio_stream(
        _metadata("en-GB"), _audio(b"\x07\x08")
    )
    assert reconfirmed.result is stt.SpeechResultState.SUCCESS
    assert mock_init_component.audio.transcriptions.complete_async.await_args.kwargs[
        "context_bias"
    ] == ["Secret Term"]


async def test_response_validation_error_invalidates_positive_vocab(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
) -> None:
    """SDK schema errors also clear positive context_bias while keeping limits."""
    coordinator = mock_config_entry.runtime_data
    coordinator.async_set_updated_data(
        [
            MistralModel(
                id="voxtral-mini-transcribe-3-1",
                audio_transcription=True,
                audio_transcription_modes=("offline",),
                audio_transcription_context_bias=True,
                audio_transcription_languages=("en-GB",),
            ),
            MistralModel(
                id="voxtral-denied",
                audio_transcription=True,
                audio_transcription_context_bias=False,
                audio_transcription_languages=("fr",),
            ),
        ]
    )
    mock_init_component.models.list_async.side_effect = ResponseValidationError(
        "Invalid model list",
        httpx2.Response(
            200,
            request=httpx2.Request("GET", "https://api.mistral.ai/v1/models"),
        ),
        ValueError("bad schema"),
    )
    with (
        patch(
            "custom_components.mistral_conversation.coordinator.async_get_models",
            wraps=async_get_models,
        ),
        pytest.raises(UpdateFailed),
    ):
        await coordinator.async_update_data()

    positive, _ = coordinator.get_model_info("voxtral-mini-transcribe-3-1")
    denied, _ = coordinator.get_model_info("voxtral-denied")
    assert positive.audio_transcription_context_bias is None
    assert positive.audio_transcription_languages == ("en-GB",)
    assert denied.audio_transcription_context_bias is False
    assert denied.audio_transcription_languages == ("fr",)

    # Mixed archived fine-tune + unsupported card (with or without ID) also fails.
    archived_card = FTModelCard(
        id="ft:archived-1",
        job="job-1",
        root="root-1",
        archived=True,
        capabilities=ModelCapabilities(completion_chat=True),
    )
    mock_init_component.models.list_async.side_effect = None
    for unknown_raw in ({"oops": 1}, {"id": "voxtral-mini-transcribe-3-1"}):
        mock_init_component.models.list_async.return_value = ModelList(
            data=[archived_card, UnknownModelListData(raw=unknown_raw)]
        )
        with pytest.raises(MalformedModelListError):
            await async_get_models(
                mock_init_component, previous_models=coordinator.data
            )


async def test_consecutive_malformed_refreshes_preserve_last_authoritative_binding(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component: MagicMock,
) -> None:
    """Consecutive malformed refreshes keep the last authoritative ID binding."""
    initial = [
        MistralModel(
            id="shared",
            aliases=("legacy-only",),
            audio_transcription=True,
            audio_transcription_modes=("offline",),
            audio_transcription_context_bias=True,
            audio_transcription_languages=("en", "pl"),
        )
    ]

    # Refresh 1: A ("shared") becomes malformed; fresh B claims "shared" as an alias.
    refresh_1_payload = {
        "object": "list",
        "data": [
            {"id": "shared", "type": "unknown_variant"},
            {
                "id": "current-b",
                "type": "base",
                "aliases": ["shared"],
                "capabilities": {
                    "completion_chat": False,
                    "audio_transcription": True,
                },
                "audio_transcription_capabilities": {
                    "modes": ["offline"],
                    "context_bias": False,
                    "languages": ["en-GB"],
                },
            },
        ],
    }
    mock_init_component.models.list_async.return_value = ModelList.model_validate(
        refresh_1_payload, context={ALLOW_UNKNOWN_UNION_VARIANTS: True}
    )
    after_refresh_1 = await async_get_models(
        mock_init_component, previous_models=initial
    )

    # Refresh 2: Both A and B become malformed alongside an unrelated fresh card.
    refresh_2_payload = {
        "object": "list",
        "data": [
            {"id": "shared", "type": "unknown_variant"},
            {"id": "current-b", "type": "unknown_variant"},
            {
                "id": "unrelated-chat",
                "type": "base",
                "capabilities": {"completion_chat": True},
            },
        ],
    }
    mock_init_component.models.list_async.return_value = ModelList.model_validate(
        refresh_2_payload, context={ALLOW_UNKNOWN_UNION_VARIANTS: True}
    )
    after_refresh_2 = await async_get_models(
        mock_init_component, previous_models=after_refresh_1
    )

    coordinator = mock_config_entry.runtime_data
    coordinator.async_set_updated_data(after_refresh_2)

    # "shared" stays bound to retained B (en-GB, context_bias=False), never old A.
    resolved_shared, known_shared = coordinator.get_model_info("shared")
    assert known_shared
    assert resolved_shared.id == "current-b"
    assert resolved_shared.audio_transcription_languages == ("en-GB",)
    assert resolved_shared.audio_transcription_context_bias is False

    # Uncontested "legacy-only" still resolves to retained A with its restrictions.
    resolved_legacy, known_legacy = coordinator.get_model_info("legacy-only")
    assert known_legacy
    assert resolved_legacy.id == "shared"
    assert resolved_legacy.superseded_id is True
    assert resolved_legacy.audio_transcription_languages == ("en", "pl")
    assert resolved_legacy.audio_transcription_context_bias is None

    subentry = ConfigSubentry(
        data=MappingProxyType(
            {
                CONF_MODEL: "shared",
                CONF_TRANSCRIPTION_MODE: "batch",
                CONF_TRANSCRIPTION_LANGUAGE: "pipeline",
                CONF_CUSTOM_VOCABULARY: "Secret Term",
                CONF_ASSIST_VOCABULARY: False,
            }
        ),
        subentry_type=SUBENTRY_TYPE_STT,
        title="Consecutive mic",
        unique_id=None,
    )
    entity = MistralSTTEntity(mock_config_entry, subentry)
    assert not entity.check_metadata(_metadata("pl-PL"))
    assert entity.check_metadata(_metadata("en-GB"))

    # If superseded A later returns as a valid card with malformed languages,
    # it fails closed to () instead of inheriting its superseded ("en", "pl").
    refresh_3_payload = {
        "object": "list",
        "data": [
            {
                "id": "shared",
                "type": "base",
                "capabilities": {
                    "completion_chat": False,
                    "audio_transcription": True,
                },
                "audio_transcription_capabilities": {
                    "modes": ["offline"],
                    "languages": ["not-valid!!!"],
                },
            }
        ],
    }
    mock_init_component.models.list_async.return_value = ModelList.model_validate(
        refresh_3_payload, context={ALLOW_UNKNOWN_UNION_VARIANTS: True}
    )
    after_refresh_3 = await async_get_models(
        mock_init_component, previous_models=after_refresh_2
    )
    assert after_refresh_3[0].id == "shared"
    assert after_refresh_3[0].superseded_id is False
    assert after_refresh_3[0].audio_transcription_languages == ()

"""Per-entity Mistral token usage extraction, accumulation and storage."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, TypeIs, override

from homeassistant.core import HomeAssistant
from homeassistant.exceptions import (
    HomeAssistantError,
    UnsupportedStorageVersionError,
)
from homeassistant.helpers.storage import Store
from mistralai.client.models import (
    ConversationUsageInfo,
    PromptTokensDetails,
    UsageInfo,
)
from mistralai.client.types.basemodel import Unset

from .const import (
    ATTR_LAST_INPUT_TOKENS,
    ATTR_LAST_OUTPUT_TOKENS,
    ATTR_TOTAL_INPUT_TOKENS,
    ATTR_TOTAL_OUTPUT_TOKENS,
    DOMAIN,
    LOGGER,
    USAGE_SAVE_DELAY_SECONDS,
    USAGE_STORAGE_VERSION,
)


def _is_non_negative_int(value: object) -> TypeIs[int]:
    """Return True strictly for non-negative integers (excluding booleans)."""
    return type(value) is int and value >= 0


def sanitize_raw_usage_mapping(usage: dict[str, Any]) -> bool:
    """Remove malformed numeric usage fields before Pydantic coercion.

    Returns True when the mapping was modified.
    """
    changed = False
    for key in (
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "connector_tokens",
    ):
        if key in usage and not _is_non_negative_int(usage[key]):
            del usage[key]
            changed = True

    if "prompt_tokens_details" in usage:
        details = usage["prompt_tokens_details"]
        if details is not None and not isinstance(details, dict):
            del usage["prompt_tokens_details"]
            changed = True
        elif isinstance(details, dict):
            for nested_key in ("cached_tokens", "audio_tokens"):
                if nested_key in details and not _is_non_negative_int(
                    details[nested_key]
                ):
                    del details[nested_key]
                    changed = True

    return changed


def sanitize_raw_usage_payload(payload: object) -> bool:
    """Sanitize a top-level raw JSON dict carrying a ``usage`` field in place."""
    if not isinstance(payload, dict):
        return False
    usage = payload.get("usage")
    if isinstance(usage, dict):
        return sanitize_raw_usage_mapping(usage)
    return False


def _reported_model_int(model: object, field_name: str) -> int | None:
    """Return an explicitly reported non-negative integer from a Pydantic model."""
    fields_set = getattr(model, "model_fields_set", None)
    if not isinstance(fields_set, set | frozenset) or field_name not in fields_set:
        return None
    value = getattr(model, field_name, None)
    if isinstance(value, Unset) or not _is_non_negative_int(value):
        return None
    return int(value)


def _reported_audio_tokens(usage: UsageInfo) -> int | None:
    """Return explicitly reported ``prompt_tokens_details.audio_tokens``."""
    details = getattr(usage, "prompt_tokens_details", None)
    if isinstance(details, PromptTokensDetails):
        return _reported_model_int(details, "audio_tokens")
    if isinstance(details, Mapping):
        raw_audio = details.get("audio_tokens")
        return raw_audio if _is_non_negative_int(raw_audio) else None
    additional = getattr(usage, "additional_properties", None)
    if isinstance(additional, Mapping):
        raw_details = additional.get("prompt_tokens_details")
        if isinstance(raw_details, Mapping):
            raw_audio = raw_details.get("audio_tokens")
            return raw_audio if _is_non_negative_int(raw_audio) else None
    return None


@dataclass(frozen=True, slots=True)
class UsageSnapshot:
    """Confirmed token counts extracted from one provider call snapshot."""

    input_tokens: int | None = None
    input_complete: bool = False
    output_tokens: int | None = None
    output_complete: bool = False


def merge_stream_usage(
    previous: UsageSnapshot | None,
    current: UsageSnapshot,
) -> UsageSnapshot:
    """Keep the latest valid snapshot per direction inside one provider call."""
    if previous is None:
        return current
    if current.input_tokens is not None:
        input_tokens: int | None = current.input_tokens
        input_complete = current.input_complete
    else:
        input_tokens = previous.input_tokens
        input_complete = previous.input_complete
    if current.output_tokens is not None:
        output_tokens: int | None = current.output_tokens
        output_complete = current.output_complete
    else:
        output_tokens = previous.output_tokens
        output_complete = previous.output_complete
    return UsageSnapshot(
        input_tokens=input_tokens,
        input_complete=input_complete,
        output_tokens=output_tokens,
        output_complete=output_complete,
    )


def extract_chat_usage(usage: object) -> UsageSnapshot:
    """Extract provider-reported token counts from Chat or Conversations usage.

    Cached input tokens are already included in ``prompt_tokens``. Connector
    tokens remain separate from model prompt and completion counts.
    """
    if not isinstance(usage, UsageInfo | ConversationUsageInfo):
        return UsageSnapshot()
    prompt_tokens = _reported_model_int(usage, "prompt_tokens")
    completion_tokens = _reported_model_int(usage, "completion_tokens")
    return UsageSnapshot(
        input_tokens=prompt_tokens,
        input_complete=prompt_tokens is not None,
        output_tokens=completion_tokens,
        output_complete=completion_tokens is not None,
    )


def extract_transcription_usage(usage: object) -> UsageSnapshot:
    """Extract provider-reported STT token counts per Mistral's contract.

    Mistral documents ``prompt_tokens`` as excluding audio tokens, which are
    counted in ``prompt_tokens_details.audio_tokens``. Complete input therefore
    requires both values; when only one is reported, that confirmed count is
    preserved in cumulative totals while latest input stays ``None``.
    """
    if not isinstance(usage, UsageInfo):
        return UsageSnapshot()
    prompt_tokens = _reported_model_int(usage, "prompt_tokens")
    audio_tokens = _reported_audio_tokens(usage)
    completion_tokens = _reported_model_int(usage, "completion_tokens")

    if prompt_tokens is not None and audio_tokens is not None:
        input_tokens: int | None = prompt_tokens + audio_tokens
        input_complete = True
    elif prompt_tokens is not None:
        input_tokens = prompt_tokens
        input_complete = False
    elif audio_tokens is not None:
        input_tokens = audio_tokens
        input_complete = False
    else:
        input_tokens = None
        input_complete = False

    return UsageSnapshot(
        input_tokens=input_tokens,
        input_complete=input_complete,
        output_tokens=completion_tokens,
        output_complete=completion_tokens is not None,
    )


def extract_speech_usage(usage: object) -> UsageSnapshot:
    """Discard non-token speech usage counts.

    Mistral's speech API documents ``usage`` as counting generated audio samples
    under ``completion_tokens`` and does not confirm a token unit for speech
    input. Both directions stay ``None`` until provider token units are confirmed.
    """
    del usage
    return UsageSnapshot()


class RequestUsageAccumulator:
    """Request-local token accumulator safe across concurrent entity calls."""

    __slots__ = (
        "_committed",
        "_confirmed_input",
        "_confirmed_output",
        "_has_confirmed_input",
        "_has_confirmed_output",
        "_input_complete",
        "_output_complete",
        "_provider_calls",
    )

    def __init__(self) -> None:
        """Initialize an empty request accumulator."""
        self._provider_calls = 0
        self._confirmed_input = 0
        self._has_confirmed_input = False
        self._input_complete = True
        self._confirmed_output = 0
        self._has_confirmed_output = False
        self._output_complete = True
        self._committed = False

    def record_call(self, snapshot: UsageSnapshot | None) -> None:
        """Record the finalized usage outcome for one distinct provider call."""
        self._provider_calls += 1
        if snapshot is None:
            self._input_complete = False
            self._output_complete = False
            return

        if snapshot.input_tokens is not None:
            self._confirmed_input += snapshot.input_tokens
            self._has_confirmed_input = True
        if not snapshot.input_complete:
            self._input_complete = False

        if snapshot.output_tokens is not None:
            self._confirmed_output += snapshot.output_tokens
            self._has_confirmed_output = True
        if not snapshot.output_complete:
            self._output_complete = False

    @property
    def has_activity(self) -> bool:
        """Return whether at least one provider call was recorded."""
        return self._provider_calls > 0

    @property
    def committed(self) -> bool:
        """Return whether this accumulator has already been applied."""
        return self._committed

    def mark_committed(self) -> bool:
        """Atomically mark the accumulator committed; return False if already done."""
        if self._committed:
            return False
        self._committed = True
        return True

    @property
    def last_input_tokens(self) -> int | None:
        """Complete input token count for this request, or None if any call omitted."""
        if (
            self._provider_calls > 0
            and self._input_complete
            and self._has_confirmed_input
        ):
            return self._confirmed_input
        return None

    @property
    def last_output_tokens(self) -> int | None:
        """Complete output token count for this request, or None if any call omitted."""
        if (
            self._provider_calls > 0
            and self._output_complete
            and self._has_confirmed_output
        ):
            return self._confirmed_output
        return None

    @property
    def delta_input_tokens(self) -> int | None:
        """Confirmed input tokens to add once to cumulative totals."""
        return self._confirmed_input if self._has_confirmed_input else None

    @property
    def delta_output_tokens(self) -> int | None:
        """Confirmed output tokens to add once to cumulative totals."""
        return self._confirmed_output if self._has_confirmed_output else None


@dataclass(slots=True)
class _EntityTotals:
    """Persisted cumulative totals for one subentry."""

    total_input_tokens: int | None = None
    total_output_tokens: int | None = None


@dataclass(slots=True)
class _EntityLatest:
    """In-memory latest-request counts for one subentry (unknown after restart)."""

    last_input_tokens: int | None = None
    last_output_tokens: int | None = None


def _storage_key(entry_id: str) -> str:
    """Return the per-account Home Assistant storage key."""
    return f"{DOMAIN}.{entry_id}.usage"


def _parse_stored_counter(value: object) -> int | None:
    """Validate one persisted non-negative integer counter."""
    return value if _is_non_negative_int(value) else None


class _FutureUsageStorageVersionError(Exception):
    """Raised when usage storage uses a newer minor or major schema version."""


class _MistralUsageStore(Store[dict[str, Any]]):
    """HA Store that never downgrades or overwrites newer minor schema files."""

    @override
    async def _async_migrate_func(
        self,
        old_major_version: int,
        old_minor_version: int,
        old_data: dict[str, Any],
    ) -> dict[str, Any]:
        """Reject newer minor versions before HA auto-downgrades and rewrites."""
        if (old_major_version, old_minor_version) > (
            self.version,
            self.minor_version,
        ):
            raise _FutureUsageStorageVersionError
        raise NotImplementedError


class MistralUsageTracker:
    """Per-account persistent cumulative token counter backed by HA Store."""

    def __init__(self, hass: HomeAssistant, entry_id: str) -> None:
        """Initialize the account usage tracker."""
        self._hass = hass
        self._entry_id = entry_id
        self._store: _MistralUsageStore = _MistralUsageStore(
            hass, USAGE_STORAGE_VERSION, _storage_key(entry_id)
        )
        self._totals: dict[str, _EntityTotals] = {}
        self._latest: dict[str, _EntityLatest] = {}
        self._valid_subentries: set[str] = set()
        self._io_lock = asyncio.Lock()
        self._generation = 0
        self._saved_generation = 0
        self._closed = False
        self._read_only = False

    def _enter_read_only(self) -> None:
        """Protect unreadable or future-version storage from destructive writes."""
        self._read_only = True
        self._store.make_read_only()

    async def _async_flush_locked(self) -> None:
        """Write snapshots until storage reflects the latest in-memory generation."""
        while self._saved_generation < self._generation and not self._read_only:
            target_generation = self._generation
            await self._store.async_save(self._serialize())
            self._saved_generation = target_generation

    async def async_load(self, valid_subentry_ids: Iterable[str]) -> None:
        """Load persisted totals before entities publish initial state."""
        async with self._io_lock:
            self._valid_subentries = set(valid_subentry_ids)
            self._totals.clear()
            self._latest.clear()
            self._generation = 0
            self._saved_generation = 0
            self._closed = False
            self._read_only = False

            try:
                raw = await self._store.async_load()
            except (
                UnsupportedStorageVersionError,
                _FutureUsageStorageVersionError,
                NotImplementedError,
            ):
                # Never overwrite a file written by a newer storage schema version.
                LOGGER.warning(
                    "Mistral token usage storage uses a newer schema version; "
                    "leaving persisted totals untouched"
                )
                self._enter_read_only()
                return
            except (
                HomeAssistantError,
                json.JSONDecodeError,
                KeyError,
                OSError,
                TypeError,
                ValueError,
            ) as err:
                LOGGER.warning(
                    "Ignoring unreadable Mistral token usage storage (%s); "
                    "leaving persisted file untouched",
                    type(err).__name__,
                )
                self._enter_read_only()
                return

            if raw is None:
                return
            if not isinstance(raw, dict):
                LOGGER.warning(
                    "Ignoring malformed Mistral token usage storage; "
                    "leaving persisted file untouched"
                )
                self._enter_read_only()
                return

            stored_entry_id = raw.get("entry_id")
            if stored_entry_id is not None and stored_entry_id != self._entry_id:
                LOGGER.warning(
                    "Ignoring Mistral token usage storage with mismatched entry ID; "
                    "leaving persisted file untouched"
                )
                self._enter_read_only()
                return

            subentries = raw.get("subentries")
            if not isinstance(subentries, dict):
                LOGGER.warning(
                    "Ignoring malformed Mistral token usage subentry map; "
                    "leaving persisted file untouched"
                )
                self._enter_read_only()
                return

            pruned = False
            for subentry_id, record in subentries.items():
                if not isinstance(subentry_id, str) or not subentry_id:
                    pruned = True
                    continue
                if subentry_id not in self._valid_subentries:
                    pruned = True
                    continue
                if not isinstance(record, dict):
                    pruned = True
                    continue
                total_in = _parse_stored_counter(record.get(ATTR_TOTAL_INPUT_TOKENS))
                total_out = _parse_stored_counter(record.get(ATTR_TOTAL_OUTPUT_TOKENS))
                if total_in is not None or total_out is not None:
                    self._totals[subentry_id] = _EntityTotals(
                        total_input_tokens=total_in,
                        total_output_tokens=total_out,
                    )

            if pruned and not self._read_only:
                self._generation += 1
                self._store.async_delay_save(self._serialize, USAGE_SAVE_DELAY_SECONDS)

    def _serialize(self) -> dict[str, Any]:
        """Serialize only stable identifiers and confirmed cumulative counters."""
        return {
            "entry_id": self._entry_id,
            "subentries": {
                subentry_id: {
                    ATTR_TOTAL_INPUT_TOKENS: totals.total_input_tokens,
                    ATTR_TOTAL_OUTPUT_TOKENS: totals.total_output_tokens,
                }
                for subentry_id, totals in sorted(self._totals.items())
                if totals.total_input_tokens is not None
                or totals.total_output_tokens is not None
            },
        }

    def get_attributes(self, subentry_id: str) -> dict[str, int | None]:
        """Return a fresh attribute mapping for one entity."""
        latest = self._latest.get(subentry_id)
        totals = self._totals.get(subentry_id)
        return {
            ATTR_LAST_INPUT_TOKENS: (
                latest.last_input_tokens if latest is not None else None
            ),
            ATTR_LAST_OUTPUT_TOKENS: (
                latest.last_output_tokens if latest is not None else None
            ),
            ATTR_TOTAL_INPUT_TOKENS: (
                totals.total_input_tokens if totals is not None else None
            ),
            ATTR_TOTAL_OUTPUT_TOKENS: (
                totals.total_output_tokens if totals is not None else None
            ),
        }

    def record_request(
        self, subentry_id: str, accumulator: RequestUsageAccumulator
    ) -> bool:
        """Apply one completed request synchronously without intervening awaits."""
        if (
            self._closed
            or subentry_id not in self._valid_subentries
            or not accumulator.has_activity
            or not accumulator.mark_committed()
        ):
            return False

        self._latest[subentry_id] = _EntityLatest(
            last_input_tokens=accumulator.last_input_tokens,
            last_output_tokens=accumulator.last_output_tokens,
        )

        delta_in = accumulator.delta_input_tokens
        delta_out = accumulator.delta_output_tokens
        totals_changed = False
        if delta_in is not None or delta_out is not None:
            totals = self._totals.setdefault(subentry_id, _EntityTotals())
            if delta_in is not None:
                totals.total_input_tokens = (totals.total_input_tokens or 0) + delta_in
                totals_changed = True
            if delta_out is not None:
                totals.total_output_tokens = (
                    totals.total_output_tokens or 0
                ) + delta_out
                totals_changed = True

        if totals_changed and not self._read_only:
            self._generation += 1
            self._store.async_delay_save(self._serialize, USAGE_SAVE_DELAY_SECONDS)

        return True

    async def async_remove_subentries(self, removed_ids: Iterable[str]) -> None:
        """Remove persisted counters for deleted subentries before reload."""
        removed = set(removed_ids)
        if not removed:
            return
        async with self._io_lock:
            self._valid_subentries.difference_update(removed)
            changed = False
            for subentry_id in removed:
                self._latest.pop(subentry_id, None)
                if self._totals.pop(subentry_id, None) is not None:
                    changed = True
            if changed:
                self._generation += 1
            await self._async_flush_locked()

    async def async_close(self) -> None:
        """Stop accepting updates and flush pending totals on unload or shutdown."""
        self._closed = True
        async with self._io_lock:
            await self._async_flush_locked()

    async def async_remove_storage(self) -> None:
        """Wait for any in-flight write, then remove this account's storage file."""
        self._closed = True
        async with self._io_lock:
            # Flush via the public Store API before removing so older HA
            # versions whose async_remove() skips the write lock cannot race
            # with a previously scheduled delayed write.
            await self._async_flush_locked()
            self._totals.clear()
            self._latest.clear()
            self._valid_subentries.clear()
            await self._store.async_remove()


async def async_remove_account_usage_storage(
    hass: HomeAssistant,
    entry_id: str,
    tracker: MistralUsageTracker | None = None,
) -> None:
    """Delete persisted token usage storage for a removed config entry."""
    if tracker is not None:
        await tracker.async_remove_storage()
        return
    store: Store[dict[str, Any]] = Store(
        hass, USAGE_STORAGE_VERSION, _storage_key(entry_id)
    )
    await store.async_remove()

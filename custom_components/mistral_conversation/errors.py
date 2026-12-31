"""Error normalization for the Mistral AI Conversation integration."""

from __future__ import annotations

import re

import httpx2
from mistralai.client.errors import MistralError, NoResponseError

from .const import ApiErrorKind

_MAX_ERROR_MESSAGE_LENGTH = 400
_WHITESPACE = re.compile(r"\s+")


class RealtimeError(Exception):
    """A classified Realtime failure with a safe, integration-owned message."""

    def __init__(self, message: str, kind: ApiErrorKind = ApiErrorKind.API) -> None:
        """Keep provider events and connection credentials out of errors."""
        super().__init__(message)
        self.kind = kind


class SpeechStreamError(RealtimeError):
    """A local speech-stream validation failure with a translated error key."""

    def __init__(self, translation_key: str) -> None:
        """Exclude input text and provider payloads from validation failures."""
        super().__init__("Invalid realtime speech stream")
        self.translation_key = translation_key


class ImageDownloadError(Exception):
    """A storage failure without its signed URL or provider response body."""

    def __init__(self, kind: ApiErrorKind = ApiErrorKind.API) -> None:
        """Keep storage credentials out of Home Assistant errors and logs."""
        super().__init__("Generated image download failed")
        self.kind = kind


class MalformedModelListError(ValueError):
    """Raised when model discovery returns an unusable model-list payload."""


def classify_api_error(err: BaseException) -> ApiErrorKind:
    """Classify an exception raised while communicating with Mistral."""
    error_kind = ApiErrorKind.API
    if isinstance(err, RealtimeError | ImageDownloadError):
        return err.kind
    if isinstance(err, MistralError):
        if err.status_code in (401, 403):
            error_kind = ApiErrorKind.AUTHENTICATION
        elif err.status_code == 429:
            error_kind = ApiErrorKind.RATE_LIMIT
        elif err.status_code in (408, 504):
            error_kind = ApiErrorKind.TIMEOUT
        elif err.status_code is not None and err.status_code >= 500:
            error_kind = ApiErrorKind.CONNECTION
    elif isinstance(err, TimeoutError | httpx2.TimeoutException):
        error_kind = ApiErrorKind.TIMEOUT
    elif isinstance(err, NoResponseError | httpx2.RequestError):
        error_kind = ApiErrorKind.CONNECTION
    return error_kind


def api_error_message(err: BaseException) -> str:
    """Return a bounded, single-line provider error message."""
    if isinstance(err, MistralError | NoResponseError):
        message = err.message
    else:
        message = str(err)

    normalized = _WHITESPACE.sub(" ", message).strip()
    if not normalized:
        return type(err).__name__
    if len(normalized) <= _MAX_ERROR_MESSAGE_LENGTH:
        return normalized
    return f"{normalized[: _MAX_ERROR_MESSAGE_LENGTH - 1]}…"


def is_auth_error(err: BaseException) -> bool:
    """Return whether an error represents rejected credentials."""
    return classify_api_error(err) is ApiErrorKind.AUTHENTICATION

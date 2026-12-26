"""Verify dependency pins, transport availability and the native JPEG backend."""

import json
from importlib.metadata import PackageNotFoundError, requires, version
from pathlib import Path

import numpy as np
import pytest
from packaging.requirements import Requirement
from turbojpeg import TurboJPEG

from scripts.validate_hacs import validate_runtime_requirements_sync

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "custom_components" / "mistral_conversation" / "manifest.json"


def test_sdk_supplies_httpx2_on_older_home_assistant() -> None:
    """The SDK must install the transport even when HA does not provide it."""
    dependencies = [Requirement(value) for value in requires("mistralai") or []]
    transports = [
        requirement
        for requirement in dependencies
        if requirement.name == "httpx2"
        and (requirement.marker is None or requirement.marker.evaluate())
    ]
    assert transports
    assert all(version("httpx2") in requirement.specifier for requirement in transports)


def test_manifest_runtime_requirements_match_test_baseline_and_environment() -> None:
    """Runtime pins in manifest.json must match requirements_test_base.txt and env."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    validate_runtime_requirements_sync(manifest)

    requirements = manifest["requirements"]
    assert requirements
    for raw_requirement in requirements:
        requirement = Requirement(raw_requirement)
        assert version(requirement.name) in requirement.specifier


def test_validate_runtime_requirements_sync_accepts_matching_pins(
    tmp_path: Path,
) -> None:
    """Matching runtime pins succeed with comments, pip flags and formatting."""
    req_file = tmp_path / "requirements_test_base.txt"
    req_file.write_text(
        "# Shared test dependencies\n"
        "-c constraints.txt\n"
        "\n"
        "MistralAI[realtime] == 3.7.0  # synced with manifest\n"
        "ruff==0.17.5\n",
        encoding="utf-8",
    )

    validate_runtime_requirements_sync(
        {"requirements": ["mistralai[realtime]==3.7.0"]},
        req_file,
    )


@pytest.mark.parametrize(
    ("content", "expected_message"),
    [
        (
            "mistralai[realtime]==3.9.0\n",
            "must match manifest.json requirement",
        ),
        (
            "mistralai==3.7.0\n",
            "must match manifest.json requirement",
        ),
        (
            "ruff==0.17.5\n",
            "is missing runtime requirement",
        ),
        (
            "mistralai[realtime]==3.7.0\nmistralai[realtime]==3.7.0\n",
            "defines 'mistralai' multiple times",
        ),
        (
            None,
            "is required",
        ),
    ],
)
def test_validate_runtime_requirements_sync_rejects_drift(
    tmp_path: Path,
    content: str | None,
    expected_message: str,
) -> None:
    """Version drift, missing extras, duplicates or missing files must fail."""
    req_file = tmp_path / "requirements_test_base.txt"
    if content is not None:
        req_file.write_text(content, encoding="utf-8")

    with pytest.raises(SystemExit, match=expected_message):
        validate_runtime_requirements_sync(
            {"requirements": ["mistralai[realtime]==3.7.0"]},
            req_file,
        )


def test_jpeg_codec_encodes_and_decodes_synthetic_pixels() -> None:
    """PyTurboJPEG 2 must work with the actual native library, beyond importing."""
    jpeg = TurboJPEG()
    pixels = np.full((16, 16, 3), (24, 80, 160), dtype=np.uint8)

    encoded = jpeg.encode(pixels, quality=95)
    decoded = jpeg.decode(encoded)

    assert encoded.startswith(b"\xff\xd8")
    assert jpeg.decode_header(encoded)[:2] == (16, 16)
    assert decoded.shape == pixels.shape
    assert np.max(np.abs(decoded.astype(np.int16) - pixels)) <= 3


def test_official_ha_fixtures_match_homeassistant_version() -> None:
    """Official pytest-homeassistant fixtures must match the installed HA version."""
    try:
        fixtures_version = version("pytest-homeassistant")
    except PackageNotFoundError:
        return
    assert fixtures_version == version("homeassistant")


def test_primary_requirements_sync_homeassistant_and_fixtures() -> None:
    """Primary test pins keep homeassistant and pytest-homeassistant aligned."""
    req_lines = [
        line.strip()
        for line in (ROOT / "requirements_test.txt")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip() and not line.strip().startswith(("#", "-"))
    ]
    pinned = {
        Requirement(line).name.lower(): str(Requirement(line).specifier)
        for line in req_lines
    }
    assert "homeassistant" in pinned
    assert "pytest-homeassistant" in pinned
    assert pinned["homeassistant"].startswith("==")
    assert pinned["pytest-homeassistant"] == pinned["homeassistant"]

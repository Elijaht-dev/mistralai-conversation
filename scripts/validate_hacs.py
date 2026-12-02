"""Validate the repository structure needed by HACS without network access."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CUSTOM_COMPONENTS = ROOT / "custom_components"
HACS_MANIFEST = ROOT / "hacs.json"
REQUIREMENTS_TEST_BASE = ROOT / "requirements_test_base.txt"
SEMANTIC_VERSION = re.compile(r"^\d+\.\d+\.\d+(?:[ab]\d+)?$")
INLINE_COMMENT = re.compile(r"(?:^|\s+)#.*$")
NORMALIZE_NAME = re.compile(r"[-_.]+")
REQUIREMENT_SPEC = re.compile(
    r"^(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)"
    r"(?:\[(?P<extras>[^\]]+)\])?"
    r"(?P<spec>.*)$"
)

INTEGRATION_MANIFEST_KEYS = {
    "codeowners",
    "documentation",
    "domain",
    "issue_tracker",
    "name",
    "version",
}
HACS_MANIFEST_KEYS = {
    "content_in_root",
    "country",
    "filename",
    "hacs",
    "hide_default_branch",
    "homeassistant",
    "name",
    "persistent_directory",
    "zip_release",
}


def _load_json_object(path: Path) -> dict[str, object]:
    """Load a JSON object or fail with a repository-facing message."""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as err:
        raise SystemExit(f"{path.relative_to(ROOT)} is not valid JSON: {err}") from err

    if not isinstance(value, dict):
        raise SystemExit(f"{path.relative_to(ROOT)} must contain a JSON object")
    return value


def _normalize_package_name(name: str) -> str:
    """Normalize a Python distribution or extra name according to PEP 503."""
    return NORMALIZE_NAME.sub("-", name).lower()


def _parse_requirement(spec: str, source: str) -> tuple[str, tuple[str, ...], str]:
    """Parse a requirement string into normalized name, extras and specifier."""
    cleaned = spec.strip()
    match = REQUIREMENT_SPEC.fullmatch(cleaned)
    if match is None:
        raise SystemExit(f"{source} contains an invalid requirement: {spec!r}")

    remainder = re.sub(r"\s+", "", match.group("spec"))
    if remainder.startswith("["):
        raise SystemExit(f"{source} contains an invalid requirement: {spec!r}")

    raw_extras = match.group("extras")
    extras: tuple[str, ...] = ()
    if raw_extras is not None:
        parts = [part.strip() for part in raw_extras.split(",")]
        if not parts or any(not part for part in parts):
            raise SystemExit(f"{source} contains an invalid requirement: {spec!r}")
        extras = tuple(sorted(_normalize_package_name(part) for part in parts))

    return _normalize_package_name(match.group("name")), extras, remainder


def _load_requirements_file(
    path: Path,
) -> dict[str, list[tuple[str, tuple[str, ...], str]]]:
    """Load non-comment requirement entries from a pip requirements file."""
    try:
        content = path.read_text(encoding="utf-8")
    except OSError as err:
        raise SystemExit(f"{path.name} is required") from err

    entries: dict[str, list[tuple[str, tuple[str, ...], str]]] = {}
    for raw_line in content.splitlines():
        line = INLINE_COMMENT.sub("", raw_line).strip()
        if not line or line.startswith("-"):
            continue
        name, extras, remainder = _parse_requirement(line, path.name)
        entries.setdefault(name, []).append((line, extras, remainder))
    return entries


def validate_runtime_requirements_sync(
    manifest: dict[str, object],
    requirements_path: Path = REQUIREMENTS_TEST_BASE,
) -> None:
    """Ensure manifest.json runtime requirements match requirements_test_base.txt."""
    raw_requirements = manifest.get("requirements", [])
    if not isinstance(raw_requirements, list) or any(
        not isinstance(item, str) or not item.strip() for item in raw_requirements
    ):
        raise SystemExit(
            "manifest.json requirements must be a list of non-empty strings"
        )
    if not raw_requirements:
        return

    pinned = _load_requirements_file(requirements_path)
    seen: set[str] = set()
    for raw_expected in raw_requirements:
        dist_name, expected_extras, expected_spec = _parse_requirement(
            raw_expected, "manifest.json"
        )
        if dist_name in seen:
            raise SystemExit(f"manifest.json defines {dist_name!r} multiple times")
        seen.add(dist_name)

        matches = pinned.get(dist_name, [])
        if not matches:
            raise SystemExit(
                f"{requirements_path.name} is missing runtime requirement "
                f"{raw_expected!r} from manifest.json"
            )
        if len(matches) > 1:
            raise SystemExit(
                f"{requirements_path.name} defines {dist_name!r} multiple times"
            )

        raw_actual, actual_extras, actual_spec = matches[0]
        if (actual_extras, actual_spec) != (expected_extras, expected_spec):
            raise SystemExit(
                f"{requirements_path.name} must match manifest.json requirement "
                f"{raw_expected!r}, found {raw_actual!r}"
            )


def _validate_integration() -> dict[str, object]:
    """Validate the single-integration layout and its manifest."""
    integrations = sorted(
        path
        for path in CUSTOM_COMPONENTS.iterdir()
        if path.is_dir() and not path.name.startswith((".", "__"))
    )
    if len(integrations) != 1:
        raise SystemExit(
            "custom_components must contain exactly one integration directory"
        )

    integration = integrations[0]
    manifest = _load_json_object(integration / "manifest.json")
    missing = INTEGRATION_MANIFEST_KEYS - manifest.keys()
    if missing:
        raise SystemExit(
            "manifest.json is missing required keys: " + ", ".join(sorted(missing))
        )
    if manifest["domain"] != integration.name:
        raise SystemExit("manifest domain must match the integration directory")

    version = manifest["version"]
    if not isinstance(version, str) or SEMANTIC_VERSION.fullmatch(version) is None:
        raise SystemExit("manifest version must be a semantic version")

    icon = integration / "brand" / "icon.png"
    try:
        signature = icon.read_bytes()[:8]
    except OSError as err:
        raise SystemExit("integration brand/icon.png is required") from err
    if signature != b"\x89PNG\r\n\x1a\n":
        raise SystemExit("integration brand/icon.png must be a PNG image")

    return manifest


def _validate_hacs_manifest() -> None:
    """Validate the root HACS manifest against supported public keys."""
    manifest = _load_json_object(HACS_MANIFEST)
    if not isinstance(manifest.get("name"), str) or not manifest["name"]:
        raise SystemExit("hacs.json must contain a non-empty name")

    unsupported = manifest.keys() - HACS_MANIFEST_KEYS
    if unsupported:
        raise SystemExit(
            "hacs.json contains unsupported keys: " + ", ".join(sorted(unsupported))
        )

    minimum_ha = manifest.get("homeassistant")
    if minimum_ha is not None and (
        not isinstance(minimum_ha, str)
        or SEMANTIC_VERSION.fullmatch(minimum_ha) is None
    ):
        raise SystemExit("hacs.json homeassistant must be a semantic version")


def main() -> None:
    """Run all offline HACS readiness checks."""
    manifest = _validate_integration()
    validate_runtime_requirements_sync(manifest)
    _validate_hacs_manifest()
    print("HACS repository structure is valid")


if __name__ == "__main__":
    main()

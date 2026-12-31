"""Generate the offline Unicode CLDR locale index shipped with the integration.

Run from the repository root to regenerate
``custom_components/mistral_conversation/cldr_locales.py`` from the pinned
Unicode CLDR JSON release:

    python scripts/generate_cldr_locales.py

Pass ``--check`` to verify the committed index matches freshly downloaded CLDR
sources without modifying the repository.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = ROOT / "custom_components" / "mistral_conversation" / "cldr_locales.py"

CLDR_VERSION = "49.0.0"
CLDR_BASE_URL = (
    f"https://raw.githubusercontent.com/unicode-org/cldr-json/{CLDR_VERSION}"
)

CLDR_FILES: dict[str, str] = {
    "cldr-json/cldr-core/availableLocales.json": (
        "f96e42e059182a3ae1329f7e5d380442e84753c2a2c12119cc1c5c468ff6f620"
    ),
    "cldr-json/cldr-core/defaultContent.json": (
        "4e832b82e71024d89b326f8a901460e5a86242061b129470a73289b41301128e"
    ),
    "LICENSE": ("220ba0e1c43b99530d2d5bdb892a99dca0989414f51ab695ecd90163eaa1ec3b"),
}

_EXCLUDED_LANGUAGES = frozenset({"root", "und"})


def canonicalize_locale_tag(raw: str) -> str | None:
    """Normalize a BCP-47 locale tag into canonical casing or return None."""
    cleaned = raw.strip().replace("_", "-")
    if not cleaned:
        return None
    parts = cleaned.split("-")
    language = parts[0].lower()
    if (
        not language.isascii()
        or not language.isalpha()
        or not 2 <= len(language) <= 3
        or language in _EXCLUDED_LANGUAGES
    ):
        return None

    normalized = [language]
    index = 1
    if (
        index < len(parts)
        and len(parts[index]) == 4
        and parts[index].isascii()
        and parts[index].isalpha()
    ):
        normalized.append(parts[index].title())
        index += 1

    if index < len(parts):
        subtag = parts[index]
        if subtag.isascii() and (
            (len(subtag) == 2 and subtag.isalpha())
            or (len(subtag) == 3 and subtag.isdigit())
        ):
            normalized.append(subtag.upper())
            index += 1

    while index < len(parts):
        variant = parts[index].lower()
        if (
            not variant.isascii()
            or not variant.isalnum()
            or not (
                (5 <= len(variant) <= 8) or (len(variant) == 4 and variant[0].isdigit())
            )
        ):
            return None
        normalized.append(variant)
        index += 1

    return "-".join(normalized)


def build_cldr_locale_index(
    available_locales: Iterable[str],
    default_content: Iterable[str],
) -> dict[str, tuple[str, ...]]:
    """Combine CLDR available and default-content locales grouped by base code."""
    grouped: dict[str, set[str]] = defaultdict(set)
    for raw_tag in (*available_locales, *default_content):
        if not isinstance(raw_tag, str):
            continue
        tag = canonicalize_locale_tag(raw_tag)
        if tag is None:
            continue
        base = tag.partition("-")[0]
        grouped[base].add(base)
        grouped[base].add(tag)

    return {language: tuple(sorted(tags)) for language, tags in sorted(grouped.items())}


def render_cldr_module(
    index: Mapping[str, tuple[str, ...]],
    license_text: str,
    *,
    cldr_version: str = CLDR_VERSION,
    checksums: Mapping[str, str] = CLDR_FILES,
) -> str:
    """Render the deterministic Python source for ``cldr_locales.py``."""
    license_block = "\n".join(
        line.rstrip() for line in license_text.strip().splitlines()
    )
    lines: list[str] = [
        '"""Offline Unicode CLDR locale index for Assist language expansion.',
        "",
        f"Generated from Unicode CLDR JSON {cldr_version} by",
        "``scripts/generate_cldr_locales.py``. Do not edit by hand.",
        "",
        "Source license notice (included in runtime distributions):",
        "",
        license_block,
        '"""',
        "",
        "from __future__ import annotations",
        "",
        "from collections.abc import Mapping",
        "from types import MappingProxyType",
        "from typing import Final",
        "",
        f'CLDR_VERSION: Final = "{cldr_version}"',
        "CLDR_SOURCE_SHA256: Final[Mapping[str, str]] = MappingProxyType(",
        "    {",
    ]
    for rel_path, digest in sorted(checksums.items()):
        single_line = f'        "{rel_path}": ("{digest}"),'
        if len(single_line) <= 88:
            lines.append(single_line)
        else:
            lines.append(f'        "{rel_path}": (')
            lines.append(f'            "{digest}"')
            lines.append("        ),")
    lines.extend(
        [
            "    }",
            ")",
            "",
            "# Canonical BCP-47 tags from CLDR availableLocales + defaultContent,",
            "# grouped by base language subtag (e.g. zh and yue stay separate).",
            "CLDR_LOCALES_BY_LANGUAGE: Final[Mapping[str, tuple[str, ...]]] = "
            "MappingProxyType(",
            "    {",
        ]
    )
    for language, tags in sorted(index.items()):
        if len(tags) == 1:
            lines.append(f'        "{language}": ("{tags[0]}",),')
        else:
            lines.append(f'        "{language}": (')
            lines.extend(f'            "{tag}",' for tag in tags)
            lines.append("        ),")
    lines.extend(
        [
            "    }",
            ")",
            "",
        ]
    )
    return "\n".join(lines)


def _fetch_verified(rel_path: str, expected_sha256: str) -> bytes:
    """Download one pinned CLDR file and verify its SHA-256 digest."""
    url = f"{CLDR_BASE_URL}/{rel_path}"
    with urllib.request.urlopen(url, timeout=30) as response:
        payload = response.read()
    actual = hashlib.sha256(payload).hexdigest()
    if actual != expected_sha256:
        raise SystemExit(
            f"SHA-256 mismatch for {rel_path}: expected {expected_sha256}, got {actual}"
        )
    return payload


def generate_from_upstream() -> str:
    """Fetch pinned CLDR 49.0.0 files, verify digests, and render the module."""
    avail_raw = _fetch_verified(
        "cldr-json/cldr-core/availableLocales.json",
        CLDR_FILES["cldr-json/cldr-core/availableLocales.json"],
    )
    default_raw = _fetch_verified(
        "cldr-json/cldr-core/defaultContent.json",
        CLDR_FILES["cldr-json/cldr-core/defaultContent.json"],
    )
    license_raw = _fetch_verified("LICENSE", CLDR_FILES["LICENSE"])

    available_locales = json.loads(avail_raw.decode("utf-8"))["availableLocales"][
        "full"
    ]
    default_content = json.loads(default_raw.decode("utf-8"))["defaultContent"]
    license_text = license_raw.decode("utf-8")

    index = build_cldr_locale_index(available_locales, default_content)
    return render_cldr_module(index, license_text)


def main(argv: list[str] | None = None) -> int:
    """Generate or check ``cldr_locales.py``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit non-zero if the committed index differs from generated output.",
    )
    args = parser.parse_args(argv)
    rendered = generate_from_upstream()
    if args.check:
        if not OUTPUT_PATH.is_file():
            raise SystemExit(f"Missing generated file: {OUTPUT_PATH}")
        existing = OUTPUT_PATH.read_text(encoding="utf-8")
        if existing != rendered:
            raise SystemExit(
                "cldr_locales.py is out of date; run scripts/generate_cldr_locales.py"
            )
        print(f"CLDR {CLDR_VERSION} locale index is up to date")
        return 0

    OUTPUT_PATH.write_text(rendered, encoding="utf-8", newline="\n")
    print(f"Wrote {OUTPUT_PATH.relative_to(ROOT)} from CLDR {CLDR_VERSION}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

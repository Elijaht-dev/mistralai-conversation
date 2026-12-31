"""Offline Unicode CLDR locale index for Assist language expansion.

Generated from Unicode CLDR JSON 49.0.0 by
``scripts/generate_cldr_locales.py``. Do not edit by hand.

Source license notice (included in runtime distributions):

UNICODE LICENSE V3

COPYRIGHT AND PERMISSION NOTICE

Copyright © 2015-2024 Unicode, Inc.

NOTICE TO USER: Carefully read the following legal agreement. BY
DOWNLOADING, INSTALLING, COPYING OR OTHERWISE USING DATA FILES, AND/OR
SOFTWARE, YOU UNEQUIVOCALLY ACCEPT, AND AGREE TO BE BOUND BY, ALL OF THE
TERMS AND CONDITIONS OF THIS AGREEMENT. IF YOU DO NOT AGREE, DO NOT
DOWNLOAD, INSTALL, COPY, DISTRIBUTE OR USE THE DATA FILES OR SOFTWARE.

Permission is hereby granted, free of charge, to any person obtaining a
copy of data files and any associated documentation (the "Data Files") or
software and any associated documentation (the "Software") to deal in the
Data Files or Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, and/or sell
copies of the Data Files or Software, and to permit persons to whom the
Data Files or Software are furnished to do so, provided that either (a)
this copyright and permission notice appear with all copies of the Data
Files or Software, or (b) this copyright and permission notice appear in
associated Documentation.

THE DATA FILES AND SOFTWARE ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY
KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT OF
THIRD PARTY RIGHTS.

IN NO EVENT SHALL THE COPYRIGHT HOLDER OR HOLDERS INCLUDED IN THIS NOTICE
BE LIABLE FOR ANY CLAIM, OR ANY SPECIAL INDIRECT OR CONSEQUENTIAL DAMAGES,
OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION,
ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THE DATA
FILES OR SOFTWARE.

Except as contained in this notice, the name of a copyright holder shall
not be used in advertising or otherwise to promote the sale, use or other
dealings in these Data Files or Software without prior written
authorization of the copyright holder.

SPDX-License-Identifier: Unicode-3.0
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

CLDR_VERSION: Final = "49.0.0"
CLDR_SOURCE_SHA256: Final[Mapping[str, str]] = MappingProxyType(
    {
        "LICENSE": ("220ba0e1c43b99530d2d5bdb892a99dca0989414f51ab695ecd90163eaa1ec3b"),
        "cldr-json/cldr-core/availableLocales.json": (
            "f96e42e059182a3ae1329f7e5d380442e84753c2a2c12119cc1c5c468ff6f620"
        ),
        "cldr-json/cldr-core/defaultContent.json": (
            "4e832b82e71024d89b326f8a901460e5a86242061b129470a73289b41301128e"
        ),
    }
)

# Canonical BCP-47 tags from CLDR availableLocales + defaultContent,
# grouped by base language subtag (e.g. zh and yue stay separate).
CLDR_LOCALES_BY_LANGUAGE: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {
        "ady": (
            "ady",
            "ady-JO",
            "ady-RU",
            "ady-TR",
        ),
        "af": (
            "af",
            "af-NA",
            "af-ZA",
        ),
        "agq": (
            "agq",
            "agq-CM",
        ),
        "ak": (
            "ak",
            "ak-GH",
        ),
        "am": (
            "am",
            "am-ET",
        ),
        "ar": (
            "ar",
            "ar-001",
            "ar-AE",
            "ar-BH",
            "ar-DJ",
            "ar-DZ",
            "ar-EG",
            "ar-EH",
            "ar-ER",
            "ar-IL",
            "ar-IQ",
            "ar-JO",
            "ar-KM",
            "ar-KW",
            "ar-LB",
            "ar-LY",
            "ar-MA",
            "ar-MR",
            "ar-OM",
            "ar-PS",
            "ar-QA",
            "ar-SA",
            "ar-SD",
            "ar-SO",
            "ar-SS",
            "ar-SY",
            "ar-TD",
            "ar-TN",
            "ar-YE",
        ),
        "as": (
            "as",
            "as-IN",
        ),
        "asa": (
            "asa",
            "asa-TZ",
        ),
        "ast": (
            "ast",
            "ast-ES",
        ),
        "az": (
            "az",
            "az-Cyrl",
            "az-Cyrl-AZ",
            "az-Latn",
            "az-Latn-AZ",
        ),
        "ba": (
            "ba",
            "ba-RU",
        ),
        "bal": (
            "bal",
            "bal-Latn",
            "bal-Latn-PK",
        ),
        "bas": (
            "bas",
            "bas-CM",
        ),
        "be": (
            "be",
            "be-BY",
            "be-tarask",
        ),
        "bem": (
            "bem",
            "bem-ZM",
        ),
        "bez": (
            "bez",
            "bez-TZ",
        ),
        "bg": (
            "bg",
            "bg-BG",
        ),
        "bgc": (
            "bgc",
            "bgc-IN",
        ),
        "bho": (
            "bho",
            "bho-IN",
        ),
        "blo": (
            "blo",
            "blo-BJ",
        ),
        "bm": (
            "bm",
            "bm-ML",
        ),
        "bn": (
            "bn",
            "bn-BD",
            "bn-IN",
        ),
        "bo": (
            "bo",
            "bo-CN",
            "bo-IN",
        ),
        "br": (
            "br",
            "br-FR",
        ),
        "brx": (
            "brx",
            "brx-IN",
        ),
        "bs": (
            "bs",
            "bs-Cyrl",
            "bs-Cyrl-BA",
            "bs-Latn",
            "bs-Latn-BA",
        ),
        "bua": (
            "bua",
            "bua-RU",
        ),
        "ca": (
            "ca",
            "ca-AD",
            "ca-ES",
            "ca-ES-valencia",
            "ca-FR",
            "ca-IT",
        ),
        "ccp": (
            "ccp",
            "ccp-BD",
            "ccp-IN",
        ),
        "ce": (
            "ce",
            "ce-RU",
        ),
        "ceb": (
            "ceb",
            "ceb-PH",
        ),
        "cgg": (
            "cgg",
            "cgg-UG",
        ),
        "chr": (
            "chr",
            "chr-US",
        ),
        "ckb": (
            "ckb",
            "ckb-IQ",
            "ckb-IR",
        ),
        "cop": (
            "cop",
            "cop-EG",
        ),
        "cs": (
            "cs",
            "cs-CZ",
        ),
        "csw": (
            "csw",
            "csw-CA",
        ),
        "cv": (
            "cv",
            "cv-RU",
        ),
        "cy": (
            "cy",
            "cy-GB",
        ),
        "da": (
            "da",
            "da-DK",
            "da-GL",
        ),
        "dav": (
            "dav",
            "dav-KE",
        ),
        "de": (
            "de",
            "de-AT",
            "de-BE",
            "de-CH",
            "de-DE",
            "de-IT",
            "de-LI",
            "de-LU",
        ),
        "dje": (
            "dje",
            "dje-NE",
        ),
        "doi": (
            "doi",
            "doi-IN",
        ),
        "dsb": (
            "dsb",
            "dsb-DE",
        ),
        "dua": (
            "dua",
            "dua-CM",
        ),
        "dyo": (
            "dyo",
            "dyo-SN",
        ),
        "dz": (
            "dz",
            "dz-BT",
        ),
        "ebu": (
            "ebu",
            "ebu-KE",
        ),
        "ee": (
            "ee",
            "ee-GH",
            "ee-TG",
        ),
        "el": (
            "el",
            "el-CY",
            "el-GR",
            "el-polyton",
        ),
        "en": (
            "en",
            "en-001",
            "en-150",
            "en-AE",
            "en-AG",
            "en-AI",
            "en-AS",
            "en-AT",
            "en-AU",
            "en-BB",
            "en-BE",
            "en-BI",
            "en-BM",
            "en-BS",
            "en-BW",
            "en-BZ",
            "en-CA",
            "en-CC",
            "en-CH",
            "en-CK",
            "en-CM",
            "en-CX",
            "en-CY",
            "en-CZ",
            "en-DE",
            "en-DG",
            "en-DK",
            "en-DM",
            "en-EE",
            "en-ER",
            "en-ES",
            "en-FI",
            "en-FJ",
            "en-FK",
            "en-FM",
            "en-FR",
            "en-GB",
            "en-GD",
            "en-GE",
            "en-GG",
            "en-GH",
            "en-GI",
            "en-GM",
            "en-GS",
            "en-GU",
            "en-GY",
            "en-HK",
            "en-HU",
            "en-ID",
            "en-IE",
            "en-IL",
            "en-IM",
            "en-IN",
            "en-IO",
            "en-IT",
            "en-JE",
            "en-JM",
            "en-JP",
            "en-KE",
            "en-KI",
            "en-KN",
            "en-KY",
            "en-LC",
            "en-LR",
            "en-LS",
            "en-LT",
            "en-LV",
            "en-MG",
            "en-MH",
            "en-MO",
            "en-MP",
            "en-MS",
            "en-MT",
            "en-MU",
            "en-MV",
            "en-MW",
            "en-MY",
            "en-NA",
            "en-NF",
            "en-NG",
            "en-NL",
            "en-NO",
            "en-NR",
            "en-NU",
            "en-NZ",
            "en-PG",
            "en-PH",
            "en-PK",
            "en-PL",
            "en-PN",
            "en-PR",
            "en-PT",
            "en-PW",
            "en-RO",
            "en-RW",
            "en-SB",
            "en-SC",
            "en-SD",
            "en-SE",
            "en-SG",
            "en-SH",
            "en-SI",
            "en-SK",
            "en-SL",
            "en-SS",
            "en-SX",
            "en-SZ",
            "en-TC",
            "en-TK",
            "en-TO",
            "en-TT",
            "en-TV",
            "en-TZ",
            "en-UA",
            "en-UG",
            "en-UM",
            "en-US",
            "en-VC",
            "en-VG",
            "en-VI",
            "en-VU",
            "en-WS",
            "en-ZA",
            "en-ZM",
            "en-ZW",
        ),
        "eo": (
            "eo",
            "eo-001",
        ),
        "es": (
            "es",
            "es-419",
            "es-AR",
            "es-BO",
            "es-BR",
            "es-BZ",
            "es-CL",
            "es-CO",
            "es-CR",
            "es-CU",
            "es-DO",
            "es-EA",
            "es-EC",
            "es-ES",
            "es-GQ",
            "es-GT",
            "es-HN",
            "es-IC",
            "es-MX",
            "es-NI",
            "es-PA",
            "es-PE",
            "es-PH",
            "es-PR",
            "es-PY",
            "es-SV",
            "es-US",
            "es-UY",
            "es-VE",
        ),
        "et": (
            "et",
            "et-EE",
        ),
        "eu": (
            "eu",
            "eu-ES",
        ),
        "ewo": (
            "ewo",
            "ewo-CM",
        ),
        "fa": (
            "fa",
            "fa-AF",
            "fa-IR",
        ),
        "ff": (
            "ff",
            "ff-Adlm",
            "ff-Adlm-BF",
            "ff-Adlm-CM",
            "ff-Adlm-GH",
            "ff-Adlm-GM",
            "ff-Adlm-GN",
            "ff-Adlm-GW",
            "ff-Adlm-LR",
            "ff-Adlm-MR",
            "ff-Adlm-NE",
            "ff-Adlm-NG",
            "ff-Adlm-SL",
            "ff-Adlm-SN",
            "ff-Latn",
            "ff-Latn-BF",
            "ff-Latn-CM",
            "ff-Latn-GH",
            "ff-Latn-GM",
            "ff-Latn-GN",
            "ff-Latn-GW",
            "ff-Latn-LR",
            "ff-Latn-MR",
            "ff-Latn-NE",
            "ff-Latn-NG",
            "ff-Latn-SL",
            "ff-Latn-SN",
        ),
        "fi": (
            "fi",
            "fi-FI",
        ),
        "fil": (
            "fil",
            "fil-PH",
        ),
        "fo": (
            "fo",
            "fo-DK",
            "fo-FO",
        ),
        "fr": (
            "fr",
            "fr-BE",
            "fr-BF",
            "fr-BI",
            "fr-BJ",
            "fr-BL",
            "fr-CA",
            "fr-CD",
            "fr-CF",
            "fr-CG",
            "fr-CH",
            "fr-CI",
            "fr-CM",
            "fr-DJ",
            "fr-DZ",
            "fr-FR",
            "fr-GA",
            "fr-GF",
            "fr-GN",
            "fr-GP",
            "fr-GQ",
            "fr-HT",
            "fr-KM",
            "fr-LU",
            "fr-MA",
            "fr-MC",
            "fr-MF",
            "fr-MG",
            "fr-ML",
            "fr-MQ",
            "fr-MR",
            "fr-MU",
            "fr-NC",
            "fr-NE",
            "fr-PF",
            "fr-PM",
            "fr-RE",
            "fr-RW",
            "fr-SC",
            "fr-SN",
            "fr-SY",
            "fr-TD",
            "fr-TG",
            "fr-TN",
            "fr-VU",
            "fr-WF",
            "fr-YT",
        ),
        "fur": (
            "fur",
            "fur-IT",
        ),
        "fy": (
            "fy",
            "fy-NL",
        ),
        "ga": (
            "ga",
            "ga-GB",
            "ga-IE",
        ),
        "gaa": (
            "gaa",
            "gaa-GH",
        ),
        "gd": (
            "gd",
            "gd-GB",
        ),
        "gl": (
            "gl",
            "gl-ES",
        ),
        "gsw": (
            "gsw",
            "gsw-CH",
            "gsw-FR",
            "gsw-LI",
        ),
        "gu": (
            "gu",
            "gu-IN",
        ),
        "guz": (
            "guz",
            "guz-KE",
        ),
        "gv": (
            "gv",
            "gv-IM",
        ),
        "ha": (
            "ha",
            "ha-GH",
            "ha-NE",
            "ha-NG",
        ),
        "haw": (
            "haw",
            "haw-US",
        ),
        "he": (
            "he",
            "he-IL",
        ),
        "hi": (
            "hi",
            "hi-IN",
            "hi-Latn",
            "hi-Latn-IN",
        ),
        "hr": (
            "hr",
            "hr-BA",
            "hr-HR",
        ),
        "hsb": (
            "hsb",
            "hsb-DE",
        ),
        "hu": (
            "hu",
            "hu-HU",
        ),
        "hy": (
            "hy",
            "hy-AM",
        ),
        "ia": (
            "ia",
            "ia-001",
        ),
        "id": (
            "id",
            "id-ID",
        ),
        "ie": (
            "ie",
            "ie-EE",
        ),
        "ig": (
            "ig",
            "ig-NG",
        ),
        "ii": (
            "ii",
            "ii-CN",
        ),
        "is": (
            "is",
            "is-IS",
        ),
        "it": (
            "it",
            "it-CH",
            "it-IT",
            "it-SM",
            "it-VA",
        ),
        "ja": (
            "ja",
            "ja-JP",
        ),
        "jgo": (
            "jgo",
            "jgo-CM",
        ),
        "jmc": (
            "jmc",
            "jmc-TZ",
        ),
        "jv": (
            "jv",
            "jv-ID",
        ),
        "ka": (
            "ka",
            "ka-GE",
        ),
        "kab": (
            "kab",
            "kab-DZ",
        ),
        "kam": (
            "kam",
            "kam-KE",
        ),
        "kbd": (
            "kbd",
            "kbd-RU",
            "kbd-TR",
        ),
        "kde": (
            "kde",
            "kde-TZ",
        ),
        "kea": (
            "kea",
            "kea-CV",
        ),
        "kek": (
            "kek",
            "kek-GT",
        ),
        "kgp": (
            "kgp",
            "kgp-BR",
        ),
        "khq": (
            "khq",
            "khq-ML",
        ),
        "ki": (
            "ki",
            "ki-KE",
        ),
        "kk": (
            "kk",
            "kk-Arab",
            "kk-Arab-CN",
            "kk-Cyrl",
            "kk-Cyrl-KZ",
            "kk-KZ",
        ),
        "kkj": (
            "kkj",
            "kkj-CM",
        ),
        "kl": (
            "kl",
            "kl-GL",
        ),
        "kln": (
            "kln",
            "kln-KE",
        ),
        "km": (
            "km",
            "km-KH",
        ),
        "kn": (
            "kn",
            "kn-IN",
        ),
        "ko": (
            "ko",
            "ko-CN",
            "ko-KP",
            "ko-KR",
        ),
        "kok": (
            "kok",
            "kok-Deva",
            "kok-Deva-IN",
            "kok-Latn",
            "kok-Latn-IN",
        ),
        "ks": (
            "ks",
            "ks-Arab",
            "ks-Arab-IN",
            "ks-Deva",
            "ks-Deva-IN",
        ),
        "ksb": (
            "ksb",
            "ksb-TZ",
        ),
        "ksf": (
            "ksf",
            "ksf-CM",
        ),
        "ksh": (
            "ksh",
            "ksh-DE",
        ),
        "ku": (
            "ku",
            "ku-Latn",
            "ku-Latn-IQ",
            "ku-Latn-SY",
            "ku-Latn-TR",
            "ku-TR",
        ),
        "kw": (
            "kw",
            "kw-GB",
        ),
        "kxv": (
            "kxv",
            "kxv-Deva",
            "kxv-Deva-IN",
            "kxv-Latn",
            "kxv-Latn-IN",
            "kxv-Orya",
            "kxv-Orya-IN",
            "kxv-Telu",
            "kxv-Telu-IN",
        ),
        "ky": (
            "ky",
            "ky-KG",
        ),
        "lag": (
            "lag",
            "lag-TZ",
        ),
        "lb": (
            "lb",
            "lb-LU",
        ),
        "lg": (
            "lg",
            "lg-UG",
        ),
        "lij": (
            "lij",
            "lij-IT",
        ),
        "lkt": (
            "lkt",
            "lkt-US",
        ),
        "lld": (
            "lld",
            "lld-IT",
        ),
        "lmo": (
            "lmo",
            "lmo-IT",
        ),
        "ln": (
            "ln",
            "ln-AO",
            "ln-CD",
            "ln-CF",
            "ln-CG",
        ),
        "lo": (
            "lo",
            "lo-LA",
        ),
        "lrc": (
            "lrc",
            "lrc-IQ",
            "lrc-IR",
        ),
        "lt": (
            "lt",
            "lt-LT",
        ),
        "lu": (
            "lu",
            "lu-CD",
        ),
        "luo": (
            "luo",
            "luo-KE",
        ),
        "luy": (
            "luy",
            "luy-KE",
        ),
        "lv": (
            "lv",
            "lv-LV",
        ),
        "mai": (
            "mai",
            "mai-IN",
        ),
        "mas": (
            "mas",
            "mas-KE",
            "mas-TZ",
        ),
        "mer": (
            "mer",
            "mer-KE",
        ),
        "mfe": (
            "mfe",
            "mfe-MU",
        ),
        "mg": (
            "mg",
            "mg-MG",
        ),
        "mgh": (
            "mgh",
            "mgh-MZ",
        ),
        "mgo": (
            "mgo",
            "mgo-CM",
        ),
        "mi": (
            "mi",
            "mi-NZ",
        ),
        "mk": (
            "mk",
            "mk-MK",
        ),
        "ml": (
            "ml",
            "ml-IN",
        ),
        "mn": (
            "mn",
            "mn-MN",
        ),
        "mni": (
            "mni",
            "mni-Beng",
            "mni-Beng-IN",
        ),
        "mr": (
            "mr",
            "mr-IN",
        ),
        "ms": (
            "ms",
            "ms-BN",
            "ms-ID",
            "ms-MY",
            "ms-SG",
        ),
        "mt": (
            "mt",
            "mt-MT",
        ),
        "mua": (
            "mua",
            "mua-CM",
        ),
        "my": (
            "my",
            "my-MM",
        ),
        "mzn": (
            "mzn",
            "mzn-IR",
        ),
        "naq": (
            "naq",
            "naq-NA",
        ),
        "nb": (
            "nb",
            "nb-NO",
            "nb-SJ",
        ),
        "nd": (
            "nd",
            "nd-ZW",
        ),
        "nds": (
            "nds",
            "nds-DE",
            "nds-NL",
        ),
        "ne": (
            "ne",
            "ne-IN",
            "ne-NP",
        ),
        "nl": (
            "nl",
            "nl-AW",
            "nl-BE",
            "nl-BQ",
            "nl-CW",
            "nl-NL",
            "nl-SR",
            "nl-SX",
        ),
        "nmg": (
            "nmg",
            "nmg-CM",
        ),
        "nn": (
            "nn",
            "nn-NO",
        ),
        "nnh": (
            "nnh",
            "nnh-CM",
        ),
        "no": ("no",),
        "nqo": (
            "nqo",
            "nqo-GN",
        ),
        "nso": (
            "nso",
            "nso-ZA",
        ),
        "nus": (
            "nus",
            "nus-SS",
        ),
        "nyn": (
            "nyn",
            "nyn-UG",
        ),
        "oc": (
            "oc",
            "oc-ES",
            "oc-FR",
        ),
        "om": (
            "om",
            "om-ET",
            "om-KE",
        ),
        "or": (
            "or",
            "or-IN",
        ),
        "os": (
            "os",
            "os-GE",
            "os-RU",
        ),
        "pa": (
            "pa",
            "pa-Arab",
            "pa-Arab-PK",
            "pa-Guru",
            "pa-Guru-IN",
        ),
        "pcm": (
            "pcm",
            "pcm-NG",
        ),
        "pl": (
            "pl",
            "pl-PL",
        ),
        "pms": (
            "pms",
            "pms-IT",
        ),
        "prg": (
            "prg",
            "prg-PL",
        ),
        "ps": (
            "ps",
            "ps-AF",
            "ps-PK",
        ),
        "pt": (
            "pt",
            "pt-AO",
            "pt-BR",
            "pt-CH",
            "pt-CV",
            "pt-GQ",
            "pt-GW",
            "pt-LU",
            "pt-MO",
            "pt-MZ",
            "pt-PT",
            "pt-ST",
            "pt-TL",
        ),
        "qu": (
            "qu",
            "qu-BO",
            "qu-EC",
            "qu-PE",
        ),
        "quc": (
            "quc",
            "quc-GT",
        ),
        "raj": (
            "raj",
            "raj-IN",
        ),
        "rm": (
            "rm",
            "rm-CH",
        ),
        "rn": (
            "rn",
            "rn-BI",
        ),
        "ro": (
            "ro",
            "ro-MD",
            "ro-RO",
        ),
        "rof": (
            "rof",
            "rof-TZ",
        ),
        "ru": (
            "ru",
            "ru-BY",
            "ru-KG",
            "ru-KZ",
            "ru-MD",
            "ru-RU",
            "ru-UA",
        ),
        "rw": (
            "rw",
            "rw-RW",
        ),
        "rwk": (
            "rwk",
            "rwk-TZ",
        ),
        "sa": (
            "sa",
            "sa-IN",
        ),
        "sah": (
            "sah",
            "sah-RU",
        ),
        "saq": (
            "saq",
            "saq-KE",
        ),
        "sat": (
            "sat",
            "sat-Olck",
            "sat-Olck-IN",
        ),
        "sbp": (
            "sbp",
            "sbp-TZ",
        ),
        "sc": (
            "sc",
            "sc-IT",
        ),
        "scn": (
            "scn",
            "scn-IT",
        ),
        "sd": (
            "sd",
            "sd-Arab",
            "sd-Arab-PK",
            "sd-Deva",
            "sd-Deva-IN",
        ),
        "se": (
            "se",
            "se-FI",
            "se-NO",
            "se-SE",
        ),
        "seh": (
            "seh",
            "seh-MZ",
        ),
        "ses": (
            "ses",
            "ses-ML",
        ),
        "sg": (
            "sg",
            "sg-CF",
        ),
        "shi": (
            "shi",
            "shi-Latn",
            "shi-Latn-MA",
            "shi-Tfng",
            "shi-Tfng-MA",
        ),
        "shn": (
            "shn",
            "shn-MM",
            "shn-TH",
        ),
        "si": (
            "si",
            "si-LK",
        ),
        "sk": (
            "sk",
            "sk-SK",
        ),
        "sl": (
            "sl",
            "sl-SI",
        ),
        "smn": (
            "smn",
            "smn-FI",
        ),
        "sn": (
            "sn",
            "sn-ZW",
        ),
        "so": (
            "so",
            "so-DJ",
            "so-ET",
            "so-KE",
            "so-SO",
        ),
        "sq": (
            "sq",
            "sq-AL",
            "sq-MK",
            "sq-XK",
        ),
        "sr": (
            "sr",
            "sr-Cyrl",
            "sr-Cyrl-BA",
            "sr-Cyrl-ME",
            "sr-Cyrl-RS",
            "sr-Cyrl-XK",
            "sr-Latn",
            "sr-Latn-BA",
            "sr-Latn-ME",
            "sr-Latn-RS",
            "sr-Latn-XK",
        ),
        "st": (
            "st",
            "st-LS",
            "st-ZA",
        ),
        "su": (
            "su",
            "su-Latn",
            "su-Latn-ID",
        ),
        "suz": (
            "suz",
            "suz-Sunu",
            "suz-Sunu-NP",
        ),
        "sv": (
            "sv",
            "sv-AX",
            "sv-FI",
            "sv-SE",
        ),
        "sw": (
            "sw",
            "sw-CD",
            "sw-KE",
            "sw-TZ",
            "sw-UG",
        ),
        "syr": (
            "syr",
            "syr-IQ",
            "syr-SY",
        ),
        "szl": (
            "szl",
            "szl-PL",
        ),
        "ta": (
            "ta",
            "ta-IN",
            "ta-LK",
            "ta-MY",
            "ta-SG",
        ),
        "te": (
            "te",
            "te-IN",
        ),
        "teo": (
            "teo",
            "teo-KE",
            "teo-UG",
        ),
        "tg": (
            "tg",
            "tg-TJ",
        ),
        "th": (
            "th",
            "th-TH",
        ),
        "ti": (
            "ti",
            "ti-ER",
            "ti-ET",
        ),
        "tk": (
            "tk",
            "tk-TM",
        ),
        "tn": (
            "tn",
            "tn-BW",
            "tn-ZA",
        ),
        "to": (
            "to",
            "to-TO",
        ),
        "tok": (
            "tok",
            "tok-001",
        ),
        "tr": (
            "tr",
            "tr-CY",
            "tr-TR",
        ),
        "tt": (
            "tt",
            "tt-RU",
        ),
        "twq": (
            "twq",
            "twq-NE",
        ),
        "tyv": (
            "tyv",
            "tyv-RU",
        ),
        "tzm": (
            "tzm",
            "tzm-MA",
        ),
        "ug": (
            "ug",
            "ug-CN",
        ),
        "uk": (
            "uk",
            "uk-UA",
        ),
        "ur": (
            "ur",
            "ur-IN",
            "ur-PK",
        ),
        "uz": (
            "uz",
            "uz-Arab",
            "uz-Arab-AF",
            "uz-Cyrl",
            "uz-Cyrl-UZ",
            "uz-Latn",
            "uz-Latn-UZ",
        ),
        "vai": (
            "vai",
            "vai-Latn",
            "vai-Latn-LR",
            "vai-Vaii",
            "vai-Vaii-LR",
        ),
        "vec": (
            "vec",
            "vec-IT",
        ),
        "vi": (
            "vi",
            "vi-VN",
        ),
        "vmw": (
            "vmw",
            "vmw-MZ",
        ),
        "vun": (
            "vun",
            "vun-TZ",
        ),
        "wae": (
            "wae",
            "wae-CH",
        ),
        "wo": (
            "wo",
            "wo-SN",
        ),
        "xh": (
            "xh",
            "xh-ZA",
        ),
        "xnr": (
            "xnr",
            "xnr-IN",
        ),
        "xog": (
            "xog",
            "xog-UG",
        ),
        "yav": (
            "yav",
            "yav-CM",
        ),
        "yi": (
            "yi",
            "yi-UA",
        ),
        "yo": (
            "yo",
            "yo-BJ",
            "yo-NG",
        ),
        "yrl": (
            "yrl",
            "yrl-BR",
            "yrl-CO",
            "yrl-VE",
        ),
        "yue": (
            "yue",
            "yue-Hans",
            "yue-Hans-CN",
            "yue-Hant",
            "yue-Hant-CN",
            "yue-Hant-HK",
            "yue-Hant-MO",
        ),
        "za": (
            "za",
            "za-CN",
        ),
        "zgh": (
            "zgh",
            "zgh-MA",
        ),
        "zh": (
            "zh",
            "zh-Hans",
            "zh-Hans-CN",
            "zh-Hans-HK",
            "zh-Hans-MO",
            "zh-Hans-MY",
            "zh-Hans-SG",
            "zh-Hant",
            "zh-Hant-HK",
            "zh-Hant-MO",
            "zh-Hant-MY",
            "zh-Hant-TW",
        ),
        "zu": (
            "zu",
            "zu-ZA",
        ),
    }
)

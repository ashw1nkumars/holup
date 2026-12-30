"""SPDX license ids, for the `license.id` field of a CycloneDX BOM.

CycloneDX checks `license.id` against the SPDX list, case-sensitively, so a value is mapped to
the canonical spelling only when it is one of those ids.
"""

import re
from functools import cache
from importlib import resources


@cache
def _canonical() -> dict[str, str]:
    text = resources.files("holup").joinpath("spdx_ids.txt").read_text(encoding="utf-8")
    return {line.lower(): line for line in text.splitlines() if line}


def spdx_id(value: str) -> str | None:
    """The canonical SPDX id for `value`, ignoring case, or None if it is not exactly one."""
    return _canonical().get(value.lower())


_GNU = re.compile(r"((?:a|l)?gpl-\d\.\d)(\+)?")


def normalize_license(value: str) -> str:
    """A comparison key for a license id: SPDX spelling, lowercase, deprecated GNU ids resolved.

    `GPL-3.0` and `GPL-3.0+` are deprecated SPDX ids for `GPL-3.0-only` and `GPL-3.0-or-later`.
    Anything that is not an SPDX id is only trimmed and lowercased.
    """
    text = (spdx_id(value.strip()) or value.strip()).lower()
    match = _GNU.fullmatch(text)
    if match:
        return match.group(1) + ("-or-later" if match.group(2) else "-only")
    return text

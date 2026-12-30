"""SPDX license ids, for the `license.id` field of a CycloneDX BOM.

CycloneDX checks `license.id` against the SPDX list, case-sensitively, so a value is mapped to
the canonical spelling only when it is one of those ids.
"""

from functools import cache
from importlib import resources


@cache
def _canonical() -> dict[str, str]:
    text = resources.files("holup").joinpath("spdx_ids.txt").read_text(encoding="utf-8")
    return {line.lower(): line for line in text.splitlines() if line}


def spdx_id(value: str) -> str | None:
    """The canonical SPDX id for `value`, ignoring case, or None if it is not exactly one."""
    return _canonical().get(value.lower())

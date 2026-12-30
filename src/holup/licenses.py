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


# ---------------------------------------------------------------------------------------------
# Comparing the licenses a GGUF, a model card and a base model state.
#
# Hugging Face card licenses are lowercase SPDX-like ids ("apache-2.0") plus ids for custom
# licenses ("llama3.1", "gemma") and "other", which a card pairs with `license_name`. A key is the
# comparison form: an SPDX or Hugging Face id, a family such as "llama3.1", "other" for a custom
# license that is not named, or "custom:NAME" for one that is named but not known here.

OTHER = "other"
PERMISSIVE = frozenset(
    {
        "mit",
        "apache-2.0",
        "bsd",
        "bsd-2-clause",
        "bsd-3-clause",
        "bsd-3-clause-clear",
        "isc",
        "unlicense",
        "cc0-1.0",
        "cc-by-4.0",
        "cc-by-3.0",
        "zlib",
        "bsl-1.0",
        "afl-3.0",
        "ms-pl",
        "ncsa",
        "postgresql",
        "wtfpl",
        "artistic-2.0",
        "ecl-2.0",
        "mit-0",
        "openmdw-1.0",
        "openmdw-1.1",
    }
)
_COPYLEFT = re.compile(
    r"(a|l)?gpl(-.*)?|mpl-.*|epl-.*|eupl-.*|osl-.*|cc-by-sa-.*|odbl|cdla-sharing-.*|gfdl.*"
)
_NONCOMMERCIAL = re.compile(
    r"cc-by-nc.*|.*-nc(-.*)?|.*non-?commercial.*|.*research.*|polyform-.*|bsl-1\.1|busl-1\.1"
    r"|sspl-.*|elastic-.*"
)
_NAMED_FAMILIES = (
    (re.compile(r"llama-?(\d(?:\.\d+)?)(?!\d)"), "llama{}"),
    (re.compile(r"llama-?4"), "llama4"),
    (re.compile(r"gemma"), "gemma"),
    (re.compile(r"qwen-?research|tongyi-?qianwen-?research"), "qwen-research"),
    (re.compile(r"qwen|tongyi-?qianwen"), "qwen"),
    (re.compile(r"deepseek"), "deepseek"),
    (re.compile(r"(?:creativeml-)?openrail\+\+"), "openrail++"),
    (re.compile(r"(?:\w+-)*openrail(?:-\w+)?"), "openrail"),
    (re.compile(r"mnpl|mistral-?research"), "mistral-research"),
    (re.compile(r"mrl"), "mistral-research"),
    (re.compile(r"cc-by-nc-sa-?(\d\.\d)"), "cc-by-nc-sa-{}"),
    (re.compile(r"nvidia-open-model|nvidia-.*"), "nvidia"),
    (re.compile(r"falcon-?(llm)?"), "falcon"),
    (re.compile(r"minimax"), "minimax"),
    (re.compile(r"glm-?4?"), "glm"),
)
_ALIASES = {
    "apache": "apache-2.0",
    "apache2": "apache-2.0",
    "apache-2": "apache-2.0",
    "apache2.0": "apache-2.0",
    "apache-license-2.0": "apache-2.0",
    "mit-license": "mit",
    "bsd-3": "bsd-3-clause",
    "bsd-2": "bsd-2-clause",
    "gpl": "gpl-3.0-only",
    "gpl3": "gpl-3.0-only",
    "agpl": "agpl-3.0-only",
    "lgpl": "lgpl-3.0-only",
    "cc-by-nc": "cc-by-nc-4.0",
    "cc-by": "cc-by-4.0",
    "cc-by-sa": "cc-by-sa-4.0",
    "cc0": "cc0-1.0",
}
_NOISE = re.compile(r"\b(the|license|licence|licenses|agreement|terms|of|use|community|version)\b")
_UNKNOWN = frozenset({"", "unknown", "none", "n/a", "na", "noassertion", "unlicensed"})
_SPLIT = re.compile(r"\s+(?:or|and)\s+", re.IGNORECASE)


def _slug(text: str) -> str:
    lowered = text.strip().lower()
    return re.sub(r"[^a-z0-9.+]+", "-", lowered).strip("-")


def license_key(value: str, name: str | None = None) -> str | None:
    """The comparison key of one license id, or None when it says nothing (empty, "unknown").

    "other" is resolved through `name` when that names a known family, else it stays "other"
    (or "custom:NAME" when a name is given).
    """
    slug = _slug(value)
    if slug in _UNKNOWN:
        return None
    if slug == OTHER or slug.startswith("other-"):
        named = _slug(name) if name else ""
        if not named or named in _UNKNOWN:
            return OTHER
        resolved = _resolve(named)
        return resolved if resolved is not None else f"custom:{named[:64]}"
    return _resolve(slug) or slug


def _resolve(slug: str) -> str | None:
    """A family or SPDX key for a slug that names a license, or None."""
    if slug in _ALIASES:
        return _ALIASES[slug]
    canonical = normalize_license(slug)
    if canonical in PERMISSIVE or _COPYLEFT.fullmatch(canonical):
        return canonical
    spdx = spdx_id(slug)
    if spdx is not None:
        return normalize_license(spdx)
    bare = _slug(_NOISE.sub(" ", slug.replace("-", " ")))
    for pattern, key in _NAMED_FAMILIES:
        match = pattern.search(slug) or pattern.search(bare)
        if match:
            return key.format(*match.groups()) if "{" in key else key
    return _ALIASES.get(bare) or (normalize_license(bare) if spdx_id(bare) else None)


def license_keys(
    value: str | list[str] | tuple[str, ...], name: str | None = None
) -> frozenset[str]:
    """Keys for a license field: one id, an SPDX expression (`A OR B`) or a list of ids."""
    items = [value] if isinstance(value, str) else list(value)
    keys: set[str] = set()
    for item in items:
        for part in _SPLIT.split(item.strip().strip("()")):
            key = license_key(part.strip("() "), name)
            if key is not None:
                keys.add(key)
    return frozenset(keys)


def is_custom(key: str) -> bool:
    return key == OTHER or key.startswith("custom:")


def license_class(key: str) -> str:
    """permissive, copyleft, restricted (a custom or non-commercial license) or unknown."""
    if key in PERMISSIVE:
        return "permissive"
    if _COPYLEFT.fullmatch(key) and not key.startswith("cc-by-nc"):
        return "copyleft"
    if key in ("openrail", "openrail++") or _NONCOMMERCIAL.fullmatch(key) or is_custom(key):
        return "restricted"
    if any(p.fullmatch(key) for p, _ in _NAMED_FAMILIES):
        return "restricted"
    return "restricted" if key.startswith(("llama", "gemma", "qwen")) else "unknown"


def licenses_agree(a: frozenset[str], b: frozenset[str]) -> bool:
    """True when two license statements can be the same license.

    Any shared key agrees. An unnamed or unrecognized custom license agrees with any other custom
    or non-commercial license, because the name alone cannot tell them apart.
    """
    if a & b:
        return True
    return any(
        (is_custom(x) and license_class(y) == "restricted")
        or (is_custom(y) and license_class(x) == "restricted")
        for x in a
        for y in b
    )

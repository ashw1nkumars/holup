"""The known-bad list: SHA-256 values of whole files, chat templates and unclaimed byte regions.

holup ships no list. You keep one (or take one from someone you trust) and pass it with
`--known-bad FILE`, or name it in the policy as `known-bad = "FILE"`. A file is TOML or JSON
(chosen by the extension) with `version = 1` and a list of indicators:

    version = 1
    name = "my list"                 # optional
    [[indicators]]
    kind = "template"                # file, template or region
    sha256 = "64 hex digits"
    description = "what it is"
    reference = "where it was reported"   # a URL or an advisory id
    normalized = false               # template only: match ignoring layout, see below

`file`: SHA-256 of the whole file. `template`: SHA-256 of one chat template's text, as UTF-8
(`normalized = true` hashes the text with indentation, blank lines, line endings and runs of
spaces folded away, see `holup.fingerprints.fingerprint`). `region`: SHA-256 of a byte range
the GGUF structure does not account for, from its first to its last byte; a region that
starts with zero padding also matches with the padding removed. Unknown keys are errors.
"""

import json
import re
import tomllib
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from holup.fingerprints import fingerprint, sha256_text
from holup.ggml_types import tensor_nbytes
from holup.gguf import GGUFFile

FILE, TEMPLATE, REGION = "file", "template", "region"
KINDS = (FILE, TEMPLATE, REGION)
VERSION = 1
MAX_LIST_BYTES = 32 << 20
MAX_INDICATORS = 200_000
MAX_DESCRIPTION = 300
MAX_REFERENCE = 500
LIST_KEYS = ("version", "name", "indicators")
INDICATOR_KEYS = ("kind", "sha256", "description", "reference", "normalized")
MAX_REGION_BYTES = 64 << 20  # the largest region that is read and hashed
_SHA256 = re.compile(r"[0-9a-fA-F]{64}")


class KnownBadError(ValueError):
    """The list is unreadable or invalid. The message names the file and the entry."""


@dataclass(frozen=True)
class Indicator:
    kind: str
    sha256: str  # lowercase hex
    description: str
    reference: str
    normalized: bool = False


@dataclass(frozen=True)
class KnownBad:
    origin: str
    name: str = ""
    indicators: tuple[Indicator, ...] = ()
    files: dict[str, Indicator] = field(default_factory=dict)
    templates: dict[str, Indicator] = field(default_factory=dict)
    templates_normalized: dict[str, Indicator] = field(default_factory=dict)
    regions: dict[str, Indicator] = field(default_factory=dict)

    @property
    def empty(self) -> bool:
        return not self.indicators


def _parse_indicator(origin: str, number: int, item: object) -> Indicator:
    where = f"{origin}: indicators[{number}]"
    if not isinstance(item, dict):
        raise KnownBadError(f"{where}: expected a table")
    for key in item:
        if key not in INDICATOR_KEYS:
            raise KnownBadError(
                f"{where}: unknown key {key!r} (known: {', '.join(INDICATOR_KEYS)})"
            )
    kind = item.get("kind")
    if kind not in KINDS:
        raise KnownBadError(f"{where}.kind: expected one of {', '.join(KINDS)}")
    digest = item.get("sha256")
    if not isinstance(digest, str) or not _SHA256.fullmatch(digest.strip()):
        raise KnownBadError(f"{where}.sha256: expected 64 hexadecimal digits")
    texts: list[str] = []
    for key, limit in (("description", MAX_DESCRIPTION), ("reference", MAX_REFERENCE)):
        value = item.get(key)
        if not isinstance(value, str) or not value.strip():
            raise KnownBadError(f"{where}.{key}: expected a non-empty string")
        if len(value) > limit:
            raise KnownBadError(f"{where}.{key}: longer than {limit} characters")
        texts.append(value.strip())
    normalized = item.get("normalized", False)
    if not isinstance(normalized, bool):
        raise KnownBadError(f"{where}.normalized: expected true or false")
    if normalized and kind != TEMPLATE:
        raise KnownBadError(f"{where}.normalized: only template indicators can be normalized")
    return Indicator(kind, digest.strip().lower(), texts[0], texts[1], normalized)


def parse_known_bad(document: object, origin: str) -> KnownBad:
    if not isinstance(document, dict):
        raise KnownBadError(f"{origin}: expected a table at the top level")
    for key in document:
        if key not in LIST_KEYS:
            raise KnownBadError(f"{origin}: unknown key {key!r} (known: {', '.join(LIST_KEYS)})")
    if document.get("version") != VERSION:
        raise KnownBadError(f"{origin}: version must be {VERSION}")
    items = document.get("indicators", [])
    if not isinstance(items, list):
        raise KnownBadError(f"{origin}: indicators must be a list of tables")
    if len(items) > MAX_INDICATORS:
        raise KnownBadError(f"{origin}: more than {MAX_INDICATORS} indicators")
    name = document.get("name", "")
    if not isinstance(name, str):
        raise KnownBadError(f"{origin}: name must be a string")
    indicators = tuple(_parse_indicator(origin, n, item) for n, item in enumerate(items, start=1))
    files: dict[str, Indicator] = {}
    templates: dict[str, Indicator] = {}
    normalized: dict[str, Indicator] = {}
    regions: dict[str, Indicator] = {}
    for found in indicators:
        if found.kind == FILE:
            files.setdefault(found.sha256, found)
        elif found.kind == REGION:
            regions.setdefault(found.sha256, found)
        elif found.normalized:
            normalized.setdefault(found.sha256, found)
        else:
            templates.setdefault(found.sha256, found)
    return KnownBad(origin, name[:100], indicators, files, templates, normalized, regions)


def load_known_bad(path: str | Path) -> KnownBad:
    """Read a list. Raises KnownBadError (also for an unreadable file)."""
    target = Path(path)
    origin = str(path)
    try:
        if target.stat().st_size > MAX_LIST_BYTES:
            raise KnownBadError(f"{origin}: larger than {MAX_LIST_BYTES} bytes")
        body = target.read_bytes()
    except OSError as exc:
        raise KnownBadError(f"cannot read {origin}: {exc.strerror or exc}") from None
    try:
        if target.suffix.lower() == ".json":
            document = json.loads(body)
        elif target.suffix.lower() == ".toml":
            document = tomllib.loads(body.decode("utf-8"))
        else:
            raise KnownBadError(f"{origin}: the extension must be .toml or .json")
    except (ValueError, RecursionError) as exc:
        if isinstance(exc, KnownBadError):
            raise
        raise KnownBadError(f"{origin}: not valid {target.suffix[1:].upper()}: {exc}") from None
    return parse_known_bad(document, origin)


# ---------------------------------------------------------------------------------------------
# Matching.


def template_matches(known: KnownBad, text: str) -> Indicator | None:
    """The indicator a template's text matches, exact first, then layout-insensitive."""
    if known.templates:
        found = known.templates.get(sha256_text(text))
        if found is not None:
            return found
    if known.templates_normalized:
        return known.templates_normalized.get(fingerprint(text))
    return None


@dataclass(frozen=True)
class Region:
    start: int
    end: int  # exclusive
    where: str  # for messages

    @property
    def size(self) -> int:
        return self.end - self.start


def unclaimed_regions(gguf: GGUFFile) -> list[Region]:
    """Byte ranges the structure does not account for: before the first tensor, between tensors
    and after the last one, each at least one alignment unit long (smaller ones are padding).

    Empty when the tensor table is incomplete, a tensor has an unknown size or tensors overlap
    or run past the file, since then nothing can be called unclaimed.
    """
    start = gguf.data_start
    if not gguf.complete or start is None or not 0 < start <= gguf.size or not gguf.tensors:
        return []
    extents: list[tuple[int, int]] = []
    for t in gguf.tensors:
        nbytes = tensor_nbytes(t.ggml_type, t.dims)
        if nbytes is None:
            return []
        extents.append((start + t.offset, start + t.offset + nbytes))
    extents.sort()
    if any(b[0] < a[1] for a, b in zip(extents, extents[1:], strict=False)) or (
        extents[-1][1] > gguf.size
    ):
        return []
    unit = max(gguf.alignment, 1)
    found: list[Region] = []
    if extents[0][0] - start >= unit:
        found.append(Region(start, extents[0][0], "before the first tensor"))
    for (_, a_end), (b_start, _) in zip(extents, extents[1:], strict=False):
        if b_start - a_end >= unit:
            found.append(Region(a_end, b_start, "between tensors"))
    if gguf.size - extents[-1][1] >= unit:
        found.append(Region(extents[-1][1], gguf.size, "after the last tensor"))
    return found


def region_digests(data: bytes) -> Iterator[str]:
    """The hashes a region's bytes can be listed under: as is, then without leading zero padding."""
    import hashlib

    yield hashlib.sha256(data).hexdigest()
    stripped = data.lstrip(b"\0")
    if stripped and len(stripped) != len(data):
        yield hashlib.sha256(stripped).hexdigest()

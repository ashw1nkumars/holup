"""`holup carve`: write the identified hidden regions of a local file out as inert files.

Nothing written here is ever run. Files are named from offsets only, end in .bin, and are created
read/write for the owner and nothing else, never executable. A JSON manifest records where every
piece came from, what it was identified as, and its SHA-256, so an analyst can study the pieces
in a sandbox without handing the model file around.
"""

import hashlib
import json
import mmap
import os
from dataclasses import dataclass, field
from pathlib import Path

from holup import __version__
from holup.gguf import ArrayValue, BufferSource, GGUFFile, Limits, parse_bytes
from holup.payload import BufferRanges, Hit, RegionReport, is_unexplained_blob
from holup.rules.payload import META_MAX_BYTES, PayloadResult, inspect_payload, rule_id_for

DEFAULT_MAX_REGION_BYTES = 256 << 20
_CHUNK = 1 << 20


@dataclass
class CarvedItem:
    file: str
    origin: str  # "region" or "metadata"
    start: int
    end: int
    written: int
    truncated: bool
    sha256: str
    entropy: float | None
    label: str  # the region kind or the metadata key
    hits: list[Hit] = field(default_factory=list)
    unexplained: bool = False

    def as_dict(self) -> dict[str, object]:
        return {
            "file": self.file,
            "origin": self.origin,
            "label": self.label,
            "start": self.start,
            "end": self.end,
            "length": self.end - self.start,
            "written_bytes": self.written,
            "truncated": self.truncated,
            "sha256": self.sha256,
            "entropy": None if self.entropy is None else round(self.entropy, 3),
            "identified": [
                {
                    "rule": rule_id_for(h),
                    "family": h.family,
                    "name": h.name,
                    "offset": h.offset,
                    "detail": h.detail,
                    "base64": h.base64,
                }
                for h in self.hits
            ],
            "unexplained_high_entropy": self.unexplained,
        }


@dataclass
class CarveResult:
    source: str
    size: int
    items: list[CarvedItem] = field(default_factory=list)
    manifest: Path | None = None


def _write(out: Path, name: str, chunks) -> tuple[int, str]:
    """Write chunks to a new file the owner can read and write, nothing else."""
    digest = hashlib.sha256()
    total = 0
    fd = os.open(out / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as handle:
        for chunk in chunks:
            handle.write(chunk)
            digest.update(chunk)
            total += len(chunk)
    return total, digest.hexdigest()


def _pieces(mapped: mmap.mmap, start: int, end: int):
    view = memoryview(mapped)
    for pos in range(start, end, _CHUNK):
        yield bytes(view[pos : min(pos + _CHUNK, end)])


def _carve_region(mapped, out: Path, report: RegionReport, cap: int) -> CarvedItem:
    region = report.region
    end = min(region.end, region.start + cap)
    name = f"region-{region.start:012x}-{region.kind}.bin"
    written, digest = _write(out, name, _pieces(mapped, region.start, end))
    return CarvedItem(
        name,
        "region",
        region.start,
        region.end,
        written,
        end < region.end,
        digest,
        report.entropy,
        region.kind,
        list(report.hits),
        is_unexplained_blob(report),
    )


def _carve_metadata(gguf: GGUFFile, mapped, out: Path, payload: PayloadResult, cap: int):
    for number, (entry, hits) in enumerate(payload.metadata_hits):
        value = entry.value
        if isinstance(value, ArrayValue) and value.data_offset is not None:
            end = min(value.data_offset + value.length, value.data_offset + cap)
            pieces = _pieces(mapped, value.data_offset, end)
            start, full_end = value.data_offset, value.data_offset + value.length
        else:
            raw = str(value).encode("utf-8")[:cap]
            pieces = iter([raw])
            start, full_end = entry.offset, entry.offset + len(raw)
        name = f"metadata-{number:03d}-{entry.offset:012x}.bin"
        written, digest = _write(out, name, pieces)
        yield CarvedItem(
            name,
            "metadata",
            start,
            full_end,
            written,
            written < full_end - start,
            digest,
            None,
            entry.key,
            hits,
        )


def carve_file(
    path: str | Path,
    outdir: str | Path,
    limits: Limits | None = None,
    max_region_bytes: int = DEFAULT_MAX_REGION_BYTES,
) -> CarveResult:
    """Write every identified region of a local GGUF to `outdir`. Raises OSError.

    Existing files in `outdir` are never overwritten: a name clash is an error.
    """
    cap = max(1, min(max_region_bytes, 1 << 62))
    out = Path(outdir)
    with open(path, "rb") as handle:
        if handle.seek(0, 2) == 0:
            raise OSError("the file is empty")
        with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
            gguf = parse_bytes(mapped, limits, str(path))
            payload = inspect_payload(gguf, BufferSource(mapped), BufferRanges(mapped))
            result = CarveResult(str(path), gguf.size)
            todo = [r for r in payload.reports if r.hits or is_unexplained_blob(r)]
            if not todo and not payload.metadata_hits:
                return result
            out.mkdir(parents=True, exist_ok=True)
            for report in todo:
                result.items.append(_carve_region(mapped, out, report, cap))
            result.items += _carve_metadata(gguf, mapped, out, payload, min(cap, META_MAX_BYTES))
    manifest = {
        "tool": "holup",
        "version": __version__,
        "source": result.source,
        "size": result.size,
        "note": "inert copies; none of these bytes were run or unpacked",
        "items": [item.as_dict() for item in result.items],
    }
    _, _ = _write(out, "manifest.json", [(json.dumps(manifest, indent=2) + "\n").encode()])
    result.manifest = out / "manifest.json"
    return result

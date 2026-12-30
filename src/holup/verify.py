"""Check files against the SHA-256 their publisher states.

The expected value comes from the Hugging Face Hub (Git LFS metadata), an Ollama blob name or the
command line. Files are streamed in 1 MiB chunks and never loaded whole. A size that disagrees
with the published size is a mismatch on its own, so nothing is hashed to learn it.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path

from holup import __version__
from holup.ollama import sha256_file
from holup.progress import Meter
from holup.remote import HubFile, HubListing
from holup.textutil import printable

MATCH, MISMATCH, UNVERIFIABLE = "match", "mismatch", "not-verifiable"
NO_LFS_HASH = "the Hub publishes no SHA-256 for files that are not stored in Git LFS"
_HEX = re.compile(r"(?:sha256:)?([0-9a-fA-F]{64})")


class Ambiguous(ValueError):
    """A base name that several repository files share. The message lists them."""


def parse_sha256(text: str) -> str:
    """64 hex digits, with an optional `sha256:` prefix, lower-cased. Raises ValueError."""
    match = _HEX.fullmatch(text.strip())
    if not match:
        raise ValueError("expected 64 hexadecimal digits")
    return match.group(1).lower()


@dataclass(frozen=True)
class Expectation:
    source: str  # where the expected value comes from, for the report
    sha256: str | None
    size: int | None = None
    reason: str | None = None  # why there is no sha256


def hub_expectation(
    listing: HubListing, source: str, path: str | None, base_name: str
) -> Expectation:
    """Pick the repository file a local file is compared with.

    An explicit `path` must exist. Without one the local base name must match exactly one file.
    """
    if path is not None:
        found: tuple[str, HubFile] | None = (
            (path, listing.files[path]) if path in listing.files else None
        )
        if found is None:
            return Expectation(source, None, reason=f"{path!r} is not in the repository")
    else:
        names = sorted(n for n in listing.files if n.rsplit("/", 1)[-1] == base_name)
        if len(names) > 1:
            shown = ", ".join(printable(n, 200) for n in names[:20])
            raise Ambiguous(f"{printable(base_name, 200)} matches {len(names)} files: {shown}")
        if not names:
            reason = f"no file named {printable(base_name, 200)} in the repository"
            return Expectation(source, None, reason=reason)
        found = (names[0], listing.files[names[0]])
    name, info = found
    where = f"{source}/{name}"
    if info.sha256 is None:
        return Expectation(where, None, info.size, NO_LFS_HASH)
    return Expectation(where, info.sha256, info.size)


@dataclass(frozen=True)
class Outcome:
    path: str
    status: str
    source: str | None = None
    reason: str | None = None
    expected_sha256: str | None = None
    actual_sha256: str | None = None
    expected_size: int | None = None
    actual_size: int | None = None


def verify_file(
    path: Path,
    display: str,
    expect: Expectation,
    meter: Meter | None = None,
) -> Outcome:
    """Compare one file with what is expected. Raises OSError if it cannot be read."""
    size = path.stat().st_size
    base = {"path": display, "source": expect.source, "actual_size": size}
    if expect.sha256 is None:
        return Outcome(**base, status=UNVERIFIABLE, reason=expect.reason)
    if expect.size is not None and expect.size != size:
        reason = f"size is {size} bytes, expected {expect.size} (not hashed)"
        return Outcome(
            **base,
            status=MISMATCH,
            reason=reason,
            expected_sha256=expect.sha256,
            expected_size=expect.size,
        )
    meter = meter or Meter(False)
    meter.begin(display, size)
    try:
        actual = sha256_file(path, meter.update)
    finally:
        meter.end()
    status = MATCH if actual == expect.sha256 else MISMATCH
    return Outcome(
        **base,
        status=status,
        expected_sha256=expect.sha256,
        actual_sha256=actual,
        expected_size=expect.size,
    )


def summary(outcomes: list[Outcome]) -> dict[str, int]:
    counts = {MATCH: 0, MISMATCH: 0, UNVERIFIABLE: 0}
    for outcome in outcomes:
        counts[outcome.status] += 1
    return {
        "files": len(outcomes),
        "match": counts[MATCH],
        "mismatch": counts[MISMATCH],
        "not_verifiable": counts[UNVERIFIABLE],
    }


def exit_code(outcomes: list[Outcome], errors: int) -> int:
    """2 for errors or anything unverified, 1 for a mismatch, 0 only when every file matches."""
    if errors:
        return 2
    counts = summary(outcomes)
    if counts["mismatch"]:
        return 1
    return 0 if counts["match"] and not counts["not_verifiable"] else 2


_LABEL = {MATCH: "match", MISMATCH: "MISMATCH", UNVERIFIABLE: "unverified"}


def render_text(outcomes: list[Outcome]) -> str:
    lines: list[str] = []
    for o in outcomes:
        lines.append(f"{_LABEL[o.status]:<10} {printable(o.path, 300)}")
        if o.source:
            lines.append(f"  against  {printable(o.source, 300)}")
        if o.status == MATCH:
            lines.append(f"  sha256   {o.actual_sha256}")
        elif o.status == MISMATCH:
            if o.reason:
                lines.append(f"  {printable(o.reason, 300)}")
            lines.append(f"  expected {o.expected_sha256}")
            if o.actual_sha256:
                lines.append(f"  actual   {o.actual_sha256}")
        elif o.reason:
            lines.append(f"  {printable(o.reason, 300)}")
    if outcomes:
        c = summary(outcomes)
        lines.append(
            f"{c['files']} file{'s' if c['files'] != 1 else ''}: {c['match']} match, "
            f"{c['mismatch']} mismatch, {c['not_verifiable']} not verifiable"
        )
    return "\n".join(lines) + ("\n" if lines else "")


def render_json(outcomes: list[Outcome], errors: list[str]) -> str:
    document = {
        "tool": "holup",
        "version": __version__,
        "results": [
            {
                "path": o.path,
                "status": o.status,
                "source": o.source,
                "reason": o.reason,
                "expected_sha256": o.expected_sha256,
                "actual_sha256": o.actual_sha256,
                "expected_size": o.expected_size,
                "actual_size": o.actual_size,
            }
            for o in outcomes
        ],
        "summary": summary(outcomes),
        "errors": errors,
    }
    return json.dumps(document, indent=2, ensure_ascii=True) + "\n"

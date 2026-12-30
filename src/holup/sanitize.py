"""`holup sanitize`: write a cleaned copy of a local GGUF file.

The input is never modified. The header is rewritten from the raw bytes (only values that really
change are re-encoded, so every other key keeps its exact type, order and bytes) and the tensor
data is streamed to a temporary file next to the output, checked, and renamed into place.
Nothing is recomputed in tensor data: bytes are copied, zero-filled (unclaimed bytes only) or
dropped. A file that needs no change is copied byte for byte.
"""

import hashlib
import json
import os
import re
import shutil
import stat
import struct
import sys
import tempfile
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from holup.ggml_types import tensor_nbytes
from holup.gguf import (
    _SCALARS,
    ARRAY,
    STRING,
    ByteCapReached,
    GGUFFile,
    parse_path,
)
from holup.gguf_write import HEADER_BYTES, align_up, pack_header, pack_string
from holup.remote import RemoteOptions, human_size
from holup.rules.metadata import _binary_signature
from holup.rules.template import MAX_TEMPLATE_BYTES, TEMPLATE_KEY, analyze_template
from holup.textutil import is_invisible, printable

CHUNK = 8 << 20
MAX_HEADER_BYTES = 512 << 20
MAX_DEPTH = 8
VOCAB_PREFIX = "tokenizer.ggml."  # arrays here are the vocabulary; editing them breaks the model
TOLERATED_PROBLEMS = frozenset({"invalid_utf8", "oversized_string", "oversized_key"})
_ASCII_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class SanitizeError(Exception):
    """The request cannot be carried out. Nothing was written."""


class FormatError(SanitizeError):
    """The header does not parse the way the reader said it would."""


# ---------------------------------------------------------------------------------------------
# Options and results.


@dataclass(frozen=True)
class TemplateEdit:
    key: str
    text: str
    source: str  # where the text came from, for the report


@dataclass(frozen=True)
class Options:
    remove_tail: bool = True
    remove_gaps: bool = False
    zero_unclaimed: bool = False
    strip_invisible: bool = True
    templates: tuple[TemplateEdit, ...] = ()
    verify: bool = True


@dataclass
class Gap:
    start: int  # relative to the start of tensor data
    length: int
    after: str  # name of the tensor before it, "" for the start of the data


@dataclass
class Stripped:
    key: str
    removed: dict[str, int]  # code point -> count
    strings: int = 0  # how many strings changed


@dataclass
class TemplateChange:
    key: str
    action: str  # replaced or added
    old_chars: int
    new_chars: int
    source: str
    findings: list[str] = field(default_factory=list)  # rule ids on the new text


@dataclass
class Plan:
    path: str
    size: int
    version: int
    alignment: int
    out_size: int = 0
    tail_bytes: int = 0
    tail_removed: bool = False
    tail_signature: str | None = None
    tail_nonzero: int = 0
    gaps: list[Gap] = field(default_factory=list)
    gaps_removed: bool = False
    moved_tensors: int = 0
    unclaimed_nonzero: int = 0
    unclaimed_zeroed: bool = False
    padding_cleared: int = 0  # nonzero bytes in the final padding, zeroed with the tail
    stripped: list[Stripped] = field(default_factory=list)
    left_alone: list[Stripped] = field(default_factory=list)  # vocabulary, keys
    templates: list[TemplateChange] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    verified: bool = False
    written: str | None = None

    @property
    def removed_bytes(self) -> int:
        return (self.tail_bytes if self.tail_removed else 0) + (
            sum(g.length for g in self.gaps) if self.gaps_removed else 0
        )

    @property
    def changed(self) -> bool:
        return bool(
            self.tail_removed
            or self.moved_tensors
            or (self.unclaimed_zeroed and self.unclaimed_nonzero)
            or self.padding_cleared
            or self.stripped
            or self.templates
        )


@dataclass
class Segment:
    kind: str  # copy or zeros
    src: int  # absolute position in the input (copy only)
    length: int
    tensor: int | None = None  # index in the tensor table when the bytes are one tensor


@dataclass
class _Entry:
    key_raw: bytes
    vtype: int
    start: int
    value_start: int
    end: int

    @property
    def key(self) -> str | None:
        try:
            return self.key_raw.decode("utf-8")
        except UnicodeDecodeError:
            return None


@dataclass
class _Prepared:
    plan: Plan
    gguf: GGUFFile
    header: bytes
    segments: list[Segment]
    changed_keys: dict[str, str | None]  # key -> expected text (templates), None for stripped
    offsets: list[int]  # tensor offsets in the output
    st: os.stat_result


# ---------------------------------------------------------------------------------------------
# Walking raw header bytes.


def _need(buf: bytes, pos: int, count: int, what: str) -> None:
    if count < 0 or pos + count > len(buf):
        raise FormatError(f"{what} runs past the end of the header")


def _string_end(buf: bytes, pos: int) -> int:
    _need(buf, pos, 8, "a string length")
    (length,) = struct.unpack_from("<Q", buf, pos)
    _need(buf, pos + 8, length, "a string")
    return pos + 8 + length


def _skip_value(buf: bytes, pos: int, vtype: int, depth: int = 0) -> int:
    scalar = _SCALARS.get(vtype)
    if scalar is not None:
        _need(buf, pos, scalar[1], "a value")
        return pos + scalar[1]
    if vtype == STRING:
        return _string_end(buf, pos)
    if vtype != ARRAY:
        raise FormatError(f"unknown value type {vtype}")
    if depth >= MAX_DEPTH:
        raise FormatError("arrays nest too deeply")
    _need(buf, pos, 12, "an array header")
    elem_type, length = struct.unpack_from("<IQ", buf, pos)
    pos += 12
    elem = _SCALARS.get(elem_type)
    if elem is not None:
        _need(buf, pos, length * elem[1], "array elements")
        return pos + length * elem[1]
    if elem_type not in (STRING, ARRAY):
        raise FormatError(f"unknown array element type {elem_type}")
    for _ in range(length):
        pos = _skip_value(buf, pos, elem_type, depth + 1)
    return pos


def _entries(buf: bytes, pos: int, count: int) -> tuple[list[_Entry], int]:
    found: list[_Entry] = []
    for _ in range(count):
        start = pos
        key_end = _string_end(buf, pos)
        key_raw = bytes(buf[pos + 8 : key_end])
        _need(buf, key_end, 4, "a value type")
        (vtype,) = struct.unpack_from("<I", buf, key_end)
        end = _skip_value(buf, key_end + 4, vtype)
        found.append(_Entry(key_raw, vtype, start, key_end + 4, end))
        pos = end
    return found, pos


def _map_value(
    buf: bytes, pos: int, vtype: int, fn: Callable[[str], str], depth: int = 0
) -> tuple[bytes | None, int]:
    """Apply `fn` to every string in a value. Returns the new encoding, or None if unchanged."""
    if vtype == STRING:
        end = _string_end(buf, pos)
        try:
            text = bytes(buf[pos + 8 : end]).decode("utf-8")
        except UnicodeDecodeError:
            return None, end  # never rewrite bytes that are not text
        new = fn(text)
        return (None if new == text else pack_string(new)), end
    if vtype != ARRAY:
        return None, _skip_value(buf, pos, vtype, depth)
    if depth >= MAX_DEPTH:
        raise FormatError("arrays nest too deeply")
    _need(buf, pos, 12, "an array header")
    elem_type, length = struct.unpack_from("<IQ", buf, pos)
    cur = pos + 12
    if elem_type not in (STRING, ARRAY):
        return None, _skip_value(buf, pos, vtype, depth)
    parts: list[tuple[int, int] | bytes] = []
    changed = False
    for _ in range(length):
        new, end = _map_value(buf, cur, elem_type, fn, depth + 1)
        if new is None:
            parts.append((cur, end))
        else:
            parts.append(new)
            changed = True
        cur = end
    if not changed:
        return None, cur
    body = b"".join(p if isinstance(p, bytes) else buf[p[0] : p[1]] for p in parts)
    return bytes(buf[pos : pos + 12]) + body, cur


def strip_invisible(text: str) -> str:
    """Remove zero-width, bidirectional, tag and control characters (not newline, CR or tab)."""
    if text.isascii():
        return _ASCII_CONTROL.sub("", text)
    return "".join(ch for ch in text if not is_invisible(ch))


def _hidden(text: str) -> bool:
    if text.isascii():
        return _ASCII_CONTROL.search(text) is not None
    return any(is_invisible(ch) for ch in text)


class _Stripper:
    """A string function that removes invisible characters and counts what it removed."""

    def __init__(self, apply: bool) -> None:
        self.apply = apply
        self.removed: Counter[str] = Counter()
        self.strings = 0

    def __call__(self, text: str) -> str:
        if not _hidden(text):
            return text
        self.strings += 1
        self.removed.update(f"U+{ord(ch):04X}" for ch in text if is_invisible(ch))
        return strip_invisible(text) if self.apply else text


# ---------------------------------------------------------------------------------------------
# The data layout.


@dataclass
class _Layout:
    ok: bool
    reason: str
    avail: int  # bytes after the start of tensor data
    sizes: list[int]
    order: list[int]  # tensor indices by offset
    claimed_end: int


def _layout(gguf: GGUFFile, size: int) -> _Layout:
    data_start = gguf.data_start or 0
    avail = max(0, size - data_start)
    sizes: list[int] = []
    reason = ""
    for t in gguf.tensors:
        n = tensor_nbytes(t.ggml_type, t.dims)
        if n is None:
            reason = reason or f"tensor {printable(t.name, 60)!r} has an unknown size"
            n = 0
        elif t.offset + n > avail:
            reason = reason or f"tensor {printable(t.name, 60)!r} reaches past the end of the file"
        sizes.append(n)
    order = sorted(range(len(sizes)), key=lambda i: (gguf.tensors[i].offset, sizes[i]))
    if not reason:
        for a, b in zip(order, order[1:], strict=False):
            ta, tb = gguf.tensors[a], gguf.tensors[b]
            if sizes[a] and ta.offset + sizes[a] > tb.offset:
                reason = (
                    f"tensors {printable(ta.name, 40)!r} and {printable(tb.name, 40)!r} overlap"
                )
                break
    claimed = max((gguf.tensors[i].offset + sizes[i] for i in range(len(sizes))), default=0)
    return _Layout(not reason, reason, avail, sizes, order, claimed)


def _count_nonzero(f, start: int, length: int) -> int:
    f.seek(start)
    nonzero = 0
    while length > 0:
        chunk = f.read(min(CHUNK, length))
        if not chunk:
            raise SanitizeError("the file ended while it was being read")
        nonzero += len(chunk) - chunk.count(0)
        length -= len(chunk)
    return nonzero


# ---------------------------------------------------------------------------------------------
# Planning.


def _check_source(gguf: GGUFFile, path: Path) -> None:
    if gguf.version is None or not gguf.complete:
        first = gguf.problems[0].message if gguf.problems else "unreadable"
        raise SanitizeError(
            f"{printable(str(path), 200)} is not a GGUF file holup can rewrite: {first}"
        )
    bad = [p for p in gguf.problems if p.kind not in TOLERATED_PROBLEMS]
    if bad:
        raise SanitizeError(f"the file has structural problems ({bad[0].message}); scan it first")
    if (gguf.info_end or 0) > MAX_HEADER_BYTES:
        raise SanitizeError("the header is larger than holup will load into memory")


def _prepare(path: Path, options: Options) -> _Prepared:
    st = path.stat()
    if not stat.S_ISREG(st.st_mode):
        raise SanitizeError(f"{printable(str(path), 200)} is not a regular file")
    gguf = parse_path(path)
    _check_source(gguf, path)
    assert gguf.info_end is not None and gguf.data_start is not None
    size, alignment = st.st_size, gguf.alignment
    plan = Plan(str(path), size, gguf.version or 0, alignment)
    with open(path, "rb") as f:
        buf = f.read(gguf.info_end)
        if len(buf) != gguf.info_end:
            raise SanitizeError("the file changed while it was read")
        entries, kv_end = _entries(buf, HEADER_BYTES, gguf.kv_count)
        table_start = gguf.tensors[0].info_offset if gguf.tensors else gguf.info_end
        if kv_end != table_start:
            raise FormatError("the metadata does not end where the tensor table starts")
        meta, added, changed_keys = _rewrite_metadata(buf, entries, options, plan)
        layout = _layout(gguf, size)
        offsets = [t.offset for t in gguf.tensors]
        segments, table_offsets = _plan_data(f, gguf, layout, options, plan, size)
        if table_offsets is not None:
            offsets = table_offsets
        table = _table(buf, gguf, table_start, offsets if table_offsets is not None else None)
        header = (
            pack_header(gguf.version or 3, gguf.tensor_count, gguf.kv_count + added) + meta + table
        )
        header += _header_padding(f, gguf, header, size, options, plan)
    out_size = len(header) + sum(s.length for s in segments)
    plan.out_size = out_size
    return _Prepared(plan, gguf, header, segments, changed_keys, offsets, st)


def _rewrite_metadata(
    buf: bytes, entries: list[_Entry], options: Options, plan: Plan
) -> tuple[bytes, int, dict[str, str | None]]:
    edits = {e.key: e for e in options.templates}
    done: set[str] = set()
    pieces: list[bytes | memoryview] = []
    view = memoryview(buf)
    run = entries[0].start if entries else HEADER_BYTES
    changed_keys: dict[str, str | None] = {}
    strips: dict[str, Stripped] = {}
    cut = run

    def flush(upto: int) -> None:
        if upto > cut:
            pieces.append(view[cut:upto])

    for entry in entries:
        key = entry.key
        replacement: bytes | None = None
        if key is None:
            hidden = _Stripper(False)
            hidden(entry.key_raw.decode("utf-8", "replace"))
            continue
        if key in edits:
            edit = edits[key]
            replacement = struct.pack("<I", STRING) + pack_string(edit.text)
            done.add(key)
            old = _old_text(buf, entry)
            plan.templates.append(
                TemplateChange(key, "replaced", len(old), len(edit.text), edit.source)
            )
            changed_keys[key] = edit.text
        else:
            stripper = _Stripper(options.strip_invisible)
            vocabulary = key.startswith(VOCAB_PREFIX) and entry.vtype == ARRAY
            applying = options.strip_invisible and not vocabulary
            stripper.apply = applying
            new, _ = _map_value(buf, entry.value_start, entry.vtype, stripper)
            if stripper.removed:
                info = Stripped(key, dict(stripper.removed), stripper.strings)
                if not applying:
                    plan.left_alone.append(info)
                else:
                    strips.setdefault(key, info)
                    changed_keys.setdefault(key, None)
            if new is not None and applying:
                replacement = struct.pack("<I", entry.vtype) + new
        key_hidden = _Stripper(False)
        key_hidden(key)
        if key_hidden.removed:
            plan.left_alone.append(Stripped(f"{key} (the key itself)", dict(key_hidden.removed)))
        if replacement is not None:
            flush(entry.start)
            pieces.append(buf[entry.start : entry.value_start - 4])
            pieces.append(replacement)
            cut = entry.end
    flush(entries[-1].end if entries else cut)
    added = 0
    for key, edit in edits.items():
        if key in done:
            continue
        pieces.append(pack_string(key) + struct.pack("<I", STRING) + pack_string(edit.text))
        plan.templates.append(TemplateChange(key, "added", 0, len(edit.text), edit.source))
        changed_keys[key] = edit.text
        added += 1
    plan.stripped = list(strips.values())
    for change in plan.templates:
        change.findings = sorted(
            {f.rule_id for f in analyze_template(change.key, edits[change.key].text)}
        )
    return b"".join(pieces), added, changed_keys


def _old_text(buf: bytes, entry: _Entry) -> str:
    if entry.vtype != STRING:
        return ""
    return bytes(buf[entry.value_start + 8 : entry.end]).decode("utf-8", "replace")


def _plan_data(
    f, gguf: GGUFFile, layout: _Layout, options: Options, plan: Plan, size: int
) -> tuple[list[Segment], list[int] | None]:
    """The output's data region as segments, and the new tensor offsets if they move."""
    ds = gguf.data_start or 0
    tensors = gguf.tensors
    avail = layout.avail
    wants_layout = options.remove_tail or options.remove_gaps or options.zero_unclaimed
    if wants_layout and not layout.ok:
        explicit = options.remove_gaps or options.zero_unclaimed
        if explicit:
            raise SanitizeError(
                f"cannot clean the data layout: {layout.reason}. Run `holup scan` to see it."
            )
        plan.notes.append(f"unclaimed bytes were not looked for: {layout.reason}")
    if not layout.ok:
        return ([Segment("copy", ds, avail)] if avail else []), None

    alignment = gguf.alignment
    claimed = layout.claimed_end
    aligned_end = align_up(claimed, alignment)
    pad_end = min(avail, aligned_end)
    pad_dirty = _count_nonzero(f, ds + claimed, pad_end - claimed) if pad_end > claimed else 0
    clear_pad = pad_dirty > 0 and avail >= aligned_end
    keep_end = pad_end if pad_dirty == 0 else (aligned_end if clear_pad else claimed)
    clear_pad = clear_pad and options.remove_tail
    if clear_pad and not options.zero_unclaimed:
        plan.padding_cleared = pad_dirty
    plan.tail_bytes = avail - keep_end
    if plan.tail_bytes:
        f.seek(ds + keep_end)
        head = f.read(16)
        plan.tail_signature = _binary_signature(head) or _text_signature(head)
        plan.tail_nonzero = _count_nonzero(f, ds + keep_end, plan.tail_bytes)
    plan.tail_removed = options.remove_tail and plan.tail_bytes > 0

    ordered = layout.order
    cursor = 0
    prev = ""
    for i in ordered:
        start = tensors[i].offset
        floor = align_up(cursor, alignment) if cursor else 0
        if start > floor:
            plan.gaps.append(Gap(cursor, start - cursor, prev))
        cursor = max(cursor, start + layout.sizes[i])
        prev = tensors[i].name

    if options.remove_gaps:
        packed: dict[int, int] = {}
        pos = 0
        for i in ordered:
            packed[i] = align_up(pos, alignment)
            pos = packed[i] + layout.sizes[i]
        moves = sum(1 for i in ordered if packed[i] != tensors[i].offset)
        if moves:
            plan.gaps_removed = True
            plan.moved_tensors = moves
            segments = _packed_segments(ds, layout, tensors, packed, alignment, options, avail)
            return segments, [packed[i] for i in range(len(tensors))]
    return (
        _in_place_segments(f, ds, layout, tensors, keep_end, clear_pad, options, plan, avail),
        None,
    )


def _text_signature(raw: bytes) -> str | None:
    if raw.startswith(b"\x7fELF"):
        return "ELF executable"
    if raw.startswith(b"MZ"):
        return "Windows executable"
    if raw.startswith(b"#!"):
        return "script"
    return None


def _in_place_segments(
    f,
    ds: int,
    layout: _Layout,
    tensors,
    keep_end: int,
    clear_pad: bool,
    options: Options,
    plan: Plan,
    avail: int,
) -> list[Segment]:
    end = keep_end if options.remove_tail else avail
    segments: list[Segment] = []
    cursor = 0

    def between(upto: int, force_zero: bool = False) -> None:
        nonlocal cursor
        if upto <= cursor:
            return
        length = upto - cursor
        if options.zero_unclaimed:
            plan.unclaimed_nonzero += _count_nonzero(f, ds + cursor, length)
            segments.append(Segment("zeros", 0, length))
        elif force_zero:
            segments.append(Segment("zeros", 0, length))
        else:
            segments.append(Segment("copy", ds + cursor, length))
        cursor = upto

    for i in layout.order:
        t = tensors[i]
        if layout.sizes[i] == 0:
            continue
        between(t.offset)
        segments.append(Segment("copy", ds + t.offset, layout.sizes[i], i))
        cursor = t.offset + layout.sizes[i]
    between(end, clear_pad)
    plan.unclaimed_zeroed = options.zero_unclaimed
    return segments


def _packed_segments(
    ds: int,
    layout: _Layout,
    tensors,
    packed: dict[int, int],
    alignment: int,
    options: Options,
    avail: int,
) -> list[Segment]:
    segments: list[Segment] = []
    cursor = 0
    for i in layout.order:
        if layout.sizes[i] == 0:
            continue
        if packed[i] > cursor:
            segments.append(Segment("zeros", 0, packed[i] - cursor))
        segments.append(Segment("copy", ds + tensors[i].offset, layout.sizes[i], i))
        cursor = packed[i] + layout.sizes[i]
    if options.remove_tail:
        final = align_up(cursor, alignment)
        if avail >= align_up(layout.claimed_end, alignment) and final > cursor:
            segments.append(Segment("zeros", 0, final - cursor))
    elif avail > layout.claimed_end:
        segments.append(Segment("copy", ds + layout.claimed_end, avail - layout.claimed_end))
    return segments


def _table(buf: bytes, gguf: GGUFFile, start: int, offsets: list[int] | None) -> bytes:
    assert gguf.info_end is not None
    if offsets is None:
        return bytes(buf[start : gguf.info_end])
    bounds = [t.info_offset for t in gguf.tensors] + [gguf.info_end]
    parts = []
    for i in range(len(gguf.tensors)):
        parts.append(buf[bounds[i] : bounds[i + 1] - 8])
        parts.append(struct.pack("<Q", offsets[i]))
    return b"".join(parts)


def _header_padding(
    f, gguf: GGUFFile, header: bytes, size: int, options: Options, plan: Plan
) -> bytes:
    assert gguf.info_end is not None and gguf.data_start is not None
    old_len = min(size, gguf.data_start) - gguf.info_end
    f.seek(gguf.info_end)
    original = f.read(old_len)
    nonzero = len(original) - original.count(0)
    if options.zero_unclaimed:
        plan.unclaimed_nonzero += nonzero
    if len(header) == gguf.info_end and not options.zero_unclaimed:
        return original
    if size < gguf.data_start:
        return b""
    return bytes(align_up(len(header), gguf.alignment) - len(header))


# ---------------------------------------------------------------------------------------------
# Templates from a file or from the upstream repository.


def template_key(name: str) -> str:
    return TEMPLATE_KEY if name in ("", "default") else f"{TEMPLATE_KEY}.{name}"


def template_from_file(spec: str) -> TemplateEdit:
    """`FILE` for the default template or `NAME=FILE` for a named one. Raises SanitizeError."""
    name, sep, file = spec.partition("=")
    if not sep or "/" in name or "\\" in name:
        name, file = "", spec
    path = Path(file)
    try:
        with open(path, "rb") as handle:
            raw = handle.read(MAX_TEMPLATE_BYTES + 1)
    except OSError as exc:
        raise SanitizeError(f"cannot read {printable(file, 200)}: {exc.strerror or exc}") from None
    if len(raw) > MAX_TEMPLATE_BYTES:
        raise SanitizeError(f"{printable(file, 200)} is larger than the 512 KiB template limit")
    try:
        text = raw.decode("utf-8").replace("\r\n", "\n")  # Windows editors save CRLF
    except UnicodeDecodeError:
        raise SanitizeError(f"{printable(file, 200)} is not valid UTF-8") from None
    if not text.strip():
        raise SanitizeError(f"{printable(file, 200)} is empty")
    return TemplateEdit(template_key(name), text, f"file {printable(file, 100)}")


def templates_from_upstream(
    path: Path, options: RemoteOptions, explicit, say: Callable[[str], None]
) -> tuple[TemplateEdit, ...]:
    """The upstream's text for every chat template the file has and the upstream also ships.

    Needs the network. Templates only the file has are kept as they are. Raises SanitizeError
    when no upstream is found or it cannot be read.
    """
    from holup.provenance import OK, check_provenance

    gguf = parse_path(path)
    if not gguf.complete:
        raise SanitizeError("the file's header cannot be read")
    try:
        report = check_provenance(gguf, options, path=str(path), explicit=explicit)
    except (OSError, ByteCapReached) as exc:
        raise SanitizeError(f"upstream lookup failed: {printable(str(exc), 200)}") from None
    for note in report.notes:
        say(note)
    if not report.ours:
        raise SanitizeError("the file has no chat template to replace")
    if not report.upstreams:
        raise SanitizeError("no upstream model found; name one with --upstream hf://ORG/REPO")
    for comp in report.comparisons:
        if comp.fetched.status != OK:
            say(f"upstream {printable(comp.upstream.ref, 100)}: {comp.fetched.detail or 'failed'}")
            continue
        edits: list[TemplateEdit] = []
        for ours in report.ours:
            theirs = comp.fetched.templates.get(ours.name)
            if theirs is None:
                say(f"upstream has no template {ours.key!r}; kept")
            elif theirs != ours.source:
                source = f"upstream {printable(comp.upstream.ref, 100)}"
                edits.append(TemplateEdit(ours.key, theirs, source))
        return tuple(edits)
    raise SanitizeError("no upstream could be read; nothing was changed")


# ---------------------------------------------------------------------------------------------
# Writing.


class _Progress:
    def __init__(self, total: int, label: str) -> None:
        self.total = max(total, 1)
        self.done = 0
        self.label = label
        self.tty = sys.stderr.isatty()

    def add(self, count: int) -> None:
        self.done += count
        if self.tty:
            sys.stderr.write(f"\r  {self.label} {100 * self.done // self.total:3d}%")
            sys.stderr.flush()

    def end(self) -> None:
        if self.tty:
            sys.stderr.write("\r" + " " * 30 + "\r")


def _copy_segment(src, dst, start: int, length: int, progress: _Progress) -> str:
    digest = hashlib.sha256()
    src.seek(start)
    buf = bytearray(min(CHUNK, max(length, 1)))
    while length > 0:
        view = memoryview(buf)[: min(len(buf), length)]
        got = src.readinto(view)
        if not got:
            raise SanitizeError("the input ended early; it changed while it was copied")
        chunk = view[:got]
        digest.update(chunk)
        dst.write(chunk)
        length -= got
        progress.add(got)
    return digest.hexdigest()


def _write_zeros(dst, length: int, progress: _Progress) -> None:
    block = bytes(min(CHUNK, max(length, 1)))
    while length > 0:
        n = min(len(block), length)
        dst.write(block[:n])
        length -= n
        progress.add(n)


def _verify(tmp: str, prepared: _Prepared, digests: list[str | None], progress: _Progress) -> None:
    """Re-read the finished file: every output byte is compared with what was planned."""
    plan, src = prepared.plan, prepared.gguf
    with open(tmp, "rb") as f:
        header = f.read(len(prepared.header))
        if header != prepared.header:
            raise SanitizeError("verification failed: the written header differs from the plan")
        for segment, expected in zip(prepared.segments, digests, strict=True):
            if segment.kind == "zeros":
                at = f.tell()
                if _count_nonzero(f, at, segment.length):
                    raise SanitizeError("verification failed: bytes that should be zero are not")
                f.seek(at + segment.length)
                continue
            digest = hashlib.sha256()
            left = segment.length
            while left:
                chunk = f.read(min(CHUNK, left))
                if not chunk:
                    raise SanitizeError("verification failed: the output is short")
                digest.update(chunk)
                left -= len(chunk)
                progress.add(len(chunk))
            if digest.hexdigest() != expected:
                raise SanitizeError("verification failed: a tensor's bytes differ from the input")
        if f.read(1):
            raise SanitizeError("verification failed: the output has unplanned trailing bytes")
    out = parse_path(tmp)
    if not out.complete or out.size != plan.out_size:
        raise SanitizeError("verification failed: the output does not parse as planned")
    if len(out.tensors) != len(src.tensors):
        raise SanitizeError("verification failed: the tensor count changed")
    for a, b, offset in zip(src.tensors, out.tensors, prepared.offsets, strict=True):
        if (a.name, a.dims, a.ggml_type) != (b.name, b.dims, b.ggml_type) or b.offset != offset:
            raise SanitizeError(f"verification failed: tensor {printable(a.name, 60)!r} changed")
    _verify_metadata(prepared, out)


def _verify_metadata(prepared: _Prepared, out: GGUFFile) -> None:
    src = prepared.gguf
    with open(src.path or prepared.plan.path, "rb") as f:
        old_buf = f.read(src.info_end or 0)
    with open(out.path or "", "rb") as f:
        new_buf = f.read(out.info_end or 0)
    old, _ = _entries(old_buf, HEADER_BYTES, src.kv_count)
    new, _ = _entries(new_buf, HEADER_BYTES, out.kv_count)
    kept = [e for e in old if e.key is None or e.key not in prepared.changed_keys]
    found = [e for e in new if e.key is None or e.key not in prepared.changed_keys]
    if len(kept) != len(found):
        raise SanitizeError("verification failed: metadata entries were added or lost")
    for a, b in zip(kept, found, strict=True):
        same = (
            a.key_raw == b.key_raw
            and a.vtype == b.vtype
            and old_buf[a.value_start : a.end] == new_buf[b.value_start : b.end]
        )
        if not same:
            raise SanitizeError("verification failed: an unchanged metadata entry differs")
    old_order = [e.key for e in old if e.key not in prepared.changed_keys or e.key is None]
    if [e.key for e in kept] != old_order:
        raise SanitizeError("verification failed: metadata order changed")
    for entry in new:
        key = entry.key
        if key is None or key not in prepared.changed_keys:
            continue
        expected = prepared.changed_keys[key]
        if expected is not None:
            if entry.vtype != STRING:
                raise SanitizeError(f"verification failed: {key!r} is not a string")
            text = new_buf[entry.value_start + 8 : entry.end].decode("utf-8")
            if text != expected:
                raise SanitizeError(f"verification failed: {key!r} does not hold the new text")
        else:
            probe = _Stripper(False)
            _map_value(new_buf, entry.value_start, entry.vtype, probe)
            if probe.removed:
                raise SanitizeError(f"verification failed: {key!r} still has invisible text")


def _same_file(a: Path, b: Path) -> bool:
    if os.path.realpath(a) == os.path.realpath(b):
        return True
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def _publish(tmp: str, out: Path, force: bool) -> None:
    if force:
        os.replace(tmp, out)
        return
    try:
        os.link(tmp, out)
    except FileExistsError:
        raise SanitizeError(
            f"{printable(str(out), 200)} exists; pass --force to replace it"
        ) from None
    except OSError:
        if out.exists():
            raise SanitizeError(
                f"{printable(str(out), 200)} exists; pass --force to replace it"
            ) from None
        os.rename(tmp, out)
        return
    os.unlink(tmp)


def check_target(raw: str) -> Path:
    """The input as a local path. Remote and store targets are refused with an explanation."""
    lowered = raw.lower()
    if "://" in raw and not lowered.startswith("file://"):
        scheme = raw.split("://", 1)[0]
        raise SanitizeError(
            f"sanitize writes a local file and cannot take {printable(scheme, 20)}:// targets; "
            "download the model first (holup verify can check the download)"
        )
    path = Path(raw[7:] if lowered.startswith("file://") else raw)
    if not path.exists():
        raise SanitizeError(f"cannot read {printable(raw, 200)}: no such file")
    if path.is_dir():
        raise SanitizeError(f"{printable(raw, 200)} is a directory; name one GGUF file")
    return path


def sanitize(
    source: str | Path,
    output: str | Path | None,
    options: Options | None = None,
    *,
    dry_run: bool = False,
    force: bool = False,
) -> Plan:
    """Plan and, unless `dry_run`, write the cleaned copy. Raises SanitizeError."""
    options = options or Options()
    path = check_target(str(source))
    out: Path | None = Path(output) if output is not None else None
    if out is None and not dry_run:
        raise SanitizeError("an output path is required (--output)")
    if out is not None:
        if _same_file(path, out):
            raise SanitizeError("the output is the input; sanitize never modifies its input")
        if out.is_dir():
            raise SanitizeError(f"{printable(str(out), 200)} is a directory")
        if not out.resolve().parent.is_dir():
            raise SanitizeError(f"the directory for {printable(str(out), 200)} does not exist")
        if out.exists() and not force and not dry_run:
            raise SanitizeError(f"{printable(str(out), 200)} exists; pass --force to replace it")
    prepared = _prepare(path, options)
    plan = prepared.plan
    if dry_run or out is None:
        return plan
    folder = out.resolve().parent
    free = shutil.disk_usage(folder).free
    if plan.out_size + (64 << 20) > free:
        need, have = human_size(plan.out_size), human_size(free)
        raise SanitizeError(
            f"not enough space in {printable(str(folder), 200)}: need {need}, have {have}"
        )
    fd, tmp = tempfile.mkstemp(prefix=".holup-sanitize-", suffix=".part", dir=folder)
    try:
        progress = _Progress(plan.out_size * (2 if options.verify else 1), "writing")
        digests: list[str | None] = []
        with os.fdopen(fd, "wb") as dst, open(path, "rb") as src:
            dst.write(prepared.header)
            for segment in prepared.segments:
                if segment.kind == "zeros":
                    _write_zeros(dst, segment.length, progress)
                    digests.append(None)
                else:
                    digests.append(_copy_segment(src, dst, segment.src, segment.length, progress))
            dst.flush()
            os.fsync(dst.fileno())
        after = path.stat()
        if (after.st_size, after.st_mtime_ns) != (prepared.st.st_size, prepared.st.st_mtime_ns):
            raise SanitizeError("the input changed while it was being copied; nothing was written")
        if options.verify:
            _verify(tmp, prepared, digests, progress)
            plan.verified = True
        progress.end()
        os.chmod(tmp, stat.S_IMODE(prepared.st.st_mode) & 0o666)
        _publish(tmp, out, force)
        plan.written = str(out)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return plan


# ---------------------------------------------------------------------------------------------
# Reports.


def _removed_text(removed: dict[str, int]) -> str:
    return ", ".join(f"{code} x{n}" for code, n in sorted(removed.items(), key=lambda i: -i[1])[:6])


def plan_dict(plan: Plan, dry_run: bool) -> dict[str, object]:
    return {
        "input": plan.path,
        "output": plan.written,
        "dry_run": dry_run,
        "changed": plan.changed,
        "verified": plan.verified,
        "input_bytes": plan.size,
        "output_bytes": plan.out_size,
        "gguf_version": plan.version,
        "alignment": plan.alignment,
        "tail": {
            "bytes": plan.tail_bytes,
            "removed": plan.tail_removed,
            "looks_like": plan.tail_signature,
            "nonzero_bytes": plan.tail_nonzero,
        },
        "gaps": {
            "count": len(plan.gaps),
            "bytes": sum(g.length for g in plan.gaps),
            "removed": plan.gaps_removed,
            "tensors_moved": plan.moved_tensors,
            "items": [
                {"start": g.start, "bytes": g.length, "after": g.after} for g in plan.gaps[:50]
            ],
        },
        "unclaimed": {
            "nonzero_bytes": plan.unclaimed_nonzero,
            "zeroed": plan.unclaimed_zeroed,
            "final_padding_cleared": plan.padding_cleared,
        },
        "stripped": [
            {"key": s.key, "strings": s.strings, "removed": s.removed} for s in plan.stripped
        ],
        "left_alone": [{"key": s.key, "removed": s.removed} for s in plan.left_alone],
        "templates": [
            {
                "key": t.key,
                "action": t.action,
                "old_chars": t.old_chars,
                "new_chars": t.new_chars,
                "source": t.source,
                "findings": t.findings,
            }
            for t in plan.templates
        ],
        "notes": plan.notes,
    }


def render_json(plan: Plan, dry_run: bool) -> str:
    return json.dumps(plan_dict(plan, dry_run), indent=2, ensure_ascii=True) + "\n"


def render_text(plan: Plan, dry_run: bool) -> str:
    would = "would be " if dry_run else ""
    lines = [
        f"{printable(plan.path, 300)}: {human_size(plan.size)}, GGUF v{plan.version}, "
        f"alignment {plan.alignment}"
    ]
    if plan.tail_bytes:
        what = f", starts like {plan.tail_signature}" if plan.tail_signature else ""
        state = f"{would}removed" if plan.tail_removed else "kept (--keep-tail)"
        lines.append(f"  tail: {plan.tail_bytes} bytes after the last tensor{what}; {state}")
    if plan.gaps:
        total = sum(g.length for g in plan.gaps)
        state = f"{would}removed" if plan.gaps_removed else "kept"
        lines.append(f"  gaps: {len(plan.gaps)} unclaimed range(s), {total} bytes; {state}")
        for gap in plan.gaps[:5]:
            after = (
                f"after {printable(gap.after, 60)!r}" if gap.after else "before the first tensor"
            )
            lines.append(f"    {gap.length} bytes {after}")
    if plan.padding_cleared:
        lines.append(f"  {plan.padding_cleared} nonzero byte(s) in the final padding {would}zeroed")
    if plan.moved_tensors:
        lines.append(f"  {plan.moved_tensors} tensor offset(s) {would}rewritten, alignment kept")
    if plan.unclaimed_zeroed:
        lines.append(f"  unclaimed bytes {would}zeroed: {plan.unclaimed_nonzero} were not zero")
    for item in plan.stripped:
        lines.append(
            f"  {would}stripped {sum(item.removed.values())} invisible character(s) from "
            f"{printable(item.key, 80)} ({_removed_text(item.removed)})"
        )
    for item in plan.left_alone:
        lines.append(
            f"  left alone: {sum(item.removed.values())} invisible character(s) in "
            f"{printable(item.key, 80)} ({_removed_text(item.removed)}); "
            "vocabulary entries and keys are never rewritten"
        )
    for change in plan.templates:
        found = f"; new text has {', '.join(change.findings)}" if change.findings else ""
        lines.append(
            f"  template {printable(change.key, 80)} {would}{change.action} from "
            f"{change.source} ({change.old_chars} -> {change.new_chars} characters){found}"
        )
    lines.extend(f"  note: {printable(note, 300)}" for note in plan.notes)
    if not plan.changed:
        lines.append("  nothing to change; the output would be a byte-identical copy")
    if plan.written:
        check = ", verified" if plan.verified else ""
        lines.append(f"  wrote {printable(plan.written, 300)} ({human_size(plan.out_size)}{check})")
    elif dry_run:
        lines.append(f"  dry run: nothing written, output would be {human_size(plan.out_size)}")
    return "\n".join(lines) + "\n"

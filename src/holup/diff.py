"""`holup diff A B`: what changed between two GGUF files, from their headers alone.

Everything is reported as a change from A to B. The report is built as one plain dictionary (the
JSON document) and the text output is rendered from that dictionary. Strings from the files are
kept raw in the document, where JSON escapes them, and go through `printable` for text.
"""

import hashlib
import json
import math
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from holup import __version__
from holup.engine import ScanResult
from holup.findings import Finding
from holup.ggml_types import GGML_TYPES
from holup.gguf import TOKEN_TYPE_KEY, TOKENS_KEY, ArrayValue, GGUFFile
from holup.provenance import (
    DEFAULT_NAME,
    DIFFERENT,
    EQUIVALENT,
    IDENTICAL,
    PairResult,
    compare_templates,
    comparison_dict,
    label,
    pair_text,
)
from holup.rules.template import TEMPLATE_KEY, extract_templates
from holup.textutil import printable

Doc = dict[str, Any]

ADDED, REMOVED = "added", "removed"
SHORT_STRING = 200  # strings up to this many characters are described whole
SMALL_ARRAY = 16  # arrays up to this many elements are described whole
MAX_TEXT = 20  # entries listed per group in text
MAX_METADATA_TEXT = 100
MAX_JSON = 200  # entries listed per group in JSON

VALUE_TYPES = {
    0: "u8",
    1: "i8",
    2: "u16",
    3: "i16",
    4: "u32",
    5: "i32",
    6: "f32",
    7: "bool",
    8: "string",
    9: "array",
    10: "u64",
    11: "i64",
    12: "f64",
}

# GGUF spells the separator key "seperator"; the correct spelling is checked too.
SPECIAL_IDS = (
    "bos",
    "eos",
    "eot",
    "eom",
    "padding",
    "unknown",
    "seperator",
    "separator",
    "cls",
    "mask",
)
SPECIAL_TOKEN_TYPES = (3, 4)  # control and user-defined
QUANT_KEYS = frozenset({"general.file_type", "general.quantization_version"})
SIZE_LABEL_KEY = "general.size_label"


def _ignored_key(key: str) -> bool:
    return key in QUANT_KEYS or key.startswith("quantize.")


def _squash(text: object) -> str:
    return "".join(str(text).lower().split())


def _type_name(ggml_type: int) -> str:
    known = GGML_TYPES.get(ggml_type)
    return known.name if known else f"type{ggml_type}"


# ---------------------------------------------------------------------------------------------
# Metadata values as small comparable descriptors.


def _scalar(value: object) -> object:
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    return value


def describe(value_type: int, value: object) -> Doc:
    """A JSON-ready description of a metadata value. Equal descriptions mean equal values."""
    kind = VALUE_TYPES.get(value_type, f"type{value_type}")
    if value is None:
        return {"type": kind, "skipped": True}
    if isinstance(value, str):
        raw = value.encode("utf-8", errors="surrogatepass")
        desc: Doc = {"type": kind, "length": len(value), "sha256": hashlib.sha256(raw).hexdigest()}
        if len(value) <= SHORT_STRING:
            desc["value"] = value
        return desc
    if isinstance(value, ArrayValue):
        elem = VALUE_TYPES.get(value.elem_type, f"type{value.elem_type}")
        desc = {"type": kind, "elem_type": elem, "length": value.length, "sha256": value.digest}
        if value.items is not None and value.length <= SMALL_ARRAY:
            desc["items"] = [x if isinstance(x, str) else _scalar(x) for x in value.items]
        return desc
    return {"type": kind, "value": _scalar(value)}


def _quote(value: object) -> str:
    if isinstance(value, str):
        return '"' + printable(value, 60) + '"'
    return printable(str(value), 60)


def show(desc: Doc) -> str:
    """One line of text for a description."""
    if desc.get("skipped"):
        return "(oversized, skipped)"
    if "items" in desc:
        inner = ", ".join(_quote(x) for x in desc["items"])
        return f"[{inner}] ({desc['elem_type']} array)"
    if desc["type"] == "array":
        digest = desc["sha256"]
        tail = f", sha256 {digest[:12]}" if digest else ", no digest"
        return f"{desc['elem_type']} array, {desc['length']} elements{tail}"
    if desc["type"] == "string":
        if "value" in desc:
            return _quote(desc["value"])
        return f"string, {desc['length']} chars, sha256 {desc['sha256'][:12]}"
    return f"{_quote(desc['value'])} ({desc['type']})"


# ---------------------------------------------------------------------------------------------
# Sections.


def _is_template_key(key: str) -> bool:
    return key == TEMPLATE_KEY or key.startswith(TEMPLATE_KEY + ".")


def _entries(g: GGUFFile) -> dict[str, tuple[int, object]]:
    found: dict[str, tuple[int, object]] = {}
    for entry in g.metadata:
        found.setdefault(entry.key, (entry.value_type, entry.value))
    return found


def _header(a: GGUFFile, b: GGUFFile, ignore: bool) -> Doc:
    def count(g: GGUFFile) -> int:
        if not ignore:
            return g.kv_count
        return sum(1 for e in g.metadata if not _ignored_key(e.key))

    rows: list[tuple[str, object, object]] = [
        ("version", a.version, b.version),
        ("alignment", a.alignment, b.alignment),
        ("metadata count", count(a), count(b)),
        ("tensor count", a.tensor_count, b.tensor_count),
    ]
    if not ignore:
        rows += [("file size", a.size, b.size), ("tensor data start", a.data_start, b.data_start)]
    problems_a = {(p.kind, p.message) for p in a.problems}
    problems_b = {(p.kind, p.message) for p in b.problems}

    def listed(items: Iterable[tuple[str, str]]) -> list[Doc]:
        return [{"kind": k, "message": m} for k, m in sorted(items)]

    return {
        "changes": [{"field": f, "a": x, "b": y} for f, x, y in rows if x != y],
        "problems_only_a": listed(problems_a - problems_b),
        "problems_only_b": listed(problems_b - problems_a),
    }


def _only_formatting(da: Doc | None, db: Doc | None) -> bool:
    return bool(
        da
        and db
        and "value" in da
        and "value" in db
        and _squash(da["value"]) == _squash(db["value"])
    )


def _metadata(a: GGUFFile, b: GGUFFile, ignore: bool) -> Doc:
    ea, eb = _entries(a), _entries(b)
    added: list[Doc] = []
    removed: list[Doc] = []
    changed: list[Doc] = []
    ignored: list[str] = []
    for key in sorted(set(ea) | set(eb)):
        if _is_template_key(key):
            continue
        da = describe(*ea[key]) if key in ea else None
        db = describe(*eb[key]) if key in eb else None
        if da == db:
            continue
        if ignore and (_ignored_key(key) or (key == SIZE_LABEL_KEY and _only_formatting(da, db))):
            ignored.append(key)
        elif da is None:
            added.append({"key": key, "value": db})
        elif db is None:
            removed.append({"key": key, "value": da})
        else:
            changed.append({"key": key, "a": da, "b": db})
    return {"added": added, "removed": removed, "changed": changed, "ignored": ignored}


def _template_map(g: GGUFFile) -> dict[str, str]:
    found: dict[str, str] = {}
    for key, source, _ in extract_templates(g):
        name = DEFAULT_NAME if key == TEMPLATE_KEY else key[len(TEMPLATE_KEY) + 1 :]
        found.setdefault(name, source)
    return found


def _one_sided(name: str, status: str, source: str) -> Doc:
    digest = hashlib.sha256(source.encode("utf-8", errors="surrogatepass")).hexdigest()
    return {"name": label(name), "status": status, "length": len(source), "sha256": digest}


def _templates(a: GGUFFile, b: GGUFFile, show_diff: bool) -> list[Doc]:
    ta, tb = _template_map(a), _template_map(b)
    rows: list[Doc] = []
    for name in sorted(set(ta) | set(tb)):
        if name in ta and name in tb:
            cmp = compare_templates(tb[name], ta[name], ours_label="b", theirs_label="a")
            row: Doc = {"name": label(name), "status": cmp.status}
            if cmp.status != IDENTICAL:
                row.update(comparison_dict(cmp, show_diff))
                row["_pair"] = PairResult(name, cmp.status, cmp)
            rows.append(row)
        elif name in tb:
            rows.append(_one_sided(name, ADDED, tb[name]))
        else:
            rows.append(_one_sided(name, REMOVED, ta[name]))
    return rows


def _kept(g: GGUFFile, key: str) -> list | None:
    value = g.get(key)
    return value.items if isinstance(value, ArrayValue) else None


def _signature(g: GGUFFile, key: str) -> tuple[int, str | None] | None:
    value = g.get(key)
    return (value.length, value.digest) if isinstance(value, ArrayValue) else None


def _token_at(tokens: list | None, index: int | None) -> str | None:
    if tokens is None or index is None or not 0 <= index < len(tokens):
        return None
    token = tokens[index]
    return token if isinstance(token, str) else None


def _int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _special_ids(a: GGUFFile, b: GGUFFile) -> list[Doc]:
    toks_a, toks_b = _kept(a, TOKENS_KEY), _kept(b, TOKENS_KEY)
    rows: list[Doc] = []
    for name in SPECIAL_IDS:
        key = f"tokenizer.ggml.{name}_token_id"
        ia, ib = _int(a.get(key)), _int(b.get(key))
        if ia is None and ib is None:
            continue
        ta, tb = _token_at(toks_a, ia), _token_at(toks_b, ib)
        rows.append(
            {
                "name": name,
                "a": ia,
                "b": ib,
                "a_token": ta,
                "b_token": tb,
                "changed": ia != ib or ta != tb,
            }
        )
    return rows


def _special_set(tokens: list, types: list | None) -> set[str]:
    if types is None:
        return set()
    return {
        t
        for t, kind in zip(tokens, types, strict=False)
        if isinstance(t, str) and kind in SPECIAL_TOKEN_TYPES
    }


def _tokenizer(a: GGUFFile, b: GGUFFile) -> Doc:
    toks_a, toks_b = _kept(a, TOKENS_KEY), _kept(b, TOKENS_KEY)
    types_a, types_b = _kept(a, TOKEN_TYPE_KEY), _kept(b, TOKEN_TYPE_KEY)
    sig_a, sig_b = _signature(a, TOKENS_KEY), _signature(b, TOKENS_KEY)
    out: Doc = {
        "special_ids": _special_ids(a, b),
        "vocab_size": {"a": sig_a[0] if sig_a else None, "b": sig_b[0] if sig_b else None},
        "details": toks_a is not None and toks_b is not None,
        "tokens_differ": sig_a != sig_b
        or _signature(a, TOKEN_TYPE_KEY) != _signature(b, TOKEN_TYPE_KEY),
        "changed": [],
        "type_changed": [],
        "added_at_end": [],
        "removed_at_end": [],
        "special_added": [],
        "special_removed": [],
    }
    if toks_a is None or toks_b is None:
        return out
    common = min(len(toks_a), len(toks_b))
    out["changed"] = [
        {"id": i, "a": toks_a[i], "b": toks_b[i]} for i in range(common) if toks_a[i] != toks_b[i]
    ]
    if types_a is not None and types_b is not None:
        both = min(common, len(types_a), len(types_b))
        out["type_changed"] = [
            {"id": i, "a": types_a[i], "b": types_b[i]}
            for i in range(both)
            if types_a[i] != types_b[i]
        ]
    out["added_at_end"] = [{"id": i, "token": toks_b[i]} for i in range(common, len(toks_b))]
    out["removed_at_end"] = [{"id": i, "token": toks_a[i]} for i in range(common, len(toks_a))]
    before, after = _special_set(toks_a, types_a), _special_set(toks_b, types_b)
    out["special_added"] = sorted(after - before)
    out["special_removed"] = sorted(before - after)
    return out


def _tensors(a: GGUFFile, b: GGUFFile, ignore: bool) -> Doc:
    ta = {t.name: t for t in a.tensors}
    tb = {t.name: t for t in b.tensors}
    shape: list[Doc] = []
    kind: list[Doc] = []
    for name in sorted(set(ta) & set(tb)):
        x, y = ta[name], tb[name]
        if x.dims != y.dims:
            shape.append({"name": name, "a": list(x.dims), "b": list(y.dims)})
        if x.ggml_type != y.ggml_type:
            kind.append({"name": name, "a": _type_name(x.ggml_type), "b": _type_name(y.ggml_type)})

    def entry(t: Any) -> Doc:
        return {"name": t.name, "shape": list(t.dims), "type": _type_name(t.ggml_type)}

    counts_a = Counter(_type_name(t.ggml_type) for t in a.tensors)
    counts_b = Counter(_type_name(t.ggml_type) for t in b.tensors)
    return {
        "added": [entry(tb[n]) for n in sorted(set(tb) - set(ta))],
        "removed": [entry(ta[n]) for n in sorted(set(ta) - set(tb))],
        "shape_changed": shape,
        "type_changed": [] if ignore else kind,
        "ignored_type_changes": len(kind) if ignore else 0,
        "type_counts_a": dict(counts_a.most_common()),
        "type_counts_b": dict(counts_b.most_common()),
    }


def _finding_row(f: Finding) -> Doc:
    return {"rule_id": f.rule_id, "severity": f.severity.label, "message": f.message}


def _only_in(source: Sequence[Finding], other: Sequence[Finding]) -> list[Doc]:
    seen = Counter((f.rule_id, f.message) for f in other)
    rows: list[Doc] = []
    for f in sorted(source, key=lambda f: (-f.severity, f.rule_id, f.message)):
        key = (f.rule_id, f.message)
        if seen[key] > 0:
            seen[key] -= 1
        else:
            rows.append(_finding_row(f))
    return rows


# ---------------------------------------------------------------------------------------------
# The report.


def template_state(rows: list[Doc]) -> str:
    statuses = {r["status"] for r in rows}
    if DIFFERENT in statuses:
        return "different"
    if statuses & {ADDED, REMOVED}:
        return "added or removed"
    if EQUIVALENT in statuses:
        return "whitespace-only change"
    return "unchanged"


def _counts(doc: Doc) -> dict[str, int]:
    tok, tens = doc["tokenizer"], doc["tensors"]
    size = tok["vocab_size"]
    tokenizer = (
        sum(1 for r in tok["special_ids"] if r["changed"])
        + sum(
            len(tok[k])
            for k in (
                "changed",
                "type_changed",
                "added_at_end",
                "removed_at_end",
                "special_added",
                "special_removed",
            )
        )
        + (1 if size["a"] != size["b"] else 0)
        + (1 if tok["tokens_differ"] and not tok["details"] else 0)
    )
    header, meta, find = doc["header"], doc["metadata"], doc["findings"]
    return {
        "header": len(header["changes"])
        + len(header["problems_only_a"])
        + len(header["problems_only_b"]),
        "metadata": len(meta["added"]) + len(meta["removed"]) + len(meta["changed"]),
        "tokenizer": tokenizer,
        "tensors_added": len(tens["added"]),
        "tensors_removed": len(tens["removed"]),
        "tensor_shapes": len(tens["shape_changed"]),
        "tensor_types": len(tens["type_changed"]),
        "findings": len(find["only_a"]) + len(find["only_b"]),
    }


def _plural(n: int, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def summary_text(counts: dict[str, int], template: str) -> str:
    return ", ".join(
        [
            _plural(counts["header"], "header change"),
            _plural(counts["metadata"], "metadata change"),
            f"chat template {template}",
            _plural(counts["tokenizer"], "tokenizer change"),
            f"{counts['tensors_added']} tensors added, {counts['tensors_removed']} removed",
            _plural(counts["tensor_shapes"], "tensor shape change"),
            _plural(counts["tensor_types"], "tensor type change"),
            _plural(counts["findings"], "finding difference"),
        ]
    )


@dataclass
class DiffReport:
    doc: Doc

    @property
    def differs(self) -> bool:
        return not self.doc["identical"]


def build_diff(
    a: ScanResult, b: ScanResult, *, ignore_quantization: bool = False, show_diff: bool = False
) -> DiffReport:
    ga, gb = a.gguf, b.gguf
    ignore = ignore_quantization
    templates = _templates(ga, gb, show_diff)
    doc: Doc = {
        "tool": "holup",
        "version": __version__,
        "command": "diff",
        "a": a.path,
        "b": b.path,
        "ignore_quantization": ignore,
        "fetched_bytes": {"a": a.fetched, "b": b.fetched},
        "header": _header(ga, gb, ignore),
        "metadata": _metadata(ga, gb, ignore),
        "chat_templates": templates,
        "tokenizer": _tokenizer(ga, gb),
        "tensors": _tensors(ga, gb, ignore),
        "findings": {
            "only_a": _only_in(a.findings, b.findings),
            "only_b": _only_in(b.findings, a.findings),
        },
    }
    counts = _counts(doc)
    state = template_state(templates)
    doc["identical"] = not any(counts.values()) and state == "unchanged"
    doc["summary"] = {
        "counts": counts,
        "chat_template": state,
        "text": "no differences" if doc["identical"] else summary_text(counts, state),
    }
    return DiffReport(doc)


# ---------------------------------------------------------------------------------------------
# JSON.


def _capped(items: list, name: str, into: Doc) -> None:
    into[name + "_count"] = len(items)
    into[name] = items[:MAX_JSON]


def render_json(report: DiffReport) -> str:
    """The document as JSON. Lists are capped at 200 entries, with `*_count` giving the total."""
    doc = dict(report.doc)
    doc["chat_templates"] = [
        {k: v for k, v in row.items() if k != "_pair"} for row in doc["chat_templates"]
    ]
    meta = dict(doc["metadata"])
    for key in ("added", "removed", "changed"):
        _capped(meta[key], key, meta)
    doc["metadata"] = meta
    tok = dict(doc["tokenizer"])
    for key in (
        "changed",
        "type_changed",
        "added_at_end",
        "removed_at_end",
        "special_added",
        "special_removed",
    ):
        _capped(tok[key], key, tok)
    doc["tokenizer"] = tok
    tens = dict(doc["tensors"])
    for key in ("added", "removed", "shape_changed", "type_changed"):
        _capped(tens[key], key, tens)
    doc["tensors"] = tens
    return json.dumps(doc, indent=2, ensure_ascii=True, default=str) + "\n"


# ---------------------------------------------------------------------------------------------
# Text.


def _listing(
    items: list, mark: str, title: str, fmt: Callable[[Any], str], limit: int = MAX_TEXT
) -> list[str]:
    if not items:
        return []
    lines = [f"  {mark} {title} ({len(items)}):"]
    lines += [f"    {fmt(item)}" for item in items[:limit]]
    if len(items) > limit:
        lines.append(f"    ... and {len(items) - limit} more")
    return lines


def _plain(value: object) -> str:
    return "none" if value is None else printable(str(value), 40)


def _header_lines(header: Doc) -> list[str]:
    lines = [f"  ~ {r['field']}: {_plain(r['a'])} -> {_plain(r['b'])}" for r in header["changes"]]
    for key, where in (("problems_only_b", "B"), ("problems_only_a", "A")):
        for r in header[key]:
            msg = printable(f"{r['kind']}: {r['message']}", 160)
            lines.append(f"  {'+' if where == 'B' else '-'} reader problem only in {where}: {msg}")
    return lines


def _metadata_lines(meta: Doc, ignore: bool) -> list[str]:
    rows = (
        [(r["key"], "+", show(r["value"])) for r in meta["added"]]
        + [(r["key"], "-", show(r["value"])) for r in meta["removed"]]
        + [(r["key"], "~", f"{show(r['a'])} -> {show(r['b'])}") for r in meta["changed"]]
    )
    rows.sort()
    lines = [
        f"  {mark} {printable(key, 80)}: {text}" for key, mark, text in rows[:MAX_METADATA_TEXT]
    ]
    if len(rows) > MAX_METADATA_TEXT:
        lines.append(f"    ... and {len(rows) - MAX_METADATA_TEXT} more")
    if ignore and meta["ignored"]:
        lines.append(f"  ({_plural(len(meta['ignored']), 'quantization-only difference')} ignored)")
    return lines


def _relabel(line: str) -> str:
    """Fix the two fixed headings that name the sides as GGUF and upstream. Content is untouched."""
    body = line.lstrip()
    if body == "diff (upstream to GGUF):":
        return line.replace("upstream to GGUF", "A to B")
    if body.startswith("findings only in the GGUF template "):
        return line.replace("the GGUF template", "B's template", 1)
    return line


def _template_lines(rows: list[Doc], show_diff: bool) -> list[str]:
    lines: list[str] = []
    for row in rows:
        status = row["status"]
        if status == IDENTICAL:
            continue
        name = printable(row["name"], 60)
        if status in (ADDED, REMOVED):
            mark, where = ("+", "B only") if status == ADDED else ("-", "A only")
            digest = row["sha256"][:12]
            lines.append(f"  {mark} {name}: {where}, {row['length']} chars, sha256 {digest}")
            continue
        text = pair_text(row["_pair"], show_diff)
        text[0] = text[0].replace(f"  {name}:", f"  ~ {name}:", 1)
        lines += [_relabel(t) for t in text]
    return lines


def _tok(token: object) -> str:
    return "(none)" if token is None else '"' + printable(str(token), 40) + '"'


def _special_line(r: Doc) -> str:
    def side(index: int | None, token: str | None) -> str:
        return "(unset)" if index is None else f"{index} {_tok(token)}"

    return f"  ~ {r['name']} token id: {side(r['a'], r['a_token'])} -> {side(r['b'], r['b_token'])}"


def _tokenizer_lines(tok: Doc) -> list[str]:
    lines = [_special_line(r) for r in tok["special_ids"] if r["changed"]]
    size = tok["vocab_size"]
    if size["a"] != size["b"]:
        lines.append(f"  ~ vocabulary size: {_plain(size['a'])} -> {_plain(size['b'])}")
    if tok["tokens_differ"] and not tok["details"]:
        lines.append("  ~ the token lists differ (content digest); they were not kept in full")
    lines += _listing(
        tok["changed"],
        "~",
        "token strings changed",
        lambda r: f"{r['id']}: {_tok(r['a'])} -> {_tok(r['b'])}",
    )
    lines += _listing(
        tok["type_changed"],
        "~",
        "token types changed",
        lambda r: f"{r['id']}: {r['a']} -> {r['b']}",
    )
    lines += _listing(
        tok["added_at_end"],
        "+",
        "tokens added at the end",
        lambda r: f"{r['id']}: {_tok(r['token'])}",
    )
    lines += _listing(
        tok["removed_at_end"],
        "-",
        "tokens removed from the end",
        lambda r: f"{r['id']}: {_tok(r['token'])}",
    )
    lines += _listing(
        tok["special_added"], "+", "special tokens added (control or user-defined)", _tok
    )
    lines += _listing(
        tok["special_removed"], "-", "special tokens removed (control or user-defined)", _tok
    )
    return lines


def _shape(dims: list[int]) -> str:
    return " x ".join(str(d) for d in dims)


def _tensor_lines(tens: Doc, ignore: bool) -> list[str]:
    def named(r: Doc) -> str:
        return f"{printable(r['name'], 80)} [{_shape(r['shape'])}] {r['type']}"

    lines = _listing(tens["added"], "+", "tensors added", named)
    lines += _listing(tens["removed"], "-", "tensors removed", named)
    lines += _listing(
        tens["shape_changed"],
        "~",
        "tensor shapes changed",
        lambda r: f"{printable(r['name'], 80)}: [{_shape(r['a'])}] -> [{_shape(r['b'])}]",
    )
    lines += _listing(
        tens["type_changed"],
        "~",
        "tensor types changed",
        lambda r: f"{printable(r['name'], 80)}: {r['a']} -> {r['b']}",
    )
    if not ignore and tens["type_counts_a"] != tens["type_counts_b"]:
        for side in ("a", "b"):
            counts = ", ".join(f"{n} x {t}" for t, n in tens[f"type_counts_{side}"].items())
            lines.append(f"  types in {side.upper()}: {counts or 'none'}")
    if ignore and tens["ignored_type_changes"]:
        lines.append(f"  ({_plural(tens['ignored_type_changes'], 'tensor type change')} ignored)")
    return lines


def _finding_lines(find: Doc) -> list[str]:
    lines: list[str] = []
    for key, mark, where in (("only_b", "+", "only in B"), ("only_a", "-", "only in A")):
        for r in find[key]:
            msg = printable(r["message"], 160)
            lines.append(f"  {mark} {r['rule_id']} {r['severity']:<8} {msg} ({where})")
    return lines


def render_text(report: DiffReport, show_diff: bool = False) -> str:
    doc = report.doc
    ignore = bool(doc["ignore_quantization"])
    out = [f"a: {printable(doc['a'], 300)}", f"b: {printable(doc['b'], 300)}"]
    if ignore:
        out.append("ignoring quantization differences")
    sections = (
        ("header", _header_lines(doc["header"])),
        ("metadata", _metadata_lines(doc["metadata"], ignore)),
        ("chat templates", _template_lines(doc["chat_templates"], show_diff)),
        ("tokenizer", _tokenizer_lines(doc["tokenizer"])),
        ("tensors", _tensor_lines(doc["tensors"], ignore)),
        ("findings", _finding_lines(doc["findings"])),
    )
    for title, lines in sections:
        if lines:
            out += ["", title, *lines]
    out += ["", doc["summary"]["text"]]
    return "\n".join(out) + "\n"

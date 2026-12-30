"""Rules for values that contradict each other: the header against the tensor table.

Loaders that trust the header index buffers with these numbers. Every rule skips quietly when a
key or tensor it needs is missing or has an unexpected type, and when the architecture does not
fit its assumption. Only a plain contradiction is reported.
"""

import math
import re
from collections.abc import Iterable

from holup.findings import Finding, Rule, Severity
from holup.gguf import STRING, ArrayValue, GGUFFile, TensorInfo
from holup.textutil import printable

CAT = "consistency"
MAX_CONTEXT = 2**24
MAX_LISTED = 5

_BLOCK_RE = re.compile(r"blk\.(\d+)\.")
_ATTN_Q_RE = re.compile(r"blk\.\d+\.attn_q\.weight")
_FLOAT_TYPES = (6, 12)


def _r(rule_id: str, title: str, severity: Severity, rationale: str) -> Rule:
    return Rule(rule_id, title, severity, CAT, rationale)


BLOCK_OUT_OF_RANGE = _r(
    "HU301",
    "Tensor belongs to a block beyond block_count",
    Severity.HIGH,
    "A tensor named blk.N.* has N at or above the architecture's block_count. A loader that "
    "sizes its per-layer arrays from block_count and then indexes them by the tensor name reads "
    "or writes past the end.",
)
EMBEDDING_WIDTH = _r(
    "HU302",
    "embedding_length differs from the token embedding width",
    Severity.HIGH,
    "The first dimension of token_embd.weight is the model width. When it differs from the "
    "architecture's embedding_length, activations and weights are sized by different numbers, "
    "which is how a loader ends up reading outside a buffer.",
)
VOCAB_ROWS = _r(
    "HU303",
    "More tokens than rows in the token embedding",
    Severity.HIGH,
    "The tokenizer lists more tokens than token_embd.weight has rows, so the highest token ids "
    "have no embedding and a lookup runs past the table. More rows than tokens is normal "
    "(padded vocabularies) and is not reported.",
)
HEAD_COUNTS = _r(
    "HU304",
    "Attention head counts cannot work",
    Severity.MEDIUM,
    "The head count is zero although attention tensors exist, does not divide the embedding "
    "length when no key length is given, exceeds the key-value head count, or is not a multiple "
    "of it. Per-layer arrays are checked entry by entry and zeros (layers without attention) are "
    "skipped. Loaders derive buffer shapes from these numbers.",
)
IMPLAUSIBLE = _r(
    "HU305",
    "Implausible numeric value",
    Severity.LOW,
    "A context length of 0 or above 16777216, a rope base or normalization epsilon that is not "
    "finite and positive, a NaN under the architecture's keys, or a scalar infinity there. "
    "Per-layer arrays may hold -inf for layers without a feature. Real models carry none of "
    "the rest, and arithmetic on them gives garbage or traps.",
)
MISSING_BLOCK = _r(
    "HU306",
    "A block index has no tensors",
    Severity.MEDIUM,
    "block_count promises blocks 0 to N-1, but some index has no blk.N.* tensor although other "
    "blocks do. The file is truncated, edited, or its block_count is wrong, and a loader will "
    "look for tensors that are not there. Files that are one shard of a split model are skipped, "
    "and so are the last nextn_predict_layers indices (multi-token-prediction blocks, which a "
    "file may omit) and files that hold only those blocks.",
)

RULES = (
    BLOCK_OUT_OF_RANGE,
    EMBEDDING_WIDTH,
    VOCAB_ROWS,
    HEAD_COUNTS,
    IMPLAUSIBLE,
    MISSING_BLOCK,
)


def _int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def _int_list(value: object) -> list[int] | None:
    """A scalar integer or a kept array of integers, as a list. None for anything else."""
    scalar = _int(value)
    if scalar is not None:
        return [scalar]
    if isinstance(value, ArrayValue) and value.items is not None and value.elem_type != STRING:
        items = value.items
        if len(items) == value.length and all(_int(x) is not None for x in items):
            return list(items)
    return None


def _floats(value: object) -> list[float] | None:
    one = _number(value)
    if one is not None:
        return [one]
    if (
        isinstance(value, ArrayValue)
        and value.items is not None
        and value.elem_type in _FLOAT_TYPES
    ):
        return [float(x) for x in value.items]
    return None


def _token_embd(gguf: GGUFFile) -> TensorInfo | None:
    found = [t for t in gguf.tensors if t.name == "token_embd.weight"]
    return found[0] if len(found) == 1 and len(found[0].dims) == 2 else None


def _is_split(gguf: GGUFFile) -> bool:
    parts = _int(gguf.get("split.count"))
    total = _int(gguf.get("split.tensors.count"))
    return (parts is not None and parts > 1) or (total is not None and total != len(gguf.tensors))


def _present_blocks(gguf: GGUFFile) -> dict[int, str]:
    present: dict[int, str] = {}
    for tensor in gguf.tensors:
        match = _BLOCK_RE.match(tensor.name)
        if match and len(match.group(1)) <= 9:
            present.setdefault(int(match.group(1)), tensor.name)
    return present


def holds_only_mtp_blocks(gguf: GGUFFile) -> bool:
    """True for a draft head: every blk.N tensor is one of the last nextn_predict_layers blocks.

    Such a file is used next to a main model, which does the tokenizing of the prompt.
    """
    arch = gguf.get("general.architecture")
    if not isinstance(arch, str) or not gguf.complete:
        return False
    count = _int(gguf.get(f"{arch}.block_count"))
    nextn = _int(gguf.get(f"{arch}.nextn_predict_layers"))
    present = _present_blocks(gguf)
    if not (count and nextn and nextn > 0 and present):
        return False
    return all(i >= count - min(nextn, count) for i in present)


def _block_findings(gguf: GGUFFile, count: int, nextn: int) -> list[Finding]:
    present = _present_blocks(gguf)
    findings: list[Finding] = []
    beyond = sorted(i for i in present if i >= count)
    if beyond:
        shown = ", ".join(printable(present[i], 60) for i in beyond[:MAX_LISTED])
        msg = f"block_count is {count} but tensors exist for block {beyond[-1]}: {shown}"
        findings.append(BLOCK_OUT_OF_RANGE.finding(msg, "block_count"))
    # A partial tensor table (parse stopped early, or one shard of a split model) says nothing
    # about what is absent; no blk. tensors at all means another naming scheme (T5, projectors).
    if gguf.complete and present and not _is_split(gguf) and count <= 1_000_000:
        # The last `nextn` indices are multi-token-prediction blocks: a main model may ship
        # without them, and a file holding only those blocks lacks the earlier ones on purpose.
        main = count - min(max(nextn, 0), count)
        mtp_only = main < count and all(i >= main for i in present)
        missing = [] if mtp_only else [i for i in range(main) if i not in present]
        if missing:
            listed = ", ".join(str(i) for i in missing[:MAX_LISTED])
            more = f" and {len(missing) - MAX_LISTED} more" if len(missing) > MAX_LISTED else ""
            msg = f"no tensors for block {listed}{more} (block_count is {count})"
            findings.append(MISSING_BLOCK.finding(msg, "block_count"))
    return findings


def _head_findings(gguf: GGUFFile, arch: str) -> list[Finding]:
    heads = _int_list(gguf.get(f"{arch}.attention.head_count"))
    if not heads or any(h < 0 for h in heads):
        return []
    where = f"{arch}.attention.head_count"
    if all(h == 0 for h in heads):
        if any(_ATTN_Q_RE.fullmatch(t.name) for t in gguf.tensors):
            return [HEAD_COUNTS.finding("head count is 0 but attention tensors exist", where)]
        return []
    embd = _int(gguf.get(f"{arch}.embedding_length"))
    has_key_length = any(e.key.startswith(f"{arch}.attention.key_length") for e in gguf.metadata)
    if embd and embd > 0 and not has_key_length:
        bad = next((h for h in heads if h and embd % h), None)
        if bad is not None:
            msg = f"embedding_length {embd} is not divisible by head_count {bad}"
            return [HEAD_COUNTS.finding(msg, where)]
    kv = _int_list(gguf.get(f"{arch}.attention.head_count_kv"))
    if not kv or any(k < 0 for k in kv):
        return []
    if len(heads) == len(kv):
        pairs: Iterable[tuple[int, int]] = zip(heads, kv, strict=True)
    elif len(heads) == 1:
        pairs = ((heads[0], k) for k in kv)
    elif len(kv) == 1:
        pairs = ((h, kv[0]) for h in heads)
    else:
        return []
    for h, k in pairs:
        if not h or not k:
            continue
        if k > h:
            return [HEAD_COUNTS.finding(f"head_count_kv {k} exceeds head_count {h}", where)]
        if h % k:
            msg = f"head_count {h} is not a multiple of head_count_kv {k}"
            return [HEAD_COUNTS.finding(msg, where)]
    return []


def _implausible(gguf: GGUFFile, arch: str) -> list[Finding]:
    findings: list[Finding] = []
    context = _int(gguf.get(f"{arch}.context_length"))
    if context is not None and (context == 0 or context > MAX_CONTEXT):
        msg = f"context_length is {context}"
        findings.append(IMPLAUSIBLE.finding(msg, f"{arch}.context_length"))
    positive = (f"{arch}.rope.freq_base", f"{arch}.attention.layer_norm_epsilon")
    positive += (f"{arch}.attention.layer_norm_rms_epsilon",)
    prefix = f"{arch}."
    for entry in gguf.metadata:
        if not entry.key.startswith(prefix):
            continue
        values = _floats(entry.value)
        if values is None:
            continue
        where = f"metadata {entry.key!r}"
        # Per-layer arrays may hold -inf for layers without the feature; NaN is never valid.
        scalar = not isinstance(entry.value, ArrayValue)
        if entry.key in positive and not all(math.isfinite(v) and v > 0 for v in values):
            msg = f"value must be finite and positive, found {printable(str(min(values)), 20)}"
            findings.append(IMPLAUSIBLE.finding(msg, where, entry.offset))
        elif any(math.isnan(v) or (scalar and math.isinf(v)) for v in values):
            findings.append(IMPLAUSIBLE.finding("value is not finite", where, entry.offset))
    return findings


def check(gguf: GGUFFile) -> list[Finding]:
    arch = gguf.get("general.architecture")
    if not isinstance(arch, str) or not arch:
        return []
    findings: list[Finding] = []
    count = _int(gguf.get(f"{arch}.block_count"))
    if count is not None and count > 0:
        nextn = _int(gguf.get(f"{arch}.nextn_predict_layers")) or 0
        findings += _block_findings(gguf, count, nextn)
    embd_tensor = _token_embd(gguf)
    if embd_tensor is not None:
        width = _int(gguf.get(f"{arch}.embedding_length"))
        if width is not None and width != embd_tensor.dims[0]:
            msg = f"embedding_length is {width} but token_embd.weight is {embd_tensor.dims[0]} wide"
            findings.append(EMBEDDING_WIDTH.finding(msg, f"{arch}.embedding_length"))
        tokens = gguf.get("tokenizer.ggml.tokens")
        rows = embd_tensor.dims[1]
        if isinstance(tokens, ArrayValue) and tokens.elem_type == STRING and tokens.length > rows:
            msg = f"{tokens.length} tokens but token_embd.weight has {rows} rows"
            findings.append(VOCAB_ROWS.finding(msg, "tokenizer.ggml.tokens"))
    return findings + _head_findings(gguf, arch) + _implausible(gguf, arch)

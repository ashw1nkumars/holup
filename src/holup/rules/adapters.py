"""Rules for adapter and projector files, checked from one file alone.

An adapter (LoRA) or a multimodal projector is loaded next to a base model, and the loader
trusts the shapes and numbers in its header. See `holup.adapters` for the conventions, taken
from llama.cpp. Every rule skips quietly when a key or tensor it needs is missing, when the
tensor table is partial, and for architectures it does not know. The rules that need the base
model as well are in `holup.pairing`.
"""

import math
from collections import Counter

from holup import adapters
from holup.adapters import ADAPTER, FIXED_GRID, PROJECTOR, LoraLayout
from holup.findings import Finding, Rule, Severity
from holup.gguf import GGUFFile, TensorInfo
from holup.textutil import printable

CAT = "consistency"
MAX_LISTED = 5
MAX_SCALE = 64.0  # alpha / rank above this, or below its inverse, is not a trained adapter
_SMALL = 1 << 24


def _r(rule_id: str, title: str, severity: Severity, rationale: str) -> Rule:
    return Rule(rule_id, title, severity, CAT, rationale)


LORA_INCOMPLETE = _r(
    "HU311",
    "LoRA adapter has an unpaired or stray tensor",
    Severity.MEDIUM,
    "Every adapted weight needs both a .lora_a and a .lora_b tensor, and the only other tensors "
    "an adapter may hold are norm weights. llama.cpp refuses a half pair and any other tensor "
    "when it loads the adapter; a loader that does not check indexes past what the file holds.",
)
LORA_RANK = _r(
    "HU312",
    "LoRA pair whose two halves disagree on the rank",
    Severity.MEDIUM,
    "lora_a is (inputs, rank) and lora_b is (rank, outputs), so the rank must match. llama.cpp "
    "checks it for ordinary weights but not for the token embedding, and scales the update by "
    "alpha divided by the rank it reads from lora_b, so a mismatch gives the wrong scale or "
    "reads past a tensor.",
)
LORA_ALPHA = _r(
    "HU313",
    "LoRA alpha is missing or implausible",
    Severity.LOW,
    "adapter.lora.alpha scales the update by alpha divided by the rank. When the key is absent "
    "or zero llama.cpp reads 0 and applies a scale of 1 whatever the rank; a value that is not a "
    "finite positive number, or a scale far from 1, is not what training produces. A key of the "
    "wrong type aborts the loader.",
)
ADAPTER_HEADER = _r(
    "HU314",
    "Adapter header the loader will refuse",
    Severity.MEDIUM,
    "llama.cpp requires general.type to be adapter, adapter.type to be lora and "
    "general.architecture to name the base architecture, and refuses the file otherwise. A file "
    "with LoRA tensors that does not say it is an adapter, or an adapter with no LoRA tensors, "
    "is not what its header claims.",
)
ADAPTER_TARGETS = _r(
    "HU315",
    "Adapter targets a tensor its architecture does not have",
    Severity.MEDIUM,
    "The base tensor an adapter adapts must exist in models of the architecture named in "
    "general.architecture. The names come from the tensor table of that architecture in "
    "llama.cpp (gguf-py constants). A target outside it, such as a projector tensor, cannot be "
    "applied and means the adapter was converted for another architecture or edited.",
)
PROJECTOR_DIMS = _r(
    "HU316",
    "Projector vision tower dimensions contradict its tensors",
    Severity.MEDIUM,
    "clip.vision.embedding_length and block_count must agree with the v.patch_embd and v.blk.N "
    "tensors the file holds. The clip loader sizes its "
    "buffers from the header and then reads the tensors, so a disagreement is an out-of-bounds "
    "read or a refused file.",
)
PROJECTOR_PATCH = _r(
    "HU317",
    "Projector patch or image size contradicts its tensors",
    Severity.MEDIUM,
    "clip.vision.patch_size must equal the kernel of the v.patch_embd convolution, and for the "
    "fixed-resolution encoders image_size divided by patch_size, squared, must be the number of "
    "positions in v.position_embd (plus one for a class token). The preprocessor cuts images by "
    "the header's numbers and the encoder consumes them by the tensors', so a disagreement "
    "mis-sizes every image buffer.",
)
PROJECTOR_WIDTH = _r(
    "HU318",
    "Projector projection_dim matches none of its projection tensors",
    Severity.LOW,
    "clip.vision.projection_dim (or the audio one) is the width of the vectors handed to the "
    "text model, and some dimension of the mm.* projection tensors must equal it. When none does, "
    "the header or the tensors are wrong; llama.cpp reads the width from the tensors, other "
    "loaders from the header.",
)
PROJECTOR_HEADER = _r(
    "HU319",
    "Projector header the loader will refuse",
    Severity.MEDIUM,
    "A projector is general.architecture clip. llama.cpp builds the encoders the header flags "
    "(clip.has_vision_encoder, clip.has_audio_encoder) from v.* and a.* tensors: a flag with no "
    "tensors behind it, a file that flags nothing, or a general.type of mmproj under another "
    "architecture makes the loader refuse the file or read tensors that are not there.",
)

ADAPTER_ARCH = _r(
    "HU321",
    "Adapter was made for a different architecture than the base model",
    Severity.MEDIUM,
    "An adapter's general.architecture must equal the base model's. llama.cpp refuses the pair "
    "('model arch and LoRA arch mismatch'); a loader that does not check applies deltas computed "
    "for other tensors. Checked when both files are named together.",
)
ADAPTER_SHAPE = _r(
    "HU322",
    "LoRA tensor shape does not fit the base model's weight",
    Severity.MEDIUM,
    "For a base weight with n_in inputs and n_out outputs, lora_a must be (n_in, rank) and "
    "lora_b (rank, n_out); the token embedding is the reverse. A different shape means the "
    "adapter was trained on a model of other dimensions (a different size or base), and applying "
    "it reads or writes outside the weight. Checked when both files are named together.",
)
ADAPTER_MISSING = _r(
    "HU323",
    "Adapter targets a tensor or block the base model does not have",
    Severity.MEDIUM,
    "Every adapted tensor must exist in the base model, so block numbers must be below its "
    "block_count and names must be among its tensors (a tied output head, for instance, has no "
    "output.weight to adapt). llama.cpp refuses the pair ('does not exist in base model'). "
    "Checked when both files are named together.",
)
PROJECTOR_PAIR = _r(
    "HU324",
    "Projector output width differs from the base model's embedding width",
    Severity.MEDIUM,
    "A projector hands the text model vectors of its own width, and token_embd.weight of the "
    "text model must have that width. llama.cpp refuses a mismatch ('mismatch between text model "
    "and mmproj'); a loader that does not check feeds image embeddings of the wrong length into "
    "the model. Checked when both files are named together.",
)
PAIR_ROLE = _r(
    "HU325",
    "A file named as a base model, adapter or projector is not one",
    Severity.MEDIUM,
    "A file given as --lora must be an adapter and one given as --mmproj a projector, and the "
    "base model must be neither. Swapping them is a common mistake and the loader fails with an "
    "unrelated error or loads the wrong thing. Checked when files are named together.",
)

RULES = (
    LORA_INCOMPLETE,
    LORA_RANK,
    LORA_ALPHA,
    ADAPTER_HEADER,
    ADAPTER_TARGETS,
    PROJECTOR_DIMS,
    PROJECTOR_PATCH,
    PROJECTOR_WIDTH,
    PROJECTOR_HEADER,
    ADAPTER_ARCH,
    ADAPTER_SHAPE,
    ADAPTER_MISSING,
    PROJECTOR_PAIR,
    PAIR_ROLE,
)


def _int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _shown(names: list[str]) -> str:
    text = ", ".join(printable(n, 60) for n in names[:MAX_LISTED])
    more = f" and {len(names) - MAX_LISTED} more" if len(names) > MAX_LISTED else ""
    return text + more


# ---------------------------------------------------------------------------------------------
# Adapters.


def _incomplete(layout: LoraLayout) -> list[Finding]:
    findings: list[Finding] = []
    missing_b = [w.target for w in layout.weights.values() if w.b is None]
    missing_a = [w.target for w in layout.weights.values() if w.a is None]
    if missing_b:
        msg = f"{len(missing_b)} lora_a tensor(s) have no lora_b: {_shown(missing_b)}"
        findings.append(LORA_INCOMPLETE.finding(msg, missing_b[0]))
    if missing_a:
        msg = f"{len(missing_a)} lora_b tensor(s) have no lora_a: {_shown(missing_a)}"
        findings.append(LORA_INCOMPLETE.finding(msg, missing_a[0]))
    if layout.strays:
        names = [t.name for t in layout.strays]
        msg = f"tensor(s) that are neither lora_a, lora_b nor a norm weight: {_shown(names)}"
        findings.append(LORA_INCOMPLETE.finding(msg, names[0]))
    return findings


def _ranks(layout: LoraLayout) -> list[Finding]:
    bad: list[str] = []
    for weight in layout.weights.values():
        if weight.a is None or weight.b is None:
            continue
        a, b = weight.rank_a, weight.rank_b
        if a is None or b is None:
            bad.append(f"{weight.target} (a tensor has fewer than 2 dimensions)")
        elif a != b or a == 0:
            bad.append(f"{weight.target} (lora_a rank {a}, lora_b rank {b})")
    if not bad:
        return []
    return [LORA_RANK.finding(f"{len(bad)} pair(s) disagree: {_shown(bad)}", bad[0].split(" ")[0])]


def _alpha(gguf: GGUFFile, layout: LoraLayout) -> list[Finding]:
    entry = next((e for e in gguf.metadata if e.key == "adapter.lora.alpha"), None)
    if entry is None:
        msg = "adapter.lora.alpha is missing: the loader will scale by 1, not alpha / rank"
        near = [e.key for e in gguf.metadata if "alpha" in e.key.lower()]
        if near:
            msg += f" (the file has {printable(near[0], 60)} instead)"
        return [LORA_ALPHA.finding(msg, "adapter.lora.alpha")]
    where = "adapter.lora.alpha"
    value = adapters.alpha(gguf)
    if value is None:
        return [LORA_ALPHA.finding("alpha is not a number", where, entry.offset, Severity.MEDIUM)]
    if not math.isfinite(value) or value < 0:
        msg = f"alpha is {printable(str(value), 20)}, not a finite positive number"
        return [LORA_ALPHA.finding(msg, where, entry.offset, Severity.MEDIUM)]
    if value == 0:
        msg = "alpha is 0: the loader treats it as unset and scales by 1, not alpha / rank"
        return [LORA_ALPHA.finding(msg, where, entry.offset)]
    rank = adapters.typical_rank(layout)
    if rank and not 1 / MAX_SCALE <= value / rank <= MAX_SCALE:
        msg = f"alpha {value:g} with rank {rank} scales the update by {value / rank:g}"
        return [LORA_ALPHA.finding(msg, where, entry.offset)]
    return []


def _header(gguf: GGUFFile, layout: LoraLayout) -> list[Finding]:
    findings: list[Finding] = []
    has_lora = bool(layout.weights)
    general = gguf.get("general.type")
    if general != "adapter":
        what = "is missing" if general is None else f"is {printable(str(general), 40)!r}"
        msg = f"general.type {what} but the file holds LoRA tensors; llama.cpp expects 'adapter'"
        findings.append(ADAPTER_HEADER.finding(msg, "general.type"))
    kind = gguf.get("adapter.type")
    if kind != "lora":
        what = "is missing" if kind is None else f"is {printable(str(kind), 40)!r}"
        msg = f"adapter.type {what}; llama.cpp expects 'lora'"
        findings.append(ADAPTER_HEADER.finding(msg, "adapter.type"))
    arch = gguf.get("general.architecture")
    if not isinstance(arch, str) or not arch:
        msg = "general.architecture is missing, so the base architecture is unknown"
        findings.append(ADAPTER_HEADER.finding(msg, "general.architecture"))
    if gguf.complete and not has_lora and kind == "lora":
        findings.append(ADAPTER_HEADER.finding("an adapter with no LoRA tensors adapts nothing"))
    return findings


def _targets(gguf: GGUFFile, layout: LoraLayout) -> list[Finding]:
    arch = gguf.get("general.architecture")
    if not isinstance(arch, str):
        return []
    foreign = [t for t in layout.weights if t.startswith(("v.", "mm.", "a."))]
    unknown = [t for t in adapters.unknown_targets(layout, arch) if t not in foreign]
    findings: list[Finding] = []
    if foreign:
        msg = f"adapter targets projector tensors, which a text adapter cannot: {_shown(foreign)}"
        findings.append(ADAPTER_TARGETS.finding(msg, foreign[0]))
    if unknown:
        msg = f"{arch} has no tensor named like: {_shown(unknown)}"
        findings.append(ADAPTER_TARGETS.finding(msg, unknown[0]))
    return findings


def _adapter(gguf: GGUFFile) -> list[Finding]:
    layout = adapters.lora_layout(gguf)
    findings = _header(gguf, layout)
    if not gguf.complete or not adapters.is_lora(gguf):
        return findings
    findings += _incomplete(layout) + _ranks(layout) + _targets(gguf, layout)
    if layout.weights:
        findings += _alpha(gguf, layout)
    return findings


# ---------------------------------------------------------------------------------------------
# Projectors.


def _by_name(gguf: GGUFFile) -> dict[str, TensorInfo]:
    counts = Counter(t.name for t in gguf.tensors)
    return {t.name: t for t in gguf.tensors if counts[t.name] == 1}


def patch_kernel(tensor: TensorInfo) -> tuple[int, int] | None:
    """(patch size, embedding width) of a convolutional patch embedding (kw, kh, channels,
    width), or None for any other layout."""
    if len(tensor.dims) == 4 and tensor.dims[0] == tensor.dims[1]:
        return tensor.dims[0], tensor.dims[3]
    return None


def block_numbers(gguf: GGUFFile) -> set[int]:
    found: set[int] = set()
    for tensor in gguf.tensors:
        if tensor.name.startswith("v.blk."):
            digits = tensor.name[len("v.blk.") :].split(".", 1)[0]
            if digits.isdigit() and len(digits) <= adapters.MAX_DIGITS:
                found.add(int(digits))
    return found


def _vision_dims(gguf: GGUFFile, by_name: dict[str, TensorInfo]) -> list[Finding]:
    findings: list[Finding] = []
    embd = _int(gguf.get("clip.vision.embedding_length"))
    patch = by_name.get("v.patch_embd.weight")
    kernel = patch_kernel(patch) if patch is not None else None
    if embd and kernel is not None and kernel[1] != embd:
        msg = f"embedding_length is {embd} but v.patch_embd.weight is {kernel[1]} wide"
        findings.append(PROJECTOR_DIMS.finding(msg, "clip.vision.embedding_length"))
    count = _int(gguf.get("clip.vision.block_count"))
    blocks = block_numbers(gguf)
    if count and 0 < count < _SMALL and blocks:
        where = "clip.vision.block_count"
        if max(blocks) >= count:
            msg = f"block_count is {count} but tensors exist for block {max(blocks)}"
            findings.append(PROJECTOR_DIMS.finding(msg, where))
        elif len(blocks) < count:
            missing = ", ".join(str(i) for i in range(count) if i not in blocks)[:40]
            msg = f"block_count is {count} but there are no tensors for block {missing}"
            findings.append(PROJECTOR_DIMS.finding(msg, where))
    return findings


def _vision_patch(gguf: GGUFFile, by_name: dict[str, TensorInfo]) -> list[Finding]:
    findings: list[Finding] = []
    size = _int(gguf.get("clip.vision.patch_size"))
    patch = by_name.get("v.patch_embd.weight")
    kernel = patch_kernel(patch) if patch is not None else None
    if size and kernel is not None and kernel[0] != size:
        msg = f"patch_size is {size} but the v.patch_embd.weight kernel is {kernel[0]}"
        findings.append(PROJECTOR_PATCH.finding(msg, "clip.vision.patch_size"))
    image = _int(gguf.get("clip.vision.image_size"))
    pos = by_name.get("v.position_embd.weight")
    kind = adapters.projector_type(gguf)
    if size and image and pos is not None and len(pos.dims) == 2 and kind in FIXED_GRID:
        grid = (image // size) ** 2
        if pos.dims[1] not in (grid, grid + 1):
            msg = (
                f"image_size {image} and patch_size {size} give {grid} positions but "
                f"v.position_embd.weight has {pos.dims[1]}"
            )
            findings.append(PROJECTOR_PATCH.finding(msg, "clip.vision.image_size"))
    return findings


def _width(gguf: GGUFFile, kind: str | None) -> list[Finding]:
    if kind in adapters.LEGACY_TYPES:
        return []  # projection_dim is the CLIP tower's own width there, not the text model's
    dims = adapters.projection_dims(gguf)
    if not dims:
        return []
    findings: list[Finding] = []
    for key in ("clip.vision.projection_dim", "clip.audio.projection_dim"):
        value = _int(gguf.get(key))
        if value and value not in dims:
            msg = f"{key.split('.', 1)[1]} is {value} but no projection tensor has that width"
            findings.append(PROJECTOR_WIDTH.finding(msg, key))
    return findings


def _projector_header(gguf: GGUFFile, by_name: dict[str, TensorInfo]) -> list[Finding]:
    findings: list[Finding] = []
    if gguf.get("general.type") == "mmproj" and gguf.get("general.architecture") != "clip":
        msg = "general.type is mmproj but general.architecture is not clip"
        findings.append(PROJECTOR_HEADER.finding(msg, "general.architecture"))
    if not gguf.complete:
        return findings
    names = list(by_name)
    flags = (("clip.has_vision_encoder", "v."), ("clip.has_audio_encoder", "a."))
    for key, prefix in flags:
        # The unified audio encoders keep only their projection, as mm.a.*.
        backed = any(n.startswith((prefix, f"mm.{prefix}")) for n in names)
        if gguf.get(key) is True and not backed:
            msg = f"{key} is set but the file has no {prefix}* tensors"
            findings.append(PROJECTOR_HEADER.finding(msg, key))
    flagged = any(gguf.get(k) is True for k, _ in flags)
    bare = not any(n.startswith(("v.", "a.", "mm.")) for n in names)
    if gguf.get("general.architecture") == "clip" and bare and not flagged:
        findings.append(PROJECTOR_HEADER.finding("the file has no encoder and no tensors"))
    return findings


def _projector(gguf: GGUFFile) -> list[Finding]:
    by_name = _by_name(gguf)
    findings = _projector_header(gguf, by_name)
    if not gguf.complete:
        return findings
    if adapters.has_vision(gguf):
        findings += _vision_dims(gguf, by_name) + _vision_patch(gguf, by_name)
    return findings + _width(gguf, adapters.projector_type(gguf))


def check(gguf: GGUFFile) -> list[Finding]:
    which = adapters.kind(gguf)
    if which == ADAPTER:
        return _adapter(gguf)
    if which == PROJECTOR:
        return _projector(gguf)
    return []

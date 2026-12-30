"""Adapter and projector GGUF files: what they are, and how their tensors fit a base model.

Conventions, from llama.cpp at commit 2a9fb59e7bac6e5c4d24c21bd2919214801cc7c5:

* A LoRA adapter (`convert_lora_to_gguf.py`, loaded by `src/llama-adapter.cpp`) has
  `general.type = adapter`, `adapter.type = lora`, the base architecture in
  `general.architecture` and `adapter.lora.alpha`. Each adapted weight `W` of the base model
  contributes two tensors, `W.lora_a` and `W.lora_b`. For a matrix with dims `(n_in, n_out)`
  (GGUF lists the fastest axis first), `lora_a` is `(n_in, rank)` and `lora_b` is `(rank, n_out)`.
  `token_embd.weight` is the exception: its `lora_a` is `(rank, n_vocab)` and `lora_b` is
  `(rank, n_embd)`. Norm tensors (`*_norm.weight`) may ride along and are ignored by the loader.
* A multimodal projector (`tools/mtmd`, written by `convert_hf_to_gguf.py --mmproj`) has
  `general.architecture = clip`, `clip.projector_type`, `clip.has_vision_encoder` and
  `clip.has_audio_encoder`, vision hyperparameters under `clip.vision.*`, and tensors named
  `v.*` (vision tower), `a.*` (audio tower) and `mm.*` (the projection into the text model).
  Files made before 2025 carry no `general.type`.
"""

import json
import re
from dataclasses import dataclass, field
from functools import cache
from importlib import resources

from holup.gguf import GGUFFile, TensorInfo
from holup.textutil import printable

ADAPTER = "adapter"
PROJECTOR = "projector"
LLAMA_CPP_COMMIT = "2a9fb59e7bac6e5c4d24c21bd2919214801cc7c5"

# Projector types whose vision tower has a fixed grid of positions (verified on real files), and
# the older types, written before clip.projector_type existed or with projection_dim meaning the
# CLIP tower's own width.
FIXED_GRID = frozenset(
    {None, "mlp", "mlp_norm", "gemma3", "qwen3vl_merger", "lfm2", "idefics3", "glm4v", "llama4"}
)
LEGACY_TYPES = frozenset({None, "mlp", "mlp_norm", "ldp", "ldpv2", "resampler", "adapter"})
PROJECTION_PREFIXES = ("mm.", "resampler.", "v.deepstack.", "adapter.")

# Types whose projection_dim is not the width the text model sees, with the tensor and axis the
# loader reads it from instead (mtmd_model::n_mmproj_embd). ggml-org's ultravox files carry the
# adapter's intermediate width, 4096 for a 2048 wide Llama 3.2 1B.
OUTPUT_TENSOR = {"ultravox": ("mm.a.mlp.2.weight", 1)}

LORA_A = ".lora_a"
LORA_B = ".lora_b"
_BLOCK = re.compile(r"blk\.(\d+)\.")
MAX_DIGITS = 9


def _int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def _text(value: object) -> str | None:
    return printable(value, 80) if isinstance(value, str) else None


def kind(gguf: GGUFFile) -> str | None:
    """`adapter`, `projector`, or None for anything else (an ordinary model).

    A model that says `general.type` model and names no `adapter.type` is never an adapter, even
    if it carries LoRA tensors of its own (Granite Switch ships its adapters inside the model).
    """
    general = gguf.get("general.type")
    if general == "adapter" or gguf.get("adapter.type") is not None:
        return ADAPTER
    if general == "mmproj" or gguf.get("general.architecture") == "clip":
        return PROJECTOR
    if general is None and any(t.name.endswith((LORA_A, LORA_B)) for t in gguf.tensors):
        return ADAPTER
    return None


def is_lora(gguf: GGUFFile) -> bool:
    """False for an adapter of another kind (`adapter.type` names it), whose tensors are not
    LoRA pairs."""
    kind_of = gguf.get("adapter.type")
    return kind_of is None or kind_of == "lora"


# ---------------------------------------------------------------------------------------------
# LoRA adapters.


@dataclass
class LoraWeight:
    """The two halves of one adapted weight. Either may be missing in a damaged file."""

    target: str  # the base tensor name, such as blk.0.attn_q.weight
    a: TensorInfo | None = None
    b: TensorInfo | None = None

    @property
    def embedding(self) -> bool:
        return self.target.endswith("token_embd.weight")

    @property
    def rank_a(self) -> int | None:
        if self.a is None or len(self.a.dims) < 2:
            return None
        return self.a.dims[0] if self.embedding else self.a.dims[1]

    @property
    def rank_b(self) -> int | None:
        return self.b.dims[0] if self.b is not None and len(self.b.dims) >= 2 else None


@dataclass
class LoraLayout:
    weights: dict[str, LoraWeight] = field(default_factory=dict)
    strays: list[TensorInfo] = field(default_factory=list)  # neither lora_a, lora_b nor a norm


def lora_layout(gguf: GGUFFile) -> LoraLayout:
    """Pair the `.lora_a` and `.lora_b` tensors the way llama.cpp does, by the name before them."""
    layout = LoraLayout()
    for tensor in gguf.tensors:
        name = tensor.name
        if name.endswith(LORA_A):
            target = name[: -len(LORA_A)]
            layout.weights.setdefault(target, LoraWeight(target)).a = tensor
        elif name.endswith(LORA_B):
            target = name[: -len(LORA_B)]
            layout.weights.setdefault(target, LoraWeight(target)).b = tensor
        elif not name.endswith("_norm.weight"):
            layout.strays.append(tensor)
    return layout


def typical_rank(layout: LoraLayout) -> int | None:
    """The most common rank, read from lora_b the way the loader does. None when unknown."""
    counts: dict[int, int] = {}
    for weight in layout.weights.values():
        rank = weight.rank_b
        if rank:
            counts[rank] = counts.get(rank, 0) + 1
    return max(counts, key=lambda r: (counts[r], r)) if counts else None


def alpha(gguf: GGUFFile) -> float | None:
    return _number(gguf.get("adapter.lora.alpha"))


def _norm_target(name: str) -> str:
    """blk.12.attn_q.weight -> blk.N.attn_q, the form the architecture table uses."""
    name = _BLOCK.sub("blk.N.", name, count=1)
    for suffix in (".weight", ".bias"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


@cache
def _decoder_table() -> tuple[tuple[str, ...], dict[str, tuple[int, ...]]]:
    body = resources.files("holup").joinpath("data", "decoder_tensors.json").read_text("utf-8")
    document = json.loads(body)
    return tuple(document["names"]), {a: tuple(i) for a, i in document["archs"].items()}


def decoder_names(arch: str) -> frozenset[str] | None:
    """The tensor names (block numbers as N, no `.weight`) models of `arch` can have, or None
    when llama.cpp at the pinned commit has no such architecture."""
    names, archs = _decoder_table()
    found = archs.get(arch)
    return None if found is None else frozenset(names[i] for i in found)


def unknown_targets(weights: LoraLayout, arch: str) -> list[str]:
    """Base tensor names an adapter adapts that no model of `arch` has. Empty when the
    architecture is not in the table."""
    allowed = decoder_names(arch)
    if allowed is None:
        return []
    return [t for t in weights.weights if _norm_target(t) not in allowed]


def target_blocks(layout: LoraLayout) -> set[int]:
    found: set[int] = set()
    for target in layout.weights:
        match = _BLOCK.match(target)
        if match and len(match.group(1)) <= MAX_DIGITS:
            found.add(int(match.group(1)))
    return found


def adapter_summary(gguf: GGUFFile) -> dict[str, object]:
    """What the report shows for an adapter."""
    layout = lora_layout(gguf)
    blocks = target_blocks(layout)
    ranks = sorted({w.rank_b for w in layout.weights.values() if w.rank_b})
    out: dict[str, object] = {
        "kind": ADAPTER,
        "type": _text(gguf.get("adapter.type")),
        "architecture": _text(gguf.get("general.architecture")),
        "alpha": alpha(gguf),
        "rank": typical_rank(layout),
        "ranks": ranks,
        "weights": len(layout.weights),
        "blocks": len(blocks),
        "first_block": min(blocks) if blocks else None,
        "last_block": max(blocks) if blocks else None,
        "targets": sorted({_norm_target(t) for t in layout.weights}),
    }
    task = _text(gguf.get("adapter.lora.task_name"))
    if task is not None:
        out["task_name"] = task
    invocation = gguf.get("adapter.alora.invocation_tokens")
    if invocation is not None:
        out["activated"] = True
    return out


# ---------------------------------------------------------------------------------------------
# Projectors.


def projector_type(gguf: GGUFFile) -> str | None:
    for key in ("clip.projector_type", "clip.vision.projector_type", "clip.audio.projector_type"):
        value = gguf.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def projection_dims(gguf: GGUFFile) -> set[int]:
    """Every dimension of the tensors that project into the text model."""
    dims: set[int] = set()
    for tensor in gguf.tensors:
        if tensor.name.startswith(PROJECTION_PREFIXES):
            dims.update(tensor.dims)
    return dims


def has_vision(gguf: GGUFFile) -> bool:
    return gguf.get("clip.has_vision_encoder") is True or any(
        t.name.startswith("v.") for t in gguf.tensors
    )


def has_audio(gguf: GGUFFile) -> bool:
    return gguf.get("clip.has_audio_encoder") is True or any(
        t.name.startswith("a.") for t in gguf.tensors
    )


def projector_summary(gguf: GGUFFile) -> dict[str, object]:
    """What the report shows for a projector."""
    out: dict[str, object] = {
        "kind": PROJECTOR,
        "projector_type": _text(projector_type(gguf)),
        "vision": has_vision(gguf),
        "audio": has_audio(gguf),
    }
    for field_name, key in (
        ("image_size", "clip.vision.image_size"),
        ("patch_size", "clip.vision.patch_size"),
        ("vision_embedding_length", "clip.vision.embedding_length"),
        ("vision_block_count", "clip.vision.block_count"),
        ("projection_dim", "clip.vision.projection_dim"),
        ("audio_projection_dim", "clip.audio.projection_dim"),
    ):
        value = _int(gguf.get(key))
        if value is not None:
            out[field_name] = value
    width = projector_width(gguf)
    if width is not None:
        out["output_width"] = width
    return out


def summary(gguf: GGUFFile) -> dict[str, object] | None:
    which = kind(gguf)
    if which == ADAPTER:
        return adapter_summary(gguf)
    if which == PROJECTOR:
        return projector_summary(gguf)
    return None


def projector_width(projector: GGUFFile) -> int | None:
    """The width of the vectors a projector produces, when the file settles it.

    The metadata (`projection_dim`) counts only when a projection tensor has that width, and
    the older llava layouts, where the key means something else, are read from the last matrix.
    """
    dims = projection_dims(projector)
    which = projector_type(projector)
    if not dims:  # no projection tensors (a speaker encoder): the header is all there is
        for key in ("clip.vision.projection_dim", "clip.audio.projection_dim"):
            value = _int(projector.get(key))
            if value and value > 0:
                return value
        return None
    if which in OUTPUT_TENSOR:
        name, axis = OUTPUT_TENSOR[which]
        found = [t for t in projector.tensors if t.name == name and len(t.dims) > axis]
        return found[0].dims[axis] if len(found) == 1 else None
    if which in LEGACY_TYPES:
        matrices = {}
        for t in projector.tensors:
            parts = t.name.split(".")
            layer = len(parts) == 3 and parts[0] == "mm" and parts[1].isdigit()
            if layer and parts[2] == "weight" and len(t.dims) == 2:
                matrices[int(parts[1])] = t
        return matrices[max(matrices)].dims[1] if matrices else None
    for key in ("clip.vision.projection_dim", "clip.audio.projection_dim"):
        value = _int(projector.get(key))
        if value and value in dims:
            return value
    return None


def describe(gguf: GGUFFile) -> list[str]:
    """Lines for `holup inspect`: what an adapter or projector is. Empty for a model."""
    info = summary(gguf)
    if info is None:
        return []
    if info["kind"] == ADAPTER:
        base = info["architecture"] or "an unknown architecture"
        bits = [f"{info['weights']} adapted weights"]
        if info["blocks"]:
            bits.append(f"blocks {info['first_block']} to {info['last_block']}")
        if info["rank"]:
            bits.append(f"rank {info['rank']}")
        ranks = info["ranks"]
        if isinstance(ranks, list) and len(ranks) > 1:
            bits[-1] = f"ranks {', '.join(str(r) for r in ranks[:6])}"
        bits.append("alpha " + (f"{info['alpha']:g}" if info["alpha"] is not None else "missing"))
        label = "LoRA" if info["type"] == "lora" else info["type"] or "unknown type of"
        lines = [f"kind:     {label} adapter for {base} ({', '.join(bits)})"]
        targets = info["targets"]
        if isinstance(targets, list) and targets:
            shown = ", ".join(printable(t, 40) for t in targets[:12])
            lines.append(f"targets:  {shown}{' ...' if len(targets) > 12 else ''}")
        return lines
    towers = [n for n, on in (("vision", info["vision"]), ("audio", info["audio"])) if on]
    parts = [f"{info['projector_type'] or 'unknown type'}", "+".join(towers) or "no encoder"]
    if "vision_embedding_length" in info:
        parts.append(
            f"vision {info['vision_embedding_length']} wide, {info.get('vision_block_count', '?')} "
            f"blocks, patch {info.get('patch_size', '?')}, image {info.get('image_size', '?')}"
        )
    width = info.get("output_width")
    if width is not None:
        parts.append(f"projects to {width}")
    return [f"kind:     multimodal projector ({'; '.join(parts)})"]

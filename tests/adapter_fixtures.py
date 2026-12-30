"""Synthetic adapters and projectors written the way llama.cpp writes them.

Dimensions are GGUF order (fastest axis first). A base weight (n_in, n_out) gets lora_a
(n_in, rank) and lora_b (rank, n_out); token_embd.weight (n_embd, n_vocab) gets lora_a
(rank, n_vocab) and lora_b (rank, n_embd).
"""

from gguf_writer import F32, STR, Tensor, arr, build, s, u32

N_EMBD, N_VOCAB, N_FF, N_KV, BLOCKS, RANK = 8, 32, 16, 4, 2, 2
Meta = list[tuple[str | bytes, tuple[int, object]]]


def f32(value: float) -> tuple[int, object]:
    return (F32, value)


def base_tensors(
    n_embd: int = N_EMBD, n_vocab: int = N_VOCAB, blocks: int = BLOCKS
) -> list[Tensor]:
    out = [Tensor("token_embd.weight", (n_embd, n_vocab)), Tensor("output_norm.weight", (n_embd,))]
    out.append(Tensor("output.weight", (n_embd, n_vocab)))
    for n in range(blocks):
        out += [
            Tensor(f"blk.{n}.attn_norm.weight", (n_embd,)),
            Tensor(f"blk.{n}.attn_q.weight", (n_embd, n_embd)),
            Tensor(f"blk.{n}.attn_k.weight", (n_embd, N_KV)),
            Tensor(f"blk.{n}.attn_v.weight", (n_embd, N_KV)),
            Tensor(f"blk.{n}.attn_output.weight", (n_embd, n_embd)),
            Tensor(f"blk.{n}.ffn_up.weight", (n_embd, N_FF)),
            Tensor(f"blk.{n}.ffn_down.weight", (N_FF, n_embd)),
        ]
    return out


def base_model(
    arch: str = "llama", n_embd: int = N_EMBD, blocks: int = BLOCKS, **kw: object
) -> bytes:
    meta: Meta = [
        ("general.architecture", s(arch)),
        ("general.type", s("model")),
        (f"{arch}.block_count", u32(blocks)),
        (f"{arch}.embedding_length", u32(n_embd)),
        ("tokenizer.ggml.tokens", arr(STR, [f"t{i}" for i in range(N_VOCAB)])),
    ]
    return build(meta, base_tensors(n_embd, N_VOCAB, blocks), **kw)  # type: ignore[arg-type]


def lora_tensors(
    n_embd: int = N_EMBD, blocks: int = BLOCKS, rank: int = RANK, embeddings: bool = True
) -> list[Tensor]:
    out: list[Tensor] = []
    shapes = {
        "attn_q": (n_embd, n_embd),
        "attn_k": (n_embd, N_KV),
        "attn_v": (n_embd, N_KV),
        "attn_output": (n_embd, n_embd),
        "ffn_up": (n_embd, N_FF),
        "ffn_down": (N_FF, n_embd),
    }
    for n in range(blocks):
        for name, (n_in, n_out) in shapes.items():
            target = f"blk.{n}.{name}.weight"
            out += [
                Tensor(f"{target}.lora_a", (n_in, rank)),
                Tensor(f"{target}.lora_b", (rank, n_out)),
            ]
    if embeddings:
        out += [
            Tensor("token_embd.weight.lora_a", (rank, N_VOCAB)),
            Tensor("token_embd.weight.lora_b", (rank, n_embd)),
            Tensor("output.weight.lora_a", (n_embd, rank)),
            Tensor("output.weight.lora_b", (rank, N_VOCAB)),
        ]
    return out


def adapter_meta(arch: str = "llama", alpha: float | None = 4.0) -> Meta:
    meta: Meta = [
        ("general.architecture", s(arch)),
        ("general.type", s("adapter")),
        ("adapter.type", s("lora")),
    ]
    if alpha is not None:
        meta.append(("adapter.lora.alpha", f32(alpha)))
    return meta


def adapter(
    arch: str = "llama",
    alpha: float | None = 4.0,
    tensors: list[Tensor] | None = None,
    meta: Meta | None = None,
    **build_args: object,
) -> bytes:
    use = adapter_meta(arch, alpha) if meta is None else meta
    return build(use, lora_tensors() if tensors is None else tensors, **build_args)  # type: ignore[arg-type]


IMAGE, PATCH, V_EMBD, V_BLOCKS = 32, 4, 12, 2


def projector_tensors(
    width: int = N_EMBD, v_embd: int = V_EMBD, blocks: int = V_BLOCKS
) -> list[Tensor]:
    grid = (IMAGE // PATCH) ** 2
    out = [
        Tensor("v.patch_embd.weight", (PATCH, PATCH, 3, v_embd)),
        Tensor("v.patch_embd.bias", (v_embd,)),
        Tensor("v.position_embd.weight", (v_embd, grid)),
        Tensor("v.post_ln.weight", (v_embd,)),
        Tensor("mm.0.weight", (4 * v_embd, 4 * v_embd)),
        Tensor("mm.2.weight", (4 * v_embd, width)),
    ]
    for n in range(blocks):
        out += [
            Tensor(f"v.blk.{n}.attn_q.weight", (v_embd, v_embd)),
            Tensor(f"v.blk.{n}.ffn_up.weight", (v_embd, 2 * v_embd)),
        ]
    return out


def projector_meta(width: int = N_EMBD, kind: str = "qwen3vl_merger") -> Meta:
    return [
        ("general.architecture", s("clip")),
        ("general.type", s("mmproj")),
        ("clip.projector_type", s(kind)),
        ("clip.has_vision_encoder", (7, True)),
        ("clip.vision.image_size", u32(IMAGE)),
        ("clip.vision.patch_size", u32(PATCH)),
        ("clip.vision.embedding_length", u32(V_EMBD)),
        ("clip.vision.block_count", u32(V_BLOCKS)),
        ("clip.vision.projection_dim", u32(width)),
    ]


def projector(
    width: int = N_EMBD,
    kind: str = "qwen3vl_merger",
    tensors: list[Tensor] | None = None,
    meta: Meta | None = None,
    **build_args: object,
) -> bytes:
    use = projector_meta(width, kind) if meta is None else meta
    return build(use, projector_tensors(width) if tensors is None else tensors, **build_args)  # type: ignore[arg-type]


def replace_meta(meta: Meta, key: str, value: tuple[int, object] | None) -> Meta:
    kept = [(k, v) for k, v in meta if k != key]
    return kept if value is None else kept + [(key, value)]

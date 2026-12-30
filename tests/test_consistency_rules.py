import pytest

from gguf_writer import F32, STR, U32, Tensor, arr, build, s, u32, valid_model
from holup.gguf import Limits, parse_bytes
from holup.rules.consistency import check

BASE = [("general.architecture", s("llama"))]


def ids(
    extra: list,
    tensors: list[Tensor] | None = None,
    only: str | None = None,
    limits: Limits | None = None,
    **build_args: object,
) -> list[str]:
    data = build(BASE + extra, tensors or [], **build_args)  # type: ignore[arg-type]
    found = check(parse_bytes(data, limits))
    return [f.rule_id for f in found if only is None or f.rule_id == only]


def blocks(*numbers: int, prefix: str = "blk") -> list[Tensor]:
    return [Tensor(f"{prefix}.{n}.attn_norm.weight", (4,)) for n in numbers]


def test_valid_model_is_clean() -> None:
    assert check(parse_bytes(valid_model())) == []


# HU301 and HU306


def test_block_beyond_block_count() -> None:
    assert ids([("llama.block_count", u32(2))], blocks(0, 1, 2)) == ["HU301"]
    assert ids([("llama.block_count", u32(2))], blocks(0, 1, 7)) == ["HU301"]


def test_block_count_that_includes_an_mtp_layer_is_fine() -> None:
    assert ids([("llama.block_count", u32(3))], blocks(0, 1, 2)) == []


def test_block_rules_skip_when_inputs_are_unusable() -> None:
    assert ids([], blocks(0, 5)) == []
    assert ids([("llama.block_count", s("2"))], blocks(0, 5)) == []
    assert ids([("llama.block_count", u32(0))], blocks(0, 5)) == []
    assert ids([("llama.block_count", arr(U32, [2]))], blocks(0, 5)) == []
    # Only names that start exactly with blk. count.
    assert ids([("llama.block_count", u32(2))], blocks(0, 9, prefix="mtp.blk")) == []
    assert ids([("llama.block_count", u32(2))], blocks(0, 9, prefix="v.blk")) == []


def test_missing_block_index() -> None:
    found = ids([("llama.block_count", u32(4))], blocks(0, 1, 3))
    assert found == ["HU306"]


def test_nextn_layers_may_be_absent_from_a_main_model() -> None:
    meta = [("llama.block_count", u32(5)), ("llama.nextn_predict_layers", u32(1))]
    assert ids(meta, blocks(0, 1, 2, 3)) == []
    assert ids(meta, blocks(0, 1, 2, 3, 4)) == []
    assert ids(meta, blocks(0, 1, 3)) == ["HU306"]  # a hole in the main stack is still one
    two = [("llama.block_count", u32(5)), ("llama.nextn_predict_layers", u32(2))]
    assert ids(two, blocks(0, 1, 2)) == []
    assert ids(two, blocks(0, 2)) == ["HU306"]


def test_file_with_only_nextn_blocks_is_not_missing_the_rest() -> None:
    meta = [("llama.block_count", u32(5)), ("llama.nextn_predict_layers", u32(1))]
    assert ids(meta, blocks(4)) == []
    two = [("llama.block_count", u32(5)), ("llama.nextn_predict_layers", u32(2))]
    assert ids(two, blocks(3, 4)) == []
    assert ids(two, blocks(4)) == []
    # Without the key, or with a block outside the last N, it is a gap as before.
    assert ids([("llama.block_count", u32(5))], blocks(4)) == ["HU306"]
    assert ids(meta, blocks(3)) == ["HU306"]


def test_nextn_does_not_widen_the_block_limit() -> None:
    meta = [("llama.block_count", u32(5)), ("llama.nextn_predict_layers", u32(1))]
    assert ids(meta, blocks(0, 1, 2, 3, 4, 5)) == ["HU301"]


def test_missing_block_skips_other_layouts_and_partial_tables() -> None:
    meta = [("llama.block_count", u32(4))]
    assert ids(meta, blocks(0, 1, 2, 3)) == []
    assert ids(meta, [Tensor("token_embd.weight", (4, 4))]) == []
    # Encoder-decoder models name their blocks enc.blk and dec.blk.
    assert ids(meta, blocks(0, 1, prefix="enc.blk") + blocks(0, 1, prefix="dec.blk")) == []
    # One shard of a split model holds only some blocks.
    assert ids(meta + [("split.count", u32(2))], blocks(0, 1)) == []
    split = meta + [("split.tensors.count", u32(9))]
    assert ids(split, blocks(0, 1)) == []
    # A table that stopped early is not a complete picture.
    cut = build(BASE + meta, blocks(0, 1, 3), tensor_count=9)
    assert not parse_bytes(cut).complete
    assert [f.rule_id for f in check(parse_bytes(cut))] == []


# HU302 and HU303


def embd_meta(width: int) -> list:
    return [("llama.embedding_length", u32(width))]


def test_embedding_width_mismatch() -> None:
    table = [Tensor("token_embd.weight", (8, 6))]
    assert ids(embd_meta(16), table) == ["HU302"]
    assert ids(embd_meta(8), table) == []


def test_embedding_width_skips() -> None:
    assert ids(embd_meta(16), []) == []
    assert ids(embd_meta(16), [Tensor("token_embd.weight", (8, 6, 2))]) == []
    assert ids([("llama.embedding_length", s("16"))], [Tensor("token_embd.weight", (8, 6))]) == []
    assert ids([], [Tensor("token_embd.weight", (8, 6))]) == []
    twice = [Tensor("token_embd.weight", (8, 6)), Tensor("token_embd.weight", (9, 6))]
    assert ids(embd_meta(16), twice) == []


def tokens_meta(n: int) -> list:
    return [("tokenizer.ggml.tokens", arr(STR, [f"t{i}" for i in range(n)]))]


def test_more_tokens_than_rows() -> None:
    table = [Tensor("token_embd.weight", (8, 6))]
    assert ids(tokens_meta(7), table, "HU303") == ["HU303"]
    # Padded vocabularies have more rows than tokens.
    assert ids(tokens_meta(6), table) == []
    assert ids(tokens_meta(3), table) == []


def test_token_rows_skips() -> None:
    table = [Tensor("token_embd.weight", (8, 6))]
    assert ids([], table) == []
    assert ids([("tokenizer.ggml.tokens", s("x"))], table) == []
    assert ids([("tokenizer.ggml.tokens", arr(U32, [1, 2, 3, 4, 5, 6, 7]))], table) == []
    assert ids(tokens_meta(7), [Tensor("token_embd.weight", (8, 6, 1))]) == []
    assert ids(tokens_meta(7), []) == []
    # The count is known even when the list itself was not kept.
    assert ids(tokens_meta(7), table, limits=Limits(keep_token_items=2)) == ["HU303"]


# HU304


def heads(h: object, kv: object = None, embd: int | None = 16, key_length: bool = False) -> list:
    meta: list = [("llama.attention.head_count", h)]
    if kv is not None:
        meta.append(("llama.attention.head_count_kv", kv))
    if embd is not None:
        meta.append(("llama.embedding_length", u32(embd)))
    if key_length:
        meta.append(("llama.attention.key_length", u32(4)))
    return meta


ATTN = [Tensor("blk.0.attn_q.weight", (4, 4))]


def test_zero_heads_with_attention_tensors() -> None:
    assert ids(heads(u32(0), embd=None), ATTN) == ["HU304"]
    assert ids(heads(arr(U32, [0, 0]), embd=None), ATTN) == ["HU304"]


def test_zero_heads_without_attention_is_fine() -> None:
    # Recurrent models store 0 and have no attention tensors.
    assert ids(heads(u32(0), embd=None), [Tensor("blk.0.ssm_in.weight", (4, 4))]) == []


def test_heads_must_divide_embedding_without_key_length() -> None:
    assert ids(heads(u32(5)), only="HU304") == ["HU304"]
    assert ids(heads(u32(4))) == []
    assert ids(heads(u32(5), key_length=True)) == []
    assert ids(heads(u32(5), embd=None)) == []


def test_kv_heads() -> None:
    assert ids(heads(u32(4), u32(8), key_length=True)) == ["HU304"]
    assert ids(heads(u32(8), u32(3), key_length=True)) == ["HU304"]
    assert ids(heads(u32(8), u32(2), key_length=True)) == []
    assert ids(heads(u32(8), u32(8), key_length=True)) == []


def test_per_layer_arrays_skip_zeros() -> None:
    # A hybrid model: attention only on some layers, 0 elsewhere.
    meta = heads(arr(U32, [0, 8, 0, 8]), arr(U32, [0, 2, 0, 2]), key_length=True)
    assert ids(meta, ATTN) == []
    assert ids(heads(u32(8), arr(U32, [0, 2, 0, 4]), key_length=True), ATTN) == []
    assert ids(heads(arr(U32, [0, 8, 0, 8]), u32(2), key_length=True), ATTN) == []


def test_per_layer_arrays_with_a_bad_pair() -> None:
    meta = heads(arr(U32, [0, 8, 0, 8]), arr(U32, [0, 2, 0, 3]), key_length=True)
    assert ids(meta) == ["HU304"]
    assert ids(heads(arr(U32, [4, 5]), key_length=False)) == ["HU304"]


def test_head_counts_skip_when_unusable() -> None:
    assert ids(heads(s("8"), u32(3), key_length=True)) == []
    assert ids(heads(u32(8), s("3"), key_length=True)) == []
    assert ids(heads(arr(F32, [8.0]), u32(3), key_length=True)) == []
    # Arrays of different lengths cannot be paired.
    assert ids(heads(arr(U32, [8, 8, 8]), arr(U32, [3, 3]), key_length=True)) == []


# HU305


def test_context_length_range() -> None:
    assert ids([("llama.context_length", u32(0))]) == ["HU305"]
    assert ids([("llama.context_length", u32(2**24 + 1))]) == ["HU305"]
    assert ids([("llama.context_length", u32(2**24))]) == []
    assert ids([("llama.context_length", u32(131072))]) == []
    assert ids([("llama.context_length", s("0"))]) == []


@pytest.mark.parametrize("key", ["rope.freq_base", "attention.layer_norm_rms_epsilon"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), 0.0, -1.0])
def test_positive_floats(key: str, bad: float) -> None:
    assert ids([(f"llama.{key}", (F32, bad))]) == ["HU305"]


def test_positive_floats_near_misses() -> None:
    assert ids([("llama.rope.freq_base", (F32, 10000.0))]) == []
    assert ids([("llama.attention.layer_norm_epsilon", (F32, 1e-6))]) == []
    assert ids([("llama.attention.layer_norm_epsilon", s("0"))]) == []
    assert ids([("other.rope.freq_base", (F32, 0.0))]) == []


def test_non_finite_floats_under_the_architecture() -> None:
    assert ids([("llama.something.scale", (F32, float("nan")))]) == ["HU305"]
    assert ids([("llama.something.scales", arr(F32, [1.0, float("nan")]))]) == ["HU305"]
    assert ids([("llama.something.scale", (F32, float("inf")))]) == ["HU305"]


def test_infinity_in_a_per_layer_array_is_fine() -> None:
    # Gemma 3n stores -inf for layers without activation sparsity.
    scales = arr(F32, [1.64, 1.64, float("-inf"), float("-inf")])
    assert ids([("llama.activation_sparsity_scale", scales)]) == []
    assert ids([("tokenizer.something", (F32, float("nan")))]) == []


def test_unknown_architecture_skips_everything() -> None:
    data = build([("llama.context_length", u32(0))], blocks(9))
    assert check(parse_bytes(data)) == []
    data = build([("general.architecture", u32(1)), ("llama.context_length", u32(0))])
    assert check(parse_bytes(data)) == []

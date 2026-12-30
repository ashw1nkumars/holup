import math

import pytest

from adapter_fixtures import (
    N_EMBD,
    adapter,
    adapter_meta,
    f32,
    lora_tensors,
    projector,
    projector_meta,
    projector_tensors,
    replace_meta,
)
from gguf_writer import STR, U32, Tensor, s, u32, valid_model
from holup import adapters
from holup.gguf import parse_bytes
from holup.rules import ALL_RULES
from holup.rules.adapters import check


def found(data: bytes, only: str | None = None) -> list[str]:
    return [f.rule_id for f in check(parse_bytes(data)) if only is None or f.rule_id == only]


def messages(data: bytes) -> list[str]:
    return [f.message for f in check(parse_bytes(data))]


def drop(tensors: list[Tensor], *names: str) -> list[Tensor]:
    return [t for t in tensors if t.name not in names]


def test_the_catalog_lists_the_adapter_and_projector_rules() -> None:
    ids = {r.id for r in ALL_RULES}
    assert {f"HU{n}" for n in range(311, 320)} <= ids
    assert {f"HU{n}" for n in range(321, 326)} <= ids
    assert all(r.category == "consistency" for r in ALL_RULES if r.id[2:5] in ("311", "321"))


def test_well_formed_files_are_clean_and_ordinary_models_are_not_adapters() -> None:
    assert found(adapter()) == []
    assert found(projector()) == []
    assert check(parse_bytes(valid_model())) == []
    assert adapters.kind(parse_bytes(adapter())) == adapters.ADAPTER
    assert adapters.kind(parse_bytes(projector())) == adapters.PROJECTOR
    assert adapters.kind(parse_bytes(valid_model())) is None


def test_old_files_without_general_type_are_still_recognised() -> None:
    meta = replace_meta(projector_meta(), "general.type", None)
    assert adapters.kind(parse_bytes(projector(meta=meta))) == adapters.PROJECTOR
    legacy = replace_meta(projector_meta(), "general.type", s("clip-vision"))
    assert found(projector(meta=legacy)) == []


def test_a_file_with_lora_tensors_is_an_adapter_even_without_the_keys() -> None:
    data = adapter(meta=[("general.architecture", s("llama"))])
    assert adapters.kind(parse_bytes(data)) == adapters.ADAPTER
    assert found(data) == ["HU314", "HU314", "HU313"]  # no general.type, adapter.type, alpha


def test_a_model_that_carries_its_own_lora_tensors_is_not_an_adapter() -> None:
    meta = [("general.architecture", s("graniteswitch")), ("general.type", s("model"))]
    data = adapter(meta=meta)  # general.type model, with .lora_a and .lora_b tensors inside
    assert adapters.kind(parse_bytes(data)) is None
    assert found(data) == []


def test_an_adapter_of_another_type_is_judged_by_its_header_only() -> None:
    meta = replace_meta(adapter_meta(), "adapter.type", s("ple"))
    tensors = [Tensor("ple_reader.0.w_vk", (8, 8))]
    assert found(adapter(meta=meta, tensors=tensors)) == ["HU314"]
    assert found(adapter(meta=meta)) == ["HU314"]  # LoRA-looking tensors are not judged either


# HU311


def test_lora_a_without_lora_b() -> None:
    data = adapter(tensors=drop(lora_tensors(), "blk.1.attn_q.weight.lora_b"))
    assert found(data) == ["HU311"]
    assert "blk.1.attn_q.weight" in messages(data)[0]


def test_lora_b_without_lora_a() -> None:
    data = adapter(tensors=drop(lora_tensors(), "output.weight.lora_a"))
    assert found(data) == ["HU311"]


def test_a_tensor_that_is_not_lora_or_norm_is_stray() -> None:
    data = adapter(tensors=lora_tensors() + [Tensor("blk.0.attn_q.weight", (8, 8))])
    assert found(data) == ["HU311"]


def test_norm_tensors_in_an_adapter_are_allowed() -> None:
    extra = [Tensor("blk.0.attn_norm.weight", (8,)), Tensor("output_norm.weight", (8,))]
    assert found(adapter(tensors=lora_tensors() + extra)) == []


# HU312


def test_ranks_that_disagree_inside_a_pair() -> None:
    tensors = lora_tensors()
    tensors[1] = Tensor("blk.0.attn_q.weight.lora_b", (3, N_EMBD))
    assert found(adapter(tensors=tensors)) == ["HU312"]


def test_embedding_ranks_are_checked_on_the_other_axis() -> None:
    tensors = lora_tensors()
    idx = next(i for i, t in enumerate(tensors) if t.name == "token_embd.weight.lora_b")
    tensors[idx] = Tensor("token_embd.weight.lora_b", (5, N_EMBD))
    assert found(adapter(tensors=tensors)) == ["HU312"]


def test_different_ranks_in_different_pairs_are_fine() -> None:
    tensors = lora_tensors()
    tensors[0] = Tensor("blk.0.attn_q.weight.lora_a", (N_EMBD, 4))
    tensors[1] = Tensor("blk.0.attn_q.weight.lora_b", (4, N_EMBD))
    assert found(adapter(tensors=tensors)) == []


def test_a_one_dimensional_lora_tensor_is_reported_not_crashed_on() -> None:
    tensors = lora_tensors()
    tensors[0] = Tensor("blk.0.attn_q.weight.lora_a", (N_EMBD,))
    assert found(adapter(tensors=tensors)) == ["HU312"]


# HU313


def test_alpha_missing() -> None:
    assert found(adapter(alpha=None)) == ["HU313"]


def test_a_misspelled_alpha_key_is_pointed_out() -> None:
    meta = replace_meta(adapter_meta(), "adapter.lora.alpha", None)
    meta.append(("adapter.lora_alpha", f32(1.0)))
    assert "adapter.lora_alpha instead" in messages(adapter(meta=meta))[0]


@pytest.mark.parametrize("alpha", [0.0, -2.0, math.nan, math.inf, 1e9, 1e-9])
def test_alpha_implausible(alpha: float) -> None:
    assert found(adapter(alpha=alpha)) == ["HU313"]


def test_alpha_of_the_wrong_type() -> None:
    meta = replace_meta(adapter_meta(), "adapter.lora.alpha", s("4"))
    assert found(adapter(meta=meta)) == ["HU313"]
    assert check(parse_bytes(adapter(meta=meta)))[0].severity.label == "medium"


@pytest.mark.parametrize("alpha", [1.0, 2.0, 4.0, 16.0, 64.0])
def test_usual_alpha_values_pass(alpha: float) -> None:
    assert found(adapter(alpha=alpha)) == []  # rank 2: scales 0.5 to 32


def test_an_integer_alpha_is_a_number() -> None:
    meta = replace_meta(adapter_meta(), "adapter.lora.alpha", u32(4))
    assert found(adapter(meta=meta)) == []


# HU314


def test_header_the_loader_refuses() -> None:
    meta = replace_meta(adapter_meta(), "general.type", s("model"))
    assert found(adapter(meta=meta)) == ["HU314"]
    meta = replace_meta(adapter_meta(), "adapter.type", s("control_vector"))
    assert found(adapter(meta=meta)) == ["HU314"]
    meta = replace_meta(adapter_meta(), "general.architecture", None)
    assert found(adapter(meta=meta)) == ["HU314"]


def test_an_adapter_with_no_lora_tensors() -> None:
    assert found(adapter(tensors=[Tensor("blk.0.attn_norm.weight", (8,))])) == ["HU314"]


# HU315


def test_target_the_architecture_does_not_have() -> None:
    extra = [
        Tensor("blk.0.attn_bogus.weight.lora_a", (8, 2)),
        Tensor("blk.0.attn_bogus.weight.lora_b", (2, 8)),
    ]
    data = adapter(tensors=lora_tensors() + extra)
    assert found(data) == ["HU315"]
    assert "attn_bogus" in messages(data)[0]


def test_target_that_belongs_to_another_architecture() -> None:
    extra = [
        Tensor("blk.0.ssm_in.weight.lora_a", (8, 2)),
        Tensor("blk.0.ssm_in.weight.lora_b", (2, 8)),
    ]
    assert found(adapter(arch="llama", tensors=lora_tensors() + extra)) == ["HU315"]
    assert found(adapter(arch="mamba", tensors=extra)) == []


def test_projector_tensors_in_an_adapter() -> None:
    extra = [
        Tensor("v.blk.0.attn_q.weight.lora_a", (8, 2)),
        Tensor("v.blk.0.attn_q.weight.lora_b", (2, 8)),
    ]
    assert found(adapter(tensors=lora_tensors() + extra)) == ["HU315"]


def test_unknown_architectures_are_not_judged() -> None:
    extra = [
        Tensor("blk.0.anything.weight.lora_a", (8, 2)),
        Tensor("blk.0.anything.weight.lora_b", (2, 8)),
    ]
    assert found(adapter(arch="zzz-new-arch", tensors=extra)) == []


def test_the_decoder_table_covers_the_common_architectures() -> None:
    for arch in ("llama", "qwen2", "qwen3", "gemma3", "mistral3"):
        names = adapters.decoder_names(arch)
        assert names is not None and {"token_embd", "blk.N.attn_q"} <= names, arch
    assert adapters.decoder_names("not-an-architecture") is None


# HU316


def test_vision_width_that_contradicts_the_patch_embedding() -> None:
    meta = replace_meta(projector_meta(), "clip.vision.embedding_length", u32(16))
    assert found(projector(meta=meta)) == ["HU316"]


def test_vision_block_count_that_contradicts_the_tensors() -> None:
    meta = replace_meta(projector_meta(), "clip.vision.block_count", u32(1))
    assert found(projector(meta=meta)) == ["HU316"]
    meta = replace_meta(projector_meta(), "clip.vision.block_count", u32(3))
    assert found(projector(meta=meta)) == ["HU316"]


def test_vision_rules_skip_projectors_without_a_vision_tower() -> None:
    meta = [
        ("general.architecture", s("clip")),
        ("clip.projector_type", s("voxtral")),
        ("clip.has_audio_encoder", (7, True)),
        ("clip.audio.projection_dim", u32(8)),
    ]
    tensors = [Tensor("a.conv1d.1.weight", (3, 4, 8)), Tensor("mm.a.mlp.2.weight", (8, 8))]
    assert found(projector(meta=meta, tensors=tensors)) == []


# HU317


def test_patch_size_that_contradicts_the_kernel() -> None:
    meta = replace_meta(projector_meta(), "clip.vision.patch_size", u32(8))
    assert found(projector(meta=meta)) == ["HU317", "HU317"]  # the kernel and the grid


def test_image_size_that_contradicts_the_position_table() -> None:
    meta = replace_meta(projector_meta(), "clip.vision.image_size", u32(64))
    assert found(projector(meta=meta)) == ["HU317"]


def test_a_class_token_adds_one_position() -> None:
    tensors = projector_tensors()
    idx = next(i for i, t in enumerate(tensors) if t.name == "v.position_embd.weight")
    tensors[idx] = Tensor("v.position_embd.weight", (12, 65))
    assert found(projector(tensors=tensors)) == []


def test_dynamic_resolution_types_have_no_fixed_grid() -> None:
    meta = replace_meta(projector_meta(kind="gemma4v"), "clip.vision.image_size", u32(64))
    assert found(projector(meta=meta)) == []


# HU318


def test_projection_width_that_no_tensor_has() -> None:
    meta = replace_meta(projector_meta(), "clip.vision.projection_dim", u32(99))
    assert found(projector(meta=meta)) == ["HU318"]


def test_legacy_llava_projection_dim_is_the_clip_width() -> None:
    meta = replace_meta(projector_meta(kind="mlp"), "clip.vision.projection_dim", u32(768))
    meta = replace_meta(meta, "clip.projector_type", None)
    assert found(projector(meta=meta)) == []


# HU319


def test_encoder_flag_without_tensors() -> None:
    tensors = [Tensor("mm.0.weight", (8, 8))]
    meta = projector_meta()
    assert found(projector(meta=meta, tensors=tensors)) == ["HU319"]


def test_mmproj_type_under_another_architecture() -> None:
    meta = replace_meta(projector_meta(), "general.architecture", s("llama"))
    assert "HU319" in found(projector(meta=meta))


def test_a_unified_audio_encoder_keeps_only_its_projection() -> None:
    meta = projector_meta() + [("clip.has_audio_encoder", (7, True))]
    tensors = projector_tensors() + [Tensor("mm.a.input_projection.weight", (4, 8))]
    assert found(projector(meta=meta, tensors=tensors)) == []


# Partial reads and hostile values


def test_a_truncated_tensor_table_is_not_judged() -> None:
    data = adapter(tensors=drop(lora_tensors(), "blk.1.attn_q.weight.lora_b"))
    header_only = parse_bytes(data[:200])
    assert not header_only.complete
    assert [f.rule_id for f in check(header_only) if f.rule_id != "HU314"] == []


def test_strings_in_metadata_cannot_inject_into_the_summary() -> None:
    meta = replace_meta(adapter_meta(), "adapter.lora.task_name", s("x\x1b[31m" + "y" * 500))
    info = adapters.summary(parse_bytes(adapter(meta=meta)))
    assert (
        info is not None
        and "\x1b" not in str(info["task_name"])
        and len(str(info["task_name"])) < 100
    )


def test_arrays_of_the_wrong_type_do_not_crash() -> None:
    from gguf_writer import arr

    meta = replace_meta(adapter_meta(), "adapter.lora.alpha", arr(U32, [1, 2]))
    assert found(adapter(meta=meta)) == ["HU313"]
    meta = replace_meta(projector_meta(), "clip.vision.patch_size", arr(STR, ["a"]))
    assert found(projector(meta=meta)) == []


def test_f32_helper_round_trips() -> None:
    assert f32(1.5) == (6, 1.5)


# The generator for the architecture table (scripts/make_decoder_tensors.py)


def _generator():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / "scripts" / "make_decoder_tensors.py"
    if not path.exists():
        pytest.skip("the generator is not in the source distribution")
    spec = importlib.util.spec_from_file_location("make_decoder_tensors", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CONSTANTS = """
class MODEL_ARCH(IntEnum):
    LLAMA = auto()
    LLAMA2 = auto()
MODEL_ARCH_NAMES: dict[MODEL_ARCH, str] = {
    MODEL_ARCH.LLAMA: "llama",
    MODEL_ARCH.LLAMA2: "llama2",
}
TENSOR_NAMES: dict[MODEL_TENSOR, str] = {
    MODEL_TENSOR.TOKEN_EMBD: "token_embd",
    MODEL_TENSOR.ATTN_Q: "blk.{bid}.attn_q",
    MODEL_TENSOR.FFN_UP_EXP: "blk.{bid}.ffn_up_exps",
}
MODEL_TENSORS: dict[MODEL_ARCH, list[MODEL_TENSOR]] = {
    MODEL_ARCH.LLAMA: [MODEL_TENSOR.TOKEN_EMBD, MODEL_TENSOR.ATTN_Q],
}
MODEL_TENSORS[MODEL_ARCH.LLAMA2] = [
    *MODEL_TENSORS[MODEL_ARCH.LLAMA],
    MODEL_TENSOR.FFN_UP_EXP,
]
"""


def test_the_table_generator_reads_constants_without_running_them() -> None:
    table = _generator().parse(CONSTANTS)
    assert table == {
        "llama": ["blk.N.attn_q", "token_embd"],
        "llama2": ["blk.N.attn_q", "blk.N.ffn_up_exps", "token_embd"],
    }
    # Executing it would raise NameError: IntEnum and auto are not defined here.

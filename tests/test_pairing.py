import json
from pathlib import Path

import pytest

import holup
from adapter_fixtures import (
    N_EMBD,
    adapter,
    base_model,
    projector,
    projector_meta,
    replace_meta,
)
from gguf_writer import Tensor, build, s, u32, valid_model
from holup.cli import EXIT_FINDINGS, EXIT_OK, EXIT_USAGE, main
from holup.guard import EXIT_BLOCKED, discover


@pytest.fixture
def files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "base.gguf").write_bytes(base_model())
    (tmp_path / "lora.gguf").write_bytes(adapter())
    (tmp_path / "proj.gguf").write_bytes(projector())
    return tmp_path


def scan(capsys, *argv: str) -> tuple[int, dict]:
    code = main(["scan", "--format", "json", "--no-policy", *argv])
    out = capsys.readouterr().out
    return code, json.loads(out) if out else {}


def by_name(doc: dict) -> dict[str, list[str]]:
    return {
        f["path"].rsplit("/", 1)[-1]: [x["rule_id"] for x in f["findings"]] for f in doc["files"]
    }


def test_a_matching_pair_is_clean(files, capsys) -> None:
    code, doc = scan(capsys, "base.gguf", "--lora", "lora.gguf", "--mmproj", "proj.gguf")
    assert code == EXIT_OK
    assert by_name(doc) == {"base.gguf": [], "lora.gguf": [], "proj.gguf": []}


def test_the_report_says_what_each_file_is(files, capsys) -> None:
    _, doc = scan(capsys, "base.gguf", "--lora", "lora.gguf", "--mmproj", "proj.gguf")
    kinds = {f["path"].rsplit("/", 1)[-1]: f.get("kind") for f in doc["files"]}
    assert kinds == {"base.gguf": None, "lora.gguf": "adapter", "proj.gguf": "projector"}
    lora = next(f for f in doc["files"] if f["path"].endswith("lora.gguf"))["adapter"]
    assert lora["architecture"] == "llama" and lora["rank"] == 2 and lora["alpha"] == 4.0
    assert lora["blocks"] == 2 and "blk.N.attn_q" in lora["targets"]
    proj = next(f for f in doc["files"] if f["path"].endswith("proj.gguf"))["projector"]
    assert proj["projector_type"] == "qwen3vl_merger" and proj["output_width"] == N_EMBD


def test_files_without_pairing_are_not_checked_against_each_other(files, capsys) -> None:
    (files / "other.gguf").write_bytes(base_model(arch="qwen2"))
    code, doc = scan(capsys, "other.gguf", "lora.gguf")
    assert code == EXIT_OK
    assert by_name(doc)["lora.gguf"] == []


def test_adapter_for_another_architecture(files, capsys) -> None:
    (files / "base.gguf").write_bytes(base_model(arch="qwen2"))
    code, doc = scan(capsys, "base.gguf", "--lora", "lora.gguf")
    assert code == EXIT_FINDINGS
    assert by_name(doc)["lora.gguf"] == ["HU321"]


def test_adapter_trained_on_a_wider_model(files, capsys) -> None:
    (files / "base.gguf").write_bytes(base_model(n_embd=16))
    code, doc = scan(capsys, "base.gguf", "--lora", "lora.gguf")
    assert code == EXIT_FINDINGS
    assert by_name(doc)["lora.gguf"] == ["HU322"]
    assert by_name(doc)["base.gguf"] == []


def test_adapter_with_more_blocks_than_the_base(files, capsys) -> None:
    (files / "base.gguf").write_bytes(base_model(blocks=1))
    _, doc = scan(capsys, "base.gguf", "--lora", "lora.gguf")
    assert by_name(doc)["lora.gguf"] == ["HU323"]
    message = next(f for f in doc["files"] if f["path"].endswith("lora.gguf"))["findings"][0]
    assert "has 1 blocks" in message["message"]


def test_adapter_for_a_tensor_the_base_lacks(files, capsys) -> None:
    base_tensors = [Tensor("token_embd.weight", (8, 32))]
    for n in range(2):
        for part in ("attn_q", "attn_k", "attn_v", "attn_output"):
            n_out = 4 if part in ("attn_k", "attn_v") else 8
            base_tensors.append(Tensor(f"blk.{n}.{part}.weight", (8, n_out)))
    meta = [
        ("general.architecture", s("llama")),
        ("llama.block_count", u32(2)),
        ("llama.embedding_length", u32(8)),
    ]
    (files / "base.gguf").write_bytes(build(meta, base_tensors))
    _, doc = scan(capsys, "base.gguf", "--lora", "lora.gguf")
    assert by_name(doc)["lora.gguf"] == ["HU323"]  # ffn_up, ffn_down and output are missing


def test_a_split_base_is_not_judged_on_tensor_names(files, capsys) -> None:
    meta = [("general.architecture", s("llama")), ("split.count", (4, 3))]
    (files / "base.gguf").write_bytes(build(meta, [Tensor("token_embd.weight", (8, 32))]))
    _, doc = scan(capsys, "base.gguf", "--lora", "lora.gguf")
    assert by_name(doc)["lora.gguf"] == []


def test_a_split_base_is_still_judged_on_the_tensors_it_holds(files, capsys) -> None:
    meta = [
        ("general.architecture", s("llama")),
        ("split.count", (4, 3)),
        ("llama.block_count", u32(1)),
    ]
    tensors = [Tensor("token_embd.weight", (16, 32)), Tensor("blk.0.attn_q.weight", (16, 16))]
    (files / "base.gguf").write_bytes(build(meta, tensors))
    _, doc = scan(capsys, "base.gguf", "--lora", "lora.gguf")
    assert by_name(doc)["lora.gguf"] == ["HU323", "HU322"] or by_name(doc)["lora.gguf"] == [
        "HU322",
        "HU323",
    ]


def test_projector_for_another_text_model(files, capsys) -> None:
    (files / "proj.gguf").write_bytes(projector(width=12))
    code, doc = scan(capsys, "base.gguf", "--mmproj", "proj.gguf")
    assert code == EXIT_FINDINGS
    assert by_name(doc)["proj.gguf"] == ["HU324"]


def test_projector_with_a_wrong_projection_dim_is_not_blamed_on_the_pair(files, capsys) -> None:
    meta = replace_meta(projector_meta(), "clip.vision.projection_dim", u32(32768))
    (files / "proj.gguf").write_bytes(projector(meta=meta))
    _, doc = scan(capsys, "base.gguf", "--mmproj", "proj.gguf")
    assert by_name(doc)["proj.gguf"] == ["HU318"]  # the tensors still end at the base's width


def test_legacy_llava_projector_is_read_from_its_last_matrix(files, capsys) -> None:
    meta = [
        ("general.architecture", s("clip")),
        ("clip.has_vision_encoder", (7, True)),
        ("clip.vision.projection_dim", u32(768)),
    ]
    tensors = [Tensor("v.patch_embd.weight", (4, 4, 3, 12)), Tensor("mm.0.weight", (12, 8))]
    tensors.append(Tensor("mm.2.weight", (8, N_EMBD)))
    (files / "proj.gguf").write_bytes(build(meta, tensors))
    assert scan(capsys, "base.gguf", "--mmproj", "proj.gguf")[0] == EXIT_OK
    (files / "base.gguf").write_bytes(base_model(n_embd=16))
    _, doc = scan(capsys, "base.gguf", "--mmproj", "proj.gguf")
    assert by_name(doc)["proj.gguf"] == ["HU324"]


def test_files_in_the_wrong_role(files, capsys) -> None:
    _, doc = scan(capsys, "base.gguf", "--lora", "proj.gguf", "--mmproj", "lora.gguf")
    assert by_name(doc) == {"base.gguf": [], "lora.gguf": ["HU325"], "proj.gguf": ["HU325"]}
    _, doc = scan(capsys, "lora.gguf", "--lora", "base.gguf")
    assert by_name(doc) == {"lora.gguf": ["HU325"], "base.gguf": ["HU325"]}


def test_pairing_needs_exactly_one_base(files, capsys) -> None:
    assert main(["scan", "--lora", "lora.gguf"]) == EXIT_USAGE
    capsys.readouterr()
    code = main(["scan", "base.gguf", "lora.gguf", "--lora", "lora.gguf"])
    assert code == EXIT_USAGE
    assert "name one base model" in capsys.readouterr().err


def test_a_file_cannot_be_two_roles(files, capsys) -> None:
    code = main(["scan", "base.gguf", "--lora", "lora.gguf", "--mmproj", "lora.gguf"])
    assert code == EXIT_USAGE
    assert "both" in capsys.readouterr().err


def test_ignore_file_applies_to_pair_findings(files, capsys) -> None:
    (files / "base.gguf").write_bytes(base_model(arch="qwen2"))
    (files / ".holupignore").write_text("HU321\n", encoding="utf-8")
    code, doc = scan(capsys, "base.gguf", "--lora", "lora.gguf")
    assert code == EXIT_OK and by_name(doc)["lora.gguf"] == []


def test_python_api_pairs_files(files) -> None:
    report = holup.check("base.gguf", lora=["lora.gguf"], mmproj=["proj.gguf"], policy=False)
    assert report.ok
    (files / "base.gguf").write_bytes(base_model(arch="qwen2"))
    report = holup.check("base.gguf", lora=["lora.gguf"], policy=False)
    assert not report.ok
    with pytest.raises(ValueError, match="one base model"):
        holup.check("base.gguf", "valid.gguf", lora=["lora.gguf"], policy=False)


def test_inspect_shows_what_the_file_is(files, capsys) -> None:
    assert main(["inspect", "lora.gguf", "proj.gguf", "base.gguf"]) == EXIT_OK
    out = capsys.readouterr().out
    assert "kind:     LoRA adapter for llama (" in out and "rank 2, alpha 4" in out
    assert "targets:  blk.N.attn_k" in out
    assert "kind:     multimodal projector (qwen3vl_merger; vision;" in out
    assert "projects to 8" in out
    assert out.count("kind:") == 2


# guard


def guard(capsys, *argv: str) -> tuple[int, str]:
    ran: list[list[str]] = []
    code = main(["guard", "--no-policy", *argv], execute=lambda a: ran.append(a) or 0)
    return code, capsys.readouterr().err + ("RAN" if ran else "")


def test_guard_pairs_the_files_a_command_names(files, capsys) -> None:
    argv = ["--", "llama-server", "-m", "base.gguf", "--lora", "lora.gguf", "--mmproj", "proj.gguf"]
    code, err = guard(capsys, *argv)
    assert code == 0 and "RAN" in err and "3 file(s) scanned, clean" in err
    (files / "proj.gguf").write_bytes(projector(width=12))
    code, err = guard(capsys, *argv)
    assert code == EXIT_BLOCKED and "RAN" not in err and "HU324" in err


def test_guard_pairs_lora_scaled_and_short_flags(files, capsys) -> None:
    (files / "base.gguf").write_bytes(base_model(arch="qwen2"))
    code, err = guard(
        capsys, "--", "llama-cli", "-m", "base.gguf", "--lora-scaled", "lora.gguf:0.5"
    )
    assert code == EXIT_BLOCKED and "HU321" in err
    code, err = guard(capsys, "--", "llama-cli", "-m", "base.gguf", "-mm", "proj.gguf")
    assert code == 0 and "2 file(s) scanned, clean" in err


def test_guard_roles_from_the_command_line(files) -> None:
    (files / "draft.gguf").write_bytes(valid_model())
    argv = ["llama-server", "-m", "base.gguf", "--lora", "lora.gguf", "-md", "draft.gguf"]
    argv += ["--mmproj", "proj.gguf"]
    roles = {t.spec: t.role for t in discover(argv, {}).targets}
    assert roles == {
        "base.gguf": "base",
        "lora.gguf": "adapter",
        "draft.gguf": None,
        "proj.gguf": "projector",
    }


def test_guard_roles_from_the_environment(files) -> None:
    env = {"LLAMA_ARG_MODEL": "base.gguf", "LLAMA_ARG_MMPROJ": "proj.gguf"}
    roles = {t.spec: t.role for t in discover(["llama-server"], env).targets}
    assert roles == {"base.gguf": "base", "proj.gguf": "projector"}


def test_two_base_models_are_not_paired(files, capsys) -> None:
    models = files / "models"
    models.mkdir()
    (models / "a.gguf").write_bytes(base_model(arch="qwen2"))
    (models / "b.gguf").write_bytes(base_model(arch="qwen2"))
    code, doc = scan(capsys, "models", "--lora", "lora.gguf")
    assert code == EXIT_OK and by_name(doc)["lora.gguf"] == []


def test_remote_files_pair_from_their_headers(server, capsys) -> None:
    big = [Tensor("w", (1024, 1024, 4), 0)]
    server.files["base.gguf"] = build(
        [("general.architecture", s("qwen2")), ("qwen2.embedding_length", u32(8))], big
    )
    server.files["lora.gguf"] = adapter()
    server.files["proj.gguf"] = projector(width=12)
    urls = [server.url(f"/files/{n}.gguf") for n in ("base", "lora", "proj")]
    code = main(["scan", "--format", "json", "--no-policy", urls[0], "--lora", urls[1]])
    doc = json.loads(capsys.readouterr().out)
    assert code == EXIT_FINDINGS and by_name(doc)["lora.gguf"] == ["HU321"]
    code = main(["scan", "--no-policy", urls[0], "--mmproj", urls[2]])
    out = capsys.readouterr().out
    assert code == EXIT_FINDINGS and "HU324 medium   projector output is 12 wide" in out
    assert "fetched 1.0 MB of 16.8 MB" in out  # the 16 MiB tensor is never fetched
    assert all(h.range and h.range.startswith("bytes=0-") for h in server.hits)
    assert all(int(h.range.split("-")[1]) < 1 << 21 for h in server.hits if h.range)


def test_ultravox_width_comes_from_its_last_matrix(files, capsys) -> None:
    meta = [
        ("general.architecture", s("clip")),
        ("general.type", s("mmproj")),
        ("clip.projector_type", s("ultravox")),
        ("clip.has_audio_encoder", (7, True)),
        ("clip.audio.projection_dim", u32(16)),  # the adapter's intermediate width
    ]
    tensors = [
        Tensor("a.conv1d.1.weight", (3, 4, 8)),
        Tensor("mm.a.mlp.1.weight", (32, 16)),
        Tensor("mm.a.mlp.2.weight", (8, N_EMBD)),
    ]
    (files / "proj.gguf").write_bytes(build(meta, tensors))
    code, doc = scan(capsys, "base.gguf", "--mmproj", "proj.gguf")
    assert code == EXIT_OK and by_name(doc)["proj.gguf"] == []
    (files / "base.gguf").write_bytes(base_model(n_embd=16))
    _, doc = scan(capsys, "base.gguf", "--mmproj", "proj.gguf")
    assert by_name(doc)["proj.gguf"] == ["HU324"]


def test_a_projector_without_projection_tensors_is_read_from_its_header(files, capsys) -> None:
    meta = [
        ("general.architecture", s("clip")),
        ("general.type", s("mmproj")),
        ("clip.projector_type", s("voxcpm2_spkenc")),
        ("clip.has_audio_encoder", (7, True)),
        ("clip.audio.projection_dim", u32(16)),
    ]
    (files / "proj.gguf").write_bytes(build(meta, [Tensor("a.enc.weight", (4, 4))]))
    _, doc = scan(capsys, "base.gguf", "--mmproj", "proj.gguf")
    assert by_name(doc)["proj.gguf"] == ["HU324"]

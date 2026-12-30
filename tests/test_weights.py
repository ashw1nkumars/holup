import json
import struct

import pytest

import holup
from gguf_writer import Tensor, build, s
from holup import weights
from holup.cli import EXIT_FINDINGS, EXIT_OK, EXIT_USAGE, main
from holup.engine import scan_path
from holup.ggml_types import GGML_TYPES
from holup.gguf import parse_bytes
from holup.pipeline import ScanSettings, add_weights
from holup.remote import RemoteFile, RemoteOptions

F16_ONE = struct.pack("<e", 1.0)
F16_NAN = struct.pack("<H", 0x7E00)
F16_INF = struct.pack("<H", 0x7C00)
F16_NEG_INF = struct.pack("<H", 0xFC00)
META = [("general.architecture", s("llama"))]
BLOCKS = 6  # per tensor: 3 rows of 2 blocks

# Test-side layouts, written out independently of holup.weights.QUANTS: (type id, scale offsets).
QUANT_CASES = {
    "Q4_0": (2, [0]),
    "Q4_1": (3, [0, 2]),
    "Q5_0": (6, [0]),
    "Q5_1": (7, [0, 2]),
    "Q8_0": (8, [0]),
    "Q2_K": (10, [80, 82]),
    "Q3_K": (11, [108]),
    "Q4_K": (12, [0, 2]),
    "Q5_K": (13, [0, 2]),
    "Q6_K": (14, [208]),
    "IQ2_XXS": (16, [0]),
    "IQ2_XS": (17, [0]),
    "IQ3_XXS": (18, [0]),
    "IQ1_S": (19, [0]),
    "IQ4_NL": (20, [0]),
    "IQ3_S": (21, [0]),
    "IQ2_S": (22, [0]),
    "IQ4_XS": (23, [0]),
    "TQ1_0": (34, [52]),
    "TQ2_0": (35, [64]),
    "Q1_0": (41, [0]),
    "Q2_0": (42, [0]),
}
FLOAT_CASES = {"F32": (0, 4), "F16": (1, 2), "BF16": (30, 2), "F64": (28, 8)}


def _quant_blocks(type_id: int, offsets: list[int], scale: bytes | None, fill: int = 0x11):
    """BLOCKS blocks whose scale fields hold `scale` (None leaves them zero)."""
    size = GGML_TYPES[type_id].type_size
    blocks = []
    for _ in range(BLOCKS):
        block = bytearray([fill]) * size
        for off in offsets:
            block[off : off + 2] = scale if scale is not None else bytes(2)
        blocks.append(block)
    return blocks


def _tensor(name, type_id, blocks, dims=None) -> Tensor:
    bs = GGML_TYPES[type_id].block_size
    data = b"".join(bytes(b) for b in blocks)
    return Tensor(name, dims or (bs * 2, 3), type_id, data)


def _iq1m_set(block: bytearray, value: int, junk: int = 0x0ABC) -> None:
    for k in range(4):
        nibble = (value >> (4 * k)) & 0xF
        struct.pack_into("<H", block, 48 + 2 * k, (nibble << 12) | junk)


def _quant_tensor(case: str, scale: bytes | None, name="blk.0.ffn_up.weight") -> Tensor:
    type_id, offsets = QUANT_CASES[case] if case != "IQ1_M" else (29, [])
    blocks = _quant_blocks(type_id, offsets, scale)
    if case == "IQ1_M":
        for b in blocks:
            _iq1m_set(b, struct.unpack("<H", scale)[0] if scale else 0)
    return _tensor(name, type_id, blocks)


def _scan(tmp_path, tensors, sample=None, **kw):
    path = tmp_path / "m.gguf"
    path.write_bytes(build(META, tensors))
    report = holup.check(str(path), policy=False, weights=True, weights_sample=sample, **kw)
    return report.files[0].findings


def _ids(findings):
    return [f.rule_id for f in findings]


def _by(findings, rule):
    return [f for f in findings if f.rule_id == rule]


ALL_CASES = [*QUANT_CASES, "IQ1_M"]


@pytest.mark.parametrize("case", ALL_CASES)
def test_clean_quantized_tensor_has_no_weight_findings(tmp_path, case) -> None:
    findings = _scan(tmp_path, [_quant_tensor(case, F16_ONE)])
    assert _ids(findings) == ["HU336"]
    assert "checked 1 tensors (0 by value, 1 by scale)" in findings[0].message


@pytest.mark.parametrize("bad", [F16_NAN, F16_INF, F16_NEG_INF], ids=["nan", "inf", "-inf"])
@pytest.mark.parametrize("case", ALL_CASES)
def test_non_finite_scale_is_found_at_its_block(tmp_path, case, bad) -> None:
    tensor = _quant_tensor(case, F16_ONE)
    type_id = 29 if case == "IQ1_M" else QUANT_CASES[case][0]
    size = GGML_TYPES[type_id].type_size
    block = 4  # not the first, not the last
    chunk = bytearray(tensor.data)
    if case == "IQ1_M":
        value = struct.unpack("<H", bad)[0]
        patch = bytearray(chunk[block * size : (block + 1) * size])
        _iq1m_set(patch, value)
        chunk[block * size : (block + 1) * size] = patch
    else:
        off = QUANT_CASES[case][1][-1]
        chunk[block * size + off : block * size + off + 2] = bad
    tensor.data = bytes(chunk)
    path = tmp_path / "m.gguf"
    raw = build(META, [tensor])
    path.write_bytes(raw)
    findings = holup.check(str(path), policy=False, weights=True).files[0].findings
    hit = _by(findings, "HU332")
    assert len(hit) == 1 and hit[0].severity.label == "high"
    assert hit[0].location == "blk.0.ffn_up.weight"
    assert "1 NaN or infinite scales" in hit[0].message or "1 infinite scales" in hit[0].message
    assert f"first at block {block}" in hit[0].message
    gguf = parse_bytes(raw)
    assert hit[0].offset == gguf.data_start + block * size


@pytest.mark.parametrize("case", ALL_CASES)
def test_all_zero_scales_are_one_finding(tmp_path, case) -> None:
    findings = _scan(tmp_path, [_quant_tensor(case, None)])
    assert _ids(findings) == ["HU334", "HU336"]
    assert findings[0].severity.label == "medium"


def test_one_zero_scale_block_is_normal(tmp_path) -> None:
    tensor = _quant_tensor("Q4_K", F16_ONE)
    data = bytearray(tensor.data)
    data[0:4] = bytes(4)  # block 0 has d = dmin = 0
    tensor.data = bytes(data)
    assert _ids(_scan(tmp_path, [tensor])) == ["HU336"]


def test_q4_1_with_only_the_min_nonzero_is_not_all_zero(tmp_path) -> None:
    tensor = _quant_tensor("Q4_1", None)
    data = bytearray(tensor.data)
    data[2:4] = F16_ONE  # m of block 0
    tensor.data = bytes(data)
    assert _ids(_scan(tmp_path, [tensor])) == ["HU336"]


FLOAT_VALUES = {
    "F32": {
        "one": 0x3F800000,
        "nan": 0x7FC00000,
        "-nan": 0xFFC00000,
        "inf": 0x7F800000,
        "-inf": 0xFF800000,
        "huge": 0x7F7FFFFF,
        "denormal": 0x00000001,
    },
    "F16": {
        "one": 0x3C00,
        "nan": 0x7E00,
        "-nan": 0xFE00,
        "inf": 0x7C00,
        "-inf": 0xFC00,
        "huge": 0x7BFF,
        "denormal": 0x0001,
    },
    "BF16": {
        "one": 0x3F80,
        "nan": 0x7FC0,
        "-nan": 0xFFC0,
        "inf": 0x7F80,
        "-inf": 0xFF80,
        "huge": 0x7F7F,
        "denormal": 0x0001,
    },
    "F64": {
        "one": 0x3FF0000000000000,
        "nan": 0x7FF8000000000000,
        "-nan": 0xFFF8000000000000,
        "inf": 0x7FF0000000000000,
        "-inf": 0xFFF0000000000000,
        "huge": 0x7FEFFFFFFFFFFFFF,
        "denormal": 0x0000000000000001,
    },
}


def _float_tensor(kind: str, names: list[str], dims=None, name="blk.0.attn_q.weight") -> Tensor:
    type_id, width = FLOAT_CASES[kind]
    data = b"".join(FLOAT_VALUES[kind][n].to_bytes(width, "little") for n in names)
    return Tensor(name, dims or (len(names), 1), type_id, data)


@pytest.mark.parametrize("kind", FLOAT_CASES)
def test_clean_float_tensor_including_huge_and_denormal_values(tmp_path, kind) -> None:
    names = ["one", "huge", "denormal", "one", "huge", "one"]
    assert _ids(_scan(tmp_path, [_float_tensor(kind, names)])) == ["HU336"]


@pytest.mark.parametrize("bad", ["nan", "-nan"])
@pytest.mark.parametrize("kind", FLOAT_CASES)
def test_nan_value_is_high_and_located(tmp_path, kind, bad) -> None:
    names = ["one"] * 7 + [bad] + ["huge"] * 3
    findings = _scan(tmp_path, [_float_tensor(kind, names)])
    hit = _by(findings, "HU331")
    assert len(hit) == 1 and hit[0].severity.label == "high"
    assert "1 NaN or infinite values" in hit[0].message and "first at value 7" in hit[0].message


@pytest.mark.parametrize("bad", ["inf", "-inf"])
@pytest.mark.parametrize("kind", FLOAT_CASES)
def test_infinity_alone_is_medium(tmp_path, kind, bad) -> None:
    names = ["one"] * 5 + [bad, bad] + ["one"]
    hit = _by(_scan(tmp_path, [_float_tensor(kind, names)]), "HU331")
    assert len(hit) == 1 and hit[0].severity.label == "medium"
    assert "2 infinite values" in hit[0].message


def test_nan_among_many_infinities_is_still_high(tmp_path) -> None:
    names = ["inf"] * 100 + ["nan"]  # the NaN is past the values that get decoded one by one
    hit = _by(_scan(tmp_path, [_float_tensor("F16", names)]), "HU331")
    assert hit[0].severity.label == "high" and "101" in hit[0].message


@pytest.mark.parametrize("kind", FLOAT_CASES)
def test_all_zero_float_tensor(tmp_path, kind) -> None:
    type_id, width = FLOAT_CASES[kind]
    flat = Tensor("blk.0.ffn_up.weight", (8, 4), type_id, bytes(32 * width))
    bias = Tensor("blk.0.attn_q.bias", (8,), type_id, bytes(8 * width))
    findings = _scan(tmp_path, [flat, bias])
    zero = {f.location: f.severity.label for f in _by(findings, "HU333")}
    assert zero == {"blk.0.ffn_up.weight": "medium", "blk.0.attn_q.bias": "low"}


def test_findings_across_chunks_are_all_counted(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(weights, "CHUNK", 16)
    names = ["nan" if i % 5 == 0 else "one" for i in range(64)]
    hit = _by(_scan(tmp_path, [_float_tensor("F16", names)]), "HU331")
    assert "13 NaN or infinite values" in hit[0].message and "first at value 0" in hit[0].message
    q = _quant_tensor("Q6_K", F16_ONE)
    data = bytearray(q.data)
    size = GGML_TYPES[14].type_size
    data[5 * size + 208 : 5 * size + 210] = F16_NAN
    q.data = bytes(data)
    hit = _by(_scan(tmp_path, [q]), "HU332")
    assert "first at block 5" in hit[0].message


def test_unchecked_types_are_listed_not_guessed(tmp_path) -> None:
    tensors = [
        Tensor("a.weight", (64, 2), 39),  # MXFP4
        Tensor("b.weight", (256, 2), 15),  # Q8_K
        Tensor("c.weight", (4,), 26),  # I32
        _float_tensor("F32", ["one"] * 4),
    ]
    findings = _scan(tmp_path, tensors)
    assert _ids(findings) == ["HU336", "HU337"]
    note = findings[1].message
    assert "3 tensors" in note and "MXFP4 x 1" in note and "Q8_K x 1" in note and "I32 x 1" in note
    assert findings[1].severity.label == "info"


def test_tensor_past_the_end_is_skipped_and_said(tmp_path) -> None:
    bad = Tensor("big.weight", (4,), 0, bytes(16), offset=1 << 20)
    findings = _scan(tmp_path, [bad, _float_tensor("F32", ["one"] * 4)])
    assert "HU335" in _ids(findings) and "HU336" in _ids(findings)
    assert _by(findings, "HU335")[0].severity.label == "info"


def test_sampling_reads_the_first_and_last_pieces_and_skips_some(tmp_path) -> None:
    # 2 MiB-segments of 1 MiB: 8 segments of F32, sampled at 10% reads 0, and the last.
    per_seg = weights.SEGMENT // 4
    total = per_seg * 8

    def tensor(bad_segment: int) -> Tensor:
        data = bytearray(struct.pack("<f", 1.0)) * total
        data[bad_segment * weights.SEGMENT + 4 : bad_segment * weights.SEGMENT + 8] = struct.pack(
            "<I", 0x7FC00000
        )
        return Tensor("blk.0.attn_q.weight", (total,), 0, bytes(data))

    for seg, found in ((0, True), (7, True), (3, False)):
        findings = _scan(tmp_path, [tensor(seg)], sample=10)
        assert bool(_by(findings, "HU331")) is found, seg
        summary = _by(findings, "HU336")[0].message
        assert "10% sample" in summary
        assert not _by(_scan(tmp_path, [tensor(seg)]), "HU336")[0].message.count("sample")
    full = _scan(tmp_path, [tensor(3)])
    assert _by(full, "HU331")


def test_sample_is_a_percentage() -> None:
    with pytest.raises(ValueError, match="1 to 100"):
        holup.check("x.gguf", policy=False, weights_sample=0)
    with pytest.raises(ValueError, match="1 to 100"):
        ScanSettings(RemoteOptions.from_env(), weights_sample=101)


def test_default_scan_never_reads_tensor_data(tmp_path, monkeypatch) -> None:
    path = tmp_path / "m.gguf"
    path.write_bytes(build(META, [_float_tensor("F32", ["nan", "inf"])]))

    def boom(*args, **kwargs):
        raise AssertionError("tensor data was read")

    monkeypatch.setattr(weights, "scan_weights", boom)
    monkeypatch.setattr(weights, "_scan_float", boom)
    monkeypatch.setattr(weights, "_scan_quant", boom)
    report = holup.check(str(path), policy=False)
    assert not any(f.category == "weights" for f in report.findings)
    assert main(["scan", str(path)]) in (EXIT_OK, EXIT_FINDINGS)


def test_default_scan_does_not_touch_bytes_inside_a_tensor(tmp_path) -> None:
    # The same file with the tensor data replaced by other bytes scans identically.
    a = tmp_path / "a.gguf"
    b = tmp_path / "b.gguf"
    a.write_bytes(build(META, [_float_tensor("F32", ["one"] * 64)]))
    b.write_bytes(build(META, [_float_tensor("F32", ["nan"] * 64)]))
    fa = [(f.rule_id, f.message) for f in scan_path(a).findings]
    fb = [(f.rule_id, f.message) for f in scan_path(b).findings]
    assert fa == fb


def test_remote_files_are_not_read(tmp_path) -> None:
    notes: list[str] = []
    settings = ScanSettings(RemoteOptions.from_env(), weights=True, note=notes.append)
    path = tmp_path / "m.gguf"
    path.write_bytes(build(META))
    result = scan_path(path)
    add_weights(
        result,
        RemoteFile("https://example.invalid/m.gguf", "https://example.invalid/m.gguf"),
        settings,
    )
    assert _ids(result.findings) == ["HU335"]
    assert "local files only" in notes[0]


def test_cli_weights_flag_and_exit_code(tmp_path, capsys) -> None:
    path = tmp_path / "m.gguf"
    path.write_bytes(build(META, [_quant_tensor("Q4_K", F16_NAN)]))
    assert main(["scan", str(path), "--no-policy"]) == EXIT_OK
    capsys.readouterr()
    assert main(["scan", str(path), "--no-policy", "--weights"]) == EXIT_FINDINGS
    out = capsys.readouterr().out
    assert "HU332" in out and "blk.0.ffn_up.weight" in out
    assert main(["scan", str(path), "--no-policy", "--weights-sample", "50", "--format", "json"])
    report = json.loads(capsys.readouterr().out)
    assert {f["rule_id"] for f in report["files"][0]["findings"]} >= {"HU332", "HU336"}


def test_cli_rejects_a_bad_sample(tmp_path, capsys) -> None:
    path = tmp_path / "m.gguf"
    path.write_bytes(build(META))
    assert main(["scan", str(path), "--weights-sample", "0"]) == EXIT_USAGE
    assert "1 to 100" in capsys.readouterr().err


def test_policy_key_turns_weights_on(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "m.gguf").write_bytes(build(META, [_quant_tensor("Q4_K", F16_NAN)]))
    assert "HU332" not in _ids(holup.check("m.gguf", policy=False).files[0].findings)
    (tmp_path / "holup.toml").write_text("[policy]\nweights = true\n", encoding="utf-8")
    assert "HU332" in _ids(holup.check("m.gguf").files[0].findings)
    (tmp_path / "holup.toml").write_text(
        "[policy]\nweights = true\nweights-sample = 0\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="weights-sample"):
        holup.check("m.gguf")


def test_severity_policy_applies_to_weight_rules(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "m.gguf").write_bytes(build(META, [_quant_tensor("Q4_K", F16_NAN)]))
    (tmp_path / "holup.toml").write_text(
        '[policy]\nweights = true\n[policy.severity]\nHU332 = "low"\n', encoding="utf-8"
    )
    findings = holup.check("m.gguf").files[0].findings
    assert [f.severity.label for f in findings if f.rule_id == "HU332"] == ["low"]


def test_layout_table_matches_the_type_table() -> None:
    for type_id, layout in weights.QUANTS.items():
        info = GGML_TYPES[type_id]
        assert info.type_size == layout.stride, info.name
        assert all(0 <= off <= layout.stride - 2 for _, off in layout.fields), info.name
    for type_id, kind in weights.FLOATS.items():
        assert GGML_TYPES[type_id].type_size == kind.width
    assert {GGML_TYPES[t].name for t in weights.QUANTS} == {
        GGML_TYPES[t].name for t, _ in QUANT_CASES.values()
    } | {"IQ1_M"}

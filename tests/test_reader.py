import random
import struct

import pytest

from gguf_writer import ARR, F32, STR, U32, U64, Tensor, arr, build, s, u32, valid_model
from holup.ggml_types import tensor_nbytes
from holup.gguf import ArrayValue, Limits, parse_bytes, parse_path


def kinds(data: bytes, limits: Limits | None = None) -> list[str]:
    return [p.kind for p in parse_bytes(data, limits).problems]


def test_valid_model_parses_cleanly() -> None:
    parsed = parse_bytes(valid_model())
    assert parsed.problems == []
    assert parsed.complete
    assert parsed.version == 3
    assert parsed.get("general.architecture") == "llama"
    assert parsed.get("llama.context_length") == 128
    tokens = parsed.get("tokenizer.ggml.tokens")
    assert isinstance(tokens, ArrayValue) and tokens.items == ["<s>", "a", "b"]
    assert [t.name for t in parsed.tensors] == ["token_embd.weight", "blk.0.attn_q.weight"]
    assert parsed.data_start is not None and parsed.data_start % 32 == 0


def test_parse_path_uses_mmap_and_matches_bytes(tmp_path) -> None:
    path = tmp_path / "m.gguf"
    path.write_bytes(valid_model())
    from_disk = parse_path(path)
    assert from_disk.problems == []
    assert from_disk.get("general.name") == "tiny"


def test_empty_file(tmp_path) -> None:
    path = tmp_path / "empty.gguf"
    path.write_bytes(b"")
    assert [p.kind for p in parse_path(path).problems] == ["truncated"]


def test_missing_file_raises_oserror(tmp_path) -> None:
    with pytest.raises(OSError):
        parse_path(tmp_path / "nope.gguf")


def test_bad_magic() -> None:
    assert kinds(build(magic=b"GGML")) == ["bad_magic"]


@pytest.mark.parametrize("version", [0, 1, 4, 99])
def test_unsupported_version(version: int) -> None:
    assert kinds(build(version=version)) == ["unsupported_version"]


def test_big_endian_is_detected_not_parsed() -> None:
    data = b"GGUF" + struct.pack(">I", 3) + bytes(16)
    parsed = parse_bytes(data)
    assert parsed.big_endian
    assert [p.kind for p in parsed.problems] == ["big_endian"]


def test_absurd_counts() -> None:
    assert kinds(build(kv_count=2**40)) == ["absurd_count"]
    assert kinds(build(tensor_count=2**40)) == ["absurd_count"]


def test_string_past_end() -> None:
    data = bytearray(build([("general.name", s("hello"))]))
    key_len_at = 24
    struct.pack_into("<Q", data, key_len_at, 10**9)
    assert kinds(bytes(data)) == ["string_past_end"]


def test_oversized_string_is_skipped_and_parsing_continues() -> None:
    data = build([("big", s("x" * 100)), ("after", u32(7))])
    parsed = parse_bytes(data, Limits(max_string_bytes=50))
    assert [p.kind for p in parsed.problems] == ["oversized_string"]
    assert parsed.get("after") == 7


def test_invalid_utf8_key_is_reported_and_replaced() -> None:
    parsed = parse_bytes(build([(b"bad\xff", u32(1))]))
    assert [p.kind for p in parsed.problems] == ["invalid_utf8"]
    assert parsed.metadata[0].key == "bad\ufffd"


def test_unknown_value_type_stops_parsing() -> None:
    raw = bytearray(build([("k", u32(1))]))
    struct.pack_into("<I", raw, 24 + 8 + 1, 99)
    parsed = parse_bytes(bytes(raw))
    assert "unknown_type" in [p.kind for p in parsed.problems]
    assert not parsed.complete


def test_deep_array_nesting_is_capped() -> None:
    nested: tuple = arr(U32, [1])
    for _ in range(10):
        nested = arr(ARR, [nested[1]])
    assert "deep_array" in kinds(build([("deep", nested)]))
    ok = build([("shallow", arr(ARR, [(U32, [1, 2])]))])
    assert kinds(ok) == []


def test_array_length_cap() -> None:
    assert kinds(build([("a", arr(U32, [1, 2, 3]))]), Limits(max_array_length=2)) == [
        "absurd_count"
    ]


def test_array_longer_than_file_is_truncated() -> None:
    data = bytearray(build([("a", arr(U32, [1, 2, 3]))]))
    struct.pack_into("<Q", data, 24 + 8 + 1 + 4 + 4, 10**6)
    assert "truncated" in kinds(bytes(data))


def test_long_arrays_keep_no_items() -> None:
    parsed = parse_bytes(build([("a", arr(U32, list(range(300))))]))
    value = parsed.get("a")
    assert isinstance(value, ArrayValue) and value.length == 300 and value.items is None


def test_truncated_tensor_table() -> None:
    data = valid_model()
    parsed = parse_bytes(data[:100])
    assert not parsed.complete
    assert "truncated" in [p.kind for p in parsed.problems]


def test_alignment_is_read_from_metadata() -> None:
    data = build([("general.alignment", u32(64))], [Tensor("t", (32,), 0)], alignment=64)
    parsed = parse_bytes(data)
    assert parsed.alignment == 64 and parsed.declared_alignment == 64
    assert parsed.data_start is not None and parsed.data_start % 64 == 0


def test_bad_alignment_falls_back_to_default() -> None:
    parsed = parse_bytes(build([("general.alignment", u32(48))]))
    assert parsed.declared_alignment == 48 and parsed.alignment == 32


def test_float_and_wide_scalars() -> None:
    parsed = parse_bytes(build([("f", (F32, 0.5)), ("w", (U64, 2**40))]))
    assert parsed.get("f") == 0.5 and parsed.get("w") == 2**40


def test_tensor_nbytes() -> None:
    assert tensor_nbytes(0, (32, 4)) == 512
    assert tensor_nbytes(8, (64, 2)) == 2 * 2 * 34
    assert tensor_nbytes(8, (33, 2)) is None
    assert tensor_nbytes(999, (4,)) is None
    assert tensor_nbytes(40, (64,)) == 36
    assert tensor_nbytes(37, (32,)) is None


def test_random_mutations_never_crash() -> None:
    rng = random.Random(1234)
    base = valid_model()
    limits = Limits(max_string_bytes=4096, max_array_length=10_000)
    for _ in range(3000):
        data = bytearray(base)
        for _ in range(rng.randint(1, 8)):
            data[rng.randrange(len(data))] = rng.randrange(256)
        if rng.random() < 0.3:
            data = data[: rng.randrange(len(data) + 1)]
        parsed = parse_bytes(bytes(data), limits)
        assert parsed.size == len(data)


def test_random_bytes_after_a_valid_header_never_crash() -> None:
    rng = random.Random(99)
    for _ in range(500):
        body = bytes(rng.randrange(256) for _ in range(rng.randint(0, 300)))
        parse_bytes(b"GGUF" + struct.pack("<I", 3) + body)
        parse_bytes(b"GGUF" + struct.pack("<IQQ", 3, 2, 3) + body)


def test_string_type_constant_matches_spec() -> None:
    assert (STR, ARR) == (8, 9)

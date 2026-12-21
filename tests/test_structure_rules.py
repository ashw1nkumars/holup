import struct

import pytest

from gguf_writer import Tensor, build, s, u32, valid_model
from holup.engine import MAX_PER_RULE, scan_bytes
from holup.findings import Severity
from holup.gguf import Limits


def ids(data: bytes, limits: Limits | None = None) -> list[str]:
    found = scan_bytes(data, limits=limits).findings
    return [f.rule_id for f in found if f.category == "structure"]


def test_valid_model_is_clean() -> None:
    assert scan_bytes(valid_model()).findings == []


def test_bad_magic() -> None:
    assert ids(build(magic=b"NOPE")) == ["HU001"]


def test_unsupported_version() -> None:
    assert ids(build(version=7)) == ["HU002"]


def test_big_endian() -> None:
    assert ids(b"GGUF" + struct.pack(">I", 3) + bytes(16)) == ["HU003"]


def test_absurd_count() -> None:
    assert ids(build(kv_count=2**50)) == ["HU004"]


def test_truncated_file() -> None:
    assert "HU005" in ids(valid_model()[:100])


def test_string_past_end() -> None:
    data = bytearray(build([("general.name", s("x"))]))
    struct.pack_into("<Q", data, 24, 2**40)
    assert ids(bytes(data)) == ["HU006"]


def test_invalid_utf8_key() -> None:
    assert ids(build([(b"bad\xff", u32(1))])) == ["HU007"]


def test_duplicate_keys() -> None:
    result = scan_bytes(build([("a", u32(1)), ("a", u32(2)), ("b", u32(3))]))
    findings = [f for f in result.findings if f.category == "structure"]
    assert [f.rule_id for f in findings] == ["HU008"]
    assert findings[0].location == "metadata 'a'"


def test_unknown_value_type() -> None:
    raw = bytearray(build([("k", u32(1))]))
    struct.pack_into("<I", raw, 24 + 8 + 1, 99)
    assert "HU009" in ids(bytes(raw))


def test_deep_arrays() -> None:
    from gguf_writer import ARR, U32, arr

    nested = arr(U32, [1])
    for _ in range(8):
        nested = arr(ARR, [nested[1]])
    assert "HU010" in ids(build([("deep", nested)]))


def test_dimension_overflow() -> None:
    assert ids(build(tensors=[Tensor("t", (2**40, 2**40), 0, data=b"")])) == ["HU011"]


def test_misaligned_offset() -> None:
    data = build(tensors=[Tensor("t", (8,), 0, data=bytes(32), offset=16)])
    assert "HU012" in ids(data)


def test_out_of_bounds() -> None:
    data = build(tensors=[Tensor("t", (8,), 0, data=b"", offset=64 * 1024)])
    assert ids(data) == ["HU013"]


def test_tensor_extends_past_end() -> None:
    data = build(tensors=[Tensor("t", (64,), 0, data=bytes(32))])
    assert ids(data) == ["HU013"]


def test_overlapping_tensors() -> None:
    tensors = [
        Tensor("a", (32,), 0, data=bytes(128), offset=0),
        Tensor("b", (32,), 0, data=bytes(128), offset=64),
    ]
    found = ids(build(tensors=tensors))
    assert "HU014" in found and "HU012" not in found


def test_block_size_mismatch_and_unknown_type() -> None:
    assert ids(build(tensors=[Tensor("t", (33, 2), 8, data=b"")])) == ["HU015"]
    assert "HU015" in ids(build(tensors=[Tensor("t", (4,), 999, data=b"")]))


def test_trailing_bytes() -> None:
    assert ids(build(tensors=[Tensor("t", (8,), 0)], trailing=bytes(100))) == ["HU016"]


def test_gap_between_tensors() -> None:
    tensors = [Tensor("a", (8,), 0, data=bytes(512), offset=0), Tensor("b", (8,), 0, offset=512)]
    assert "HU016" in ids(build(tensors=tensors))


def test_small_padding_is_not_flagged() -> None:
    assert ids(build(tensors=[Tensor("t", (8,), 0)], trailing=bytes(8))) == []


@pytest.mark.parametrize(
    ("alignment", "expected", "pad"),
    [(48, Severity.MEDIUM, 32), (0, Severity.MEDIUM, 32), (4, Severity.LOW, 4)],
)
def test_bad_alignment(alignment: int, expected: Severity, pad: int) -> None:
    findings = [
        f
        for f in scan_bytes(build([("general.alignment", u32(alignment))], alignment=pad)).findings
        if f.category == "structure"
    ]
    assert [(f.rule_id, f.severity) for f in findings] == [("HU017", expected)]


def test_valid_custom_alignment_is_clean() -> None:
    data = build([("general.alignment", u32(64))], [Tensor("t", (16,), 0)], alignment=64)
    assert ids(data) == []


def test_oversized_names_and_strings() -> None:
    assert ids(build(tensors=[Tensor("n" * 65, (8,), 0)])) == ["HU018"]
    assert ids(build([("k", s("x" * 100))]), Limits(max_string_bytes=10)) == ["HU018"]
    assert ids(build([("k" * 70000, u32(1))])) == ["HU018"]


def test_findings_per_rule_are_capped() -> None:
    tensors = [Tensor(f"t{i}", (8,), 0, data=bytes(32), offset=16) for i in range(40)]
    found = [f for f in scan_bytes(build(tensors=tensors)).findings if f.rule_id == "HU012"]
    assert len(found) == MAX_PER_RULE + 1
    assert "not listed" in found[-1].message

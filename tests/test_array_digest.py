import hashlib
import struct

from gguf_writer import I32, STR, Tensor, arr, build, s
from holup.engine import scan_bytes
from holup.gguf import ArrayValue, Limits, parse_bytes


def _array(data: bytes, key: str) -> ArrayValue:
    value = parse_bytes(data).get(key)
    assert isinstance(value, ArrayValue)
    return value


def test_string_array_digest_covers_length_prefixes() -> None:
    value = _array(build([("k", arr(STR, ["ab", "c"]))]), "k")
    raw = struct.pack("<Q", 2) + b"ab" + struct.pack("<Q", 1) + b"c"
    assert value.digest == hashlib.sha256(raw).hexdigest()


def test_scalar_array_digest_is_over_the_raw_bytes() -> None:
    value = _array(build([("k", arr(I32, [1, -2, 3]))]), "k")
    assert value.digest == hashlib.sha256(struct.pack("<3i", 1, -2, 3)).hexdigest()


def test_digest_tells_same_length_arrays_apart() -> None:
    a = _array(build([("k", arr(STR, ["x", "y"]))]), "k")
    b = _array(build([("k", arr(STR, ["x", "z"]))]), "k")
    assert a.length == b.length and a.digest != b.digest


def test_long_arrays_have_a_digest_but_no_items() -> None:
    value = _array(build([("k", arr(I32, list(range(300))))]), "k")
    assert value.items is None and value.digest is not None


def test_token_arrays_are_kept_in_full() -> None:
    tokens = [f"t{i}" for i in range(1000)]
    kinds = [i % 4 for i in range(1000)]
    data = build(
        [
            ("tokenizer.ggml.tokens", arr(STR, tokens)),
            ("tokenizer.ggml.token_type", arr(I32, kinds)),
            ("other.list", arr(STR, tokens)),
        ]
    )
    g = parse_bytes(data)
    assert _array(data, "tokenizer.ggml.tokens").items == tokens
    assert _array(data, "tokenizer.ggml.token_type").items == kinds
    assert _array(data, "other.list").items is None
    assert g.problems == []


def test_token_cap_keeps_only_the_digest() -> None:
    tokens = [f"t{i}" for i in range(1000)]
    data = build([("tokenizer.ggml.tokens", arr(STR, tokens))])
    value = parse_bytes(data, Limits(keep_token_items=500)).get("tokenizer.ggml.tokens")
    assert isinstance(value, ArrayValue)
    assert value.items is None and value.length == 1000 and value.digest is not None


def test_kept_tokens_are_not_scanned_as_metadata_strings() -> None:
    tokens = ["http://example.com/x"] * 400
    data = build(
        [("general.architecture", s("llama")), ("tokenizer.ggml.tokens", arr(STR, tokens))],
        [Tensor("w", (32,), 0)],
    )
    assert not [f for f in scan_bytes(data).findings if "example.com" in f.message]


def test_oversized_string_element_gives_no_digest() -> None:
    data = build([("k", arr(STR, ["a", "b" * 100]))])
    value = parse_bytes(data, Limits(max_string_bytes=10)).get("k")
    assert isinstance(value, ArrayValue) and value.digest is None

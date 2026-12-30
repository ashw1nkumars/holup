import dataclasses

import pytest

from gguf_writer import STR, Tensor, arr, build, s, u32, valid_model
from holup.gguf import (
    BufferSource,
    ByteCapReached,
    NeedMoreData,
    PrefixSource,
    parse_bytes,
    parse_source,
    parse_with_fetch,
)


def big_model() -> bytes:
    tokens = arr(STR, [f"tok{i}" for i in range(5000)])
    meta = [("general.architecture", s("llama")), ("tokenizer.ggml.tokens", tokens)]
    return build(meta, [Tensor("w", (4096, 256), 0)])


def same(a, b) -> bool:
    return dataclasses.asdict(a) == dataclasses.asdict(b)


def test_buffer_source_matches_parse_bytes() -> None:
    data = valid_model()
    assert same(parse_source(BufferSource(data), name="x"), parse_bytes(data, path="x"))


def test_prefix_source_raises_need_more_data_inside_the_file() -> None:
    data = valid_model()
    with pytest.raises(NeedMoreData) as info:
        parse_source(PrefixSource(data[:40], len(data)))
    assert 40 < info.value.end_offset <= len(data)


def test_prefix_with_the_whole_file_needs_nothing() -> None:
    data = valid_model()
    assert same(parse_source(PrefixSource(data, len(data))), parse_bytes(data))


def test_truncated_file_is_a_finding_not_need_more_data() -> None:
    data = valid_model()[:60]
    assert same(parse_source(PrefixSource(data, len(data))), parse_bytes(data))


def test_fetch_loop_matches_parse_bytes_and_stops_early() -> None:
    data = big_model()
    calls: list[tuple[int, int]] = []

    def fetch(start: int, end: int) -> bytes:
        calls.append((start, end))
        return data[start:end]

    parsed = parse_with_fetch(fetch, len(data), name="m")
    assert same(parsed, parse_bytes(data, path="m"))
    assert calls[0] == (0, min(len(data), 1 << 20))
    assert all(a == b for (_, a), (b, _) in zip(calls, calls[1:], strict=False))
    assert calls[-1][1] < len(data)  # tensor data never fetched


def test_fetch_loop_grows_in_steps(monkeypatch) -> None:
    import holup.gguf as gguf

    monkeypatch.setattr(gguf, "FIRST_CHUNK", 2048)
    monkeypatch.setattr(gguf, "MAX_CHUNK", 8192)
    data = big_model()
    calls: list[tuple[int, int]] = []

    def fetch(start: int, end: int) -> bytes:
        calls.append((start, end))
        return data[start:end]

    assert same(parse_with_fetch(fetch, len(data)), parse_bytes(data))
    sizes = [b - a for a, b in calls]
    assert len(calls) > 3 and sizes[1] >= sizes[0] and max(sizes) <= 8192 * 2


def test_fetch_loop_cap_is_an_error_not_a_finding() -> None:
    data = big_model()
    with pytest.raises(ByteCapReached) as info:
        parse_with_fetch(lambda a, b: data[a:b], len(data), max_bytes=2000)
    assert info.value.cap == 2000 and info.value.size == len(data)


def test_fetch_loop_rejects_a_short_answer() -> None:
    data = valid_model()
    with pytest.raises(OSError, match="returned"):
        parse_with_fetch(lambda a, b: data[a : b - 1], len(data))


def test_small_value_reads_across_prefix_boundary() -> None:
    data = build([("general.architecture", s("llama")), ("k", u32(7))])
    end = parse_bytes(data).info_end
    assert end is not None
    for cut in range(8, end):
        with pytest.raises(NeedMoreData):
            parse_source(PrefixSource(data[:cut], len(data)))

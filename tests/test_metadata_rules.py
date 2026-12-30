import base64

import pytest

from gguf_writer import ARR, U8, U32, arr, build, s, u32, valid_model
from holup.engine import scan_bytes, scan_path
from holup.gguf import parse_bytes
from holup.ignore import load_ignore, parse_ignore
from holup.rules.metadata import check

BASE = [("general.architecture", s("llama"))]


def ids(extra: list, only: str | None = None) -> list[str]:
    found = check(parse_bytes(build(BASE + extra)))
    return [f.rule_id for f in found if only is None or f.rule_id == only]


def blob(n: int = 400) -> str:
    return base64.b64encode(bytes(range(256)) * (n // 100 + 1)).decode()[:n]


def test_valid_model_has_no_metadata_findings() -> None:
    assert check(parse_bytes(valid_model())) == []


def test_url_in_unexpected_key_only() -> None:
    assert ids([("general.description", s("see https://example.invalid/a"))]) == ["HU201"]
    assert ids([("general.url", s("https://example.invalid/a"))]) == []
    assert ids([("general.base_model.0.repo_url", s("https://example.invalid/a"))]) == []
    for kind in ("dataset", "base_model"):
        for leaf in ("url", "repo_url", "doi"):
            assert ids([(f"general.{kind}.12.{leaf}", s("https://example.invalid/a"))]) == []
    assert ids([("general.dataset.0.name", s("https://example.invalid/a"))]) == ["HU201"]
    assert ids([("general.dataset.url", s("https://example.invalid/a"))]) == ["HU201"]
    assert ids([("general.dataset.x.url", s("https://example.invalid/a"))]) == ["HU201"]
    assert ids([("general.base_model.0.name", s("https://example.invalid/a"))]) == ["HU201"]
    tags = arr(8, ["fine", "http://example.invalid/x"])
    assert ids([("general.tags", tags)]) == ["HU201"]


def test_base64_and_hex_blobs() -> None:
    assert "HU202" in ids([("general.description", s(blob()))])
    assert "HU202" in ids([("general.description", s("ab12" * 100))])
    assert ids([("general.description", s("a normal sentence " * 40))]) == []


@pytest.mark.parametrize(
    "payload",
    [b"\x7fELF" + bytes(300), b"MZ" + bytes(300), b"#!/bin/sh\n" + bytes(300)],
)
def test_signature_inside_base64(payload: bytes) -> None:
    text = base64.b64encode(payload).decode()
    assert "HU203" in ids([("general.description", s(text))])


def test_text_signatures() -> None:
    assert "HU203" in ids([("general.description", s("#!/usr/bin/env python\nprint(1)"))])
    assert "HU203" in ids([("general.description", s("hello <script>x</script>"))])
    mz = "MZ" + "x" * 40 + "This program cannot be run in DOS mode"
    assert "HU203" in ids([("general.description", s(mz))])


def test_byte_array_signatures() -> None:
    assert "HU203" in ids([("x.blob", arr(U8, list(b"\x7fELF" + bytes(500))))])
    assert "HU203" in ids([("x.blob", arr(U8, list(b"\x80\x04\x95" + bytes(10))))])
    assert "HU203" not in ids([("x.blob", arr(U8, list(bytes(500))))])


def test_big_string_exempts_tokenizer_json() -> None:
    big = "word " * 300_000
    assert ids([("general.description", s(big))], "HU204") == ["HU204"]
    assert ids([("tokenizer.huggingface.json", s(big))], "HU204") == []


def test_unknown_namespaces_are_informational() -> None:
    found = check(parse_bytes(build(BASE + [("llama.rope", u32(1)), ("acme.knob", u32(1))])))
    assert [(f.rule_id, f.severity.label) for f in found] == [("HU205", "info")]
    assert "acme" in found[0].message and "llama" not in found[0].message


def test_wrong_types() -> None:
    assert "HU206" in ids([("general.name", u32(1))])
    assert "HU206" in ids([("general.alignment", s("32"))])
    found = check(parse_bytes(build(BASE + [("tokenizer.chat_template", u32(1))])))
    assert [(f.rule_id, f.severity.label) for f in found if f.rule_id == "HU206"] == [
        ("HU206", "medium")
    ]


def test_missing_architecture() -> None:
    found = check(parse_bytes(build([("general.name", s("x"))])))
    assert "HU207" in [f.rule_id for f in found]


def test_hidden_characters_in_values() -> None:
    assert "HU208" in ids([("general.description", s("clean\u202etext"))])
    assert "HU208" in ids([("general.description", s("a\u200bb"))])


def test_ignore_parsing_and_errors() -> None:
    rules = parse_ignore("# comment\nHU110\nhu201 models/*.gguf  # trailing\n* vendor.gguf\n")
    assert [(e.rule_id, e.glob) for e in rules.entries] == [
        ("HU110", None),
        ("HU201", "models/*.gguf"),
        ("*", "vendor.gguf"),
    ]
    with pytest.raises(ValueError, match="line 1"):
        parse_ignore("HU999\n")
    with pytest.raises(ValueError, match="line 2"):
        parse_ignore("HU110\n*\n")


def test_ignore_suppresses_by_rule_and_path(tmp_path) -> None:
    model = tmp_path / "models" / "m.gguf"
    model.parent.mkdir()
    model.write_bytes(build([("general.description", s("see https://example.invalid/a"))] + BASE))
    assert any(f.rule_id == "HU201" for f in scan_path(model).findings)

    ignore = tmp_path / ".holupignore"
    ignore.write_text("HU201 models/*.gguf\n")
    result = scan_path(model, ignore=load_ignore(ignore))
    assert all(f.rule_id != "HU201" for f in result.findings)
    assert result.suppressed == 1

    ignore.write_text("HU201 other/*.gguf\n")
    assert any(f.rule_id == "HU201" for f in scan_path(model, ignore=load_ignore(ignore)).findings)

    ignore.write_text("* m.gguf\n")
    assert scan_path(model, ignore=load_ignore(ignore)).findings == []


def test_ignore_without_path_applies_everywhere(tmp_path) -> None:
    model = tmp_path / "m.gguf"
    model.write_bytes(build([("general.description", s("see https://example.invalid/a"))] + BASE))
    assert scan_path(model, ignore=parse_ignore("HU201\n")).suppressed == 1


def test_engine_reports_metadata_findings() -> None:
    data = build(BASE + [("general.description", s("see https://example.invalid/a"))])
    assert [f.rule_id for f in scan_bytes(data).findings] == ["HU201"]


def test_constants_match_spec_type_ids() -> None:
    assert (ARR, U32) == (9, 4)

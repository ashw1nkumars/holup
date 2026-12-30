"""HU904 to HU906: what llama.cpp's template engine and loader accept, at the pinned commit."""

from pathlib import Path

import pytest

from gguf_writer import build, s, valid_model
from holup.engine import scan_bytes
from holup.fingerprints import load_database
from holup.gguf import parse_bytes
from holup.rules.runtime import (
    CompatError,
    analyze_compat,
    check,
    load_compat,
    parse_compat,
)

FIXTURES = Path(__file__).parent / "data" / "templates" / "compat"


def fixture(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


def found(source: str) -> list[tuple[str, str]]:
    return [(f.rule_id, f.message.split(" at line")[0]) for f in analyze_compat("t", source)]


def test_the_table_records_the_commit_it_was_read_at() -> None:
    compat = load_compat()
    assert len(compat.commit) == 40 and set(compat.commit) <= set("0123456789abcdef")
    assert compat.tag.startswith("b") and compat.generated
    assert {"llama", "qwen3", "gemma3", "clip", "gpt-oss"} <= compat.architectures
    assert "(unknown)" not in compat.architectures
    assert {"set", "if", "for", "macro", "call", "filter", "break", "continue"} <= compat.statements
    assert "do" not in compat.statements and "with" not in compat.statements


def test_a_malformed_table_is_rejected() -> None:
    with pytest.raises(CompatError):
        parse_compat({"format": 2})
    with pytest.raises(CompatError):
        parse_compat({"format": 1, "statements": []})


def test_what_the_engine_supports_is_not_flagged() -> None:
    assert found(fixture("supported.jinja")) == []


def test_syntax_the_engine_cannot_parse_is_hu904() -> None:
    hits = found(fixture("unsupported_syntax.jinja"))
    assert {h[1] for h in hits if h[0] == "HU904"} == {
        "{% do %}",
        "{% with %}",
        "the ** operator",
        "a recursive for loop",
        "{% raw %}",
        "{% autoescape %}",
        "{% block %}",
    }
    assert [h[1] for h in hits if h[0] == "HU905"] == ["a recursive loop(...) call"]


def test_names_the_engine_lacks_are_hu905() -> None:
    hits = {h[1] for h in found(fixture("unsupported_builtins.jinja"))}
    assert hits == {
        "the escape filter",
        "the e filter",
        "the batch filter",
        "the 'startingwith' test",
        "the 'le' test",
        "the method .find()",
        "the method .splitlines()",
        "the method .update()",
        "the function undefined_helper()",
        "loop.cycle()",
    }
    assert {h[0] for h in found(fixture("unsupported_builtins.jinja"))} == {"HU905"}


def test_feature_detection_and_handled_names_are_not_flagged() -> None:
    assert found(fixture("probed.jinja")) == []


def test_a_name_the_template_defines_is_not_a_missing_function() -> None:
    source = "{% macro tts_norm_sub2(x) %}{{ x }}{% endmacro %}{{ tts_norm_sub2(1) }}{{ messages }}"
    assert found(source) == []
    assert found("{% set f = 1 %}{{ f() }}") == []  # a call on a value, not a missing function


def test_messages_are_located_and_name_the_commit() -> None:
    (finding,) = analyze_compat("tokenizer.chat_template", "x\n{% do 1 %}")
    assert finding.location == "tokenizer.chat_template"
    assert "line 2" in finding.message and load_compat().commit[:9] in finding.message


def test_a_template_that_does_not_parse_is_left_to_hu107() -> None:
    assert analyze_compat("t", "{% if %}") == []


def test_each_construct_is_listed_once() -> None:
    hits = found("{{ a | escape }}{{ b | escape }}{{ c | escape }}")
    assert hits == [("HU905", "the escape filter")]


def test_official_templates_are_clean_except_one_known_dict_update() -> None:
    """The shipped fingerprint database holds the templates of 80 official repositories: the
    only construct reported on them is Hunyuan's dict.update(), which the engine really lacks."""
    flagged = {}
    for sha, text in load_database().texts.items():
        hits = found(text)
        if hits:
            flagged[sha[:8]] = hits
    assert flagged == {"816b4f48": [("HU905", "the method .update()")]}


def arch_ids(*meta) -> list[str]:
    gguf = parse_bytes(build(list(meta)))
    return [f.rule_id for f in check(gguf)]


def test_a_known_architecture_is_quiet_and_an_unknown_one_is_info() -> None:
    assert arch_ids(("general.architecture", s("llama"))) == []
    assert arch_ids(("general.architecture", s("qwen35"))) == []
    assert arch_ids(("general.architecture", s("flux"))) == ["HU906"]
    (finding,) = check(parse_bytes(build([("general.architecture", s("flux"))])))
    assert finding.severity.label == "info" and finding.location == "general.architecture"
    assert "flux" in finding.message and load_compat().commit[:9] in finding.message


def test_architecture_is_not_judged_for_adapters_projectors_or_when_absent() -> None:
    odd = ("general.architecture", s("flux"))
    assert arch_ids(odd, ("general.type", s("adapter"))) == []
    assert arch_ids(odd, ("general.type", s("mmproj"))) == []
    assert arch_ids(odd, ("general.type", s("model"))) == ["HU906"]
    assert arch_ids(odd, ("clip.projector_type", s("mlp"))) == []
    assert arch_ids(("general.name", s("x"))) == []


def test_the_scan_reports_the_runtime_rules_and_a_valid_model_stays_clean() -> None:
    assert [f.rule_id for f in scan_bytes(valid_model()).findings] == []
    data = build(
        [
            ("general.architecture", s("llama")),
            ("tokenizer.chat_template", s("{% do messages.append(1) %}{{ messages }}")),
        ]
    )
    result = scan_bytes(data)
    assert [(f.rule_id, f.category) for f in result.findings] == [("HU904", "runtime")]

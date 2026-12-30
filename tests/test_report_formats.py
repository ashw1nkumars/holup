"""The gitlab, junit, markdown and jsonl scan formats, validated against vendored schemas where
one exists, with baselines, suppressions, --fail-on and hostile strings."""

import json
import re
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path

import pytest

from gguf_writer import build, s, valid_model
from holup.baseline import fingerprint
from holup.cli import EXIT_FINDINGS, EXIT_OK, EXIT_USAGE, main
from holup.engine import ScanResult, scan_bytes
from holup.findings import Finding, Severity
from holup.pipeline import ScanError
from holup.report import FORMATS, render
from holup.report_common import entries, fingerprints
from holup.report_markdown import code
from holup.rules import ALL_RULES
from report_schemas import gitlab_errors, junit_errors

NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
WITH_URL = build(
    [
        ("general.architecture", s("llama")),
        ("general.name", s("tiny")),
        ("general.description", s("https://example.invalid/x")),
    ]
)  # HU201, medium
HIGH = build(magic=b"NOPE")  # HU001, high
HOSTILE = [
    "plain",
    "<script>alert(1)</script> & \"quotes\" 'single'",
    "[click](http://evil.example) ![img](http://evil.example/x.png) <https://auto.link>",
    "# heading\n- list\n> quote\n| a | b |\n--- \n```\nfence\n```\n`` ` ``",
    "line1\nline2\r\nline3\u2028line4\u2029",
    "nul\x00 bell\x07 esc\x1b[31m del\x7f vt\x0b ff\x0c",
    "bidi \u202e\u2066 zero\u200b bom\ufeff tag\U000e0041",
    "lone \ud800 surrogate \udfff and nonchars \ufffe \uffff \U0010ffff",
    "emoji \U0001f600 cjk \u4e2d\u6587 combining e\u0301",
    "@everyone #123 :smile: www.example.com ftp://x.example user@example.com",
    "]]> <![CDATA[ <?xml version='1.0'?> &amp; &#0; &#x1;",
    "|" * 5 + "\\" * 5 + "`" * 5,
    "x" * 5000,
]


def all_rule_ids() -> list[str]:
    return [rule.id for rule in ALL_RULES]


@pytest.fixture
def work(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    (tmp_path / "ok.gguf").write_bytes(valid_model())
    (tmp_path / "url.gguf").write_bytes(WITH_URL)
    (tmp_path / "bad.gguf").write_bytes(HIGH)
    return tmp_path


def run(capsys, *argv: str) -> tuple[int, str, str]:
    code_ = main(list(argv))
    captured = capsys.readouterr()
    return code_, captured.out, captured.err


def result_with(findings: list[Finding], path: str = "m.gguf") -> ScanResult:
    result = scan_bytes(valid_model(), path)
    result.findings = findings
    return result


def hostile_findings() -> list[Finding]:
    return [
        Finding("HU201", Severity.MEDIUM, "metadata", text, f"metadata {text}", n)
        for n, text in enumerate(HOSTILE)
    ]


# --- the formats exist and share the exit codes -------------------------------------------------


def test_every_format_is_offered() -> None:
    assert set(FORMATS) == {"text", "json", "sarif", "gitlab", "junit", "markdown", "jsonl"}


@pytest.mark.parametrize("fmt", ["gitlab", "junit", "markdown", "jsonl"])
def test_exit_codes_do_not_depend_on_the_format(work, capsys, fmt) -> None:
    assert run(capsys, "scan", "ok.gguf", "--format", fmt)[0] == EXIT_OK
    assert run(capsys, "scan", "url.gguf", "--format", fmt)[0] == EXIT_FINDINGS
    assert run(capsys, "scan", "url.gguf", "--format", fmt, "--fail-on", "high")[0] == EXIT_OK
    assert run(capsys, "scan", "url.gguf", "--format", fmt, "--fail-on", "none")[0] == EXIT_OK
    assert run(capsys, "scan", "missing.gguf", "--format", fmt)[0] == EXIT_USAGE


@pytest.mark.parametrize("fmt", ["gitlab", "junit", "markdown", "jsonl"])
def test_output_goes_to_a_file(work, capsys, fmt) -> None:
    code_, out, _ = run(capsys, "scan", "url.gguf", "--format", fmt, "--output", "r.out")
    assert code_ == EXIT_FINDINGS and out == ""
    assert (work / "r.out").read_text(encoding="utf-8").strip()


# --- GitLab -------------------------------------------------------------------------------------


def gitlab(capsys, *argv: str) -> dict:
    _, out, _ = run(capsys, "scan", *argv, "--format", "gitlab")
    document = json.loads(out)
    assert gitlab_errors(document) == []
    return document


def test_gitlab_report_is_valid_and_maps_severities(work, capsys) -> None:
    document = gitlab(capsys, "ok.gguf", "url.gguf", "bad.gguf")
    assert document["version"] == "15.2.5" and document["scan"]["type"] == "sast"
    assert document["scan"]["status"] == "success"
    by_rule = {v["identifiers"][1]["value"]: v for v in document["vulnerabilities"]}
    assert by_rule["HU201"]["severity"] == "Medium" and by_rule["HU001"]["severity"] == "High"
    assert by_rule["HU201"]["location"] == {"file": "url.gguf"}
    assert by_rule["HU201"]["name"] == next(r.title for r in ALL_RULES if r.id == "HU201")


def test_gitlab_clean_scan_has_no_vulnerabilities(work, capsys) -> None:
    assert gitlab(capsys, "ok.gguf")["vulnerabilities"] == []


def test_gitlab_ids_are_stable_unique_and_ignore_offsets(work, capsys) -> None:
    first = gitlab(capsys, "url.gguf", "bad.gguf")["vulnerabilities"]
    second = gitlab(capsys, "url.gguf", "bad.gguf")["vulnerabilities"]
    assert [v["id"] for v in first] == [v["id"] for v in second]
    assert len({v["id"] for v in first}) == len(first)
    assert all(re.fullmatch(r"[0-9a-f-]{36}", v["id"]) for v in first)
    # a padding change moves offsets but not the identity of the finding
    (work / "url.gguf").write_bytes(WITH_URL.replace(b"tiny", b"tiny"))
    shifted = build(
        [
            ("general.architecture", s("llama")),
            ("general.name", s("a-much-longer-model-name")),
            ("general.description", s("https://example.invalid/x")),
        ]
    )
    (work / "url.gguf").write_bytes(shifted)
    third = gitlab(capsys, "url.gguf", "bad.gguf")["vulnerabilities"]
    assert sorted(v["id"] for v in third) == sorted(v["id"] for v in first)


def test_gitlab_identical_findings_get_distinct_ids() -> None:
    twin = Finding("HU201", Severity.MEDIUM, "metadata", "same", None, 1)
    document = json.loads(render([result_with([twin, twin])], "gitlab", now=NOW))
    assert gitlab_errors(document) == []
    ids = [v["id"] for v in document["vulnerabilities"]]
    assert len(ids) == 2 and len(set(ids)) == 2
    values = [v["identifiers"][0]["value"] for v in document["vulnerabilities"]]
    assert len(set(values)) == 2


def test_gitlab_time_is_the_given_time() -> None:
    document = json.loads(render([result_with([])], "gitlab", now=NOW))
    assert document["scan"]["start_time"] == "2026-01-02T03:04:05"


def test_gitlab_scan_errors_set_the_status() -> None:
    document = json.loads(
        render([result_with([])], "gitlab", [ScanError("gone.gguf", "cannot read gone.gguf")])
    )
    assert gitlab_errors(document) == []
    assert document["scan"]["status"] == "failure"
    assert document["scan"]["messages"][0]["level"] == "warn"


def test_gitlab_hostile_text_is_valid_and_inert() -> None:
    document = json.loads(render([result_with(hostile_findings(), "x" + HOSTILE[1])], "gitlab"))
    assert gitlab_errors(document) == []
    for vulnerability in document["vulnerabilities"]:
        head = vulnerability["description"].split("\n\n")[0]
        assert head.startswith("`") and "\n" not in head
        assert "<script>" not in strip_code(head)


# --- JUnit --------------------------------------------------------------------------------------


def junit(capsys, *argv: str) -> ET.Element:
    _, out, _ = run(capsys, "scan", *argv, "--format", "junit")
    assert junit_errors(out) == []
    return ET.fromstring(out)


def test_junit_has_a_suite_per_file_and_a_failure_per_finding(work, capsys) -> None:
    root = junit(capsys, "ok.gguf", "url.gguf", "bad.gguf")
    suites = {s_.get("name"): s_ for s_ in root.findall("testsuite")}
    assert list(suites) == ["bad.gguf", "ok.gguf", "url.gguf"]
    assert [s_.get("id") for s_ in root.findall("testsuite")] == ["0", "1", "2"]
    assert suites["ok.gguf"].get("tests") == "1" and suites["ok.gguf"].get("failures") == "0"
    (case,) = suites["url.gguf"].findall("testcase")
    assert case.get("name").startswith("HU201 ") and case.get("classname") == "holup.metadata"
    failure = case.find("failure")
    assert failure.get("type") == "HU201" and "severity: medium" in failure.text
    assert suites["url.gguf"].get("failures") == "1"


def test_junit_failures_follow_fail_on(work, capsys) -> None:
    high = junit(capsys, "url.gguf", "--fail-on", "high")
    assert high.find("testsuite").get("failures") == "0"
    out = high.find("testsuite/system-out").text
    assert "HU201 medium" in out
    none = junit(capsys, "bad.gguf", "--fail-on", "none")
    assert none.find("testsuite").get("failures") == "0"
    assert junit(capsys, "url.gguf", "--fail-on", "low").find("testsuite").get("failures") == "1"


def test_junit_fail_on_comes_from_the_policy_per_path(work, capsys) -> None:
    (work / "holup.toml").write_text('[policy]\nfail-on = "high"\n')
    assert junit(capsys, "url.gguf").find("testsuite").get("failures") == "0"
    assert junit(capsys, "bad.gguf").find("testsuite").get("failures") == "1"


def test_junit_a_target_that_cannot_be_read_is_an_error_suite(work, capsys) -> None:
    _, out, _ = run(capsys, "scan", "ok.gguf", "missing.gguf", "--format", "junit")
    assert junit_errors(out) == []
    root = ET.fromstring(out)
    suite = [x for x in root.findall("testsuite") if x.get("name") == "missing.gguf"][0]
    assert suite.get("errors") == "1" and suite.find("testcase/error").get("type") == "ScanError"


def test_junit_hostile_text_is_valid_xml() -> None:
    results = [result_with(hostile_findings(), "m " + t + ".gguf") for t in HOSTILE[:12]]
    text = render(results, "junit", [ScanError(HOSTILE[5], HOSTILE[6])], lambda r: Severity.LOW)
    assert junit_errors(text) == []
    root = ET.fromstring(text)
    assert len(root.findall("testsuite")) == len(results) + 1
    for char in "\x00\x07\x1b\x7f\x0b\x0c\ud800\ufffe\uffff\u202e\u200b":
        assert char not in text
    assert "\\u0000" in text and "\\u202e" in text and "\\ud800" in text
    assert "<![CDATA[" not in text and "<script>" not in text


def test_junit_names_are_single_line_tokens() -> None:
    text = render([result_with(hostile_findings(), "a\n\tb  c.gguf")], "junit")
    assert junit_errors(text) == []
    for case in ET.fromstring(text).iter("testcase"):
        assert "\n" not in case.get("name") and "  " not in case.get("name")


# --- Markdown -----------------------------------------------------------------------------------

SPAN = re.compile(r"(`+) .*? \1(?!`)")


def strip_code(text: str) -> str:
    return SPAN.sub("", text)


def test_markdown_summary_shape(work, capsys) -> None:
    _, out, _ = run(capsys, "scan", "ok.gguf", "url.gguf", "bad.gguf", "--format", "markdown")
    lines = out.splitlines()
    assert lines[0] == "### holup scan"
    assert lines[2].startswith("**Verdict: fail.** 2 findings in 3 files (1 high, 1 medium).")
    assert "| File | Critical | High | Medium | Low | Info |" in lines
    assert "| ` url.gguf ` | 0 | 0 | 1 | 0 | 0 |" in lines
    assert (
        "  - **medium** HU201: ` https://example.invalid/x ` at ` metadata 'general.description' `"
        in lines
    )


def test_markdown_verdicts(work, capsys) -> None:
    def verdict(*argv: str) -> str:
        return run(capsys, "scan", *argv, "--format", "markdown")[1].splitlines()[2].split(".")[0]

    assert verdict("ok.gguf") == "**Verdict: pass"
    assert verdict("url.gguf") == "**Verdict: fail"
    assert verdict("url.gguf", "--fail-on", "high") == "**Verdict: pass"
    assert verdict("url.gguf", "missing.gguf") == "**Verdict: error"


def test_markdown_hostile_text_cannot_inject_anything() -> None:
    results = [result_with(hostile_findings(), "m " + t + ".gguf") for t in HOSTILE]
    text = render(results, "markdown", [ScanError(HOSTILE[2], HOSTILE[3])], lambda r: Severity.LOW)
    outside = strip_code(text)
    assert not re.search(r"[<>\[\]!&@#]|https?:|www\.|ftp:", outside.replace("### holup scan", ""))
    for line in text.splitlines():
        assert line == "" or line.startswith(("###", "**", "Failing", "|", "- ", "  - "))
    assert [line for line in text.splitlines() if line.startswith("#")] == ["### holup scan"]
    for char in "\x00\x07\x1b\x7f\u202e\u200b\u2028\ud800":
        assert char not in text


@pytest.mark.parametrize("text", HOSTILE)
def test_code_spans_hold_one_line_whatever_the_text(text) -> None:
    span = code(text)
    assert "\n" not in span and "\r" not in span
    assert strip_code(span) == ""


def test_code_span_fence_is_longer_than_any_backtick_run() -> None:
    assert code("a ``` b") == "```` a ``` b ````"
    assert code("`").startswith("`` ")


def test_markdown_is_bounded() -> None:
    many = [Finding("HU201", Severity.LOW, "metadata", f"m{n}", None, n) for n in range(500)]
    text = render([result_with(many)], "markdown")
    assert text.count("HU201:") == 100 and "400 more not listed" in text
    assert len(text) < 30_000


# --- JSON Lines ---------------------------------------------------------------------------------


def test_jsonl_one_object_per_finding(work, capsys) -> None:
    _, out, _ = run(capsys, "scan", "ok.gguf", "url.gguf", "bad.gguf", "--format", "jsonl")
    records = [json.loads(line) for line in out.splitlines()]
    assert [(r["file"], r["rule_id"], r["state"]) for r in records] == [
        ("bad.gguf", "HU001", "new"),
        ("url.gguf", "HU201", "new"),
    ]
    assert records[1]["severity"] == "medium" and records[1]["offset"] > 0
    assert re.fullmatch(r"[0-9a-f]{32}", records[1]["fingerprint"])
    assert run(capsys, "scan", "ok.gguf", "--format", "jsonl")[1] == ""


def test_jsonl_fingerprint_is_the_baseline_fingerprint(work, capsys) -> None:
    _, out, _ = run(capsys, "scan", "url.gguf", "--format", "jsonl")
    (record,) = [json.loads(line) for line in out.splitlines()]
    finding = Finding("HU201", Severity.MEDIUM, "metadata", "m", record["location"], 0)
    assert record["fingerprint"] == fingerprint(finding, "url.gguf")


def test_jsonl_reports_files_that_could_not_be_scanned(work, capsys) -> None:
    code_, out, _ = run(capsys, "scan", "url.gguf", "missing.gguf", "--format", "jsonl")
    assert code_ == EXIT_USAGE
    records = [json.loads(line) for line in out.splitlines()]
    assert records[-1]["type"] == "error" and "missing.gguf" in records[-1]["target"]


def test_jsonl_hostile_text_stays_on_its_line() -> None:
    results = [result_with(hostile_findings(), "m" + t + ".gguf") for t in HOSTILE]
    text = render(results, "jsonl", [ScanError(HOSTILE[4], HOSTILE[3])])
    assert text.endswith("\n") and "\r" not in text and "\u2028" not in text
    lines = text.split("\n")[:-1]
    assert len(lines) == len(results) * len(HOSTILE) + 1
    records = [json.loads(line) for line in lines]
    assert records[0]["message"] == HOSTILE[0]
    assert records[4]["message"] == HOSTILE[4] and records[-1]["message"] == HOSTILE[3]
    assert records[7]["message"] == HOSTILE[7]


# --- baselines and suppressions -----------------------------------------------------------------


def baselined(work, capsys) -> None:
    assert run(capsys, "baseline", "create", "url.gguf", "bad.gguf")[0] == EXIT_OK


def test_baselined_findings_are_marked_or_left_out_and_never_fail(work, capsys) -> None:
    baselined(work, capsys)
    args = ("scan", "url.gguf", "bad.gguf", "--baseline", "holup-baseline.json")
    assert run(capsys, *args)[0] == EXIT_OK
    assert gitlab(capsys, *args[1:], "--baseline", "holup-baseline.json")["vulnerabilities"] == []
    document = gitlab(capsys, *args[1:3], "--baseline", "holup-baseline.json")
    assert "2 findings were in the baseline" in document["scan"]["messages"][0]["value"]
    root = junit(capsys, *args[1:3], "--baseline", "holup-baseline.json")
    assert root.find("testsuite").get("failures") == "0"
    skipped = root.find("testsuite/testcase/skipped")
    assert skipped is not None and skipped.get("message") == "baselined"
    assert root.find("testsuite").get("skipped") == "1"
    _, out, _ = run(capsys, *args, "--format", "jsonl")
    assert {json.loads(line)["state"] for line in out.splitlines()} == {"baselined"}
    _, out, _ = run(capsys, *args, "--format", "markdown")
    assert "**Verdict: pass.** 0 new findings in 2 files." in out
    assert "2 baselined, 0 fixed since the baseline." in out


def test_new_findings_after_a_baseline_still_fail_in_every_format(work, capsys) -> None:
    baselined(work, capsys)
    extra = build(
        [
            ("general.architecture", s("llama")),
            ("general.description", s("https://example.invalid/x")),
            ("general.comment", s("http://new.invalid/y")),
        ]
    )
    (work / "url.gguf").write_bytes(extra)
    base = ("--baseline", "holup-baseline.json")
    for fmt in ("gitlab", "junit", "markdown", "jsonl"):
        assert run(capsys, "scan", "url.gguf", "--format", fmt, *base)[0] == EXIT_FINDINGS
    document = gitlab(capsys, "url.gguf", *base)
    (vulnerability,) = document["vulnerabilities"]
    assert vulnerability["identifiers"][1]["value"] == "HU201"
    _, out, _ = run(capsys, "scan", "url.gguf", "--format", "jsonl", *base)
    states = sorted(json.loads(line)["state"] for line in out.splitlines())
    assert states == ["baselined", "new"]


def test_junit_new_findings_fail_and_fixed_ones_are_noted(work, capsys) -> None:
    baselined(work, capsys)
    (work / "bad.gguf").write_bytes(valid_model())
    root = junit(capsys, "bad.gguf", "--baseline", "holup-baseline.json")
    assert "fixed since the baseline: HU001" in root.find("testsuite/system-out").text
    _, out, _ = run(
        capsys, "scan", "bad.gguf", "--baseline", "holup-baseline.json", "--format", "markdown"
    )
    assert "fixed since the baseline: HU001" in out


def suppress(work: Path) -> None:
    (work / "holup.toml").write_text(
        '[[suppress]]\nrule = "HU201"\nreason = "vendor <b>URL</b> [x](http://e)"\nowner = "ml"\n'
    )


def test_suppressed_findings_are_marked_or_left_out_and_never_fail(work, capsys) -> None:
    suppress(work)
    for fmt in ("gitlab", "junit", "markdown", "jsonl"):
        assert run(capsys, "scan", "url.gguf", "--format", fmt)[0] == EXIT_OK
    assert gitlab(capsys, "url.gguf")["vulnerabilities"] == []
    root = junit(capsys, "url.gguf")
    skipped = root.find("testsuite/testcase/skipped")
    assert skipped.get("message").startswith("suppressed: vendor")
    assert root.find("testsuite").get("failures") == "0"
    _, out, _ = run(capsys, "scan", "url.gguf", "--format", "jsonl")
    (record,) = [json.loads(line) for line in out.splitlines()]
    assert record["state"] == "suppressed" and record["owner"] == "ml"
    assert record["reason"].startswith("vendor")
    _, out, _ = run(capsys, "scan", "url.gguf", "--format", "markdown")
    assert "1 suppressed." in out and "**Verdict: pass.**" in out
    assert "(suppressed: ` vendor <b>URL</b> [x](http://e) `)" in out
    assert "<b>" not in strip_code(out)


def test_entries_and_fingerprints_cover_every_state(work) -> None:
    result = result_with(
        [Finding("HU201", Severity.MEDIUM, "metadata", "a", "k", 1)] * 2, "url.gguf"
    )
    found = entries(result)
    assert [e.state for e in found] == ["new", "new"]
    first, second = fingerprints(result, found)
    assert second == first + "-2"

import json
import os
import sys

import pytest

from gguf_writer import Tensor, build, s, valid_model
from holup.cli import EXIT_FINDINGS, EXIT_OK, EXIT_USAGE, main

WITH_URL = build(
    [("general.architecture", s("llama")), ("general.description", s("https://example.invalid/x"))]
)  # one medium finding (HU201)
WITH_LOW = build([("general.architecture", s("llama"))], [Tensor("t", (8,), 0)], trailing=bytes(64))
HIGH = build(magic=b"NOPE")


@pytest.fixture
def tree(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "ok.gguf").write_bytes(valid_model())
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "url.gguf").write_bytes(WITH_URL)
    (tmp_path / "sub" / "notes.txt").write_text("not a model")
    return tmp_path


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    code = main(["scan", *argv])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_clean_file_exits_zero(tree, capsys) -> None:
    code, out, _ = run(capsys, "ok.gguf")
    assert code == EXIT_OK
    assert "clean" in out and "1 file scanned, 0 findings" in out


def test_directory_is_searched_recursively(tree, capsys) -> None:
    code, out, _ = run(capsys, ".")
    assert code == EXIT_FINDINGS
    assert "url.gguf" in out and "ok.gguf" in out and "notes.txt" not in out
    assert "2 files scanned, 1 findings (1 medium)" in out


def test_fail_on_threshold(tree, capsys) -> None:
    assert run(capsys, "sub/url.gguf")[0] == EXIT_FINDINGS
    assert run(capsys, "sub/url.gguf", "--fail-on", "high")[0] == EXIT_OK
    assert run(capsys, "sub/url.gguf", "--fail-on", "none")[0] == EXIT_OK
    assert run(capsys, "sub/url.gguf", "--fail-on", "low")[0] == EXIT_FINDINGS


def test_info_findings_never_fail_by_default(tree, capsys) -> None:
    (tree / "ns.gguf").write_bytes(
        build([("general.architecture", s("llama")), ("acme.x", s("y"))])
    )
    assert run(capsys, "ns.gguf")[0] == EXIT_OK
    assert run(capsys, "ns.gguf", "--fail-on", "info")[0] == EXIT_FINDINGS


def test_bad_severity_and_bad_paths_are_usage_errors(tree, capsys) -> None:
    code, _, err = run(capsys, "ok.gguf", "--fail-on", "scary")
    assert code == EXIT_USAGE and "unknown severity" in err
    code, _, err = run(capsys, "missing.gguf")
    assert code == EXIT_USAGE and "no such file" in err
    assert main(["scan"]) == EXIT_USAGE
    capsys.readouterr()


def test_ignore_file_default_and_explicit(tree, capsys) -> None:
    (tree / ".holupignore").write_text("HU201\n")
    code, out, _ = run(capsys, "sub/url.gguf")
    assert code == EXIT_OK and "ignored by the ignore file" in out
    (tree / "other-ignore").write_text("HU201 nomatch.gguf\n")
    assert run(capsys, "sub/url.gguf", "--ignore-file", "other-ignore")[0] == EXIT_FINDINGS
    (tree / "broken").write_text("HU999\n")
    code, _, err = run(capsys, "sub/url.gguf", "--ignore-file", "broken")
    assert code == EXIT_USAGE and "HU999" in err
    assert run(capsys, "sub/url.gguf", "--ignore-file", "absent")[0] == EXIT_USAGE


def test_limits_flags(tree, capsys) -> None:
    code, out, _ = run(capsys, "sub/url.gguf", "--max-string-bytes", "5", "--fail-on", "low")
    assert code == EXIT_FINDINGS and "HU018" in out


def test_json_format(tree, capsys) -> None:
    code, out, _ = run(capsys, ".", "--format", "json")
    document = json.loads(out)
    assert code == EXIT_FINDINGS
    assert document["summary"] == {
        "files": 2,
        "findings": 1,
        "by_severity": {"critical": 0, "high": 0, "medium": 1, "low": 0, "info": 0},
    }
    finding = document["files"][1]["findings"][0]
    assert finding["rule_id"] == "HU201" and finding["severity"] == "medium"


def test_sarif_format_shape(tree, capsys) -> None:
    (tree / "bad.gguf").write_bytes(HIGH)
    code, out, _ = run(capsys, "sub/url.gguf", "bad.gguf", "--format", "sarif")
    document = json.loads(out)
    assert code == EXIT_FINDINGS
    assert document["version"] == "2.1.0" and document["$schema"].endswith("sarif-2.1.0.json")
    (sarif_run,) = document["runs"]
    rules = sarif_run["tool"]["driver"]["rules"]
    assert len({r["id"] for r in rules}) == len(rules)
    levels = {r["ruleId"]: r["level"] for r in sarif_run["results"]}
    assert levels == {"HU001": "error", "HU201": "warning"}
    for result in sarif_run["results"]:
        assert rules[result["ruleIndex"]]["id"] == result["ruleId"]
        location = result["locations"][0]["physicalLocation"]
        assert location["artifactLocation"]["uri"].endswith(".gguf")
        assert location["region"]["byteOffset"] >= 0


def test_low_findings_are_notes(tree, capsys) -> None:
    (tree / "low.gguf").write_bytes(WITH_LOW)
    code, out, _ = run(capsys, "low.gguf", "--format", "sarif", "--fail-on", "critical")
    levels = {r["level"] for r in json.loads(out)["runs"][0]["results"]}
    assert code == EXIT_OK and levels <= {"note", "warning"}


def test_hostile_text_never_reaches_the_terminal(tree, capsys) -> None:
    (tree / "esc.gguf").write_bytes(
        build([("general.architecture", s("llama")), ("general.description", s("\x1b[2J\u202e"))])
    )
    code, out, _ = run(capsys, "esc.gguf")
    assert "\x1b" not in out and "\u202e" not in out
    assert code == EXIT_FINDINGS


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0,
    reason="needs POSIX permission bits, and root can read anything",
)
def test_unreadable_file_is_an_io_error(tree, capsys) -> None:
    (tree / "locked.gguf").write_bytes(valid_model())
    (tree / "locked.gguf").chmod(0)
    try:
        code, _, err = run(capsys, "locked.gguf", "ok.gguf")
    finally:
        (tree / "locked.gguf").chmod(0o644)
    assert code == EXIT_USAGE and "cannot read" in err


def test_unencodable_text_does_not_crash_a_legacy_console(monkeypatch) -> None:
    import io

    from holup import cli

    raw = io.BytesIO()
    console = io.TextIOWrapper(raw, encoding="cp1252", errors="strict")
    monkeypatch.setattr(cli.sys, "stdout", console)
    cli._safe_streams()
    console.write("caf\u00e9 \u4e2d")
    console.flush()
    assert raw.getvalue() == b"caf\xe9 \\u4e2d"

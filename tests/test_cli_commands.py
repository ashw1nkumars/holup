import pytest

from gguf_writer import Tensor, build, valid_model
from holup.cli import EXIT_OK, EXIT_USAGE, main
from holup.rules import ALL_RULES


def test_rule_ids_are_unique_and_documented() -> None:
    ids = [r.id for r in ALL_RULES]
    assert len(ids) == len(set(ids))
    assert all(r.rationale and r.title for r in ALL_RULES)


def test_rules_lists_the_catalog(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["rules"]) == EXIT_OK
    out = capsys.readouterr().out
    assert all(r.id in out for r in ALL_RULES)


def test_rules_shows_one_rationale(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["rules", "hu014"]) == EXIT_OK
    assert "overlap" in capsys.readouterr().out.lower()
    assert main(["rules", "HU999"]) == EXIT_USAGE
    capsys.readouterr()


def test_inspect_summarises_a_file(tmp_path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "m.gguf"
    path.write_bytes(valid_model())
    assert main(["inspect", str(path)]) == EXIT_OK
    out = capsys.readouterr().out
    assert "general.architecture: llama" in out and "findings: 0" in out


def test_inspect_reports_findings(tmp_path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "bad.gguf"
    path.write_bytes(build(tensors=[Tensor("t", (8,), 0)], trailing=bytes(100)))
    assert main(["inspect", str(path)]) == EXIT_OK
    assert "HU016" in capsys.readouterr().out


def test_inspect_missing_file_is_an_io_error(tmp_path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["inspect", str(tmp_path / "nope.gguf")]) == EXIT_USAGE
    assert "cannot read" in capsys.readouterr().err

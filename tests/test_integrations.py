from pathlib import Path

import yaml

from gguf_writer import valid_model
from holup.cli import EXIT_OK, main
from holup.docs import rules_markdown
from holup.rules import ALL_RULES

ROOT = Path(__file__).resolve().parent.parent


def test_rules_doc_is_in_sync_with_the_registry() -> None:
    committed = (ROOT / "docs" / "rules.md").read_text(encoding="utf-8")
    assert committed == rules_markdown(), (
        "regenerate with: uv run holup rules --markdown > docs/rules.md"
    )


def test_rules_doc_lists_every_rule() -> None:
    text = rules_markdown()
    assert all(f"## {rule.id}: {rule.title}" in text for rule in ALL_RULES)


def test_markdown_flag_prints_the_same_text(capsys) -> None:
    assert main(["rules", "--markdown"]) == EXIT_OK
    assert capsys.readouterr().out == rules_markdown()


def test_pre_commit_hook_definition_runs_the_scan_command() -> None:
    hooks = yaml.safe_load((ROOT / ".pre-commit-hooks.yaml").read_text())
    (hook,) = hooks
    assert hook["id"] == "holup" and hook["entry"] == "holup scan"
    assert hook["language"] == "python" and "gguf" in hook["files"]


def test_action_declares_its_inputs_and_runs_in_a_shell() -> None:
    action = yaml.safe_load((ROOT / "action.yml").read_text())
    assert action["runs"]["using"] == "composite"
    assert {"paths", "fail-on", "ignore-file", "sarif-file"} <= set(action["inputs"])
    steps = action["runs"]["steps"]
    assert all("shell" in step for step in steps if "run" in step)


def test_action_passes_inputs_through_the_environment_not_the_script() -> None:
    action = yaml.safe_load((ROOT / "action.yml").read_text())
    scripts = [step["run"] for step in action["runs"]["steps"] if "run" in step]
    assert not any("${{" in script for script in scripts)


def test_output_flag_writes_a_report_file(tmp_path, capsys) -> None:
    model = tmp_path / "m.gguf"
    model.write_bytes(valid_model())
    out = tmp_path / "report.sarif"
    assert main(["scan", str(model), "--format", "sarif", "--output", str(out)]) == EXIT_OK
    assert '"version": "2.1.0"' in out.read_text()
    assert capsys.readouterr().out == ""
    assert main(["scan", str(model), "--output", str(tmp_path / "no" / "dir" / "r.txt")]) == 2
    capsys.readouterr()

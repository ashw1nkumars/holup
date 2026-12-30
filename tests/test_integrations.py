import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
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
    assert {"paths", "fail-on", "ignore-file", "sarif-file", "policy"} <= set(action["inputs"])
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


def _bash() -> str:
    """The bash that runs the action. On Windows that is Git for Windows', not WSL's."""
    if sys.platform == "win32":
        git = shutil.which("git")
        if git:
            candidate = Path(git).resolve().parent.parent / "bin" / "bash.exe"
            if candidate.exists():
                return str(candidate)
    return "bash"


def _run_action_script(tmp_path, **env) -> list[list[str]]:
    """Run the action's scan step with a stub `holup` that records its arguments."""
    action = yaml.safe_load((ROOT / "action.yml").read_text())
    script = next(s["run"] for s in action["runs"]["steps"] if s.get("name") == "Scan")
    bash = _bash()
    if subprocess.run([bash, "-c", "type mapfile"], capture_output=True).returncode:
        # macOS ships bash 3.2, which has no mapfile; only the one-path case is tested then.
        script = script.replace('mapfile -t paths <<< "$INPUT_PATHS"', 'paths=("$INPUT_PATHS")')
    stub = tmp_path / "bin" / "holup"
    stub.parent.mkdir()
    stub.write_text('#!/bin/sh\nprintf "%s\\n" "$*" >> "$CALLS"\n')
    stub.chmod(0o755)
    calls = tmp_path / "calls.txt"
    base = {
        "PATH": f"{stub.parent}{os.pathsep}{os.environ['PATH']}",
        "CALLS": str(calls),
        "INPUT_PATHS": "models",
        "INPUT_FAIL_ON": "",
        "INPUT_IGNORE_FILE": "",
        "INPUT_SARIF_FILE": "",
        "INPUT_POLICY": "",
    }
    subprocess.run([bash, "-c", script], env=base | env, check=True)
    return [line.split() for line in calls.read_text().splitlines()]


def test_action_policy_input_becomes_the_policy_flag(tmp_path) -> None:
    (call,) = _run_action_script(tmp_path, INPUT_POLICY="policies/team.toml")
    assert call == ["scan", "models", "--policy", "policies/team.toml"]


def test_action_without_a_policy_or_fail_on_passes_neither(tmp_path) -> None:
    (call,) = _run_action_script(tmp_path)
    assert call == ["scan", "models"]


def test_action_fail_on_input_still_wins_over_the_policy(tmp_path) -> None:
    (call,) = _run_action_script(tmp_path, INPUT_FAIL_ON="high", INPUT_POLICY="p.toml")
    assert call == ["scan", "models", "--policy", "p.toml", "--fail-on", "high"]


def test_action_sarif_run_does_not_fail_and_carries_the_policy(tmp_path) -> None:
    first, second = _run_action_script(
        tmp_path, INPUT_POLICY="p.toml", INPUT_SARIF_FILE="out.sarif", INPUT_FAIL_ON="low"
    )
    assert first == [
        "scan",
        "models",
        "--policy",
        "p.toml",
        "--format",
        "sarif",
        "--fail-on",
        "none",
        "--output",
        "out.sarif",
    ]
    assert second[-2:] == ["--fail-on", "low"] and "--policy" in second


def test_action_step_summary_runs_a_markdown_scan_with_the_same_options(tmp_path) -> None:
    summary = tmp_path / "summary.md"
    first, second = _run_action_script(
        tmp_path,
        INPUT_STEP_SUMMARY="true",
        GITHUB_STEP_SUMMARY=str(summary),
        INPUT_FAIL_ON="high",
        INPUT_POLICY="p.toml",
    )
    assert first == [
        "scan",
        "models",
        "--policy",
        "p.toml",
        "--fail-on",
        "high",
        "--format",
        "markdown",
    ]
    assert second == ["scan", "models", "--policy", "p.toml", "--fail-on", "high"]


@pytest.mark.parametrize("value", ["", "false"])
def test_action_step_summary_is_off_unless_asked_for(tmp_path, value) -> None:
    calls = _run_action_script(
        tmp_path, INPUT_STEP_SUMMARY=value, GITHUB_STEP_SUMMARY=str(tmp_path / "s.md")
    )
    assert calls == [["scan", "models"]]

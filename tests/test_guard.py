import os
import subprocess
import sys
from pathlib import Path

import pytest

from gguf_writer import build, s, valid_model
from holup.cli import main
from holup.guard import EXIT_BLOCKED, EXIT_REFUSED, discover
from store_fixtures import OllamaStore, model_bytes

WITH_URL = build(
    [("general.architecture", s("llama")), ("general.description", s("https://example.invalid/x"))]
)  # one medium finding (HU201)
BY_SOMEONE = build([("general.architecture", s("llama")), ("general.quantized_by", s("else"))])


@pytest.fixture
def work(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("LOCALAPPDATA", str(home / "AppData" / "Local"))
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    for name in ("OLLAMA_MODELS", "HF_HUB_CACHE", "HF_HOME", "LLAMA_CACHE"):
        monkeypatch.delenv(name, raising=False)
    for name in os.environ.copy():
        if name.startswith("LLAMA_ARG_"):
            monkeypatch.delenv(name)
    cwd = tmp_path / "work"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    for name, data in (("ok", valid_model()), ("url", WITH_URL), ("else", BY_SOMEONE)):
        (cwd / f"{name}.gguf").write_bytes(data)
    (cwd / "draft.gguf").write_bytes(valid_model())
    (cwd / "proj.gguf").write_bytes(valid_model())
    return cwd


class Runner:
    def __init__(self) -> None:
        self.ran: list[list[str]] = []

    def __call__(self, argv: list[str]) -> int:
        self.ran.append(argv)
        return 0


def guard(capsys, *argv: str, execute=None) -> tuple[int, str, str, Runner]:
    runner = execute or Runner()
    code = main(["guard", *argv], execute=runner)
    captured = capsys.readouterr()
    return code, captured.out, captured.err, runner


def specs(argv: list[str], env: dict[str, str] | None = None) -> list[str]:
    return [t.spec for t in discover(argv, env or {}).targets]


# Discovery


@pytest.mark.parametrize("program", ["llama-cli", "llama-server", "/opt/bin/llama-bench"])
def test_model_flags(work, program) -> None:
    assert specs([program, "-m", "ok.gguf", "--port", "8080"]) == ["ok.gguf"]
    assert specs([program, "--model", "ok.gguf"]) == ["ok.gguf"]
    assert specs([program, "--model=ok.gguf"]) == ["ok.gguf"]


def test_every_model_flag(work) -> None:
    cases = [
        (["-md", "draft.gguf"], ["draft.gguf"]),
        (["--model-draft", "draft.gguf"], ["draft.gguf"]),
        (["--model-draft=draft.gguf"], ["draft.gguf"]),
        (["--mmproj", "proj.gguf"], ["proj.gguf"]),
        (["-mm", "proj.gguf"], ["proj.gguf"]),
        (["--lora", "ok.gguf"], ["ok.gguf"]),
        (["--lora", "ok.gguf,draft.gguf"], ["ok.gguf", "draft.gguf"]),
        (["--lora-scaled", "ok.gguf:0.5,draft.gguf:1.0"], ["ok.gguf", "draft.gguf"]),
        (["--lora-scaled=ok.gguf:0.5"], ["ok.gguf"]),
        (["--control-vector", "ok.gguf"], ["ok.gguf"]),
        (["--control-vector-scaled", "ok.gguf:2"], ["ok.gguf"]),
        (["-mu", "https://example.com/m.gguf"], ["https://example.com/m.gguf"]),
        (["--model-url=https://example.com/m.gguf"], ["https://example.com/m.gguf"]),
        (["-mmu", "https://example.com/p.gguf"], ["https://example.com/p.gguf"]),
        (["-ngl", "99", "ok.gguf"], ["ok.gguf"]),
        (["--whatever=ok.gguf"], ["ok.gguf"]),
        (["-m", "hf://org/repo/x.gguf"], ["hf://org/repo/x.gguf"]),
    ]
    for flags, expected in cases:
        assert specs(["llama-server", *flags]) == expected, flags


def test_mixed_forms_and_order(work) -> None:
    argv = ["llama-server", "--port", "1", "-m=ok.gguf", "-md", "draft.gguf", "--mmproj=proj.gguf"]
    # "-m=ok.gguf" is accepted the same as --model=...
    assert specs(argv) == ["ok.gguf", "draft.gguf", "proj.gguf"]


def test_flag_value_is_not_mistaken_for_a_flag(work) -> None:
    assert specs(["llama-server", "-m", "--port"]) == []  # no such file, nothing to scan
    assert specs(["llama-server", "-m"]) == []


def test_missing_local_files_are_skipped(work) -> None:
    found = discover(["llama-server", "-m", "nope.gguf", "python-module"], {})
    assert found.targets == [] and any("nope.gguf" in n for n in found.notes)
    assert discover(["python", "-m", "pytest"], {}).notes == []  # not a model path, no noise


def test_hf_repo_forms(work) -> None:
    assert specs(["llama-cli", "-hf", "org/repo:Q4_K_M"]) == [
        "hf://org/repo/*[qQ]4_[kK]_[mM][-.]*gguf"
    ]
    assert specs(["llama-cli", "--hf-repo=org/repo:q8_0"]) == ["hf://org/repo/*[qQ]8_0[-.]*gguf"]
    assert specs(["llama-cli", "-hfr", "org/repo", "-hff", "sub/f.gguf"]) == [
        "hf://org/repo/sub/f.gguf"
    ]
    assert specs(["llama-cli", "-hff", "f.gguf", "-hf", "org/repo:Q4_K_M"]) == [
        "hf://org/repo/f.gguf"
    ]
    (default,) = discover(["llama-cli", "-hf", "org/repo"], {}).targets
    assert default.spec == "hf://org/repo/*[qQ]4_[kK]_[mM][-.]*gguf"
    assert default.fallback == "hf://org/repo"
    assert specs(["llama-cli", "-hfd", "org/draft:Q8_0"]) == ["hf://org/draft/*[qQ]8_0[-.]*gguf"]


def test_bad_hf_argument_is_unscannable(work) -> None:
    found = discover(["llama-cli", "-hf", "not a repo"], {})
    assert found.targets == [] and "not ORG/REPO" in found.unscannable[0]


def test_environment_variables_for_llama_programs(work) -> None:
    env = {"LLAMA_ARG_MODEL": "ok.gguf", "LLAMA_ARG_HF_REPO": "org/repo:Q8_0"}
    assert specs(["llama-server"], env) == ["ok.gguf", "hf://org/repo/*[qQ]8_0[-.]*gguf"]
    assert specs(["llama-server", "-m", "draft.gguf"], env) == [
        "draft.gguf",
        "hf://org/repo/*[qQ]8_0[-.]*gguf",
    ], "a flag replaces its variable"
    assert specs(["python", "serve.py"], env) == [], "other programs are not read for them"


def test_ollama_names(work) -> None:
    store = OllamaStore(Path.home() / ".ollama" / "models")
    store.add_model("llama3.2", "1b", [("model", model_bytes("a"))])
    store.add_model("tiny", "latest", [("model", model_bytes("b"))])
    assert specs(["ollama", "run", "llama3.2:1b"]) == ["ollama://llama3.2:1b"]
    assert specs(["ollama", "run", "tiny"]) == ["ollama://tiny:latest"]
    assert specs(["ollama", "pull", "tiny", "--insecure"]) == ["ollama://tiny:latest"]
    assert specs(["/usr/local/bin/ollama", "create", "tiny", "-f", "Modelfile"]) == [
        "ollama://tiny:latest"
    ]
    found = discover(["ollama", "run", "llama3.2:3b"], {})
    assert found.targets == [] and "cannot be scanned first" in found.unscannable[0]
    assert discover(["ollama", "list"], {}).targets == []
    created = discover(["ollama", "create", "mine", "-f", "Modelfile"], {})
    assert created.unscannable == [] and "--target" in created.notes[0]


# The decision


def test_clean_model_runs_the_command(work, capsys) -> None:
    code, out, err, runner = guard(capsys, "--", "llama-server", "-m", "ok.gguf")
    assert code == 0 and runner.ran == [["llama-server", "-m", "ok.gguf"]]
    assert "clean" in err and out == ""


def test_blocked_model_does_not_run(work, capsys) -> None:
    code, out, err, runner = guard(capsys, "--", "llama-server", "-m", "url.gguf")
    assert code == EXIT_BLOCKED == 3 and runner.ran == []
    assert "HU201" in err and "url.gguf" in err and "blocked" in err and out == ""


def test_one_bad_model_among_good_ones_blocks(work, capsys) -> None:
    code, *_, runner = guard(capsys, "--", "llama-server", "-m", "ok.gguf", "-md", "url.gguf")
    assert code == EXIT_BLOCKED and runner.ran == []


def test_fail_on_is_honoured(work, capsys) -> None:
    argv = ("--fail-on", "high", "--", "llama-server", "-m", "url.gguf")
    code, *_, runner = guard(capsys, *argv)
    assert code == 0 and runner.ran


def test_policy_is_applied(work, capsys) -> None:
    (work / "holup.toml").write_text('[policy.allow]\nquantized-by = ["unsloth"]\n')
    code, _, err, runner = guard(capsys, "--", "llama-server", "-m", "else.gguf")
    assert code == EXIT_BLOCKED and runner.ran == [] and "using policy" in err
    assert "HU6" in err
    code, *_, runner = guard(capsys, "--no-policy", "--", "llama-server", "-m", "else.gguf")
    assert code == 0 and runner.ran
    explicit = work / "other.toml"
    explicit.write_text('[policy.allow]\nquantized-by = ["else"]\n')
    code, *_ = guard(capsys, "--policy", str(explicit), "--", "llama-server", "-m", "else.gguf")
    assert code == 0


def test_ignore_file_is_applied(work, capsys) -> None:
    (work / ".holupignore").write_text("HU201\n")
    code, *_, runner = guard(capsys, "--", "llama-server", "-m", "url.gguf")
    assert code == 0 and runner.ran
    (work / "named.ignore").write_text("* url.gguf\n")
    (work / ".holupignore").unlink()
    code, *_ = guard(capsys, "--ignore-file", "named.ignore", "--", "x", "-m", "url.gguf")
    assert code == 0


def test_no_model_is_refused(work, capsys) -> None:
    code, _, err, runner = guard(capsys, "--", "python", "serve.py")
    assert code == EXIT_REFUSED and runner.ran == [] and "no model found" in err
    code, *_, runner = guard(capsys, "--allow-no-model", "--", "python", "serve.py")
    assert code == 0 and runner.ran == [["python", "serve.py"]]


def test_an_empty_directory_is_no_model(work, capsys) -> None:
    (work / "empty").mkdir()
    code, *_, runner = guard(capsys, "--target", "empty", "--", "echo")
    assert code == EXIT_REFUSED and runner.ran == []


def test_explicit_targets(work, capsys) -> None:
    code, *_, runner = guard(capsys, "--target", "ok.gguf", "--", "python", "serve.py")
    assert code == 0 and runner.ran
    code, *_, runner = guard(capsys, "--target", "url.gguf", "--", "python", "serve.py")
    assert code == EXIT_BLOCKED and runner.ran == []


def test_no_discover_uses_only_explicit_targets(work, capsys) -> None:
    argv = ("--no-discover", "--target", "ok.gguf", "--", "llama-server", "-m", "url.gguf")
    code, out, *_, runner = guard(capsys, *argv)
    assert code == 0 and runner.ran
    code, *_ = guard(capsys, "--no-discover", "--", "llama-server", "-m", "url.gguf")
    assert code == EXIT_REFUSED, "nothing explicit means no model"


def test_a_missing_explicit_target_is_a_scan_error(work, capsys) -> None:
    code, _, err, runner = guard(capsys, "--target", "gone.gguf", "--", "echo")
    assert code == EXIT_REFUSED and runner.ran == [] and "gone.gguf" in err
    assert "--allow-unscanned" in err
    code, _, err, runner = guard(
        capsys, "--allow-unscanned", "--target", "gone.gguf", "--target", "ok.gguf", "--", "echo"
    )
    assert code == 0 and runner.ran == [["echo"]] and "WARNING" in err and "NOT scanned" in err


def test_unscanned_does_not_hide_a_block(work, capsys) -> None:
    argv = ("--allow-unscanned", "--target", "gone.gguf", "--target", "url.gguf", "--", "echo")
    code, *_, runner = guard(capsys, *argv)
    assert code == EXIT_BLOCKED and runner.ran == []


def test_ollama_model_absent_from_the_store(work, capsys) -> None:
    code, _, err, runner = guard(capsys, "--", "ollama", "run", "llama3.2")
    assert code == EXIT_REFUSED and runner.ran == [] and "cannot be scanned first" in err
    code, _, err, runner = guard(capsys, "--allow-unscanned", "--", "ollama", "run", "llama3.2")
    assert code == 0 and runner.ran and "WARNING" in err


def test_ollama_model_present(work, capsys) -> None:
    store = OllamaStore(Path.home() / ".ollama" / "models")
    store.add_model("tiny", "latest", [("model", WITH_URL)])
    code, _, err, runner = guard(capsys, "--", "ollama", "run", "tiny")
    assert code == EXIT_BLOCKED and runner.ran == [] and "ollama://tiny:latest" in err
    store.add_model("good", "1b", [("model", valid_model())])
    code, *_, runner = guard(capsys, "--", "ollama", "run", "good:1b")
    assert code == 0 and runner.ran


def test_hf_repo_is_scanned_before_any_download(work, capsys, server) -> None:
    server.add_repo(
        "org",
        "repo",
        {
            "m-Q4_K_M.gguf": valid_model(),
            "m-Q8_0.gguf": WITH_URL,
            "m-Q8_0_XL.gguf": WITH_URL,
            "sharded-Q6_K-00001-of-00002.gguf": valid_model(),
            "sharded-Q6_K-00002-of-00002.gguf": valid_model(),
        },
    )
    code, _, err, runner = guard(capsys, "--", "llama-cli", "-hf", "org/repo:Q4_K_M")
    assert code == 0 and runner.ran and "1 file(s) scanned" in err
    code, _, err, runner = guard(capsys, "--", "llama-cli", "-hf", "org/repo:q8_0")
    assert code == EXIT_BLOCKED and runner.ran == [] and "hf://org/repo/m-Q8_0.gguf" in err
    assert "XL" not in err, "the tag ends at the dash or the dot"
    code, _, err, _ = guard(capsys, "--", "llama-cli", "-hf", "org/repo:Q6_K")
    assert code == 0 and "2 file(s) scanned" in err
    code, *_ = guard(capsys, "--", "llama-cli", "-hf", "org/repo", "-hff", "m-Q8_0.gguf")
    assert code == EXIT_BLOCKED
    assert not [h for h in server.hits if "resolve" in h.path and h.range is None], (
        "only byte ranges are requested"
    )


def test_hf_without_a_quant_falls_back_to_the_first_file(work, capsys, server) -> None:
    server.add_repo("org", "other", {"b.gguf": WITH_URL, "a.gguf": valid_model()})
    code, _, err, runner = guard(capsys, "--", "llama-cli", "-hf", "org/other")
    assert code == 0 and runner.ran and "1 file(s) scanned" in err, "a.gguf, the first"
    server.add_repo("org", "q4", {"x-Q4_K_M.gguf": WITH_URL, "a.gguf": valid_model()})
    code, *_ = guard(capsys, "--", "llama-cli", "-hf", "org/q4")
    assert code == EXIT_BLOCKED, "Q4_K_M is llama.cpp's default"


def test_hf_failures_refuse(work, capsys, server) -> None:
    code, _, err, runner = guard(capsys, "--", "llama-cli", "-hf", "org/missing:Q4_K_M")
    assert code == EXIT_REFUSED and runner.ran == [] and "org/missing" in err
    server.add_repo("org", "repo", {"m-Q4_K_M.gguf": valid_model()})
    code, *_ = guard(capsys, "--", "llama-cli", "-hf", "org/repo:Q2_K")
    assert code == EXIT_REFUSED, "a quant the repository lacks is not a pass"
    code, *_, runner = guard(capsys, "--allow-unscanned", "--", "llama-cli", "-hf", "org/repo:Q2_K")
    assert code == 0 and runner.ran


def test_environment_models_are_scanned(work, capsys, monkeypatch) -> None:
    monkeypatch.setenv("LLAMA_ARG_MODEL", "url.gguf")
    code, *_, runner = guard(capsys, "--", "llama-server")
    assert code == EXIT_BLOCKED and runner.ran == []


def test_dry_run(work, capsys) -> None:
    code, out, err, runner = guard(
        capsys, "--dry-run", "--", "llama-server", "-m", "ok.gguf", "--port", "8080"
    )
    assert code == 0 and runner.ran == []
    assert "dry run" in out and "ok.gguf  (-m)" in out and "decision: run" in out
    assert "command: llama-server -m ok.gguf --port 8080" in out
    code, out, err, runner = guard(capsys, "--dry-run", "--", "llama-server", "-m", "url.gguf")
    assert code == EXIT_BLOCKED and runner.ran == []
    assert "decision: blocked (exit 3)" in out and "HU201" in err
    code, out, *_ = guard(capsys, "--dry-run", "--", "python", "x.py")
    assert code == EXIT_REFUSED and "(none)" in out and "decision: refused" in out


def test_command_that_cannot_start(work, capsys) -> None:
    def broken(argv: list[str]) -> int:
        raise FileNotFoundError(2, "No such file or directory")

    code, _, err, _ = guard(capsys, "--target", "ok.gguf", "--", "nope", execute=broken)
    assert code == 127 and "cannot run nope" in err


def test_usage_errors(work, capsys) -> None:
    assert guard(capsys, "--target", "ok.gguf")[0] == 2
    assert guard(capsys, "--fail-on", "bogus", "--", "echo")[0] == 2
    assert guard(capsys, "--policy", "missing.toml", "--", "echo", "-m", "ok.gguf")[0] == 2


def test_arguments_after_the_separator_are_not_holup_options(work, capsys) -> None:
    code, *_, runner = guard(capsys, "--", "tool", "--dry-run", "--target", "-m", "ok.gguf")
    assert runner.ran == [["tool", "--dry-run", "--target", "-m", "ok.gguf"]]
    assert code == 0


# The real thing, in a subprocess


def holup(work: Path, *argv: str) -> subprocess.CompletedProcess[str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if k in ("PATH", "HOME", "USERPROFILE", "LOCALAPPDATA", "SYSTEMROOT")
    }
    return subprocess.run(
        [sys.executable, "-m", "holup", *argv],
        cwd=work,
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def test_clean_model_really_runs_the_command(work) -> None:
    result = holup(work, "guard", "--target", "ok.gguf", "--", sys.executable, "-c", "print('ran')")
    assert result.returncode == 0 and result.stdout.strip() == "ran", result.stderr


def test_command_exit_code_is_passed_through(work) -> None:
    code = "import sys; sys.exit(7)"
    result = holup(work, "guard", "--target", "ok.gguf", "--", sys.executable, "-c", code)
    assert result.returncode == 7


def test_blocked_model_really_does_not_run(work) -> None:
    result = holup(
        work, "guard", "--target", "url.gguf", "--", sys.executable, "-c", "print('ran')"
    )
    assert result.returncode == 3 and "ran" not in result.stdout and "HU201" in result.stderr


def test_windows_runs_the_child_and_returns_its_exit_code(monkeypatch) -> None:
    import types

    from holup import guard as guard_module

    calls = []

    def fake_run(argv, check):
        calls.append(argv)
        return types.SimpleNamespace(returncode=9)

    monkeypatch.setattr(guard_module, "os", types.SimpleNamespace(name="nt"))
    monkeypatch.setattr(guard_module.subprocess, "run", fake_run)
    assert guard_module.execute_command(["tool", "-m", "x.gguf"]) == 9
    assert calls == [["tool", "-m", "x.gguf"]]

"""Runtime discovery, version parsing, advisories, `holup runtimes` and the guard warning.

The fake runtimes are small Python scripts on a temporary PATH: a script with a shebang on POSIX,
a .cmd wrapper on Windows. Each one appends its arguments to a log, so a test can prove the only
thing ever run was the version flag.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from gguf_writer import valid_model
from holup import runtimes
from holup.cli import main
from holup.findings import Severity
from holup.guard import EXIT_BLOCKED
from holup.runtimes import (
    LLAMACPP,
    OLLAMA,
    AdvisoryError,
    Run,
    find_runtimes,
    kind_of,
    llamacpp_build,
    load_advisories,
    ollama_versions,
    parse_advisories,
    parse_semver,
    probe,
    run_version,
    runtime_findings,
    with_advisories,
)

OLD_LLAMA = "version: 5000 (abcdef12)\nbuilt with cc (GCC) 13.2.0 for x86_64-linux-gnu\n"
NEW_LLAMA = "version: 1.1.0-dev (build 12826, commit 8e23278c7)\nbuilt with AppleClang\n"


def fake(directory: Path, name: str, stdout: str = "", stderr: str = "", raw: bytes = b"") -> Path:
    """A program on PATH that logs its arguments and prints the given text."""
    directory.mkdir(parents=True, exist_ok=True)
    log = directory / f"{name}.log"
    script = directory / f"{name}.py"
    script.write_text(
        "import sys\n"
        f"open({str(log)!r}, 'a', encoding='utf-8').write(repr(sys.argv[1:]) + '\\n')\n"
        f"sys.stdout.write({stdout!r})\n"
        f"sys.stderr.write({stderr!r})\n"
        f"sys.stdout.flush()\nsys.stdout.buffer.write({raw!r})\n",
        encoding="utf-8",
    )
    if os.name == "nt":
        program = directory / f"{name}.cmd"
        program.write_text(f'@"{sys.executable}" "{script}" %*\r\n', encoding="utf-8")
    else:
        program = directory / name
        program.write_text(f"#!{sys.executable}\n{script.read_text(encoding='utf-8')}")
        program.chmod(0o755)
    return program


def calls(directory: Path, name: str) -> list[str]:
    log = directory / f"{name}.log"
    return log.read_text(encoding="utf-8").splitlines() if log.exists() else []


def path_env(*directories: Path) -> dict[str, str]:
    system = [os.environ["SYSTEMROOT"] + "\\System32"] if os.name == "nt" else []
    return {"PATH": os.pathsep.join([*map(str, directories), *system])}


@pytest.fixture
def bin_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    directory = tmp_path / "bin"
    directory.mkdir()
    monkeypatch.setenv("PATH", path_env(directory)["PATH"])
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    monkeypatch.setattr(runtimes, "OLLAMA_FALLBACKS", ())
    return directory


# ---------------------------------------------------------------------------------------------
# Reading versions.


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (NEW_LLAMA, 12826),
        (OLD_LLAMA, 5000),
        ("version: 3427 (07283b1a)\n", 3427),
        ("version: b5662 (abc)", 5662),
        ("llama-server build: 4153 (1f6a7dd5) with cc\n", 4153),
        ("b8498\n", 8498),
        ("llama.cpp b8498", 8498),
        ("version: 1.1.0-dev (build 12826, commit 8e23278c7)", 12826),
    ],
)
def test_llamacpp_builds_are_read_from_every_known_format(text: str, expected: int) -> None:
    assert llamacpp_build(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "usage: llama [-h]\n",
        "llama 0.4.2\n",
        "version: 1.2.3\n",
        "found 1 CUDA devices: Device 0: NVIDIA B200, compute capability 10.0\n",
        "\x00\x01 garbage \ufffd",
        "version: \n",
    ],
)
def test_output_without_a_build_is_unknown_not_a_crash(text: str) -> None:
    assert llamacpp_build(text) is None


def test_ollama_versions() -> None:
    assert ollama_versions("ollama version is 0.5.1\n") == ("0.5.1", None)
    both = "ollama version is 0.3.12\nWarning: client version is 0.3.13\n"
    assert ollama_versions(both) == ("0.3.12", "0.3.13")
    only_client = "Warning: could not connect to a running Ollama instance\n"
    only_client += "Warning: client version is 0.5.7\n"
    assert ollama_versions(only_client) == (None, "0.5.7")
    assert ollama_versions("nothing useful") == (None, None)


def test_semver_puts_a_pre_release_before_its_release() -> None:
    assert parse_semver("0.17.1") > parse_semver("0.17.1-rc0") > parse_semver("0.17.0")
    assert parse_semver("v0.3.14") == (0, 3, 14, 1)
    assert parse_semver("dev") is None and parse_semver("1.2") is None


def test_program_names() -> None:
    assert kind_of("/usr/bin/llama-server") == LLAMACPP
    assert kind_of("llama") == LLAMACPP
    assert kind_of("llama-cli.EXE") == LLAMACPP
    assert kind_of("ollama") == OLLAMA and kind_of("ollama.exe") == OLLAMA
    assert kind_of("python") is None and kind_of("llamafile-wrapper") is None
    assert kind_of("") is None


# ---------------------------------------------------------------------------------------------
# The advisory table.


def test_the_shipped_table_is_well_formed() -> None:
    table = load_advisories()
    assert len(table.checked) == 10 and table.checked[4] == "-"
    ids = [a.id for a in table.advisories]
    assert len(ids) == len(set(ids))
    assert {a.runtime for a in table.advisories} == {LLAMACPP, OLLAMA}
    for advisory in table.advisories:
        assert advisory.url.startswith("https://") and advisory.summary.endswith(".")
        assert advisory.fixed or advisory.last_affected
        assert advisory.url.startswith(
            ("https://nvd.nist.gov/vuln/detail/CVE-", "https://github.com/ggml-org/llama.cpp/")
        )
    assert "CVE-2026-7482" in ids and "CVE-2025-49847" in ids


@pytest.mark.parametrize(
    "bad",
    [
        {"format": 2},
        {"format": 1, "checked": "2026-12-30", "advisories": []},
        {"format": 1, "checked": "x", "advisories": [{"id": "X"}]},
    ],
)
def test_a_malformed_table_is_rejected(bad: dict) -> None:
    with pytest.raises(AdvisoryError):
        parse_advisories(bad)


def row(**changes: object) -> dict:
    base = {
        "id": "CVE-0",
        "runtime": LLAMACPP,
        "severity": "high",
        "fixed": "b100",
        "summary": "s.",
        "url": "https://example.invalid/x",
    }
    return {"format": 1, "checked": "2026-12-30", "advisories": [base | changes]}


def test_an_entry_needs_a_version_bound_and_readable_versions() -> None:
    parse_advisories(row())
    for bad in ({"fixed": None}, {"fixed": "100"}, {"runtime": "x"}, {"severity": "huge"}):
        with pytest.raises(AdvisoryError):
            parse_advisories(row(**bad))


def affected_by(advisory_id: str, runtime: str, version: str) -> bool:
    (advisory,) = [a for a in load_advisories().advisories if a.id == advisory_id]
    return advisory.affects(runtime, version)


def test_llamacpp_ranges_include_the_build_before_the_fix_and_not_the_fix() -> None:
    assert affected_by("CVE-2025-49847", LLAMACPP, "b5661")
    assert not affected_by("CVE-2025-49847", LLAMACPP, "b5662")
    assert not affected_by("CVE-2025-49847", LLAMACPP, "b12826")
    assert affected_by("CVE-2025-49847", LLAMACPP, "b1")
    assert affected_by("CVE-2024-32878", LLAMACPP, "b2715")  # introduced
    assert not affected_by("CVE-2024-32878", LLAMACPP, "b2714")
    assert not affected_by("CVE-2024-32878", LLAMACPP, "b2740")  # fixed
    assert not affected_by("CVE-2025-49847", OLLAMA, "0.1.0")  # another runtime


def test_ollama_ranges_use_semver_not_text_order() -> None:
    assert affected_by("CVE-2025-0312", OLLAMA, "0.3.14")  # last affected
    assert not affected_by("CVE-2025-0312", OLLAMA, "0.3.15")
    assert not affected_by("CVE-2025-0312", OLLAMA, "0.10.0")  # "0.10.0" < "0.3.14" as text
    assert affected_by("CVE-2025-0312", OLLAMA, "0.3.9")
    assert affected_by("CVE-2026-7482", OLLAMA, "0.17.0")
    assert affected_by("CVE-2026-7482", OLLAMA, "0.17.1-rc0")
    assert not affected_by("CVE-2026-7482", OLLAMA, "0.17.1")
    assert not affected_by("CVE-2026-7482", OLLAMA, "0.40.26")
    assert not affected_by("CVE-2026-7482", OLLAMA, "unreadable")


def runtime_for(kind: str, version: str | None):
    name = "llama-server" if kind == LLAMACPP else "ollama"
    return with_advisories(runtimes.Runtime(name, f"/x/{name}", kind, version))


def test_findings_use_the_advisory_severity_and_the_policy_table() -> None:
    old = runtime_for(LLAMACPP, "b5000")
    found = runtime_findings(old)
    assert found and {f.rule_id for f in found} == {"HU901"}
    assert Severity.MEDIUM in {f.severity for f in found} or Severity.HIGH in {
        f.severity for f in found
    }
    assert all("b5000" in f.message and "https://" in f.message for f in found)
    assert runtime_findings(old, {"HU901": None}) == []
    lowered = runtime_findings(old, {"HU901": Severity.LOW})
    assert {f.severity for f in lowered} == {Severity.LOW}
    assert {f.rule_id for f in runtime_findings(runtime_for(OLLAMA, "0.3.0"))} == {"HU902"}
    assert runtime_findings(runtime_for(LLAMACPP, "b12826")) == []


def test_an_unknown_version_is_hu903_info() -> None:
    (finding,) = runtime_findings(runtime_for(LLAMACPP, None))
    assert finding.rule_id == "HU903" and finding.severity is Severity.INFO


# ---------------------------------------------------------------------------------------------
# Probing real (fake) programs.


def test_the_only_thing_run_is_the_version_flag(bin_dir: Path) -> None:
    fake(bin_dir, "llama-server", stderr=OLD_LLAMA)
    fake(bin_dir, "llama", stderr=NEW_LLAMA)
    fake(bin_dir, "llama-cli", stdout="version: 3427 (07283b1a)\n")
    fake(bin_dir, "ollama", stdout="ollama version is 0.3.12\nWarning: client version is 0.3.13\n")
    found = {r.name: r for r in find_runtimes(env=path_env(bin_dir))}
    assert {n: r.shown_version for n, r in found.items()} == {
        "llama": "b12826",
        "llama-server": "b5000",
        "llama-cli": "b3427",
        "ollama": "0.3.12",
    }
    assert found["ollama"].detail == "client 0.3.13, server 0.3.12"
    assert found["llama"].advisories == ()
    assert {a.id for a in found["llama-server"].advisories} >= {"CVE-2025-49847"}
    assert {a.id for a in found["ollama"].advisories} >= {"CVE-2025-0312", "CVE-2026-7482"}
    for name in found:
        assert calls(bin_dir, name) == ["['--version']"]


def test_a_program_found_twice_is_probed_once(bin_dir: Path, tmp_path: Path) -> None:
    fake(bin_dir, "llama-server", stdout=NEW_LLAMA)
    env = path_env(bin_dir, bin_dir)
    assert len(find_runtimes(env=env)) == 1
    assert calls(bin_dir, "llama-server") == ["['--version']"]


def test_search_directories_are_looked_in_first(bin_dir: Path, tmp_path: Path) -> None:
    other = tmp_path / "build" / "bin"
    fake(other, "llama-server", stdout=NEW_LLAMA)
    found = find_runtimes([str(other)], env=path_env(bin_dir))
    assert [r.name for r in found] == ["llama-server"]


def test_output_that_holds_no_version_is_unknown(bin_dir: Path) -> None:
    fake(bin_dir, "llama-server", stdout="hello from a stranger\n")
    fake(bin_dir, "llama-cli", raw=b"\xff\xfe\x00 not text \x80")
    fake(bin_dir, "ollama", stdout="ollama version is banana\n")
    found = {r.name: r for r in find_runtimes(env=path_env(bin_dir))}
    assert [r.version for r in found.values()] == [None, None, None]
    assert all(r.detail for r in found.values())
    assert all(r.advisories == () for r in found.values())


def test_a_program_that_cannot_start_is_unknown(tmp_path: Path) -> None:
    assert run_version([str(tmp_path / "missing"), "--version"]) is None
    assert probe(str(tmp_path / "missing"), LLAMACPP).version is None


def test_nothing_but_the_version_flag_may_be_run() -> None:
    for argv in (["x"], ["x", "--help"], ["x", "--version", "-m", "a.gguf"]):
        with pytest.raises(ValueError, match="version flag"):
            run_version(argv)


def test_a_timeout_is_unknown_and_the_wait_is_short(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = {}

    def slow(argv, **kwargs):
        seen.update(kwargs)
        raise subprocess.TimeoutExpired(argv, kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", slow)
    assert run_version(["x", "--version"]) is None
    assert seen["timeout"] <= 10 and seen["stdin"] == subprocess.DEVNULL


def test_probe_with_an_injected_runner_never_sees_other_arguments() -> None:
    seen: list[list[str]] = []

    def run(argv, timeout):
        seen.append(list(argv))
        return NEW_LLAMA

    probe("/x/llama-server", LLAMACPP, run)
    assert seen == [["/x/llama-server", "--version"]]


def test_a_huge_output_is_cut(monkeypatch: pytest.MonkeyPatch) -> None:
    class Done:
        stdout = b"a" * (runtimes.MAX_OUTPUT * 4)

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: Done())
    assert len(run_version(["x", "--version"]) or "") == runtimes.MAX_OUTPUT


# ---------------------------------------------------------------------------------------------
# holup runtimes.


def test_the_runtimes_command_lists_versions_and_advisories(
    bin_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake(bin_dir, "llama-server", stderr=OLD_LLAMA)
    fake(bin_dir, "llama", stderr=NEW_LLAMA)
    assert main(["runtimes", "--no-policy"]) == 1
    out = capsys.readouterr().out
    assert "advisory table checked 2026-" in out
    assert "llama  llama.cpp b12826  [no known advisories]" in out
    assert "llama-server  llama.cpp b5000" in out and "CVE-2025-49847" in out
    assert "fixed in b5662" in out and "https://" in out


def test_exit_codes_follow_fail_on(bin_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    fake(bin_dir, "llama-server", stderr=OLD_LLAMA)
    assert main(["runtimes", "--no-policy", "--fail-on", "none"]) == 0
    assert main(["runtimes", "--no-policy", "--fail-on", "critical"]) == 0
    assert main(["runtimes", "--no-policy", "--fail-on", "high"]) == 1
    assert main(["runtimes", "--no-policy", "--fail-on", "bogus"]) == 2
    capsys.readouterr()


def test_a_clean_machine_and_an_empty_one_exit_zero(
    bin_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["runtimes", "--no-policy"]) == 0
    assert "no llama.cpp or Ollama program found" in capsys.readouterr().out
    fake(bin_dir, "llama", stderr=NEW_LLAMA)
    assert main(["runtimes", "--no-policy"]) == 0


def test_json_output(bin_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    fake(bin_dir, "ollama", stdout="ollama version is 0.5.1\n")
    assert main(["runtimes", "--no-policy", "--format", "json", "--fail-on", "none"]) == 0
    document = json.loads(capsys.readouterr().out)
    (entry,) = document["runtimes"]
    assert entry["runtime"] == "ollama" and entry["version"] == "0.5.1"
    assert entry["path"].lower().endswith(("/ollama", "/ollama.cmd"))
    assert {a["id"] for a in entry["advisories"]} == {"CVE-2026-7482"}
    assert document["advisories_checked"] == load_advisories().checked


def test_the_policy_severity_table_and_fail_on_apply(
    bin_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake(bin_dir, "llama-server", stderr=OLD_LLAMA)
    policy = tmp_path / "holup.toml"
    policy.write_text('[policy]\nfail-on = "none"\n', encoding="utf-8")
    assert main(["runtimes", "--policy", str(policy)]) == 0
    policy.write_text('[policy]\n[policy.severity]\nHU901 = "off"\n', encoding="utf-8")
    assert main(["runtimes", "--policy", str(policy)]) == 0
    capsys.readouterr()


# ---------------------------------------------------------------------------------------------
# holup guard.


@pytest.fixture
def work(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bin_dir: Path) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    for name in os.environ.copy():
        if name.startswith("LLAMA_ARG_"):
            monkeypatch.delenv(name)
    cwd = tmp_path / "work"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    (cwd / "ok.gguf").write_bytes(valid_model())
    return cwd


class Runner:
    def __init__(self) -> None:
        self.ran: list[list[str]] = []

    def __call__(self, argv: list[str]) -> int:
        self.ran.append(argv)
        return 0


def guard(capsys, *argv: str) -> tuple[int, str, str, Runner]:
    runner = Runner()
    code = main(["guard", "--no-policy", *argv], execute=runner)
    captured = capsys.readouterr()
    return code, captured.out, captured.err, runner


def test_guard_warns_about_an_old_runtime_and_still_runs(
    work: Path, bin_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake(bin_dir, "llama-server", stderr=OLD_LLAMA)
    code, _, err, runner = guard(capsys, "--", "llama-server", "-m", "ok.gguf")
    assert code == 0 and len(runner.ran) == 1
    assert "WARNING: HU901 llama-server b5000 is affected by" in err
    assert "CVE-2025-49847" in err and "fixed in b5662" in err
    assert calls(bin_dir, "llama-server") == ["['--version']"]


def test_guard_refuses_only_when_the_threshold_asks_for_it(
    work: Path, bin_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake(bin_dir, "llama-server", stderr=OLD_LLAMA)
    command = ("--", "llama-server", "-m", "ok.gguf")
    code, _, err, runner = guard(capsys, "--fail-on", "high", *command)
    assert code == EXIT_BLOCKED and runner.ran == []
    assert "the runtime has a known advisory" in err and "the command was not run" in err
    code, _, _, runner = guard(capsys, "--fail-on", "critical", *command)
    assert code == 0 and len(runner.ran) == 1
    code, _, _, runner = guard(capsys, "--fail-on", "none", *command)
    assert code == 0 and len(runner.ran) == 1


def test_a_policy_can_ask_guard_to_refuse(
    work: Path, bin_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake(bin_dir, "llama-server", stderr=OLD_LLAMA)
    (work / "holup.toml").write_text('[policy]\nfail-on = "high"\n', encoding="utf-8")
    runner = Runner()
    code = main(["guard", "--", "llama-server", "-m", "ok.gguf"], execute=runner)
    assert code == EXIT_BLOCKED and runner.ran == []
    assert "HU901" in capsys.readouterr().err
    (work / "holup.toml").write_text(
        '[policy]\nfail-on = "high"\n[policy.severity]\nHU901 = "off"\n', encoding="utf-8"
    )
    code = main(["guard", "--", "llama-server", "-m", "ok.gguf"], execute=runner)
    assert code == 0 and len(runner.ran) == 1
    assert "HU901" not in capsys.readouterr().err


def test_guard_is_quiet_for_a_current_runtime_and_other_programs(
    work: Path, bin_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake(bin_dir, "llama-server", stderr=NEW_LLAMA)
    fake(bin_dir, "python-fake", stderr=OLD_LLAMA)
    code, _, err, _ = guard(capsys, "--", "llama-server", "-m", "ok.gguf")
    assert code == 0 and "HU90" not in err
    code, _, err, _ = guard(capsys, "--", "python-fake", "ok.gguf")
    assert code == 0 and "HU90" not in err
    assert calls(bin_dir, "python-fake") == []  # not a runtime, so never probed


def test_guard_notes_an_unknown_version_and_runs(
    work: Path, bin_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake(bin_dir, "llama-server", stdout="who knows\n")
    code, _, err, runner = guard(capsys, "--fail-on", "info", "--", "llama-server", "-m", "ok.gguf")
    assert code == EXIT_BLOCKED  # info is at the threshold the user asked for
    code, _, err, runner = guard(capsys, "--", "llama-server", "-m", "ok.gguf")
    assert code == 0 and "note: HU903" in err and len(runner.ran) == 1


def test_guard_checks_ollama_and_the_dry_run_says_so(
    work: Path, bin_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake(bin_dir, "ollama", stdout="ollama version is 0.3.0\n")
    code, out, err, runner = guard(
        capsys, "--dry-run", "--target", "ok.gguf", "--", "ollama", "serve"
    )
    assert code == 0 and runner.ran == []
    assert "HU902" in err and "runtime: ollama 0.3.0 (" in out
    assert "decision: run" in out


def test_guard_with_an_injected_runner_never_runs_the_program(
    work: Path, bin_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The wrapped program is probed through the injected function, with the version flag only."""
    fake(bin_dir, "llama-server", stderr=OLD_LLAMA)
    seen: list[list[str]] = []

    def run(argv, timeout):
        seen.append(list(argv))
        return NEW_LLAMA

    from holup.guard import run_guard
    from holup.pipeline import ScanSettings
    from holup.remote import RemoteOptions

    settings = ScanSettings(options=RemoteOptions.from_env(None, None))
    runner = Runner()
    run_args: dict[str, Run] = {"runtime_run": run}
    code = run_guard(
        ["llama-server", "-m", "ok.gguf", "--port", "1"], settings, execute=runner, **run_args
    )
    assert code == 0 and len(seen) == 1 and seen[0][1:] == ["--version"]
    assert calls(bin_dir, "llama-server") == []
    capsys.readouterr()

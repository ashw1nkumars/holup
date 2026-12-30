import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import holup
from gguf_writer import build, s, valid_model
from holup.cli import main
from holup.policy import load_policy

WITH_URL = build(
    [("general.architecture", s("llama")), ("general.description", s("https://example.invalid/x"))]
)  # one medium finding (HU201)
BY_SOMEONE = build(
    [("general.architecture", s("llama")), ("general.quantized_by", s("someone-else"))]
)
POLICY = '[policy]\n[policy.allow]\nquantized-by = ["unsloth"]\n'


@pytest.fixture
def work(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "ok.gguf").write_bytes(valid_model())
    (tmp_path / "url.gguf").write_bytes(WITH_URL)
    (tmp_path / "someone.gguf").write_bytes(BY_SOMEONE)
    return tmp_path


def test_clean_file_is_ok(work) -> None:
    report = holup.check("ok.gguf")
    assert report.ok and not report.findings and not report.errors
    assert report.worst is None
    assert [f.path for f in report.files] == ["ok.gguf"]
    assert report.files[0].size == len(valid_model())


def test_dirty_file_is_not_ok(work) -> None:
    report = holup.check(work / "url.gguf")
    assert not report.ok and report.worst == holup.Severity.MEDIUM
    (finding,) = report.findings
    assert finding.rule_id == "HU201" and finding.severity.label == "medium"
    assert finding.file == (work / "url.gguf").as_posix() and finding.message
    assert [f.path for f in report.blocked] == [finding.file]


def test_directory_and_several_targets(work) -> None:
    report = holup.check(".")
    assert len(report.files) == 3 and not report.ok
    assert len(holup.check("ok.gguf", "url.gguf").files) == 2


def test_fail_on(work) -> None:
    assert not holup.check("url.gguf").ok
    assert holup.check("url.gguf", fail_on="high").ok
    assert holup.check("url.gguf", fail_on="none").ok
    assert not holup.check("url.gguf", fail_on="low").ok
    assert holup.check("url.gguf", fail_on="high").findings, "findings stay listed"
    with pytest.raises(ValueError, match="unknown severity"):
        holup.check("url.gguf", fail_on="bogus")


def test_no_targets_is_an_error(work) -> None:
    with pytest.raises(ValueError, match="at least one target"):
        holup.check()


def test_policy_is_discovered_by_default(work) -> None:
    (work / "holup.toml").write_text(POLICY)
    discovered = holup.check("someone.gguf")
    assert not discovered.ok and any(f.rule_id.startswith("HU6") for f in discovered.findings)
    assert holup.check("someone.gguf", policy=False).ok


def test_policy_by_path_and_object(work) -> None:
    named = work / "other.toml"
    named.write_text(POLICY)
    assert not holup.check("someone.gguf", policy=named).ok
    assert not holup.check("someone.gguf", policy=str(named)).ok
    parsed = load_policy(named)
    assert parsed is not None and not holup.check("someone.gguf", policy=parsed).ok
    with pytest.raises(holup.PolicyError):
        holup.check("someone.gguf", policy=work / "missing.toml")


def test_policy_fail_on_and_explicit_fail_on(work) -> None:
    (work / "holup.toml").write_text(
        '[policy]\nfail-on = "critical"\n' + POLICY[len("[policy]\n") :]
    )
    assert holup.check("someone.gguf").ok, "the policy's threshold is the effective one"
    assert not holup.check("someone.gguf", fail_on="low").ok, "fail_on wins"


def test_ignore_file(work) -> None:
    (work / ".holupignore").write_text("HU201\n")
    report = holup.check("url.gguf")
    assert report.ok and report.files[0].suppressed == 1
    named = work / "custom.ignore"
    named.write_text("HU201\n")
    (work / ".holupignore").unlink()
    assert not holup.check("url.gguf").ok
    assert holup.check("url.gguf", ignore_file=named).ok
    with pytest.raises(OSError):
        holup.check("url.gguf", ignore_file=work / "nope")


def test_errors_are_in_the_report(work) -> None:
    report = holup.check("ok.gguf", "missing.gguf")
    assert not report.ok and len(report.errors) == 1 and "missing.gguf" in report.errors[0]
    clean, broken = report.files
    assert clean.error is None and broken.path == "missing.gguf" and broken.error
    assert broken.findings == ()
    assert [f.path for f in report.files if f.error] == ["missing.gguf"]


def test_unreadable_target_is_an_error_not_an_exception(work) -> None:
    (work / "empty.gguf").write_bytes(b"")
    report = holup.check("empty.gguf")
    assert report.findings and not report.ok, "a truncated file is a finding"


def test_require_clean(work) -> None:
    assert holup.require_clean("ok.gguf").ok
    with pytest.raises(holup.UnsafeModelError) as caught:
        holup.require_clean("ok.gguf", "url.gguf")
    report = caught.value.report
    assert isinstance(report, holup.Report) and not report.ok
    assert "HU201" in str(caught.value) and "url.gguf" in str(caught.value)
    with pytest.raises(holup.UnsafeModelError) as missing:
        holup.require_clean("missing.gguf")
    assert missing.value.report.errors and "not scanned" in str(missing.value)
    assert holup.require_clean("url.gguf", fail_on="high").ok


def run_cli(capsys, *argv: str) -> str:
    main(["scan", *argv])
    return capsys.readouterr().out


def test_json_and_sarif_match_the_cli(work, capsys) -> None:
    for targets in (["ok.gguf"], ["url.gguf", "someone.gguf"], ["."]):
        report = holup.check(*targets, policy=False)
        assert report.to_json() == run_cli(capsys, *targets, "--no-policy", "--format", "json")
        assert report.to_sarif() == run_cli(capsys, *targets, "--no-policy", "--format", "sarif")
        assert report.to_text() == run_cli(capsys, *targets, "--no-policy")
        assert report.to_dict() == json.loads(report.to_json())


def test_remote_targets(server) -> None:
    server.add_repo("org", "repo", {"a.gguf": valid_model(), "b.gguf": WITH_URL})
    report = holup.check("hf://org/repo/a.gguf", policy=False)
    assert report.ok and report.files[0].path == "hf://org/repo/a.gguf"
    assert not holup.check("hf://org/repo", policy=False).ok
    gone = holup.check("hf://org/nothing", policy=False)
    assert not gone.ok and gone.errors and gone.files[0].error


def test_public_names() -> None:
    for name in holup.__all__:
        assert getattr(holup, name) is not None
    assert "check" in dir(holup)
    with pytest.raises(AttributeError):
        holup.nothing_here  # noqa: B018


def _windows_env() -> dict[str, str]:
    """Winsock needs SYSTEMROOT to open a socket."""
    root = os.environ.get("SYSTEMROOT")
    return {"SYSTEMROOT": root} if root else {}


def test_import_is_cheap_and_http_is_lazy(work, server) -> None:
    server.add_repo("org", "repo", {"a.gguf": valid_model()})
    code = """
import sys
import holup
assert "http.client" not in sys.modules and "holup.api" not in sys.modules
report = holup.check("ok.gguf", policy=False)
assert report.ok and "http.client" not in sys.modules
report = holup.check("hf://org/repo/a.gguf", policy=False)
assert report.ok and "http.client" in sys.modules
print("done")
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", code],
        cwd=work,
        capture_output=True,
        text=True,
        env={"HF_ENDPOINT": server.base, "PATH": "", **_windows_env()},
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "done"


def test_py_typed_marker_ships() -> None:
    assert (Path(holup.__file__).parent / "py.typed").is_file()

import json
from datetime import date
from pathlib import Path

import pytest
import yaml

import holup
from gguf_writer import build, s, valid_model
from holup.baseline import BaselineError, fingerprint, identity, load_baseline
from holup.cli import EXIT_FINDINGS, EXIT_OK, EXIT_USAGE, main
from holup.engine import scan_bytes
from holup.findings import Finding, Severity
from holup.pipeline import ScanSettings, run_scan
from holup.policy import PolicyError, load_policy
from holup.remote import RemoteOptions
from store_fixtures import OllamaStore

ROOT = Path(__file__).resolve().parent.parent


def with_url(url: str = "https://example.invalid/x", name: str = "tiny") -> bytes:
    """One medium finding (HU201, at general.description)."""
    return build(
        [
            ("general.architecture", s("llama")),
            ("general.name", s(name)),
            ("general.description", s(url)),
        ]
    )


@pytest.fixture
def work(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    return tmp_path


def run(capsys, *argv: str) -> tuple[int, str, str]:
    code = main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def make_repo(work: Path) -> None:
    (work / "models").mkdir()
    (work / "models" / "clean.gguf").write_bytes(valid_model())
    (work / "models" / "old.gguf").write_bytes(with_url())


# --- fingerprints ----------------------------------------------------------------------------


def finding(rule="HU201", location="general.description", message="m", offset=10) -> Finding:
    return Finding(rule, Severity.MEDIUM, "metadata", message, location, offset)


def test_fingerprint_ignores_offset_severity_and_message_when_there_is_a_location() -> None:
    a = finding(offset=10, message="one")
    b = Finding("HU201", Severity.HIGH, "metadata", "two", "general.description", 9999)
    assert fingerprint(a, "x.gguf") == fingerprint(b, "x.gguf")


def test_fingerprint_depends_on_rule_file_and_evidence() -> None:
    base = fingerprint(finding(), "x.gguf")
    assert base != fingerprint(finding(rule="HU202"), "x.gguf")
    assert base != fingerprint(finding(), "y.gguf")
    assert base != fingerprint(finding(location="general.url"), "x.gguf")
    no_loc = finding(location=None, message="a")
    assert fingerprint(no_loc, "x") != fingerprint(finding(location=None, message="b"), "x")


def test_same_file_scanned_twice_gives_the_same_baseline(work, capsys) -> None:
    make_repo(work)
    for name in ("a.json", "b.json"):
        assert run(capsys, "baseline", "create", "models", "--output", name)[0] == EXIT_OK
    assert (work / "a.json").read_text() == (work / "b.json").read_text()


def test_unrelated_changes_do_not_make_findings_new(work, capsys) -> None:
    make_repo(work)
    run(capsys, "baseline", "create", "models")
    longer = with_url(name="a much longer model name that moves every later offset")
    (work / "models" / "old.gguf").write_bytes(longer)
    code, out, _ = run(capsys, "scan", "models", "--baseline", "holup-baseline.json")
    assert code == EXIT_OK and "1 baselined" in out and "0 new findings" in out


def test_reordered_baseline_entries_still_match(work, capsys) -> None:
    make_repo(work)
    (work / "models" / "second.gguf").write_bytes(with_url("https://example.invalid/y"))
    run(capsys, "baseline", "create", "models")
    path = work / "holup-baseline.json"
    document = json.loads(path.read_text())
    document["findings"].reverse()
    path.write_text(json.dumps(document))
    code, out, _ = run(capsys, "scan", "models", "--baseline", str(path))
    assert code == EXIT_OK and "2 baselined" in out


def test_findings_in_a_different_scan_order_match(work, capsys) -> None:
    make_repo(work)
    run(capsys, "baseline", "create", "models/old.gguf", "models/clean.gguf")
    code, _, _ = run(
        capsys, "scan", "models/clean.gguf", "models/old.gguf", "--baseline", "holup-baseline.json"
    )
    assert code == EXIT_OK


def test_identity_is_relative_to_the_baseline_directory(work) -> None:
    (work / "sub").mkdir()
    assert identity("sub/m.gguf", work) == "sub/m.gguf"
    assert identity(str(work / "sub" / "m.gguf"), work) == "sub/m.gguf"
    assert identity("ollama://llama3.2:1b", work) == "ollama://llama3.2:1b"
    assert identity("hf://org/repo/m.gguf", work) == "hf://org/repo/m.gguf"


def test_baseline_works_from_another_working_directory(work, capsys, monkeypatch) -> None:
    make_repo(work)
    run(capsys, "baseline", "create", "models", "--output", "holup-baseline.json")
    (work / "elsewhere").mkdir()
    monkeypatch.chdir(work / "elsewhere")
    code, out, _ = run(
        capsys, "scan", "../models", "--baseline", "../holup-baseline.json", "--no-policy"
    )
    assert code == EXIT_OK and "1 baselined" in out


def test_renamed_blob_in_a_store_keeps_its_fingerprint(work, capsys) -> None:
    store = OllamaStore(work / "home" / ".ollama" / "models")
    store.add_model("tiny", "latest", [("model", with_url(name="one"))])
    assert run(capsys, "baseline", "create", "ollama://")[0] == EXIT_OK
    store.add_model("tiny", "latest", [("model", with_url(name="two"))])  # new blob, same name
    code, out, _ = run(capsys, "scan", "ollama://", "--baseline", "holup-baseline.json")
    assert code == EXIT_OK and "1 baselined" in out


def test_duplicate_findings_are_counted_once_each() -> None:
    from holup.baseline import Baseline, apply_baseline, entries_from

    def result(count: int):
        r = scan_bytes(valid_model(), "m.gguf")
        r.findings = [finding(location=None, message="same") for _ in range(count)]
        return r

    base = Baseline("b", Path.cwd(), entries_from([result(2)], Path.cwd()))
    again = result(3)
    apply_baseline(base, [again])
    assert len(again.baselined) == 2 and len(again.findings) == 1


# --- the file ---------------------------------------------------------------------------------


def test_file_is_sorted_one_finding_per_line_and_has_no_timestamp(work, capsys) -> None:
    make_repo(work)
    (work / "models" / "bad.gguf").write_bytes(build(magic=b"NOPE"))
    run(capsys, "baseline", "create", "models")
    text = (work / "holup-baseline.json").read_text()
    document = json.loads(text)
    assert document["format"] == "holup-baseline" and document["version"] == 1
    files = [e["file"] for e in document["findings"]]
    assert files == sorted(files) and len(files) >= 2
    assert sum(1 for line in text.splitlines() if '"fingerprint"' in line) == len(files)
    assert not any("time" in key or "date" in key for key in document)


def test_create_refuses_to_overwrite_without_force(work, capsys) -> None:
    make_repo(work)
    assert run(capsys, "baseline", "create", "models")[0] == EXIT_OK
    code, _, err = run(capsys, "baseline", "create", "models")
    assert code == EXIT_USAGE and "--force" in err
    assert run(capsys, "baseline", "create", "models", "--force")[0] == EXIT_OK


@pytest.mark.parametrize(
    "text",
    ["{", "[]", '{"format": "other"}', '{"format": "holup-baseline", "version": 9}',
     '{"format": "holup-baseline", "version": 1, "findings": [{"file": 1}]}'],
)  # fmt: skip
def test_bad_baseline_files_are_usage_errors(work, capsys, text) -> None:
    make_repo(work)
    (work / "b.json").write_text(text)
    code, _, err = run(capsys, "scan", "models", "--baseline", "b.json")
    assert code == EXIT_USAGE and "b.json" in err
    with pytest.raises(BaselineError):
        load_baseline(work / "b.json")


def test_missing_baseline_file_is_a_usage_error(work, capsys) -> None:
    make_repo(work)
    code, _, err = run(capsys, "scan", "models", "--baseline", "nope.json")
    assert code == EXIT_USAGE and "cannot read baseline" in err


def test_no_baseline_is_written_when_a_target_fails(work, capsys) -> None:
    code, _, err = run(capsys, "baseline", "create", "missing.gguf")
    assert code == EXIT_USAGE and not (work / "holup-baseline.json").exists()


# --- scanning with a baseline -----------------------------------------------------------------


def test_only_new_findings_fail_the_scan(work, capsys) -> None:
    make_repo(work)
    assert run(capsys, "scan", "models")[0] == EXIT_FINDINGS
    run(capsys, "baseline", "create", "models")
    code, out, _ = run(capsys, "scan", "models", "--baseline", "holup-baseline.json")
    assert code == EXIT_OK
    assert "0 new findings" in out and "1 baselined, 0 fixed" in out
    (work / "models" / "new.gguf").write_bytes(with_url("https://evil.invalid/z"))
    code, out, _ = run(capsys, "scan", "models", "--baseline", "holup-baseline.json")
    assert code == EXIT_FINDINGS
    assert "models/new.gguf" in out and "1 new findings (1 medium), 1 baselined" in out


def test_fail_on_applies_to_new_findings_only(work, capsys) -> None:
    make_repo(work)
    run(capsys, "baseline", "create", "models")
    (work / "models" / "new.gguf").write_bytes(with_url("https://evil.invalid/z"))
    args = ("scan", "models", "--baseline", "holup-baseline.json")
    assert run(capsys, *args, "--fail-on", "high")[0] == EXIT_OK  # new one is only medium
    assert run(capsys, *args, "--fail-on", "low")[0] == EXIT_FINDINGS
    assert run(capsys, *args, "--fail-on", "none")[0] == EXIT_OK


def test_a_changed_finding_in_a_baselined_file_is_new(work, capsys) -> None:
    make_repo(work)
    run(capsys, "baseline", "create", "models")
    extra = build(
        [
            ("general.architecture", s("llama")),
            ("general.description", s("https://example.invalid/x")),
            ("general.author", s("https://other.invalid")),
        ]
    )
    (work / "models" / "old.gguf").write_bytes(extra)
    code, out, _ = run(capsys, "scan", "models", "--baseline", "holup-baseline.json")
    assert code == EXIT_FINDINGS and "general.author" in out and "1 baselined" in out


def test_fixed_findings_are_reported(work, capsys) -> None:
    make_repo(work)
    run(capsys, "baseline", "create", "models")
    (work / "models" / "old.gguf").write_bytes(valid_model())
    code, out, _ = run(capsys, "scan", "models", "--baseline", "holup-baseline.json")
    assert code == EXIT_OK
    assert "fixed since the baseline: HU201 [metadata 'general.description']" in out
    assert "0 baselined, 1 fixed" in out


def test_files_that_were_not_scanned_are_not_called_fixed(work, capsys) -> None:
    make_repo(work)
    run(capsys, "baseline", "create", "models")
    code, out, _ = run(capsys, "scan", "models/clean.gguf", "--baseline", "holup-baseline.json")
    assert code == EXIT_OK and "0 fixed" in out


def test_json_output_counts_baselined_and_fixed(work, capsys) -> None:
    make_repo(work)
    run(capsys, "baseline", "create", "models")
    (work / "models" / "new.gguf").write_bytes(with_url("https://evil.invalid/z"))
    (work / "models" / "clean.gguf").write_bytes(with_url("https://x.invalid"))
    _, out, _ = run(
        capsys, "scan", "models", "--baseline", "holup-baseline.json", "--format", "json"
    )
    document = json.loads(out)
    assert document["summary"]["baseline"] == {"new": 2, "baselined": 1, "fixed": 0}
    by_path = {f["path"]: f for f in document["files"]}
    assert by_path["models/old.gguf"]["baselined"] == 1
    assert by_path["models/old.gguf"]["findings"] == []


def test_sarif_sets_baseline_state(work, capsys) -> None:
    make_repo(work)
    (work / "models" / "known.gguf").write_bytes(with_url())
    run(capsys, "baseline", "create", "models")
    (work / "models" / "new.gguf").write_bytes(with_url("https://evil.invalid/z"))
    (work / "models" / "known.gguf").write_bytes(valid_model())
    _, out, _ = run(
        capsys, "scan", "models", "--baseline", "holup-baseline.json", "--format", "sarif"
    )
    results = json.loads(out)["runs"][0]["results"]
    states = {
        r["locations"][0]["physicalLocation"]["artifactLocation"]["uri"]: r["baselineState"]
        for r in results
    }
    assert states == {
        "models/new.gguf": "new",
        "models/old.gguf": "unchanged",
        "models/known.gguf": "absent",
    }


def test_sarif_marks_new_findings_new_and_has_no_state_without_a_baseline(work, capsys) -> None:
    make_repo(work)
    _, plain, _ = run(capsys, "scan", "models", "--format", "sarif")
    assert all("baselineState" not in r for r in json.loads(plain)["runs"][0]["results"])
    (work / "empty.json").write_text(
        '{"tool": "holup", "format": "holup-baseline", "version": 1, "findings": []}'
    )
    _, out, _ = run(capsys, "scan", "models", "--baseline", "empty.json", "--format", "sarif")
    results = json.loads(out)["runs"][0]["results"]
    assert [r["baselineState"] for r in results] == ["new"]


def test_baseline_covers_policy_findings(work, capsys) -> None:
    (work / "holup.toml").write_text('[policy.allow]\narchitectures = ["qwen3"]\n')
    (work / "m.gguf").write_bytes(valid_model())
    assert run(capsys, "scan", "m.gguf")[0] == EXIT_FINDINGS
    run(capsys, "baseline", "create", "m.gguf")
    assert run(capsys, "scan", "m.gguf", "--baseline", "holup-baseline.json")[0] == EXIT_OK


# --- updating -----------------------------------------------------------------------------------


def test_baseline_update_accepts_new_findings_and_drops_fixed(work, capsys) -> None:
    make_repo(work)
    run(capsys, "baseline", "create", "models")
    (work / "models" / "old.gguf").write_bytes(valid_model())
    (work / "models" / "new.gguf").write_bytes(with_url("https://evil.invalid/z"))
    assert run(capsys, "baseline", "update", "models")[0] == EXIT_OK
    files = [e["file"] for e in json.loads((work / "holup-baseline.json").read_text())["findings"]]
    assert files == ["models/new.gguf"]


def test_baseline_update_prune_only_drops_fixed(work, capsys) -> None:
    make_repo(work)
    run(capsys, "baseline", "create", "models")
    (work / "models" / "old.gguf").write_bytes(valid_model())
    (work / "models" / "new.gguf").write_bytes(with_url("https://evil.invalid/z"))
    assert run(capsys, "baseline", "update", "models", "--prune")[0] == EXIT_OK
    assert json.loads((work / "holup-baseline.json").read_text())["findings"] == []
    code, _, _ = run(capsys, "scan", "models", "--baseline", "holup-baseline.json")
    assert code == EXIT_FINDINGS  # the new finding was not accepted


def test_update_keeps_entries_of_files_it_did_not_scan(work, capsys) -> None:
    make_repo(work)
    run(capsys, "baseline", "create", "models")
    (work / "models" / "new.gguf").write_bytes(with_url("https://evil.invalid/z"))
    run(capsys, "baseline", "update", "models/new.gguf")
    files = [e["file"] for e in json.loads((work / "holup-baseline.json").read_text())["findings"]]
    assert files == ["models/new.gguf", "models/old.gguf"]


def test_scan_update_baseline_flag(work, capsys) -> None:
    make_repo(work)
    run(capsys, "baseline", "create", "models")
    (work / "models" / "new.gguf").write_bytes(with_url("https://evil.invalid/z"))
    code, _, err = run(
        capsys, "scan", "models", "--baseline", "holup-baseline.json", "--update-baseline"
    )
    assert code == EXIT_OK and "wrote holup-baseline.json: 2 findings" in err
    assert run(capsys, "scan", "models", "--baseline", "holup-baseline.json")[0] == EXIT_OK
    assert run(capsys, "scan", "models", "--update-baseline")[0] == EXIT_USAGE


# --- python API, guard, action ------------------------------------------------------------------


def test_api_check_with_a_baseline(work, capsys) -> None:
    make_repo(work)
    run(capsys, "baseline", "create", "models")
    assert not holup.check("models", policy=False).ok
    report = holup.check("models", policy=False, baseline="holup-baseline.json")
    assert report.ok and report.findings == [] and report.baselined == 1
    (work / "models" / "old.gguf").write_bytes(valid_model())
    fixed = holup.check("models", policy=False, baseline=load_baseline("holup-baseline.json"))
    assert fixed.ok and [e.rule_id for e in fixed.fixed] == ["HU201"]
    (work / "models" / "new.gguf").write_bytes(with_url("https://evil.invalid/z"))
    assert not holup.check("models", policy=False, baseline="holup-baseline.json").ok
    with pytest.raises(holup.BaselineError):
        holup.check("models", baseline="nope.json")


def test_guard_blocks_only_on_new_findings(work, capsys) -> None:
    make_repo(work)
    run(capsys, "baseline", "create", "models")
    ran = []

    def execute(argv):
        ran.append(argv)
        return 0

    base = ["guard", "--baseline", "holup-baseline.json", "--no-discover", "--no-policy"]
    target = ["--target", "models/old.gguf", "--", "tool"]
    assert main([*base, *target], execute=execute) == 0 and ran
    (work / "models" / "new.gguf").write_bytes(with_url("https://evil.invalid/z"))
    ran.clear()
    code = main([*base, "--target", "models/new.gguf", "--", "tool"], execute=execute)
    assert code == 3 and not ran


def test_action_has_a_baseline_input_that_reaches_both_scans() -> None:
    action = yaml.safe_load((ROOT / "action.yml").read_text())
    assert "baseline" in action["inputs"]
    (scan,) = [s for s in action["runs"]["steps"] if s.get("name") == "Scan"]
    assert scan["env"]["INPUT_BASELINE"] == "${{ inputs.baseline }}"
    assert '--baseline "$INPUT_BASELINE"' in scan["run"]
    # the shared `extra` array is built before the SARIF run, so both scans see it
    assert scan["run"].index("INPUT_BASELINE") < scan["run"].index("--format sarif")


# --- suppressions -------------------------------------------------------------------------------


def suppress_file(work: Path, body: str) -> None:
    (work / "holup.toml").write_text(body)


def scan_json(work, capsys, *argv: str):
    code, out, err = run(capsys, "scan", "m.gguf", "--format", "json", *argv)
    return code, (json.loads(out) if out else None), err


def test_suppression_hides_a_finding_and_lists_the_reason(work, capsys) -> None:
    (work / "m.gguf").write_bytes(with_url())
    suppress_file(
        work,
        '[[suppress]]\nrule = "HU201"\npath = "m.gguf"\nreason = "vendor URL, SEC-1"\n'
        'owner = "ml"\nexpires = 2999-01-01\n',
    )
    code, document, _ = scan_json(work, capsys)
    assert code == EXIT_OK
    (entry,) = document["files"][0]["suppressions"]
    assert entry["rule_id"] == "HU201" and entry["reason"] == "vendor URL, SEC-1"
    assert entry["owner"] == "ml" and entry["expires"] == "2999-01-01"
    assert document["files"][0]["findings"] == [] and document["summary"]["suppressions"] == 1
    _, out, _ = run(capsys, "scan", "m.gguf")
    assert "suppressed HU201: vendor URL, SEC-1 (owner ml, expires 2999-01-01)" in out
    assert "1 suppressed" in out


def test_suppression_rule_can_be_a_glob_and_path_must_match(work, capsys) -> None:
    (work / "m.gguf").write_bytes(with_url())
    suppress_file(work, '[[suppress]]\nrule = "HU2*"\nreason = "all structure noise"\n')
    assert scan_json(work, capsys)[0] == EXIT_OK
    suppress_file(
        work, '[[suppress]]\nrule = "HU2*"\npath = "other/*.gguf"\nreason = "elsewhere"\n'
    )
    assert scan_json(work, capsys)[0] == EXIT_FINDINGS
    suppress_file(work, '[[suppress]]\nrule = "HU202"\nreason = "different rule"\n')
    assert scan_json(work, capsys)[0] == EXIT_FINDINGS


def test_a_suppression_works_in_pyproject(work, capsys) -> None:
    (work / "m.gguf").write_bytes(with_url())
    (work / "pyproject.toml").write_text(
        '[[tool.holup.suppress]]\nrule = "HU201"\nreason = "known"\n'
    )
    assert scan_json(work, capsys)[0] == EXIT_OK


@pytest.mark.parametrize(
    ("body", "needle"),
    [
        ('[[suppress]]\nrule = "HU201"\n', "reason"),
        ('[[suppress]]\nrule = "HU201"\nreason = "  "\n', "suppress[1].reason"),
        ('[[suppress]]\nreason = "x"\n', "'rule'"),
        ('[[suppress]]\nrule = "HU999"\nreason = "x"\n', "matches no rule"),
        ('[[suppress]]\nrule = "HU201"\nreason = "x"\nexpires = "soon"\n', "ISO date"),
        ('[[suppress]]\nrule = "HU201"\nreason = "x"\nexpires = 12\n', "expected a date"),
        ('[[suppress]]\nrule = "HU201"\nreason = "x"\nwhy = "x"\n', "unknown key"),
        ('[[suppress]]\nrule = "HU201"\nreason = "x"\npath = "["\n', "bad pattern"),
        ('suppress = "HU201"\n', "array of tables"),
    ],
)
def test_bad_suppressions_are_configuration_errors(work, capsys, body, needle) -> None:
    (work / "m.gguf").write_bytes(with_url())
    suppress_file(work, body)
    code, _, err = run(capsys, "scan", "m.gguf")
    assert code == EXIT_USAGE and needle in err and "holup.toml" in err


def test_a_suppression_without_a_reason_names_the_entry(work) -> None:
    suppress_file(
        work, '[[suppress]]\nrule = "HU201"\nreason = "a"\n[[suppress]]\nrule = "HU201"\n'
    )
    with pytest.raises(PolicyError, match=r"holup.toml: suppress\[2\]: missing key 'reason'"):
        load_policy(work / "holup.toml")


def test_an_expired_suppression_stops_suppressing_and_says_so(work, capsys) -> None:
    (work / "m.gguf").write_bytes(with_url())
    suppress_file(
        work,
        '[[suppress]]\nrule = "HU201"\nreason = "temporary"\nowner = "ml"\nexpires = 2020-01-31\n',
    )
    code, document, err = scan_json(work, capsys)
    assert code == EXIT_FINDINGS
    ids = {f["rule_id"]: f for f in document["files"][0]["findings"]}
    assert set(ids) == {"HU201", "HU609"}
    assert "expired on 2020-01-31" in ids["HU609"]["message"] and "ml" in ids["HU609"]["message"]
    assert document["files"][0]["suppressions"] == []
    assert "expired on 2020-01-31" in err


def test_a_suppression_is_valid_through_its_expiry_day(work) -> None:
    from holup.policy import apply_suppressions

    suppress_file(work, '[[suppress]]\nrule = "HU201"\nreason = "r"\nexpires = 2026-06-30\n')
    policy = load_policy(work / "holup.toml")
    for today, hidden in ((date(2026, 6, 30), True), (date(2026, 7, 1), False)):
        result = scan_bytes(with_url(), "m.gguf")
        apply_suppressions(policy, result, today)
        assert [f.rule_id for f in result.findings] == ([] if hidden else ["HU201", "HU609"])


def test_expiry_through_the_pipeline_with_a_fixed_day(work) -> None:
    (work / "m.gguf").write_bytes(with_url())
    suppress_file(work, '[[suppress]]\nrule = "HU201"\nreason = "r"\nexpires = 2026-06-30\n')
    policy = load_policy(work / "holup.toml")
    opts = RemoteOptions.from_env(None, None)

    def ids(today: date) -> list[str]:
        out = run_scan(["m.gguf"], ScanSettings(opts, policy=policy, today=today))
        return [f.rule_id for f in out.results[0].findings]

    assert ids(date(2026, 6, 1)) == [] and ids(date(2026, 7, 1)) == ["HU201", "HU609"]


def test_hu609_can_be_turned_off_in_the_severity_table(work, capsys) -> None:
    (work / "m.gguf").write_bytes(with_url())
    suppress_file(
        work,
        '[policy.severity]\nHU609 = "off"\n[[suppress]]\nrule = "HU201"\nreason = "r"\n'
        "expires = 2020-01-01\n",
    )
    _, document, _ = scan_json(work, capsys)
    assert [f["rule_id"] for f in document["files"][0]["findings"]] == ["HU201"]


def test_sarif_marks_suppressed_results_with_the_justification(work, capsys) -> None:
    (work / "m.gguf").write_bytes(with_url())
    suppress_file(work, '[[suppress]]\nrule = "HU201"\nreason = "vendor URL"\n')
    _, out, _ = run(capsys, "scan", "m.gguf", "--format", "sarif")
    (result,) = json.loads(out)["runs"][0]["results"]
    assert result["ruleId"] == "HU201"
    assert result["suppressions"] == [
        {"kind": "external", "status": "accepted", "justification": "vendor URL"}
    ]


def test_holupignore_still_works_as_before(work, capsys) -> None:
    (work / "m.gguf").write_bytes(with_url())
    (work / ".holupignore").write_text("HU201\n")
    _, document, _ = scan_json(work, capsys)
    assert document["files"][0]["suppressed"] == 1 and document["files"][0]["suppressions"] == []


def test_suppression_and_baseline_compose(work, capsys) -> None:
    (work / "m.gguf").write_bytes(with_url())
    run(capsys, "baseline", "create", "m.gguf")
    suppress_file(work, '[[suppress]]\nrule = "HU201"\nreason = "now justified"\n')
    code, document, _ = scan_json(work, capsys, "--baseline", "holup-baseline.json")
    assert code == EXIT_OK
    assert document["files"][0]["suppressions"][0]["reason"] == "now justified"
    assert document["summary"]["baseline"]["fixed"] == 1  # suppressed, so gone from the report


def test_policy_check_shows_suppressions(work, capsys) -> None:
    suppress_file(work, '[[suppress]]\nrule = "HU201"\nreason = "r"\nexpires = 2999-01-01\n')
    _, out, _ = run(capsys, "policy", "check")
    assert "[[suppress]]" in out and "expires = 2999-01-01" in out
    _, out, _ = run(capsys, "policy", "check", "--format", "json")
    assert json.loads(out)["suppress"][0]["expires"] == "2999-01-01"

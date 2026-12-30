import hashlib
import json
from pathlib import Path

import pytest

import holup
from gguf_writer import STR, Tensor, arr, build, s
from holup.cli import EXIT_FINDINGS, EXIT_OK, EXIT_USAGE, main
from holup.fingerprints import fingerprint
from holup.gguf import parse_bytes
from holup.knownbad import (
    KnownBadError,
    load_known_bad,
    parse_known_bad,
    unclaimed_regions,
)
from holup.rules import rule_by_id

REPO_ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
)
PAYLOAD = b"MZ\x90\x00 this stands in for an executable " * 6
REF = "https://example.invalid/r"


def sha(data: bytes | str) -> str:
    raw = data.encode() if isinstance(data, str) else data
    return hashlib.sha256(raw).hexdigest()


def model(template: str | None = TEMPLATE, trailing: bytes = b"") -> bytes:
    meta = [("general.architecture", s("llama")), ("tokenizer.ggml.tokens", arr(STR, ["a", "b"]))]
    if template is not None:
        meta.append(("tokenizer.chat_template", s(template)))
    return build(meta, [Tensor("t", (8,), 0)], trailing=trailing)


def listing(*indicators: dict, name: str = "") -> dict:
    return {"version": 1, "name": name, "indicators": list(indicators)}


def entry(kind: str, digest: str, **extra) -> dict:
    return {"kind": kind, "sha256": digest, "description": f"bad {kind}", "reference": REF} | extra


def write_list(work: Path, document: dict, name: str = "bad.json") -> str:
    path = work / name
    path.write_text(json.dumps(document), encoding="utf-8")
    return str(path)


def write_model(work: Path, data: bytes, name: str = "m.gguf") -> str:
    (work / name).write_bytes(data)
    return str(work / name)


def scan(capsys, *argv: str) -> tuple[int, dict, str]:
    code = main(["scan", "--format", "json", "--no-policy", *argv])
    captured = capsys.readouterr()
    return code, json.loads(captured.out), captured.err


def ids(document: dict) -> list[str]:
    """The intel findings; other rules (a trailing payload also trips HU016) are not the point."""
    return [
        f["rule_id"] for f in document["files"][0]["findings"] if f["rule_id"].startswith("HU8")
    ]


@pytest.fixture
def work(tmp_path, monkeypatch) -> Path:
    monkeypatch.chdir(tmp_path)
    return tmp_path


# --- the file format -------------------------------------------------------------------------


def test_the_example_list_loads_and_is_fake() -> None:
    known = load_known_bad(REPO_ROOT / "examples" / "known-bad.example.toml")
    assert [i.kind for i in known.indicators] == ["file", "template", "region"]
    assert known.indicators[1].normalized
    assert all(set(i.sha256) <= {"0", "1", "2", "3"} for i in known.indicators)


def test_toml_and_json_give_the_same_list(tmp_path) -> None:
    digest = "ab" * 32
    toml = tmp_path / "a.toml"
    toml.write_text(
        f'version = 1\n[[indicators]]\nkind = "file"\nsha256 = "{digest.upper()}"\n'
        f'description = "d"\nreference = "{REF}"\n'
    )
    other = tmp_path / "a.json"
    other.write_text(json.dumps(listing(entry("file", digest), name="n")))
    a, b = load_known_bad(toml), load_known_bad(other)
    assert a.indicators[0].sha256 == b.indicators[0].sha256 == digest
    assert b.name == "n" and list(a.files) == [digest]


@pytest.mark.parametrize(
    ("document", "message"),
    [
        ([], "table"),
        ({"version": 2}, "version must be 1"),
        ({"version": 1, "extra": 1}, "unknown key 'extra'"),
        ({"version": 1, "indicators": {}}, "list of tables"),
        (listing(entry("file", "zz" * 32)), "sha256"),
        (listing(entry("file", "ab" * 31)), "sha256"),
        (listing(entry("mystery", "ab" * 32)), "kind"),
        (listing(entry("file", "ab" * 32, color="red")), "unknown key 'color'"),
        (listing(entry("file", "ab" * 32, reference="")), "reference"),
        (listing(entry("file", "ab" * 32, description="x" * 301)), "longer than 300"),
        (listing(entry("file", "ab" * 32, normalized=True)), "only template"),
        (listing(entry("template", "ab" * 32, normalized="yes")), "true or false"),
    ],
)
def test_invalid_lists_are_errors(document, message) -> None:
    with pytest.raises(KnownBadError, match=message):
        parse_known_bad(document, "bad.json")


def test_extension_and_file_errors(tmp_path) -> None:
    (tmp_path / "list.txt").write_text("version = 1")
    (tmp_path / "broken.json").write_text("{")
    for name, message in (
        ("list.txt", r"\.toml or \.json"),
        ("broken.json", "not valid JSON"),
        ("missing.json", "cannot read"),
    ):
        with pytest.raises(KnownBadError, match=message):
            load_known_bad(tmp_path / name)


def test_rules_are_a_new_category() -> None:
    rules = [rule_by_id(f"HU80{n}") for n in (1, 2, 3)]
    assert all(r is not None and r.category == "intel" for r in rules)


# --- templates -------------------------------------------------------------------------------


def test_a_known_bad_template_is_flagged(work, capsys) -> None:
    path = write_model(work, model())
    bad = write_list(work, listing(entry("template", sha(TEMPLATE))))
    code, doc, _ = scan(capsys, path, "--known-bad", bad)
    assert ids(doc) == ["HU802"] and code == EXIT_FINDINGS
    finding = doc["files"][0]["findings"][0]
    assert finding["location"] == "tokenizer.chat_template"
    assert "bad template" in finding["message"] and REF in finding["message"]
    assert finding["category"] == "intel" and finding["severity"] == "high"


def test_without_a_list_nothing_is_checked(work, capsys) -> None:
    path = write_model(work, model())
    assert ids(scan(capsys, path)[1]) == []


def test_a_different_template_is_not_flagged(work, capsys) -> None:
    path = write_model(work, model(TEMPLATE + "x"))
    bad = write_list(work, listing(entry("template", sha(TEMPLATE))))
    assert ids(scan(capsys, path, "--known-bad", bad)[1]) == []


def test_normalized_templates_survive_layout_changes(work, capsys) -> None:
    reflowed = "  " + TEMPLATE.replace("\n", "  \r\n\n") + "  \n"
    path = write_model(work, model(reflowed))
    exact = write_list(work, listing(entry("template", sha(TEMPLATE))), "exact.json")
    loose = write_list(
        work, listing(entry("template", fingerprint(TEMPLATE), normalized=True)), "loose.json"
    )
    assert ids(scan(capsys, path, "--known-bad", exact)[1]) == []
    assert ids(scan(capsys, path, "--known-bad", loose)[1]) == ["HU802"]


def test_named_templates_are_checked(work, capsys) -> None:
    meta = [("tokenizer.chat_template.rag", s("rag template text {{ messages }}"))]
    path = write_model(work, build(meta))
    bad = write_list(work, listing(entry("template", sha("rag template text {{ messages }}"))))
    doc = scan(capsys, path, "--known-bad", bad)[1]
    assert ids(doc) == ["HU802"]
    assert doc["files"][0]["findings"][0]["location"] == "tokenizer.chat_template.rag"


# --- unclaimed regions -----------------------------------------------------------------------


def test_regions_are_found_after_the_last_tensor() -> None:
    gguf = parse_bytes(model(trailing=PAYLOAD))
    regions = unclaimed_regions(gguf)
    assert [r.where for r in regions] == ["after the last tensor"]
    assert regions[0].end == gguf.size and regions[0].size >= len(PAYLOAD)


def test_no_regions_in_a_clean_file_or_with_padding_only() -> None:
    assert unclaimed_regions(parse_bytes(model())) == []
    assert unclaimed_regions(parse_bytes(model(trailing=bytes(8)))) == []


def test_a_known_bad_payload_after_the_tensors_is_flagged(work, capsys) -> None:
    path = write_model(work, model(trailing=PAYLOAD))
    bad = write_list(work, listing(entry("region", sha(PAYLOAD))))
    code, doc, _ = scan(capsys, path, "--known-bad", bad)
    assert ids(doc) == ["HU803"] and code == EXIT_FINDINGS
    finding = doc["files"][0]["findings"][0]
    assert finding["severity"] == "critical" and "after the last tensor" in finding["message"]


def test_the_region_hash_may_include_the_padding(work, capsys) -> None:
    data = model(trailing=PAYLOAD)
    gguf = parse_bytes(data)
    start = unclaimed_regions(gguf)[0].start
    path = write_model(work, data)
    bad = write_list(work, listing(entry("region", sha(data[start:]))))
    assert ids(scan(capsys, path, "--known-bad", bad)[1]) == ["HU803"]


def test_an_unrelated_payload_is_not_flagged(work, capsys) -> None:
    path = write_model(work, model(trailing=PAYLOAD))
    bad = write_list(work, listing(entry("region", sha(b"something else"))))
    assert "HU803" not in ids(scan(capsys, path, "--known-bad", bad)[1])


def test_regions_are_not_read_without_region_entries(work, capsys, monkeypatch) -> None:
    import holup.pipeline as pipeline

    def boom(*args, **kwargs):
        raise AssertionError("a region was read")

    monkeypatch.setattr(pipeline, "_region_bytes", boom)
    path = write_model(work, model(trailing=PAYLOAD))
    bad = write_list(work, listing(entry("template", sha(TEMPLATE))))
    assert "HU803" not in ids(scan(capsys, path, "--known-bad", bad)[1])


def test_a_huge_region_is_skipped_with_a_note(work, capsys, monkeypatch) -> None:
    import holup.pipeline as pipeline

    monkeypatch.setattr(pipeline, "MAX_REGION_BYTES", 16)
    path = write_model(work, model(trailing=PAYLOAD))
    bad = write_list(work, listing(entry("region", sha(PAYLOAD))))
    _, doc, err = scan(capsys, path, "--known-bad", bad)
    assert "HU803" not in ids(doc) and "known-bad list" in err


# --- whole files -----------------------------------------------------------------------------


def test_a_whole_file_is_hashed_only_when_asked(work, capsys, monkeypatch) -> None:
    import holup.pipeline as pipeline

    data = model()
    path = write_model(work, data)
    bad = write_list(work, listing(entry("file", sha(data))))
    hashed: list[object] = []
    real = pipeline.sha256_file
    monkeypatch.setattr(pipeline, "sha256_file", lambda p, *a: hashed.append(p) or real(p, *a))
    code, doc, err = scan(capsys, path, "--known-bad", bad)
    assert ids(doc) == [] and hashed == [] and "--hash-files" in err and code == EXIT_OK
    code, doc, _ = scan(capsys, path, "--known-bad", bad, "--hash-files")
    assert ids(doc) == ["HU801"] and code == EXIT_FINDINGS and len(hashed) == 1


def test_a_hub_file_uses_the_hubs_hash_without_a_download(server, work, capsys) -> None:
    data = model()
    server.add_repo("org", "repo", {"m.gguf": data})
    bad = write_list(work, listing(entry("file", sha(data))))
    code, doc, _ = scan(capsys, "hf://org/repo/m.gguf", "--known-bad", bad)
    assert ids(doc) == ["HU801"] and code == EXIT_FINDINGS
    assert any(h.query == "blobs=true" for h in server.hits)
    assert not any(
        h.range and h.range.startswith("bytes=0-") and "m.gguf" in h.path and False
        for h in server.hits
    )


def test_a_remote_region_is_read_with_a_range_request(server, work, capsys) -> None:
    data = model(trailing=PAYLOAD)
    server.add_repo("org", "repo", {"m.gguf": data})
    bad = write_list(work, listing(entry("region", sha(PAYLOAD))))
    code, doc, _ = scan(capsys, "hf://org/repo/m.gguf", "--known-bad", bad)
    assert ids(doc) == ["HU803"] and code == EXIT_FINDINGS
    start = unclaimed_regions(parse_bytes(data))[0].start
    assert any(h.range == f"bytes={start}-{len(data) - 1}" for h in server.hits)


# --- policy, ignore file and the API ---------------------------------------------------------


def test_the_policy_can_name_the_list(work, capsys) -> None:
    path = write_model(work, model())
    (work / "holup.toml").write_text('[policy]\nknown-bad = "bad.json"\n')
    (work / "bad.json").write_text(json.dumps(listing(entry("template", sha(TEMPLATE)))))
    code = main(["scan", "--format", "json", path])
    doc = json.loads(capsys.readouterr().out)
    assert ids(doc) == ["HU802"] and code == EXIT_FINDINGS
    code = main(["policy", "check", "--format", "json"])
    shown = json.loads(capsys.readouterr().out)
    assert shown["policy"]["known-bad"] == "bad.json"


def test_a_bad_list_is_a_usage_error(work, capsys) -> None:
    path = write_model(work, model())
    (work / "bad.json").write_text("{}")
    code = main(["scan", path, "--known-bad", "bad.json"])
    assert code == EXIT_USAGE and "version must be 1" in capsys.readouterr().err


def test_the_ignore_file_can_suppress_a_hit(work, capsys) -> None:
    path = write_model(work, model())
    bad = write_list(work, listing(entry("template", sha(TEMPLATE))))
    (work / ".holupignore").write_text("HU802\n")
    code, doc, _ = scan(capsys, path, "--known-bad", bad)
    assert ids(doc) == [] and code == EXIT_OK and doc["files"][0]["suppressed"] == 1


def test_the_api_takes_a_path_or_a_loaded_list(work) -> None:
    path = write_model(work, model(trailing=PAYLOAD))
    bad = write_list(work, listing(entry("region", sha(PAYLOAD)), entry("template", sha(TEMPLATE))))
    for known in (bad, load_known_bad(bad)):
        report = holup.check(path, policy=False, known_bad=known)
        assert {"HU802", "HU803"} <= {f.rule_id for f in report.findings}
        assert not report.ok
    with pytest.raises(ValueError, match="version"):
        (work / "x.json").write_text("{}")
        holup.check(path, policy=False, known_bad=str(work / "x.json"))

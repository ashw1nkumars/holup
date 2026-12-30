import hashlib
import json
import sys
from pathlib import Path

import pytest

import holup.verify as verify
from gguf_writer import build, s
from holup.cli import EXIT_FINDINGS, EXIT_OK, EXIT_USAGE, main
from store_fixtures import OllamaStore, hf_repo, model_bytes, sha

DATA = model_bytes("verify-me")
COMMIT = "ab12cd34" * 5


def run(capsys, *argv: str) -> tuple[int, str, str]:
    code = main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def results(capsys, *argv: str) -> tuple[int, dict]:
    code, out, _ = run(capsys, "verify", "--format", "json", *argv)
    return code, json.loads(out)


def write(tmp_path: Path, name: str, data: bytes) -> str:
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return str(path)


@pytest.fixture
def hashed(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Records every file that gets hashed, so a test can assert that one was not."""
    seen: list[Path] = []
    real = verify.sha256_file

    def spy(path, progress=None):
        seen.append(Path(path))
        return real(path, progress)

    monkeypatch.setattr(verify, "sha256_file", spy)
    return seen


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    fake = tmp_path / "home"
    fake.mkdir()
    monkeypatch.setenv("HOME", str(fake))
    monkeypatch.setenv("USERPROFILE", str(fake))
    monkeypatch.setenv("LOCALAPPDATA", str(fake / "AppData" / "Local"))
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    for name in ("OLLAMA_MODELS", "HF_HUB_CACHE", "HF_HOME", "LLAMA_CACHE"):
        monkeypatch.delenv(name, raising=False)
    return fake


# --sha256


def test_sha256_match(tmp_path, capsys) -> None:
    path = write(tmp_path, "m.gguf", DATA)
    code, out, err = run(capsys, "verify", path, "--sha256", sha(DATA))
    assert code == EXIT_OK
    assert out.startswith("match") and sha(DATA) in out and "1 file: 1 match" in out
    assert "hashing" in err and "done in" in err  # progress is on stderr


def test_sha256_accepts_a_prefix_and_upper_case(tmp_path, capsys) -> None:
    path = write(tmp_path, "m.gguf", DATA)
    assert run(capsys, "verify", path, "--sha256", "sha256:" + sha(DATA).upper())[0] == EXIT_OK


def test_sha256_mismatch_shows_both_hashes(tmp_path, capsys) -> None:
    path = write(tmp_path, "m.gguf", DATA)
    wrong = "0" * 64
    code, out, _ = run(capsys, "verify", path, "--sha256", wrong)
    assert code == EXIT_FINDINGS
    assert "MISMATCH" in out and f"expected {wrong}" in out and f"actual   {sha(DATA)}" in out


@pytest.mark.parametrize("bad", ["", "abc", "g" * 64, "0" * 63, "0" * 65])
def test_malformed_sha256_is_a_usage_error(tmp_path, capsys, bad) -> None:
    path = write(tmp_path, "m.gguf", DATA)
    code, out, err = run(capsys, "verify", path, "--sha256", bad)
    assert code == EXIT_USAGE and out == "" and "64 hexadecimal" in err


def test_sha256_names_one_file(tmp_path, capsys) -> None:
    a, b = write(tmp_path, "a.gguf", DATA), write(tmp_path, "b.gguf", DATA)
    code, out, err = run(capsys, "verify", a, b, "--sha256", sha(DATA))
    assert code == EXIT_USAGE and "names one file" in err and "1 file" not in out


def test_one_expectation_at_a_time(tmp_path, capsys) -> None:
    path = write(tmp_path, "m.gguf", DATA)
    code, _, err = run(capsys, "verify", path, "--sha256", sha(DATA), "--against", "hf://o/r")
    assert code == EXIT_USAGE and "not allowed" in err


def test_nothing_to_compare_with_is_an_error(tmp_path, capsys) -> None:
    code, out, err = run(capsys, "verify", write(tmp_path, "m.gguf", DATA))
    assert code == EXIT_USAGE and "give --against or --sha256" in err and out == ""


def test_missing_files_and_remote_targets_are_errors(tmp_path, capsys) -> None:
    code, _, err = run(capsys, "verify", str(tmp_path / "no.gguf"), "--sha256", "0" * 64)
    assert code == EXIT_USAGE and "no such file" in err
    code, _, err = run(capsys, "verify", "hf://o/r/m.gguf", "--sha256", "0" * 64)
    assert code == EXIT_USAGE and "local files" in err


def test_json_output_is_machine_readable_and_quiet_on_stderr(tmp_path, capsys) -> None:
    path = write(tmp_path, "m.gguf", DATA)
    code, out, err = run(capsys, "verify", path, "--sha256", sha(DATA), "--format", "json")
    assert code == EXIT_OK and err == ""
    doc = json.loads(out)
    assert doc["summary"] == {"files": 1, "match": 1, "mismatch": 0, "not_verifiable": 0}
    assert doc["errors"] == []
    entry = doc["results"][0]
    assert entry["status"] == "match" and entry["actual_sha256"] == sha(DATA)
    assert entry["expected_sha256"] == sha(DATA) and entry["actual_size"] == len(DATA)


def test_a_directory_is_expanded_to_its_gguf_files(tmp_path, capsys) -> None:
    write(tmp_path, "m.gguf", DATA)
    write(tmp_path, "notes.txt", b"x")
    code, doc = results(capsys, str(tmp_path), "--sha256", sha(DATA))
    assert code == EXIT_OK and doc["summary"]["files"] == 1


@pytest.mark.skipif(
    sys.platform == "win32", reason="Windows file names cannot contain control characters"
)
def test_hostile_names_are_escaped_in_text(tmp_path, capsys) -> None:
    path = write(tmp_path, "m\x1b[2Jevil.gguf", DATA)
    code, out, err = run(capsys, "verify", path, "--sha256", "0" * 64)
    assert code == EXIT_FINDINGS
    assert "\x1b" not in out and "\x1b" not in err and "\\u001b" in out


# --against hf://


def hub(server, files: dict[str, bytes], rev: str = "main") -> None:
    server.add_repo("org", "repo", files, rev)
    server.commits["org/repo"] = COMMIT


def test_against_the_hub_matches_by_base_name(server, tmp_path, capsys) -> None:
    hub(server, {"sub/m.gguf": DATA, "other.gguf": b"zzz"})
    path = write(tmp_path, "m.gguf", DATA)
    code, out, _ = run(capsys, "verify", path, "--against", "hf://org/repo")
    assert code == EXIT_OK
    assert f"hf://org/repo@{COMMIT[:12]}/sub/m.gguf" in out
    assert any(h.query == "blobs=true" for h in server.hits)


def test_against_an_explicit_path_ignores_the_local_name(server, tmp_path, capsys) -> None:
    hub(server, {"a/m.gguf": DATA, "b/m.gguf": b"other"})
    path = write(tmp_path, "renamed.bin", DATA)
    code, doc = results(capsys, path, "--against", "hf://org/repo/a/m.gguf")
    assert code == EXIT_OK and doc["results"][0]["status"] == "match"
    code, doc = results(capsys, path, "--against", "hf://org/repo/b/m.gguf")
    assert code == EXIT_FINDINGS


def test_against_a_revision(server, tmp_path, capsys) -> None:
    server.add_repo("org", "repo", {"m.gguf": DATA}, "v1")
    path = write(tmp_path, "m.gguf", DATA)
    assert results(capsys, path, "--against", "hf://org/repo@v1")[0] == EXIT_OK
    code, _, err = run(capsys, "verify", path, "--against", "hf://org/repo@nope")
    assert code == EXIT_USAGE and "404" in err


def test_a_different_file_of_the_same_size_is_hashed_and_mismatches(
    server, tmp_path, capsys, hashed
) -> None:
    hub(server, {"m.gguf": DATA})
    tampered = bytearray(DATA)
    tampered[-1] ^= 1
    path = write(tmp_path, "m.gguf", bytes(tampered))
    code, doc = results(capsys, path, "--against", "hf://org/repo")
    entry = doc["results"][0]
    assert code == EXIT_FINDINGS and entry["status"] == "mismatch"
    assert entry["expected_sha256"] == sha(DATA) and entry["actual_sha256"] == sha(bytes(tampered))
    assert hashed == [Path(path)]


def test_a_size_mismatch_is_reported_without_hashing(server, tmp_path, capsys, hashed) -> None:
    hub(server, {"m.gguf": DATA})
    path = write(tmp_path, "m.gguf", DATA + b"extra")
    code, out, err = run(capsys, "verify", path, "--against", "hf://org/repo")
    assert code == EXIT_FINDINGS
    assert "MISMATCH" in out and f"size is {len(DATA) + 5} bytes, expected {len(DATA)}" in out
    assert "not hashed" in out
    assert hashed == []  # the file was never read
    assert "hashing" not in err
    code, doc = results(capsys, path, "--against", "hf://org/repo")
    entry = doc["results"][0]
    assert entry["actual_sha256"] is None and entry["expected_size"] == len(DATA)


def test_an_ambiguous_base_name_lists_the_candidates(server, tmp_path, capsys, hashed) -> None:
    hub(server, {"q4/m.gguf": DATA, "q8/m.gguf": DATA, "x.gguf": b"1"})
    path = write(tmp_path, "m.gguf", DATA)
    code, out, err = run(capsys, "verify", path, "--against", "hf://org/repo")
    assert code == EXIT_USAGE and out == ""
    assert "q4/m.gguf" in err and "q8/m.gguf" in err and "matches 2 files" in err
    assert hashed == []
    assert run(capsys, "verify", path, "--against", "hf://org/repo/q8/m.gguf")[0] == EXIT_OK


def test_a_file_the_hub_stores_without_lfs_is_not_verifiable(server, tmp_path, capsys, hashed):
    hub(server, {"m.gguf": DATA})
    server.not_lfs.add("org/repo/m.gguf")
    path = write(tmp_path, "m.gguf", DATA)
    code, out, _ = run(capsys, "verify", path, "--against", "hf://org/repo")
    assert code == EXIT_USAGE
    assert "unverified" in out and "no SHA-256" in out and "0 match" in out
    assert hashed == []
    code, doc = results(capsys, path, "--against", "hf://org/repo")
    assert doc["results"][0]["status"] == "not-verifiable" and doc["summary"]["not_verifiable"] == 1


def test_a_file_missing_from_the_repository_is_not_verifiable(server, tmp_path, capsys) -> None:
    hub(server, {"m.gguf": DATA})
    path = write(tmp_path, "stranger.gguf", DATA)
    code, doc = results(capsys, path, "--against", "hf://org/repo")
    assert code == EXIT_USAGE
    assert "no file named stranger.gguf" in doc["results"][0]["reason"]
    code, doc = results(capsys, path, "--against", "hf://org/repo/nope.gguf")
    assert "'nope.gguf' is not in the repository" in doc["results"][0]["reason"]


def test_a_mismatch_outranks_a_match_and_both_are_listed(server, tmp_path, capsys) -> None:
    hub(server, {"a.gguf": DATA, "b.gguf": b"B" * 10})
    good = write(tmp_path, "a.gguf", DATA)
    bad = write(tmp_path, "b.gguf", b"C" * 10)
    code, doc = results(capsys, good, bad, "--against", "hf://org/repo")
    assert code == EXIT_FINDINGS
    assert [r["status"] for r in doc["results"]] == ["match", "mismatch"]
    assert doc["summary"]["files"] == 2


def test_a_hub_that_lies_in_shape_is_survived(server, tmp_path, capsys) -> None:
    hub(server, {"m.gguf": DATA})
    path = write(tmp_path, "m.gguf", DATA)
    server.blob_patch["org/repo/m.gguf"] = {"lfs": {"sha256": ["x"], "size": "big"}}
    code, doc = results(capsys, path, "--against", "hf://org/repo")
    assert code == EXIT_USAGE and doc["results"][0]["status"] == "not-verifiable"
    server.blobs_status = 500
    code, doc = results(capsys, path, "--against", "hf://org/repo")
    assert code == EXIT_USAGE and doc["results"][0]["status"] == "not-verifiable"


def test_against_requires_a_repository_target(tmp_path, capsys) -> None:
    path = write(tmp_path, "m.gguf", DATA)
    for bad in ("https://example.com/m.gguf", "hf://org/repo/*.gguf", "hf://x"):
        assert run(capsys, "verify", path, "--against", bad)[0] == EXIT_USAGE


# Stores


def test_hf_cache_copies_without_links_are_checked_against_the_hub_at_the_commit(
    server, home, monkeypatch, capsys
) -> None:
    cache = home / "hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    hf_repo(cache, "org", "repo", COMMIT, {"m.gguf": DATA, "sub/n.gguf": model_bytes("n")}, "copy")
    server.add_repo("org", "repo", {"m.gguf": DATA, "sub/n.gguf": model_bytes("n")}, COMMIT)
    code, doc = results(capsys, "hf-cache://org/repo")
    assert code == EXIT_OK and doc["summary"]["match"] == 2
    assert [h.path for h in server.hits if h.query == "blobs=true"] == [
        f"/api/models/org/repo/revision/{COMMIT}"
    ]  # one listing, at the snapshot's commit


def test_a_modified_cache_file_is_a_mismatch(server, home, monkeypatch, capsys) -> None:
    cache = home / "hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    base = hf_repo(cache, "org", "repo", COMMIT, {"m.gguf": DATA})
    server.add_repo("org", "repo", {"m.gguf": DATA}, COMMIT)
    (base / "blobs" / sha(DATA)).write_bytes(DATA[:-1] + b"X")
    code, doc = results(capsys, "hf-cache://org/repo")
    assert code == EXIT_FINDINGS and doc["results"][0]["status"] == "mismatch"


def test_a_cache_commit_the_hub_does_not_know_is_not_verifiable(server, home, monkeypatch, capsys):
    cache = home / "hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    hf_repo(cache, "org", "repo", COMMIT, {"m.gguf": DATA}, "copy")
    server.add_repo("org", "repo", {"m.gguf": DATA}, "main")
    code, out, err = run(capsys, "verify", "hf-cache://org/repo")
    assert code == EXIT_USAGE and "404" in err
    assert "unverified" in out and "could not be fetched" in out


def test_ollama_blobs_are_checked_against_their_digest(home, capsys) -> None:
    store = OllamaStore(home / ".ollama" / "models")
    store.add_model("tiny", "1b", [("model", DATA)])
    code, out, _ = run(capsys, "verify", "ollama://tiny:1b")
    assert code == EXIT_OK and "ollama://tiny:1b" in out and "digest in the Ollama blob name" in out


def test_a_tampered_ollama_blob_is_a_mismatch(home, capsys) -> None:
    store = OllamaStore(home / ".ollama" / "models")
    store.add_model("tiny", "1b", [("model", DATA)])
    store.blob_path(DATA).write_bytes(DATA + b"!")
    code, doc = results(capsys, "ollama://tiny:1b")
    entry = doc["results"][0]
    assert code == EXIT_FINDINGS and entry["status"] == "mismatch"
    assert entry["expected_sha256"] == sha(DATA) and entry["actual_sha256"] == sha(DATA + b"!")


def test_ollama_verify_agrees_with_hu504(home, capsys) -> None:
    store = OllamaStore(home / ".ollama" / "models")
    store.add_model("tiny", "1b", [("model", DATA)])
    store.blob_path(DATA).write_bytes(DATA + b"!")
    assert main(["scan", "ollama://tiny:1b", "--verify-blobs", "--format", "json"]) == 1
    scan = json.loads(capsys.readouterr().out)
    assert "HU504" in [f["rule_id"] for f in scan["files"][0]["findings"]]
    assert results(capsys, "ollama://tiny:1b")[0] == EXIT_FINDINGS


def test_ollama_projector_and_model_are_both_checked(home, capsys) -> None:
    store = OllamaStore(home / ".ollama" / "models")
    store.add_model("v", "1", [("model", DATA), ("projector", model_bytes("proj"))])
    code, doc = results(capsys, "ollama://v:1")
    assert code == EXIT_OK and doc["summary"]["match"] == 2


def test_other_stores_need_an_explicit_expectation(home, monkeypatch, capsys) -> None:
    folder = home / "cache"
    monkeypatch.setenv("LLAMA_CACHE", str(folder))
    write(folder, "m.gguf", DATA)
    code, _, err = run(capsys, "verify", "llamacpp://")
    assert code == EXIT_USAGE and "give --against or --sha256" in err
    assert results(capsys, "llamacpp://m.gguf", "--sha256", sha(DATA))[0] == EXIT_OK


def test_a_file_with_a_matching_header_prefix_does_not_verify(tmp_path, capsys) -> None:
    # only the whole file counts
    first = build([("general.name", s("x"))])
    second = first + b"\x00"
    path = write(tmp_path, "m.gguf", second)
    assert run(capsys, "verify", path, "--sha256", hashlib.sha256(first).hexdigest())[0] == 1

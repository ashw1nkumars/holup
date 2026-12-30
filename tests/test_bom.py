import hashlib
import json
import re
import sys
from pathlib import Path

import pytest

from cdx_schema import schema_errors, spdx_ids
from gguf_writer import ARR, STR, U32, Tensor, arr, build, s, u32
from holup.cli import EXIT_OK, EXIT_USAGE, main
from holup.gguf import parse_bytes
from holup.licenses import spdx_id
from store_fixtures import OllamaStore, hf_repo, model_bytes, sha

ROOT = Path(__file__).parent.parent
FULL = build(
    [
        ("general.architecture", s("llama")),
        ("general.name", s("Tiny Chat")),
        ("general.version", s("v2")),
        ("general.author", s("Ada")),
        ("general.organization", s("Acme")),
        ("general.quantized_by", s("Quant Co")),
        ("general.description", s("A tiny model")),
        ("general.license", s("apache-2.0")),
        ("general.license.link", s("https://example.com/LICENSE")),
        ("general.repo_url", s("https://example.com/acme/tiny")),
        ("general.url", s("https://example.com/tiny")),
        ("general.source.url", s("https://example.com/src")),
        ("general.size_label", s("1B")),
        ("general.file_type", u32(15)),
        ("general.tags", arr(STR, ["chat", "tiny", "chat"])),
        ("general.base_model.count", u32(2)),
        ("general.base_model.0.name", s("Base A")),
        ("general.base_model.0.organization", s("Org A")),
        ("general.base_model.0.repo_url", s("https://huggingface.co/orga/base-a")),
        ("general.base_model.1.name", s("Base B")),
        ("general.base_model.1.version", s("3")),
        ("general.dataset.count", u32(1)),
        ("general.dataset.0.name", s("Corpus")),
        ("general.dataset.0.url", s("https://example.com/corpus")),
        ("llama.context_length", u32(2048)),
        ("tokenizer.chat_template", s("{{ messages }}")),
        ("tokenizer.chat_template.tool", s("{{ tools }}")),
    ],
    [Tensor("a.weight", (32, 4), 0), Tensor("b.weight", (32, 2), 8)],
)
MINIMAL = build([("general.architecture", s("llama"))])


def bom(capsys, *argv: str, code: int = EXIT_OK) -> dict:
    assert main(["bom", *argv]) == code
    out = capsys.readouterr().out
    document = json.loads(out)
    assert schema_errors(document) == []
    return document


def component(document: dict, index: int = 0) -> dict:
    return document["components"][index]


def props(comp: dict) -> dict[str, str]:
    return {p["name"]: p["value"] for p in comp["properties"]}


def write(tmp_path: Path, name: str, data: bytes) -> str:
    path = tmp_path / name
    path.write_bytes(data)
    return str(path)


def test_document_envelope(tmp_path, capsys) -> None:
    doc = bom(capsys, write(tmp_path, "m.gguf", FULL))
    assert doc["bomFormat"] == "CycloneDX" and doc["specVersion"] == "1.6" and doc["version"] == 1
    assert re.fullmatch(r"urn:uuid:[0-9a-f-]{36}", doc["serialNumber"])
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", doc["metadata"]["timestamp"])
    tool = doc["metadata"]["tools"]["components"][0]
    assert tool["name"] == "holup" and tool["version"]


def test_every_field_from_a_fully_described_file(tmp_path, capsys) -> None:
    comp = component(bom(capsys, write(tmp_path, "m.gguf", FULL)))
    assert comp["type"] == "machine-learning-model"
    assert comp["name"] == "Tiny Chat" and comp["version"] == "v2"
    assert comp["supplier"] == {"name": "Acme"}
    assert comp["authors"] == [{"name": "Ada"}]
    assert comp["publisher"] == "Quant Co"
    assert comp["description"] == "A tiny model"
    assert comp["licenses"] == [
        {"license": {"id": "Apache-2.0", "url": "https://example.com/LICENSE"}}
    ]
    refs = {(r["type"], r["url"]) for r in comp["externalReferences"]}
    assert ("vcs", "https://example.com/acme/tiny") in refs
    assert ("website", "https://example.com/tiny") in refs
    assert ("website", "https://example.com/src") in refs
    assert ("vcs", "https://huggingface.co/orga/base-a") in refs
    assert comp["tags"] == ["chat", "tiny"]
    params = comp["modelCard"]["modelParameters"]
    assert params["architectureFamily"] == "llama"
    assert params["datasets"] == [
        {"type": "dataset", "name": "Corpus", "contents": {"url": "https://example.com/corpus"}}
    ]
    assert "hashes" not in comp


def test_properties_come_from_the_header_and_tensor_table(tmp_path, capsys) -> None:
    comp = component(bom(capsys, write(tmp_path, "m.gguf", FULL)))
    p = props(comp)
    assert p["holup:architecture"] == "llama"
    assert p["holup:file-type"] == "15" and p["holup:quantization"] == "Q4_K_M"
    assert p["holup:size-label"] == "1B"
    assert p["holup:parameter-count"] == str(32 * 4 + 32 * 2)
    assert p["holup:tensor-count"] == "2"
    assert p["holup:tensor-types"] == "F32:1,Q8_0:1"
    assert p["holup:context-length"] == "2048"
    digest = hashlib.sha256(b"{{ messages }}").hexdigest()
    assert p["holup:chat-template-sha256"] == digest
    assert p["holup:chat-template-sha256:tool"] == hashlib.sha256(b"{{ tools }}").hexdigest()
    assert p["holup:gguf-version"] == "3" and p["holup:file-size"] == str(len(FULL))
    assert p["holup:header-complete"] == "true"
    assert "holup:ollama-blob" not in " ".join(p)


def test_header_hash_covers_everything_before_the_tensor_data(tmp_path, capsys) -> None:
    comp = component(bom(capsys, write(tmp_path, "m.gguf", FULL)))
    start = parse_bytes(FULL).data_start
    p = props(comp)
    assert p["holup:header-sha256"] == hashlib.sha256(FULL[:start]).hexdigest()
    assert p["holup:header-bytes"] == str(start)
    other = FULL[:start] + bytes(len(FULL) - start)[::-1]  # same header, other tensor bytes
    assert (
        props(component(bom(capsys, write(tmp_path, "o.gguf", other))))["holup:header-sha256"]
        == p["holup:header-sha256"]
    )


def test_a_file_with_few_keys_gets_only_what_it_declares(tmp_path, capsys) -> None:
    comp = component(bom(capsys, write(tmp_path, "plain-name.gguf", MINIMAL)))
    assert comp["name"] == "plain-name.gguf"
    for key in (
        "version",
        "supplier",
        "authors",
        "publisher",
        "description",
        "licenses",
        "externalReferences",
        "pedigree",
        "tags",
        "hashes",
    ):
        assert key not in comp
    assert comp["modelCard"] == {"modelParameters": {"architectureFamily": "llama"}}
    p = props(comp)
    assert "holup:file-type" not in p and "holup:chat-template-sha256" not in p
    assert "holup:parameter-count" not in p  # no tensors


def test_no_architecture_means_no_model_card(tmp_path, capsys) -> None:
    comp = component(bom(capsys, write(tmp_path, "m.gguf", build([("general.name", s("x"))]))))
    assert "modelCard" not in comp


@pytest.mark.parametrize(
    ("declared", "expected"),
    [
        ("apache-2.0", {"id": "Apache-2.0"}),
        ("MIT", {"id": "MIT"}),
        ("gpl-3.0-only", {"id": "GPL-3.0-only"}),
        ("llama3.1", {"name": "llama3.1"}),
        ("other", {"name": "other"}),
        ("MIT OR Apache-2.0", {"name": "MIT OR Apache-2.0"}),
        ("Apache 2.0", {"name": "Apache 2.0"}),
    ],
)
def test_license_id_only_when_it_is_an_spdx_id(tmp_path, capsys, declared, expected) -> None:
    data = build([("general.architecture", s("llama")), ("general.license", s(declared))])
    comp = component(bom(capsys, write(tmp_path, "m.gguf", data)))
    assert comp["licenses"] == [{"license": expected}]


def test_license_name_is_used_when_the_id_is_missing_or_unknown(tmp_path, capsys) -> None:
    only_name = build([("general.license.name", s("Custom Terms"))])
    comp = component(bom(capsys, write(tmp_path, "a.gguf", only_name)))
    assert comp["licenses"] == [{"license": {"name": "Custom Terms"}}]
    both = build([("general.license", s("custom")), ("general.license.name", s("Custom Terms"))])
    comp = component(bom(capsys, write(tmp_path, "b.gguf", both)))
    assert comp["licenses"] == [{"license": {"name": "Custom Terms"}}]
    typed = build([("general.license", u32(7)), ("general.license.link", s("not a url"))])
    assert "licenses" not in component(bom(capsys, write(tmp_path, "c.gguf", typed)))


def test_the_spdx_list_is_the_schema_enum() -> None:
    shipped = (ROOT / "src" / "holup" / "spdx_ids.txt").read_text(encoding="utf-8").split()
    assert sorted(shipped) == sorted(spdx_ids())
    assert all(spdx_id(i) == i for i in shipped)
    assert spdx_id("NOT-A-LICENSE") is None


def test_the_spdx_list_is_what_the_generator_writes() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "make_spdx_ids", ROOT / "scripts/make_spdx_ids.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert (ROOT / "src" / "holup" / "spdx_ids.txt").read_text(encoding="utf-8") == module.render()


def test_base_models_become_ancestors(tmp_path, capsys) -> None:
    comp = component(bom(capsys, write(tmp_path, "m.gguf", FULL)))
    ancestors = comp["pedigree"]["ancestors"]
    assert [a["name"] for a in ancestors] == ["Base A", "Base B"]
    assert ancestors[0]["supplier"] == {"name": "Org A"}
    assert ancestors[0]["externalReferences"] == [
        {"type": "vcs", "url": "https://huggingface.co/orga/base-a"}
    ]
    assert ancestors[1]["version"] == "3" and "externalReferences" not in ancestors[1]
    assert all(a["type"] == "machine-learning-model" for a in ancestors)


def test_base_models_without_a_count_or_a_name(tmp_path, capsys) -> None:
    data = build(
        [
            ("general.base_model.0.repo_url", s("https://huggingface.co/o/r")),
            ("general.base_model.1.author", s("nobody")),
            ("general.base_model.count", s("two")),  # wrong type: ignored, keys still found
        ]
    )
    ancestors = component(bom(capsys, write(tmp_path, "m.gguf", data)))["pedigree"]["ancestors"]
    assert [a["name"] for a in ancestors] == ["https://huggingface.co/o/r"]


def test_findings_are_counted_by_severity(tmp_path, capsys) -> None:
    path = write(tmp_path, "bad.gguf", build(tensors=[Tensor("t", (8,), 0)], trailing=bytes(100)))
    assert main(["scan", path, "--format", "json"]) in (0, 1)
    scanned = json.loads(capsys.readouterr().out)["files"][0]["findings"]
    p = props(component(bom(capsys, path)))
    assert int(p["holup:findings-total"]) == len(scanned) > 0
    for severity in ("critical", "high", "medium", "low", "info"):
        wanted = sum(1 for f in scanned if f["severity"] == severity)
        assert p[f"holup:findings-{severity}"] == str(wanted)
    assert "tensor data not read" in p["holup:scan-scope"]


@pytest.mark.skipif(
    sys.platform == "win32", reason="Windows file names cannot contain control characters"
)
def test_hostile_strings_stay_data(tmp_path, capsys) -> None:
    evil = "x\x1b[31mred\x00\u202e\n\u2028end"
    data = build(
        [
            ("general.name", s(evil)),
            ("general.author", s(evil)),
            ("general.description", s("<script>" + evil)),
            ("general.license", s(evil)),
            ("general.repo_url", s("javascript:alert(1)")),
            ("general.url", s("https://exa mple.com/\x1b")),
            ("general.tags", arr(STR, [evil])),
            ("tokenizer.chat_template." + evil, s(evil)),
        ]
    )
    assert main(["bom", write(tmp_path, "e\x1b[2Jvil.gguf", data)]) == EXIT_OK
    raw = capsys.readouterr()
    assert raw.out.isascii() and not re.search(r"[\x00-\x08\x0b-\x1f\x7f]", raw.out)
    document = json.loads(raw.out)
    assert schema_errors(document) == []
    comp = component(document)
    assert comp["name"] == evil
    assert "externalReferences" not in comp  # neither URL is a usable http(s) URL
    assert not re.search(r"[\x00-\x08\x0b-\x1f\x7f]", raw.err)


def test_non_string_values_are_ignored(tmp_path, capsys) -> None:
    data = build(
        [
            ("general.name", u32(5)),
            ("general.author", arr(U32, [1])),
            ("general.version", (ARR, (U32, [1, 2]))),
            ("general.architecture", u32(1)),
        ]
    )
    comp = component(bom(capsys, write(tmp_path, "m.gguf", data)))
    assert comp["name"] == "m.gguf" and "authors" not in comp and "modelCard" not in comp


def test_bom_refs_are_stable_and_unique(tmp_path, capsys) -> None:
    path = write(tmp_path, "m.gguf", FULL)
    first = bom(capsys, path, path)
    refs = [c["bom-ref"] for c in first["components"]]
    assert len(set(refs)) == 2
    again = bom(capsys, path)
    assert again["components"][0]["bom-ref"] == refs[0]
    other = write(tmp_path, "n.gguf", FULL)
    assert component(bom(capsys, other))["bom-ref"] != refs[0]


def test_a_directory_gives_one_component_per_file(tmp_path, capsys) -> None:
    write(tmp_path, "a.gguf", FULL)
    write(tmp_path, "b.gguf", MINIMAL)
    write(tmp_path, "notes.txt", b"hi")
    doc = bom(capsys, str(tmp_path))
    assert [c["name"] for c in doc["components"]] == ["Tiny Chat", "b.gguf"]


def test_output_goes_to_a_file(tmp_path, capsys) -> None:
    out = tmp_path / "bom.json"
    assert main(["bom", write(tmp_path, "m.gguf", FULL), "--output", str(out)]) == EXIT_OK
    assert capsys.readouterr().out == ""
    assert schema_errors(json.loads(out.read_text())) == []
    assert main(["bom", write(tmp_path, "m2.gguf", FULL), "--output", str(tmp_path / "no/x")]) == 2
    capsys.readouterr()


def test_errors_exit_2_and_good_files_are_still_described(tmp_path, capsys) -> None:
    good = write(tmp_path, "m.gguf", FULL)
    junk = write(tmp_path, "junk.gguf", b"not a model at all")
    assert main(["bom", good, junk, str(tmp_path / "missing.gguf")]) == EXIT_USAGE
    captured = capsys.readouterr()
    assert len(json.loads(captured.out)["components"]) == 1
    assert "not a GGUF file" in captured.err
    assert main(["bom", junk]) == EXIT_USAGE
    assert capsys.readouterr().out == ""
    assert main(["bom", str(tmp_path / "empty-dir-that-is-missing")]) == EXIT_USAGE
    capsys.readouterr()


def test_hash_is_computed_only_when_asked(tmp_path, capsys) -> None:
    path = write(tmp_path, "m.gguf", FULL)
    assert "hashes" not in component(bom(capsys, path))
    assert main(["bom", path, "--hash"]) == EXIT_OK
    captured = capsys.readouterr()
    comp = json.loads(captured.out)["components"][0]
    assert comp["hashes"] == [{"alg": "SHA-256", "content": hashlib.sha256(FULL).hexdigest()}]
    assert props(comp)["holup:hash-source"] == "computed"
    assert "hashing" in captured.err  # progress is on stderr, stdout is the BOM only


# Hugging Face targets


def hub(server, files: dict[str, bytes]) -> None:
    server.add_repo("org", "repo", files)
    server.commits["org/repo"] = "c0ffee" * 6 + "abcd"


def test_hf_target_carries_the_hash_the_hub_publishes(server, capsys) -> None:
    hub(server, {"m-Q4.gguf": FULL, "other.gguf": MINIMAL})
    doc = bom(capsys, "hf://org/repo/m-Q4.gguf")
    comp = component(doc)
    assert comp["hashes"] == [{"alg": "SHA-256", "content": hashlib.sha256(FULL).hexdigest()}]
    p = props(comp)
    assert p["holup:hash-source"] == "hub-lfs" and p["holup:hub-repo"] == "org/repo"
    assert p["holup:hub-revision"] == "main" and p["holup:hub-commit"].startswith("c0ffee")
    dist = [r for r in comp["externalReferences"] if r["type"] == "distribution"]
    assert [r["url"] for r in dist] == [f"{server.base}/org/repo/resolve/main/m-Q4.gguf"]
    assert "?" not in dist[0]["url"] and "SECRETSIG" not in json.dumps(doc)
    assert (
        p["holup:header-sha256"] == hashlib.sha256(FULL[: parse_bytes(FULL).data_start]).hexdigest()
    )
    # nothing but the listing, the header ranges and redirects: the weights are not downloaded
    ranges = [h.range for h in server.hits if "/resolve/" in h.path or "/files/" in h.path]
    assert all(r is not None for r in ranges)


def test_hf_repo_gives_one_component_per_file_and_lists_once_for_hashes(server, capsys) -> None:
    hub(server, {"a.gguf": FULL, "b.gguf": MINIMAL})
    doc = bom(capsys, "hf://org/repo")
    assert [c["name"] for c in doc["components"]] == ["Tiny Chat", "b.gguf"]
    assert all(props(c)["holup:hash-source"] == "hub-lfs" for c in doc["components"])
    blob_calls = [h for h in server.hits if h.query == "blobs=true"]
    assert len(blob_calls) == 1


def test_hf_file_without_lfs_has_no_hash(server, capsys) -> None:
    hub(server, {"m.gguf": FULL})
    server.not_lfs.add("org/repo/m.gguf")
    comp = component(bom(capsys, "hf://org/repo/m.gguf"))
    assert "hashes" not in comp and "holup:hash-source" not in props(comp)


def test_hf_hash_is_left_out_when_the_hub_size_disagrees(server, capsys) -> None:
    hub(server, {"m.gguf": FULL})
    server.blob_patch["org/repo/m.gguf"] = {"lfs": {"sha256": "a" * 64, "size": 1}}
    assert main(["bom", "hf://org/repo/m.gguf"]) == EXIT_OK
    captured = capsys.readouterr()
    assert "hashes" not in json.loads(captured.out)["components"][0]
    assert "size differs" in captured.err


def test_hf_listing_failure_is_a_note_not_an_error(server, capsys) -> None:
    hub(server, {"m.gguf": FULL})
    server.blobs_status = 500
    assert main(["bom", "hf://org/repo/m.gguf"]) == EXIT_OK
    captured = capsys.readouterr()
    assert "hashes" not in json.loads(captured.out)["components"][0]
    assert "no Hub hashes" in captured.err


def test_malformed_hub_hashes_are_ignored(server, capsys) -> None:
    hub(server, {"m.gguf": FULL})
    for bad in ("zz", "A" * 63, 12, None):
        server.blob_patch["org/repo/m.gguf"] = {"lfs": {"sha256": bad, "size": len(FULL)}}
        assert "hashes" not in component(bom(capsys, "hf://org/repo/m.gguf"))


def test_a_plain_url_has_no_hash(server, capsys) -> None:
    server.files["m.gguf"] = FULL
    comp = component(bom(capsys, server.url("/files/m.gguf") + "?token=SECRET"))
    assert "SECRET" not in json.dumps(comp)
    assert "hashes" not in comp
    assert any(r["type"] == "distribution" for r in comp["externalReferences"])


# Local model stores


def test_ollama_blob_digest_is_reported_as_unverified_until_hashed(
    tmp_path, monkeypatch, capsys
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "AppData" / "Local"))
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.delenv("OLLAMA_MODELS", raising=False)
    store = OllamaStore(tmp_path / ".ollama" / "models")
    data = model_bytes("o")
    store.add_model("tiny", "1b", [("model", data)])
    comp = component(bom(capsys, "ollama://tiny:1b"))
    assert comp["hashes"] == [{"alg": "SHA-256", "content": sha(data)}]
    p = props(comp)
    assert p["holup:hash-source"] == "ollama-blob-name" and p["holup:hash-verified"] == "false"
    assert p["holup:store"] == "ollama"
    comp = component(bom(capsys, "ollama://tiny:1b", "--hash"))
    p = props(comp)
    assert p["holup:hash-verified"] == "true" and p["holup:hash-source"] == "ollama-blob-name"


def test_a_tampered_ollama_blob_is_hashed_for_real(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "AppData" / "Local"))
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.delenv("OLLAMA_MODELS", raising=False)
    store = OllamaStore(tmp_path / ".ollama" / "models")
    data = model_bytes("o")
    store.add_model("tiny", "1b", [("model", data)])
    store.blob_path(data).write_bytes(data + b"tampered")
    assert main(["bom", "ollama://tiny:1b", "--hash"]) == EXIT_OK
    captured = capsys.readouterr()
    comp = json.loads(captured.out)["components"][0]
    assert comp["hashes"][0]["content"] == sha(data + b"tampered")
    p = props(comp)
    assert p["holup:hash-verified"] == "false" and p["holup:hash-source"] == "computed"
    assert p["holup:ollama-blob-digest"] == sha(data)
    assert "does not match" in captured.err


def test_hf_cache_files_are_hashed_on_request(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "AppData" / "Local"))
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    hf_repo(tmp_path / "hub", "org", "repo", "a" * 40, {"m.gguf": FULL})
    comp = component(bom(capsys, "hf-cache://org/repo"))
    assert "hashes" not in comp and props(comp)["holup:store"] == "hf-cache"
    comp = component(bom(capsys, "hf-cache://org/repo", "--hash"))
    assert comp["hashes"][0]["content"] == sha(FULL)

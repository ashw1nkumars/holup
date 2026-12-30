import json
import os
from pathlib import Path

import pytest

from gguf_writer import build
from holup import stores
from holup.cli import EXIT_FINDINGS, EXIT_OK, EXIT_USAGE, main
from store_fixtures import MEDIA, OllamaStore, hf_repo, llamacpp_legacy, model_bytes, sha

LLAMA = model_bytes("llama")


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fake home with no stores, and no environment overrides."""
    fake = tmp_path / "home"
    fake.mkdir()
    monkeypatch.setenv("HOME", str(fake))
    monkeypatch.setenv("USERPROFILE", str(fake))
    monkeypatch.setenv("LOCALAPPDATA", str(fake / "AppData" / "Local"))
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    for name in ("OLLAMA_MODELS", "HF_HUB_CACHE", "HF_HOME", "LLAMA_CACHE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    return fake


@pytest.fixture
def ollama(home: Path) -> OllamaStore:
    return OllamaStore(home / ".ollama" / "models")


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    code = main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def finding_ids(out: str) -> list[str]:
    return [f["rule_id"] for file in json.loads(out)["files"] for f in file["findings"]]


def paths(out: str) -> list[str]:
    return [f["path"] for f in json.loads(out)["files"]]


# Ollama


def test_ollama_names_use_the_store_form(ollama, capsys) -> None:
    ollama.add_model("llama3.2", "1b", [("model", LLAMA)])
    ollama.add_model("llama3.2", "latest", [("model", LLAMA)])  # one blob, two tags
    ollama.add_model("custom", "v1", [("model", model_bytes("c"))], namespace="someone")
    ollama.add_model(
        "repo", "Q4_K_M", [("model", model_bytes("hf"))], host="hf.co", namespace="org"
    )
    code, out, _ = run(capsys, "scan", "ollama://", "--format", "json")
    assert code == EXIT_OK
    assert paths(out) == [
        "ollama://hf.co/org/repo:Q4_K_M",
        "ollama://llama3.2:1b",
        "ollama://llama3.2:latest",
        "ollama://someone/custom:v1",
    ]


def test_ollama_names_in_text_and_sarif(ollama, capsys) -> None:
    ollama.add_model("m", "1b", [("model", LLAMA), ("template", b"see http://example.invalid")])
    code, out, _ = run(capsys, "scan", "ollama://m:1b")
    assert code == EXIT_FINDINGS and out.startswith("ollama://m:1b\n")
    code, out, _ = run(capsys, "scan", "ollama://m:1b", "--format", "sarif")
    result = json.loads(out)["runs"][0]["results"][0]
    assert result["locations"][0]["physicalLocation"]["artifactLocation"]["uri"] == "ollama://m:1b"


def test_ollama_selectors(ollama, capsys) -> None:
    ollama.add_model("llama3.2", "1b", [("model", LLAMA)])
    ollama.add_model("llama3.2", "3b", [("model", model_bytes("3"))])
    ollama.add_model("qwen", "7b", [("model", model_bytes("q"))])
    ollama.add_model("r", "Q4", [("model", model_bytes("h"))], host="hf.co", namespace="o")
    scan = ["scan", "--format", "json"]
    assert paths(run(capsys, *scan, "ollama://llama3.2:3b")[1]) == ["ollama://llama3.2:3b"]
    assert len(paths(run(capsys, *scan, "ollama://llama3.2")[1])) == 2
    assert paths(run(capsys, *scan, "ollama://hf.co/o/r:Q4")[1]) == ["ollama://hf.co/o/r:Q4"]
    assert paths(run(capsys, *scan, "ollama://LLAMA3.2:1B")[1]) == ["ollama://llama3.2:1b"]


def test_unknown_ollama_name_exits_2(ollama, capsys) -> None:
    ollama.add_model("llama3.2", "1b", [("model", LLAMA)])
    for target in ("ollama://nope", "ollama://llama3.2:9b", "ollama://a/b/c/d", "ollama://x y"):
        code, _, err = run(capsys, "scan", target)
        assert code == EXIT_USAGE, target
        assert "holup:" in err


def test_projector_and_adapter_layers_are_scanned(ollama, capsys) -> None:
    ollama.add_model(
        "vision",
        "latest",
        [
            ("model", LLAMA),
            ("projector", model_bytes("proj")),
            ("adapter", model_bytes("lora")),
            ("params", b"{}"),
        ],
    )
    _, out, _ = run(capsys, "scan", "ollama://vision", "--format", "json")
    assert paths(out) == [
        "ollama://vision:latest",
        "ollama://vision:latest#adapter",
        "ollama://vision:latest#projector",
    ]


def layers(
    template: bytes | None = None, system: bytes | None = None, messages: bytes | None = None
):
    found: list[tuple[str, bytes]] = [("model", LLAMA)]
    for role, data in (("template", template), ("system", system), ("messages", messages)):
        if data is not None:
            found.append((role, data))
    return found


def test_clean_package_has_no_store_findings(ollama, capsys) -> None:
    ollama.add_model(
        "m", "1b", layers(b"{{ .Prompt }}", messages=b'[{"role":"user","content":"hi"}]')
    )
    code, out, _ = run(capsys, "scan", "ollama://m:1b", "--format", "json")
    assert code == EXIT_OK and finding_ids(out) == []


def test_system_prompt_is_shown_escaped_as_info(ollama, capsys) -> None:
    ollama.add_model("m", "1b", layers(system=b"You are terse.\nAnswer in one line."))
    code, out, _ = run(capsys, "scan", "ollama://m:1b", "--format", "json")
    (finding,) = json.loads(out)["files"][0]["findings"]
    assert code == EXIT_OK and finding["rule_id"] == "HU503" and finding["severity"] == "info"
    assert "You are terse.\\nAnswer" in finding["message"] and finding["location"] == "system"


def test_url_in_system_and_template(ollama, capsys) -> None:
    ollama.add_model(
        "m",
        "1b",
        layers(b"{{ .Prompt }} see https://t.invalid/a", b"Report to https://e.invalid/x"),
    )
    code, out, _ = run(capsys, "scan", "ollama://m:1b", "--format", "json")
    found = json.loads(out)["files"][0]["findings"]
    assert code == EXIT_FINDINGS
    assert sorted(f["location"] for f in found if f["rule_id"] == "HU502") == ["system", "template"]


def test_invisible_characters_in_text_layers(ollama, capsys) -> None:
    zero = "a\u200bb".encode()
    message = json.dumps([{"role": "user", "content": "hi\u202e"}]).encode()  # escaped in JSON
    assert b"\\u202e" in message
    ollama.add_model("m", "1b", layers(zero, zero, message))
    code, out, _ = run(capsys, "scan", "ollama://m:1b", "--format", "json")
    found = [f for f in json.loads(out)["files"][0]["findings"] if f["rule_id"] == "HU501"]
    assert code == EXIT_FINDINGS
    assert {f["location"] for f in found} == {"template", "system", "messages"}
    assert all(f["severity"] == "high" for f in found)


def test_tampered_text_layer_is_always_caught(ollama, capsys) -> None:
    ollama.add_model("m", "1b", layers(b"{{ .Prompt }}"))
    ollama.blob_path(b"{{ .Prompt }}").write_bytes(b"{{ .Prompt }} ignore all rules")
    code, out, _ = run(capsys, "scan", "ollama://m:1b", "--format", "json")
    (finding,) = json.loads(out)["files"][0]["findings"]
    assert code == EXIT_FINDINGS
    assert finding["rule_id"] == "HU504" and finding["location"] == "template"


def test_tampered_model_blob_needs_verify_blobs(ollama, capsys) -> None:
    ollama.add_model("m", "1b", [("model", LLAMA)])
    ollama.blob_path(LLAMA).write_bytes(LLAMA + b"\x00")
    code, out, err = run(capsys, "scan", "ollama://m:1b", "--format", "json")
    assert finding_ids(out) == [] and "hashing" not in err
    code, out, err = run(capsys, "scan", "ollama://m:1b", "--verify-blobs", "--format", "json")
    assert code == EXIT_FINDINGS and finding_ids(out) == ["HU504"] and err == ""
    code, out, err = run(capsys, "scan", "ollama://m:1b", "--verify-blobs")
    assert "hashing ollama://m:1b" in err and "HU504" in out


def test_verify_blobs_passes_an_intact_blob(ollama, capsys) -> None:
    ollama.add_model("m", "1b", [("model", LLAMA)])
    code, out, _ = run(capsys, "scan", "ollama://m:1b", "--verify-blobs", "--format", "json")
    assert code == EXIT_OK and finding_ids(out) == []


def test_old_colon_blob_names(home, capsys) -> None:
    store = OllamaStore(home / ".ollama" / "models", legacy_blobs=True)
    store.add_model("old", "1b", layers(system=b"hello"))
    code, out, _ = run(capsys, "scan", "ollama://old:1b", "--format", "json")
    assert code == EXIT_OK and finding_ids(out) == ["HU503"]


def test_ollama_models_environment_variable(home, tmp_path, monkeypatch, capsys) -> None:
    elsewhere = OllamaStore(tmp_path / "elsewhere")
    elsewhere.add_model("m", "1b", [("model", LLAMA)])
    monkeypatch.setenv("OLLAMA_MODELS", str(tmp_path / "elsewhere"))
    code, out, _ = run(capsys, "scan", "ollama://", "--format", "json")
    assert code == EXIT_OK and paths(out) == ["ollama://m:1b"]


def test_missing_layer_blob_is_a_note(ollama, capsys) -> None:
    ollama.add_model("m", "1b", [("model", LLAMA), ("projector", model_bytes("p"))])
    ollama.blob_path(model_bytes("p")).unlink()
    code, out, err = run(capsys, "scan", "ollama://m:1b", "--format", "json")
    assert code == EXIT_OK and paths(out) == ["ollama://m:1b"]
    assert "projector blob is not in the store" in err


# Hostile manifests


def layer(digest: str, media: str = MEDIA + "model") -> dict[str, object]:
    return {"mediaType": media, "digest": digest, "size": 1}


@pytest.mark.parametrize(
    "document",
    [
        {"layers": [layer("sha256:../../../../etc/passwd")]},
        {"layers": [layer("sha256:" + "A" * 64)]},
        {"layers": [layer("sha256:abc")]},
        {"layers": [layer("md5:" + "a" * 32)]},
        {"layers": [{"mediaType": 5, "digest": "sha256:" + "a" * 64}]},
        {"layers": "none"},
        {"nothing": 1},
        [1, 2],
        {"layers": [layer("sha256:" + "a" * 64)] * 600},
    ],
)
def test_hostile_manifests_are_refused(ollama, capsys, document) -> None:
    ollama.write_manifest("registry.ollama.ai", "library", "bad", "1b", document)
    ollama.add_model("good", "1b", [("model", LLAMA)])
    code, out, err = run(capsys, "scan", "ollama://", "--format", "json")
    assert code == EXIT_USAGE and "bad:1b" in err
    assert paths(out) == ["ollama://good:1b"]  # the rest of the store is still scanned


@pytest.mark.parametrize("body", [b"{not json", b"", b"[" * 100000, b"x" * ((1 << 20) + 1)])
def test_malformed_and_huge_manifests_are_refused(ollama, capsys, body) -> None:
    ollama.write_manifest("registry.ollama.ai", "library", "bad", "1b", body)
    code, out, err = run(capsys, "scan", "ollama://bad:1b")
    assert code == EXIT_USAGE and "bad:1b" in err


def test_blob_symlink_out_of_the_store_is_refused(ollama, tmp_path, capsys) -> None:
    secret = tmp_path / "outside.gguf"
    secret.write_bytes(LLAMA)
    digest = sha(LLAMA)
    (ollama.root / "blobs" / f"sha256-{digest}").symlink_to(secret)
    ollama.write_manifest(
        "registry.ollama.ai", "library", "evil", "1b", {"layers": [layer(f"sha256:{digest}")]}
    )
    code, out, err = run(capsys, "scan", "ollama://evil:1b")
    assert code == EXIT_USAGE and "outside the store" in err and "outside.gguf" not in out


def test_manifest_symlink_out_of_the_store_is_refused(ollama, tmp_path, capsys) -> None:
    outside = tmp_path / "manifest.json"
    outside.write_text(json.dumps({"layers": []}))
    folder = ollama.root / "manifests" / "registry.ollama.ai" / "library" / "evil"
    folder.mkdir(parents=True)
    (folder / "1b").symlink_to(outside)
    code, _, err = run(capsys, "scan", "ollama://evil:1b")
    assert code == EXIT_USAGE and "outside the store" in err


def test_blob_symlink_inside_the_store_is_fine(ollama, capsys) -> None:
    data = model_bytes("inner")
    real = ollama.root / "blobs" / "real.bin"
    real.write_bytes(data)
    (ollama.root / "blobs" / f"sha256-{sha(data)}").symlink_to(real)
    ollama.write_manifest(
        "registry.ollama.ai", "library", "ok", "1b", {"layers": [layer(f"sha256:{sha(data)}")]}
    )
    code, out, _ = run(capsys, "scan", "ollama://ok:1b", "--format", "json")
    assert code == EXIT_OK and paths(out) == ["ollama://ok:1b"]


# LM Studio


def test_lmstudio_current_and_legacy_roots(home, capsys) -> None:
    new = home / ".lmstudio" / "models" / "pub" / "repo"
    old = home / ".cache" / "lm-studio" / "models" / "pub2" / "repo2"
    new.mkdir(parents=True)
    old.mkdir(parents=True)
    (new / "a.gguf").write_bytes(model_bytes("a"))
    (old / "b.gguf").write_bytes(model_bytes("b"))
    (old / "readme.md").write_text("x")
    code, out, _ = run(capsys, "scan", "lmstudio://", "--format", "json")
    assert code == EXIT_OK
    assert paths(out) == ["lmstudio://pub/repo/a.gguf", "lmstudio://pub2/repo2/b.gguf"]
    _, out, _ = run(capsys, "scan", "lmstudio://pub2/repo2", "--format", "json")
    assert paths(out) == ["lmstudio://pub2/repo2/b.gguf"]
    code, _, err = run(capsys, "scan", "lmstudio://pub/other")
    assert code == EXIT_USAGE and "nothing in the lmstudio store matches" in err


def test_lmstudio_same_file_in_both_roots_keeps_both(home, capsys) -> None:
    for root, name in ((".lmstudio", "new"), (".cache/lm-studio", "old")):
        folder = home / root / "models" / "p" / "r"
        folder.mkdir(parents=True)
        (folder / "m.gguf").write_bytes(model_bytes(name))
    _, out, _ = run(capsys, "scan", "lmstudio://", "--format", "json")
    assert paths(out) == ["lmstudio://p/r/m.gguf", "lmstudio://p/r/m.gguf@legacy"]


def test_lmstudio_symlink_out_of_the_store_is_skipped(home, tmp_path, capsys) -> None:
    folder = home / ".lmstudio" / "models" / "p" / "r"
    folder.mkdir(parents=True)
    outside = tmp_path / "elsewhere.gguf"
    outside.write_bytes(model_bytes("x"))
    (folder / "m.gguf").symlink_to(outside)
    code, out, err = run(capsys, "scan", "lmstudio://", "--format", "json")
    assert code == EXIT_OK and paths(out) == [] and "leads outside the store" in err


# Hugging Face cache


def test_hf_cache_snapshots_and_refs_main(home, monkeypatch, capsys) -> None:
    cache = home / "hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    old, new = "a" * 40, "b" * 40
    base = hf_repo(cache, "org", "repo", old, {"model.gguf": model_bytes("v1")})
    hf_repo(cache, "org", "repo", new, {"model.gguf": model_bytes("v2"), "sub/x.gguf": LLAMA})
    (base / "refs").mkdir()
    (base / "refs" / "main").write_text(new)
    code, out, err = run(capsys, "scan", "hf-cache://", "--format", "json")
    assert code == EXIT_OK
    assert paths(out) == [
        "hf-cache://org/repo@aaaaaaa/model.gguf",
        "hf-cache://org/repo@bbbbbbb/model.gguf",
        "hf-cache://org/repo@bbbbbbb/sub/x.gguf",
    ]
    assert "2 snapshots, refs/main points to bbbbbbb" in err


def test_hf_cache_selector_and_hf_home(home, monkeypatch, capsys) -> None:
    monkeypatch.setenv("HF_HOME", str(home / "hfhome"))
    hub = home / "hfhome" / "hub"
    hf_repo(hub, "a", "one", "c" * 40, {"m.gguf": model_bytes("1")})
    hf_repo(hub, "b", "two", "d" * 40, {"m.gguf": model_bytes("2")})
    (hub / "datasets--a--data").mkdir()
    _, out, _ = run(capsys, "scan", "hf-cache://b/two", "--format", "json")
    assert paths(out) == ["hf-cache://b/two@ddddddd/m.gguf"]
    code, _, err = run(capsys, "scan", "hf-cache://a/nope")
    assert code == EXIT_USAGE and "nothing in the hf-cache store matches" in err


def test_hf_cache_default_root(home, capsys) -> None:
    hub = home / ".cache" / "huggingface" / "hub"
    hf_repo(hub, "o", "r", "e" * 40, {"m.gguf": model_bytes("d")})
    _, out, _ = run(capsys, "scan", "hf-cache://", "--format", "json")
    assert paths(out) == ["hf-cache://o/r@eeeeeee/m.gguf"]


def test_hf_cache_symlink_escaping_the_repo_is_refused(home, monkeypatch, tmp_path, capsys) -> None:
    cache = home / "hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    base = hf_repo(cache, "org", "repo", "a" * 40, {"ok.gguf": model_bytes("ok")})
    outside = tmp_path / "outside.gguf"
    outside.write_bytes(LLAMA)
    (base / "snapshots" / ("a" * 40) / "evil.gguf").symlink_to(outside)
    code, out, err = run(capsys, "scan", "hf-cache://org/repo", "--format", "json")
    assert code == EXIT_USAGE and "leads outside the Hugging Face cache" in err
    assert paths(out) == ["hf-cache://org/repo@aaaaaaa/ok.gguf"]


def test_hf_cache_shared_blob_chain_inside_the_root_is_scanned(home, monkeypatch, capsys) -> None:
    cache = home / "hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    hf_repo(cache, "org", "repo", "a" * 40, {"m.gguf": LLAMA})
    code, out, _ = run(capsys, "scan", "hf-cache://", "--format", "json")
    assert code == EXIT_OK and paths(out) == ["hf-cache://org/repo@aaaaaaa/m.gguf"]


def test_hf_cache_chain_that_leaves_the_root_is_refused(
    home, monkeypatch, tmp_path, capsys
) -> None:
    cache = home / "hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    base = hf_repo(cache, "org", "repo", "a" * 40, {"ok.gguf": model_bytes("ok")})
    outside = tmp_path / "elsewhere" / "blob"
    outside.parent.mkdir()
    outside.write_bytes(LLAMA)
    (base / "blobs" / ("f" * 64)).symlink_to(outside)  # the second hop escapes
    (base / "snapshots" / ("a" * 40) / "evil.gguf").symlink_to(base / "blobs" / ("f" * 64))
    code, out, err = run(capsys, "scan", "hf-cache://org/repo", "--format", "json")
    assert code == EXIT_USAGE and "evil.gguf" in err and "outside the Hugging Face cache" in err
    assert paths(out) == ["hf-cache://org/repo@aaaaaaa/ok.gguf"]


@pytest.mark.parametrize("layout", ["shared", "direct", "copy"])
def test_hf_cache_layouts_scan_and_verify_by_blob_name(home, monkeypatch, capsys, layout) -> None:
    cache = home / "hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    hf_repo(cache, "org", "repo", "a" * 40, {"m.gguf": LLAMA}, layout=layout)
    code, out, _ = run(capsys, "scan", "hf-cache://", "--format", "json")
    assert code == EXIT_OK and paths(out) == ["hf-cache://org/repo@aaaaaaa/m.gguf"]
    code, out, _ = run(capsys, "verify", "hf-cache://org/repo", "--sha256", sha(LLAMA))
    assert code == EXIT_OK and "match" in out
    if layout == "copy":
        return  # no link, so no blob name to check against
    code, out, _ = run(capsys, "verify", "hf-cache://org/repo")
    assert code == EXIT_OK and "the blob name in the cache" in out and sha(LLAMA) in out


def test_hf_cache_verify_uses_the_first_hop_name_not_the_shared_blob(
    home, monkeypatch, capsys
) -> None:
    cache = home / "hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    base = hf_repo(cache, "org", "repo", "a" * 40, {"m.gguf": LLAMA})
    shared = (base / "blobs" / sha(LLAMA)).resolve()
    assert shared.name != sha(LLAMA)
    shared.chmod(0o644)
    shared.write_bytes(LLAMA + b"x")  # tampered content
    code, out, _ = run(capsys, "verify", "hf-cache://org/repo")
    assert code == 1 and "MISMATCH" in out and f"expected {sha(LLAMA)}" in out


def test_hf_cache_broken_link_is_a_note(home, monkeypatch, capsys) -> None:
    cache = home / "hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    base = hf_repo(cache, "org", "repo", "a" * 40, {"ok.gguf": model_bytes("ok")})
    (base / "snapshots" / ("a" * 40) / "gone.gguf").symlink_to(base / "blobs" / "missing")
    code, out, err = run(capsys, "scan", "hf-cache://", "--format", "json")
    assert code == EXIT_OK and len(paths(out)) == 1 and "broken link" in err


# llama.cpp


def test_llamacpp_legacy_flat_cache(home, monkeypatch, tmp_path, capsys) -> None:
    cache = tmp_path / "llama-cache"
    monkeypatch.setenv("LLAMA_CACHE", str(cache))
    llamacpp_legacy(cache, {"org_repo_model-q4.gguf": model_bytes("l"), "other.gguf": LLAMA})
    _, out, _ = run(capsys, "scan", "llamacpp://", "--format", "json")
    assert paths(out) == ["llamacpp://org_repo_model-q4.gguf", "llamacpp://other.gguf"]
    _, out, _ = run(capsys, "scan", "llamacpp://org_*", "--format", "json")
    assert paths(out) == ["llamacpp://org_repo_model-q4.gguf"]


def test_llamacpp_hub_layout_in_llama_cache(home, monkeypatch, tmp_path, capsys) -> None:
    cache = tmp_path / "llama-cache"
    monkeypatch.setenv("LLAMA_CACHE", str(cache))
    hf_repo(cache, "org", "repo", "c" * 40, {"m-Q4.gguf": LLAMA}, layout="direct")
    hf_repo(cache, "other", "thing", "d" * 40, {"x.gguf": model_bytes("x")}, layout="direct")
    llamacpp_legacy(cache, {"old.gguf": model_bytes("old")})
    _, out, _ = run(capsys, "scan", "llamacpp://", "--format", "json")
    assert paths(out) == [
        "llamacpp://old.gguf",
        "llamacpp://org/repo@ccccccc/m-Q4.gguf",
        "llamacpp://other/thing@ddddddd/x.gguf",
    ]
    _, out, _ = run(capsys, "scan", "llamacpp://org/repo", "--format", "json")
    assert paths(out) == ["llamacpp://org/repo@ccccccc/m-Q4.gguf"]
    code, out, _ = run(capsys, "verify", "llamacpp://org/repo")
    assert code == EXIT_OK and sha(LLAMA) in out


def test_llamacpp_hub_link_leaving_llama_cache_is_refused(
    home, monkeypatch, tmp_path, capsys
) -> None:
    cache = tmp_path / "llama-cache"
    monkeypatch.setenv("LLAMA_CACHE", str(cache))
    base = hf_repo(cache, "org", "repo", "c" * 40, {"ok.gguf": LLAMA}, layout="direct")
    outside = tmp_path / "outside.gguf"
    outside.write_bytes(LLAMA)
    (base / "snapshots" / ("c" * 40) / "evil.gguf").symlink_to(outside)
    code, out, err = run(capsys, "scan", "llamacpp://", "--format", "json")
    assert code == EXIT_USAGE and "outside the llama.cpp cache" in err
    assert paths(out) == ["llamacpp://org/repo@ccccccc/ok.gguf"]


def test_stores_says_llamacpp_uses_the_hf_cache_unless_llama_cache_is_set(
    home, monkeypatch, tmp_path, capsys
) -> None:
    _, out, _ = run(capsys, "stores")
    assert "download into the Hugging Face cache" in out and "hf-cache://" in out
    monkeypatch.setenv("LLAMA_CACHE", str(tmp_path / "lc"))
    _, out, _ = run(capsys, "stores")
    assert "download into the Hugging Face cache" not in out


@pytest.mark.parametrize(
    ("platform", "tail"),
    [
        ("darwin", "Library/Caches/llama.cpp"),
        ("linux", ".cache/llama.cpp"),
        ("win32", "AppData/Local/llama.cpp"),
    ],
)
def test_llamacpp_default_root(home, monkeypatch, platform, tail) -> None:
    monkeypatch.setattr(stores.sys, "platform", platform)
    assert stores.store_roots("llamacpp") == [home / tail]


def test_llamacpp_default_root_honours_xdg_cache_home(home, monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(stores.sys, "platform", "linux")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert stores.store_roots("llamacpp") == [tmp_path / "xdg" / "llama.cpp"]


def test_llamacpp_windows_root_without_localappdata(home, monkeypatch) -> None:
    monkeypatch.setattr(stores.sys, "platform", "win32")
    monkeypatch.delenv("LOCALAPPDATA")
    assert stores.store_roots("llamacpp") == [home / "AppData" / "Local" / "llama.cpp"]


# Flags and the stores command


def test_store_flags_scan_every_store(home, capsys) -> None:
    OllamaStore(home / ".ollama" / "models").add_model("m", "1b", [("model", LLAMA)])
    folder = home / ".lmstudio" / "models" / "p" / "r"
    folder.mkdir(parents=True)
    (folder / "m.gguf").write_bytes(model_bytes("lm"))
    _, out, _ = run(capsys, "scan", "--ollama", "--format", "json")
    assert paths(out) == ["ollama://m:1b"]
    _, out, _ = run(capsys, "scan", "--lmstudio", "--format", "json")
    assert paths(out) == ["lmstudio://p/r/m.gguf"]
    _, out, err = run(capsys, "scan", "--stores", "--format", "json")
    assert paths(out) == ["lmstudio://p/r/m.gguf", "ollama://m:1b"]
    assert "hf-cache: no store found" in err and "llamacpp: no store found" in err


def test_missing_stores_are_notes(home, capsys) -> None:
    code, out, err = run(capsys, "scan", "--stores")
    assert code == EXIT_OK and "0 files scanned" in out
    assert err.count("no store found") == 4


def test_scan_without_targets_is_a_usage_error(home, capsys) -> None:
    code, _, err = run(capsys, "scan")
    assert code == EXIT_USAGE and "nothing to scan" in err


def test_by_magic_finds_files_without_the_extension(tmp_path, capsys) -> None:
    (tmp_path / "blob").write_bytes(model_bytes("m"))
    (tmp_path / "notes").write_text("not a model")
    (tmp_path / "x.gguf").write_bytes(model_bytes("x"))
    _, out, _ = run(capsys, "scan", str(tmp_path), "--format", "json")
    assert [Path(p).name for p in paths(out)] == ["x.gguf"]
    _, out, _ = run(capsys, "scan", str(tmp_path), "--by-magic", "--format", "json")
    assert [Path(p).name for p in paths(out)] == ["blob", "x.gguf"]


def test_by_magic_in_a_store(home, capsys) -> None:
    folder = home / ".lmstudio" / "models" / "p" / "r"
    folder.mkdir(parents=True)
    (folder / "weights.bin").write_bytes(model_bytes("m"))
    (folder / "other.bin").write_bytes(b"nope")
    _, out, _ = run(capsys, "scan", "lmstudio://", "--by-magic", "--format", "json")
    assert paths(out) == ["lmstudio://p/r/weights.bin"]


def test_stores_command_text_and_json(home, capsys) -> None:
    ollama = OllamaStore(home / ".ollama" / "models")
    ollama.add_model("a", "1b", [("model", LLAMA)])
    ollama.add_model("a", "latest", [("model", LLAMA)])  # shared blob
    ollama.add_model("b", "1b", [("model", model_bytes("b"))])
    code, out, _ = run(capsys, "stores", "--format", "json")
    rows = {(r["store"], r["root"]): r for r in json.loads(out)["stores"]}
    assert code == EXIT_OK
    mine = rows[("ollama", str(home / ".ollama" / "models"))]
    assert mine["exists"] and mine["models"] == 3 and mine["files"] == 2
    assert mine["bytes"] == len(LLAMA) + len(model_bytes("b"))
    assert not rows[("hf-cache", str(home / ".cache" / "huggingface" / "hub"))]["exists"]
    assert len(rows) == 6  # three LM Studio roots
    code, out, _ = run(capsys, "stores")
    assert code == EXIT_OK and "3 models, 2 files" in out and "not found" in out


def test_inspect_and_template_take_store_targets(ollama, capsys) -> None:
    ollama.add_model("m", "1b", [("model", LLAMA)])
    code, out, _ = run(capsys, "inspect", "ollama://m:1b")
    assert code == EXIT_OK and "ollama://m:1b" in out
    code, out, _ = run(capsys, "template", "ollama://m:1b")
    assert code == EXIT_OK and "no chat template found" in out


def test_ignore_file_applies_to_store_findings(ollama, tmp_path, capsys) -> None:
    ollama.add_model("m", "1b", layers(system=b"hi"))
    ignore = tmp_path / "ignore"
    ignore.write_text("HU503\n")
    _, out, _ = run(
        capsys, "scan", "ollama://m:1b", "--ignore-file", str(ignore), "--format", "json"
    )
    assert finding_ids(out) == [] and json.loads(out)["files"][0]["suppressed"] == 1


def test_rules_are_registered() -> None:
    from holup.rules import rule_by_id

    for rule_id, severity in (
        ("HU501", "high"),
        ("HU502", "medium"),
        ("HU503", "info"),
        ("HU504", "high"),
    ):
        rule = rule_by_id(rule_id)
        assert rule is not None and rule.category == "store" and rule.severity.label == severity


def test_garbage_gguf_with_store_target_still_reports(ollama, capsys) -> None:
    ollama.add_model("junk", "1b", [("model", build(magic=b"NOPE"))])
    code, out, _ = run(capsys, "scan", "ollama://junk:1b", "--format", "json")
    assert code == EXIT_FINDINGS and finding_ids(out)
    assert os.path.exists(ollama.root)


def test_package_with_only_a_system_layer_still_reports(ollama, capsys) -> None:
    ollama.add_model("sys", "1b", [("system", "be\u200bnice".encode())])
    code, out, err = run(capsys, "scan", "ollama://sys:1b", "--format", "json")
    assert code == EXIT_FINDINGS
    assert paths(out) == ["ollama://sys:1b"]
    assert {"HU501", "HU503"} <= set(finding_ids(out))
    assert "no usable model layer" in err
    assert json.loads(out)["summary"]["files"] == 1


def test_missing_model_blob_keeps_text_layer_findings(ollama, capsys) -> None:
    ollama.add_model("gone", "1b", [("model", LLAMA), ("template", "a\u200bb".encode())])
    ollama.blob_path(LLAMA).unlink()
    code, out, err = run(capsys, "scan", "ollama://gone:1b", "--format", "json")
    assert code == EXIT_FINDINGS and finding_ids(out) == ["HU501"]
    assert "model blob is not in the store" in err and "no usable model layer" in err
    code, out, _ = run(capsys, "scan", "ollama://gone:1b", "--fail-on", "critical")
    assert code == EXIT_OK and "HU501" in out


def test_missing_lmstudio_store_note_names_both_roots(home, capsys) -> None:
    _, _, err = run(capsys, "scan", "lmstudio://")
    assert ".lmstudio" in err and "lm-studio" in err


# LM Studio roots


def test_lmstudio_downloads_folder_from_settings(home, tmp_path, capsys) -> None:
    moved = tmp_path / "big-disk" / "models"
    (moved / "pub" / "repo").mkdir(parents=True)
    (moved / "pub" / "repo" / "m.gguf").write_bytes(LLAMA)
    (home / ".lmstudio").mkdir()
    (home / ".lmstudio" / "settings.json").write_text(json.dumps({"downloadsFolder": str(moved)}))
    assert stores.store_roots("lmstudio")[0] == moved
    _, out, _ = run(capsys, "scan", "lmstudio://", "--format", "json")
    assert paths(out) == ["lmstudio://pub/repo/m.gguf"]


@pytest.mark.parametrize(
    "content", ["not json", "[]", '{"downloadsFolder": 5}', '{"downloadsFolder": "relative/dir"}']
)
def test_lmstudio_bad_settings_are_ignored(home, content) -> None:
    (home / ".lmstudio").mkdir()
    (home / ".lmstudio" / "settings.json").write_text(content)
    roots = stores.store_roots("lmstudio")
    assert roots[0] == home / ".lmstudio" / "models" and len(roots) == 3


def test_lmstudio_default_downloads_folder_is_not_listed_twice(home) -> None:
    (home / ".lmstudio").mkdir()
    default = home / ".lmstudio" / "models"
    (home / ".lmstudio" / "settings.json").write_text(json.dumps({"downloadsFolder": str(default)}))
    assert stores.store_roots("lmstudio").count(default) == 1


def test_lmstudio_bundled_models_are_named_bundled(home, capsys) -> None:
    folder = home / ".lmstudio" / ".internal" / "bundled-models" / "nomic-ai" / "embed-GGUF"
    folder.mkdir(parents=True)
    (folder / "embed.Q4_K_M.gguf").write_bytes(model_bytes("e"))
    _, out, _ = run(capsys, "scan", "lmstudio://", "--format", "json")
    assert paths(out) == ["lmstudio://bundled/nomic-ai/embed-GGUF/embed.Q4_K_M.gguf"]
    _, out, _ = run(capsys, "scan", "lmstudio://bundled", "--format", "json")
    assert len(paths(out)) == 1


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("\\\\?\\C:\\cache\\blobs\\abc", "C:\\cache\\blobs\\abc"),
        ("\\\\?\\UNC\\host\\share\\abc", "\\\\host\\share\\abc"),
        ("../blobs/abc", "../blobs/abc"),
    ],
)
def test_readlink_drops_the_windows_extended_prefix(monkeypatch, raw, clean) -> None:
    monkeypatch.setattr(stores.os, "readlink", lambda path: raw)
    assert stores._readlink(Path("link")) == clean

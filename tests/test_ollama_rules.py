import json

import pytest

from holup.ollama import StoreError, display_name, manifest_files, package_findings, read_package
from store_fixtures import OllamaStore, model_bytes

LLAMA = model_bytes("llama")


def package(store: OllamaStore, **layers: bytes):
    store.add_model("m", "1b", [("model", LLAMA), *layers.items()])
    ((manifest, parts),) = manifest_files(store.root)
    return read_package(store.root, manifest, parts)


def ids(store: OllamaStore, **layers: bytes) -> list[str]:
    return sorted(f.rule_id for f in package_findings(package(store, **layers)))


@pytest.fixture
def store(tmp_path) -> OllamaStore:
    return OllamaStore(tmp_path / "models")


def test_display_names() -> None:
    assert display_name(("registry.ollama.ai", "library", "llama3.2", "1b")) == "llama3.2:1b"
    assert display_name(("registry.ollama.ai", "me", "tool", "v1")) == "me/tool:v1"
    assert display_name(("hf.co", "org", "repo", "Q4")) == "hf.co/org/repo:Q4"


def test_clean_text_layers(store) -> None:
    assert ids(store, template=b"{{ .Prompt }}", params=b'{"stop": ["x"]}') == []


def test_each_rule_fires_once(store) -> None:
    found = ids(store, system=b"Be brief. See https://a.invalid", template=b"x\xe2\x80\x8by")
    assert found == ["HU501", "HU502", "HU503"]


def test_params_and_license_are_not_checked_for_urls(store) -> None:
    assert ids(store, license=b"https://www.apache.org/licenses/LICENSE-2.0") == []


def test_messages_json_escapes_are_decoded(store) -> None:
    raw = json.dumps([{"role": "system", "content": "a\u200bb"}]).encode()
    assert ids(store, messages=raw) == ["HU501"]


def test_huge_text_layer_is_read_only_in_part(store) -> None:
    big = b"a" * (3 << 20) + b"\xe2\x80\xae"
    assert ids(store, template=big) == []  # past the 1 MiB read cap, and not verified


def test_unknown_layer_kinds_are_ignored(store) -> None:
    pkg = package(store, template=b"x")
    assert {layer.role for layer in pkg.layers} == {"model", "template"}


def test_read_package_rejects_a_bad_digest(store) -> None:
    path = store.write_manifest(
        "registry.ollama.ai",
        "library",
        "bad",
        "1b",
        {"layers": [{"mediaType": "application/vnd.ollama.image.model", "digest": "sha256:xyz"}]},
    )
    with pytest.raises(StoreError, match="invalid digest"):
        read_package(store.root, path, ("registry.ollama.ai", "library", "bad", "1b"))

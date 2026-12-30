import importlib.util
import json
import shutil
import sys
import zipfile
from pathlib import Path

import pytest

import holup
import payloads
from gguf_writer import Tensor, s, valid_model
from gguf_writer import build as gguf_build
from holup.engine import scan_bytes
from holup.report import render_json

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "build_site_wheel.py"
GLUE = ROOT / "site" / "python" / "browser_scan.py"
if not SCRIPT.exists() or not GLUE.exists():
    pytest.skip("the site sources are not in the source distribution", allow_module_level=True)


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


build = load(SCRIPT, "build_site_wheel")
glue = load(GLUE, "browser_scan")


def test_source_version_is_the_package_version() -> None:
    assert build.source_version() == holup.__version__


def test_manifest_reads_the_version_from_the_wheel(tmp_path: Path) -> None:
    wheel = tmp_path / "holup-9.9.9-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("holup-9.9.9.dist-info/METADATA", "Name: holup\nVersion: 9.9.9\n")
    manifest = build.manifest_for(wheel)
    assert manifest["version"] == "9.9.9"
    assert manifest["file"] == f"holup-{str(manifest['sha256'])[:12]}.whl"
    assert manifest["size"] == wheel.stat().st_size


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv is not installed")
def test_the_site_wheel_is_this_source_tree(tmp_path: Path) -> None:
    wheel = build.build_wheel(tmp_path)
    assert build.manifest_for(wheel)["version"] == holup.__version__
    with zipfile.ZipFile(wheel) as archive:
        shipped = {n: archive.read(n) for n in archive.namelist() if n.startswith("holup/")}
    source = {
        f"holup/{p.relative_to(ROOT / 'src' / 'holup').as_posix()}": p.read_bytes()
        for p in (ROOT / "src" / "holup").rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    }
    assert shipped.keys() == source.keys()
    assert shipped == source


def scan_in_rounds(data: bytes, name: str) -> dict:
    """Drive the browser glue the way the worker does: grow the prefix while it asks for more."""
    have = 64
    while True:
        out = json.loads(glue.scan(data[:have], len(data), name))
        if "tail" in out:
            starts = [a for a, _ in out["tail"]]
            chunks = [data[a:b] for a, b in out["tail"]]
            return json.loads(glue.scan(data[:have], len(data), name, starts, chunks))
        if "more" not in out:
            return out
        assert out["more"] > have
        have = min(len(data), max(out["more"], have * 2))


def test_glue_matches_the_reports_the_cli_writes() -> None:
    data = valid_model()
    out = scan_in_rounds(data, "m.gguf")
    expected = scan_bytes(data, "m.gguf")
    assert out["report"] == json.loads(render_json([expected]))
    assert out["tensors"] == expected.gguf.tensor_count
    assert out["keys"] == expected.gguf.kv_count


def test_glue_asks_for_more_bytes_on_a_short_prefix() -> None:
    data = valid_model()
    assert "more" in json.loads(glue.scan(data[:20], len(data), "m.gguf"))


@pytest.mark.parametrize(
    "tail", [bytes(100), payloads.pe(), payloads.random_bytes(9000)], ids=["zeros", "pe", "random"]
)
def test_glue_inspects_the_tail_like_the_cli(tail: bytes) -> None:
    data = gguf_build(
        [("general.architecture", s("llama"))], [Tensor("w", (32, 4), 0)], trailing=tail
    )
    out = scan_in_rounds(data, "m.gguf")
    assert out["report"] == json.loads(render_json([scan_bytes(data, "m.gguf")]))


def test_glue_asks_for_the_tail_and_reports_a_missing_one() -> None:
    data = gguf_build(
        [("general.architecture", s("llama"))], [Tensor("w", (32, 4), 0)], trailing=payloads.pe()
    )
    asked = json.loads(glue.scan(data, len(data), "m.gguf"))
    assert asked["tail"] and asked["tail"][0][1] == len(data)
    out = json.loads(glue.scan(data, len(data), "m.gguf", [], []))
    ids = [f["rule_id"] for f in out["report"]["files"][0]["findings"]]
    assert "HU706" in ids and "HU701" not in ids

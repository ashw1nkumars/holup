import json
import random
import struct

import pytest

import payloads
from gguf_writer import valid_model
from holup.cli import EXIT_FINDINGS, EXIT_OK, main
from holup.engine import scan_bytes
from holup.gguf import NeedMoreData, PrefixSource
from holup.rules import ALL_RULES
from holup.safetensors import DTYPE_BITS, parse_any_source, parse_safetensors
from safetensors_writer import OK_HEADER, build, build_raw, valid_file
from store_fixtures import hf_repo

TWO = {
    "a": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]},
    "b": {"dtype": "U8", "shape": [4], "data_offsets": [16, 20]},
}


def ids(data: bytes, name: str = "m.safetensors") -> list[str]:
    return [f.rule_id for f in scan_bytes(data, name).findings]


def tensors(**changes: dict) -> dict:
    header = {k: dict(v) for k, v in TWO.items()}
    header.update(changes)
    return header


def test_a_valid_file_is_clean_and_read_as_safetensors() -> None:
    result = scan_bytes(valid_file(), "m.safetensors")
    assert result.findings == []
    assert result.gguf.format == "safetensors"
    assert [t.name for t in result.gguf.tensors] == ["a", "b"]
    assert result.gguf.get("format") == "pt"


def test_the_format_is_picked_by_extension_or_by_header_shape() -> None:
    data = valid_file()
    assert scan_bytes(data, "weights.bin").gguf.format == "safetensors"
    assert scan_bytes(valid_model(), "m.safetensors").gguf.format == "gguf"
    assert scan_bytes(b"\x01" * 40, "x.bin").gguf.format == "gguf"


def test_every_dtype_the_reference_implementation_knows_is_clean() -> None:
    for dtype, bits in DTYPE_BITS.items():
        elements = 16
        nbytes = elements * bits // 8
        header = {"t": {"dtype": dtype, "shape": [elements], "data_offsets": [0, nbytes]}}
        assert ids(build(header, bytes(nbytes))) == [], dtype


def test_empty_tensors_and_an_empty_file_are_clean() -> None:
    zero = {"z": {"dtype": "F32", "shape": [0, 7], "data_offsets": [0, 0]}}
    assert ids(build(zero, b"")) == []
    assert ids(build({}, b"")) == []


@pytest.mark.parametrize(
    ("data", "rule"),
    [
        (b"abc", "HU021"),
        (b"", "HU021"),
        (struct.pack("<Q", 100_000_001) + b"{}", "HU021"),
        (struct.pack("<Q", 2**64 - 1) + b"{}", "HU021"),
        (struct.pack("<Q", 50) + b"{}", "HU021"),
        (build_raw(b"\xff\xfe{}", b""), "HU022"),
        (build_raw(b"{not json", b""), "HU022"),
        (build_raw(b"[1, 2]", b""), "HU022"),
        (build_raw(b"", b""), "HU022"),
        (build_raw(b"[" * 100_000, b""), "HU022"),
        (build({"__metadata__": {"k": 1}}, b""), "HU022"),
        (build({"__metadata__": []}, b""), "HU022"),
        (build({"a": {"dtype": "F32", "shape": [1]}}, b""), "HU022"),
        (build({"a": {"dtype": "F32", "shape": [-1], "data_offsets": [0, 4]}}, b""), "HU022"),
        (build({"a": {"dtype": "F32", "shape": [1], "data_offsets": [0]}}, b""), "HU022"),
        (build({"a": {"dtype": 3, "shape": [1], "data_offsets": [0, 4]}}, b""), "HU022"),
        (build({"a": 5}, b""), "HU022"),
        (
            build_raw(
                b'{"a": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]}, "a": 1}', b"x"
            ),
            "HU023",
        ),
        (build_raw(b'{"__metadata__": {"k": "1", "k": "2"}}', b""), "HU023"),
        (
            build(tensors(c={"dtype": "F33", "shape": [1], "data_offsets": [20, 24]}), bytes(24)),
            "HU024",
        ),
        (
            build(tensors(a={"dtype": "F32", "shape": [3], "data_offsets": [0, 16]}), bytes(20)),
            "HU025",
        ),
        (
            build(
                tensors(a={"dtype": "F32", "shape": [2**70], "data_offsets": [0, 16]}), bytes(20)
            ),
            "HU025",
        ),
        (
            build(tensors(a={"dtype": "F4", "shape": [3], "data_offsets": [0, 16]}), bytes(20)),
            "HU025",
        ),
        (build(TWO, bytes(10)), "HU026"),
        (
            build(tensors(b={"dtype": "U8", "shape": [0], "data_offsets": [16, 8]}), bytes(20)),
            "HU026",
        ),
        (
            build(tensors(b={"dtype": "U8", "shape": [4], "data_offsets": [12, 16]}), bytes(20)),
            "HU027",
        ),
        (
            build(tensors(b={"dtype": "U8", "shape": [4], "data_offsets": [20, 24]}), bytes(24)),
            "HU028",
        ),
        (
            build({"a": {"dtype": "U8", "shape": [4], "data_offsets": [4, 8]}}, bytes(8)),
            "HU028",
        ),
        (build(TWO, bytes(20) + b"tail"), "HU029"),
        (build({}, b"x"), "HU029"),
    ],
)
def test_each_rule_fires(data: bytes, rule: str) -> None:
    assert rule in ids(data), ids(data)


def test_findings_name_the_tensor_and_stay_consistent() -> None:
    found = scan_bytes(build(TWO, bytes(20) + b"tail"), "m.safetensors").findings
    assert [(f.rule_id, f.message) for f in found] == [("HU029", "4 bytes follow the last tensor")]
    found = scan_bytes(
        build(tensors(a={"dtype": "F32", "shape": [3], "data_offsets": [0, 16]}), bytes(20))
    ).findings
    assert found[0].location == "tensor 'a'"
    assert "needs 12 bytes" in found[0].message


def test_metadata_values_use_the_metadata_rules() -> None:
    header = {"__metadata__": {"note": "see https://example.invalid/x", "z": "a\u200bb"}}
    assert sorted(ids(build(header, b""))) == ["HU201", "HU208"]
    blob = {"__metadata__": {"x": "QUJD" * 100}}
    assert "HU202" in ids(build(blob, b""))
    assert "HU204" not in ids(build(OK_HEADER, bytes(20)))  # no architecture rule here


@pytest.mark.parametrize(
    ("payload", "rule"),
    [(payloads.pe(), "HU701"), (payloads.zip_bytes(), "HU702"), (payloads.shell_script(), "HU703")],
)
def test_trailing_payloads_are_reported_by_the_payload_rules_not_hu029(payload, rule) -> None:
    found = ids(build(TWO, bytes(20) + payload))
    assert rule in found and "HU029" not in found
    between = build(
        tensors(
            b={"dtype": "U8", "shape": [4], "data_offsets": [16 + len(payload), 20 + len(payload)]}
        ),
        bytes(16) + payload + bytes(4),
    )
    found = ids(between)
    assert rule in found and "HU028" not in found


def test_the_gguf_rules_do_not_apply() -> None:
    found = {f.rule_id for f in scan_bytes(valid_file(), "m.safetensors").findings}
    assert not found & {"HU001", "HU015", "HU016", "HU204"}


def test_rule_ids_are_registered_in_the_structure_category() -> None:
    rules = {r.id: r for r in ALL_RULES}
    for number in range(21, 30):
        assert rules[f"HU0{number}"].category == "structure"


def test_header_only_parse_from_a_prefix() -> None:
    data = build(TWO, bytes(20)) + bytes(5000)
    header = 8 + struct.unpack_from("<Q", data)[0]
    source = PrefixSource(data[: header - 1], len(data))
    with pytest.raises(NeedMoreData):
        parse_any_source(source, None, "m.safetensors")
    parsed = parse_safetensors(PrefixSource(data[:header], len(data)), None, "m.safetensors")
    assert parsed.complete and len(parsed.tensors) == 2


def test_random_mutations_never_crash() -> None:
    rng = random.Random(2024)
    base = build(
        {**OK_HEADER, "c": {"dtype": "F16", "shape": [3], "data_offsets": [20, 26]}},
        bytes(range(26)) + b"tail",
    )
    for _ in range(3000):
        data = bytearray(base)
        for _ in range(rng.randint(1, 8)):
            data[rng.randrange(len(data))] = rng.choice(
                [rng.randrange(256), 0x22, 0x7B, 0x7D, 0x2C]
            )
        if rng.random() < 0.3:
            data = data[: rng.randrange(len(data) + 1)]
        result = scan_bytes(bytes(data), "m.safetensors")
        assert result.gguf.size == len(data)


def test_random_headers_never_crash() -> None:
    rng = random.Random(7)
    dtypes = [*DTYPE_BITS, "nope", 5, None]
    for _ in range(1500):
        header: dict = {}
        for index in range(rng.randint(0, 5)):
            header[f"t{index}"] = {
                "dtype": rng.choice(dtypes),
                "shape": [rng.choice([0, 1, 3, 2**40, -2, 1.5]) for _ in range(rng.randint(0, 3))],
                "data_offsets": [rng.randint(0, 40), rng.randint(0, 40)][: rng.randint(1, 2)],
            }
        data = build(header, bytes(rng.randint(0, 50)))
        scan_bytes(data, "m.safetensors")


def test_cli_local_file_and_directory(tmp_path, capsys) -> None:
    (tmp_path / "ok.safetensors").write_bytes(valid_file())
    (tmp_path / "bad.safetensors").write_bytes(build(TWO, bytes(20) + b"tail"))
    assert main(["scan", str(tmp_path / "ok.safetensors")]) == EXIT_OK
    capsys.readouterr()
    assert main(["scan", "--format", "json", str(tmp_path)]) == EXIT_FINDINGS
    doc = json.loads(capsys.readouterr().out)
    assert [f["path"].rsplit("/", 1)[1] for f in doc["files"]] == [
        "bad.safetensors",
        "ok.safetensors",
    ]
    assert doc["files"][0]["findings"][0]["rule_id"] == "HU029"


def test_cli_by_magic_finds_a_renamed_safetensors(tmp_path, capsys) -> None:
    (tmp_path / "weights.bin").write_bytes(valid_file())
    (tmp_path / "other.bin").write_bytes(b"hello world, not a model")
    assert main(["scan", "--format", "json", "--by-magic", str(tmp_path)]) == EXIT_OK
    doc = json.loads(capsys.readouterr().out)
    assert [f["path"].rsplit("/", 1)[1] for f in doc["files"]] == ["weights.bin"]


def test_cli_inspect_shows_the_format(tmp_path, capsys) -> None:
    path = tmp_path / "m.safetensors"
    path.write_bytes(valid_file())
    assert main(["inspect", str(path)]) == EXIT_OK
    out = capsys.readouterr().out
    assert "format:   safetensors" in out
    assert "tensors:  2" in out
    assert "tensor types: 1 x F32, 1 x U8" in out
    assert "findings: 0" in out


def test_diff_says_it_is_not_a_gguf(tmp_path, capsys) -> None:
    path = tmp_path / "m.safetensors"
    path.write_bytes(valid_file())
    code = main(["diff", str(path), str(path)])
    assert code != EXIT_OK
    assert "safetensors file" in capsys.readouterr().err


def test_hf_cache_scans_safetensors(tmp_path, monkeypatch, capsys) -> None:
    cache = tmp_path / "hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    commit = "a" * 40
    hf_repo(cache, "org", "repo", commit, {"model.safetensors": valid_file(), "config.json": b"{}"})
    assert main(["scan", "--format", "json", "hf-cache://"]) == EXIT_OK
    doc = json.loads(capsys.readouterr().out)
    assert [f["path"] for f in doc["files"]] == ["hf-cache://org/repo@aaaaaaa/model.safetensors"]


SHARDS = {
    f"model-0000{i}-of-00003.safetensors": build(
        {"t": {"dtype": "U8", "shape": [i], "data_offsets": [0, i]}}, bytes(i)
    )
    for i in (1, 2, 3)
}


def test_remote_repo_with_shards_reads_only_the_header(server, capsys) -> None:
    big = build(
        {"w": {"dtype": "U8", "shape": [3 << 20], "data_offsets": [0, 3 << 20]}}, bytes(3 << 20)
    )
    server.add_repo("org", "repo", {**SHARDS, "big.safetensors": big, "config.json": b"{}"})
    assert main(["scan", "--format", "json", "hf://org/repo"]) == EXIT_OK
    doc = json.loads(capsys.readouterr().out)
    assert [f["path"].rsplit("/", 1)[1] for f in doc["files"]] == sorted(
        [*SHARDS, "big.safetensors"]
    )
    assert main(["scan", "hf://org/repo/big.safetensors"]) == EXIT_OK
    assert "fetched 1.0 MB of 3.1 MB" in capsys.readouterr().out


def test_remote_glob_and_findings_match_a_local_scan(server, capsys, tmp_path) -> None:
    data = build(TWO, bytes(20) + b"tail" * 8)
    server.add_repo(
        "org", "repo", {"model-00001-of-00002.safetensors": data, "x.safetensors": data}
    )
    assert (
        main(["scan", "--format", "json", "hf://org/repo/model-*-of-*.safetensors"])
        == EXIT_FINDINGS
    )
    doc = json.loads(capsys.readouterr().out)
    assert len(doc["files"]) == 1
    remote = [(f["rule_id"], f["message"]) for f in doc["files"][0]["findings"]]
    assert remote == [(f.rule_id, f.message) for f in scan_bytes(data, "x.safetensors").findings]


def test_remote_trailing_script_is_inspected(server, capsys) -> None:
    server.files["m.safetensors"] = build(TWO, bytes(20) + payloads.shell_script())
    code = main(["scan", "--format", "json", server.url("/files/m.safetensors")])
    doc = json.loads(capsys.readouterr().out)
    rules = [f["rule_id"] for f in doc["files"][0]["findings"]]
    assert code == EXIT_FINDINGS and "HU703" in rules and "HU029" not in rules

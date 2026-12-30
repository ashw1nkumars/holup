"""`holup bom --format spdx`: SPDX 3.0.1 with the AI profile, validated against the vendored
JSON schema, carrying the same facts as the CycloneDX output."""

import hashlib
import json
from pathlib import Path

from gguf_writer import build, s
from holup.cli import EXIT_OK, EXIT_USAGE, main
from holup.engine import scan_bytes
from report_schemas import spdx3_errors
from test_bom import FULL, MINIMAL, hub

SPDX_ID = "https://spdx.org/spdxdocs/"


def spdx(capsys, *argv: str, code: int = EXIT_OK) -> dict:
    assert main(["bom", "--format", "spdx", *argv]) == code
    document = json.loads(capsys.readouterr().out)
    assert spdx3_errors(document) == []
    return document


def write(tmp_path: Path, name: str, data: bytes) -> str:
    path = tmp_path / name
    path.write_bytes(data)
    return str(path)


def graph(document: dict) -> dict[str, dict]:
    return {e.get("spdxId") or e["@id"]: e for e in document["@graph"]}


def of_type(document: dict, kind: str) -> list[dict]:
    return [e for e in document["@graph"] if e["type"] == kind]


def properties(element: dict) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for extension in element["extension"]:
        for entry in extension["extension_cdxProperty"]:
            found.setdefault(entry["extension_cdxPropName"], []).append(
                entry["extension_cdxPropValue"]
            )
    return found


def test_the_vendored_schema_rejects_a_broken_document(tmp_path, capsys) -> None:
    document = spdx(capsys, write(tmp_path, "m.gguf", FULL))
    (package,) = of_type(document, "ai_AIPackage")[:1]
    package["software_primaryPurpose"] = "not-a-purpose"
    assert spdx3_errors(document)
    document["@context"] = "https://example.com/other"
    assert spdx3_errors(document)


def test_envelope_and_document(tmp_path, capsys) -> None:
    document = spdx(capsys, write(tmp_path, "m.gguf", FULL))
    assert document["@context"] == "https://spdx.org/rdf/3.0.1/spdx-context.jsonld"
    (info,) = of_type(document, "CreationInfo")
    assert info["specVersion"] == "3.0.1" and info["created"].endswith("Z")
    (doc,) = of_type(document, "SpdxDocument")
    assert doc["spdxId"].startswith(SPDX_ID) and "ai" in doc["profileConformance"]
    ids = graph(document)
    assert all(ref in ids for ref in doc["element"] + doc["rootElement"])
    assert doc["rootElement"] == [e["spdxId"] for e in of_type(document, "ai_AIPackage")[:1]]
    assert ids[info["createdUsing"][0]]["name"].startswith("holup ")
    assert ids[doc["dataLicense"]]["simplelicensing_licenseExpression"] == "CC0-1.0"


def test_every_fact_of_the_cyclonedx_component(tmp_path, capsys) -> None:
    path = write(tmp_path, "m.gguf", FULL)
    document = spdx(capsys, path, "--hash")
    ids = graph(document)
    (package,) = [e for e in of_type(document, "ai_AIPackage") if "/base-" not in e["spdxId"]]
    assert package["name"] == "Tiny Chat" and package["software_packageVersion"] == "v2"
    assert package["description"] == "A tiny model"
    assert package["software_primaryPurpose"] == "model"
    assert (
        ids[package["suppliedBy"]]["name"] == "Acme"
        and ids[package["suppliedBy"]]["type"] == "Organization"
    )
    assert [ids[a]["name"] for a in package["originatedBy"]] == ["Ada"]
    assert package["ai_typeOfModel"] == ["llama"]
    assert package["verifiedUsing"] == [
        {"type": "Hash", "algorithm": "sha256", "hashValue": hashlib.sha256(FULL).hexdigest()}
    ]
    refs = {(r["externalRefType"], r["locator"][0]) for r in package["externalRef"]}
    assert ("vcs", "https://example.com/acme/tiny") in refs
    assert ("license", "https://example.com/LICENSE") in refs
    assert ("altWebPage", "https://example.com/tiny") in refs
    props = properties(package)
    assert props["holup:quantization"] == ["Q4_K_M"] and props["holup:tensor-count"] == ["2"]
    assert props["holup:publisher"] == ["Quant Co"] and props["holup:tag"] == ["chat", "tiny"]
    assert props["holup:scan-scope"] == ["header and tensor table only; tensor data not read"]
    assert (
        props["holup:findings-total"] == [str(len(scan_bytes(FULL).findings))]
        and "holup:header-sha256" in props
    )
    assert "holup:chat-template-sha256" in props and "holup:chat-template-sha256:tool" in props


def test_license_base_models_and_datasets_are_relationships(tmp_path, capsys) -> None:
    document = spdx(capsys, write(tmp_path, "m.gguf", FULL))
    ids = graph(document)
    package = of_type(document, "ai_AIPackage")[0]
    relations = {r["relationshipType"]: r for r in of_type(document, "Relationship")}
    assert set(relations) == {"hasDeclaredLicense", "descendantOf", "trainedOn"}
    for relation in relations.values():
        assert relation["from"] == package["spdxId"] and relation["completeness"] == "complete"
    (license_id,) = relations["hasDeclaredLicense"]["to"]
    assert ids[license_id]["simplelicensing_licenseExpression"] == "Apache-2.0"
    bases = [ids[b] for b in relations["descendantOf"]["to"]]
    assert [(b["type"], b["name"]) for b in bases] == [
        ("ai_AIPackage", "Base A"),
        ("ai_AIPackage", "Base B"),
    ]
    assert (
        ids[bases[0]["suppliedBy"]]["name"] == "Org A"
        and bases[1]["software_packageVersion"] == "3"
    )
    assert bases[0]["externalRef"][0]["locator"] == ["https://huggingface.co/orga/base-a"]
    (data,) = [ids[d] for d in relations["trainedOn"]["to"]]
    assert data["type"] == "dataset_DatasetPackage" and data["name"] == "Corpus"
    assert data["software_downloadLocation"] == "https://example.com/corpus"


def test_a_file_with_few_keys_gets_only_what_it_declares(tmp_path, capsys) -> None:
    document = spdx(capsys, write(tmp_path, "min.gguf", MINIMAL))
    (package,) = of_type(document, "ai_AIPackage")
    assert package["name"] == "min.gguf"
    for key in ("suppliedBy", "originatedBy", "verifiedUsing", "externalRef", "description"):
        assert key not in package
    assert of_type(document, "Relationship") == [] and of_type(document, "Organization") == []


def test_a_license_that_is_not_an_spdx_id_becomes_a_license_ref(tmp_path, capsys) -> None:
    data = build(
        [
            ("general.architecture", s("llama")),
            ("general.license", s("gemma")),
            ("general.license.name", s("Gemma Terms of Use")),
            ("general.license.link", s("https://ai.google.dev/gemma/terms")),
        ]
    )
    document = spdx(capsys, write(tmp_path, "g.gguf", data))
    (expression,) = of_type(document, "simplelicensing_LicenseExpression")[:1]
    assert expression["simplelicensing_licenseExpression"] == "LicenseRef-Gemma-Terms-of-Use"
    assert expression["name"] == "Gemma Terms of Use"
    assert expression["simplelicensing_customIdToUri"] == [
        {
            "type": "DictionaryEntry",
            "key": "LicenseRef-Gemma-Terms-of-Use",
            "value": "https://ai.google.dev/gemma/terms",
        }
    ]


def test_a_directory_gives_one_package_per_file_with_unique_ids(tmp_path, capsys) -> None:
    write(tmp_path, "a.gguf", FULL)
    write(tmp_path, "b.gguf", FULL)
    write(tmp_path, "c.gguf", MINIMAL)
    document = spdx(capsys, str(tmp_path))
    packages = [e for e in of_type(document, "ai_AIPackage") if "/base-" not in e["spdxId"]]
    assert len(packages) == 3
    spdx_ids = [e["spdxId"] for e in document["@graph"] if "spdxId" in e]
    assert len(spdx_ids) == len(set(spdx_ids))
    (doc,) = of_type(document, "SpdxDocument")
    assert doc["rootElement"] == [p["spdxId"] for p in packages]
    assert len(of_type(document, "Organization")) == 2  # Acme and Org A, shared across files


def test_agents_are_shared_between_packages(tmp_path, capsys) -> None:
    write(tmp_path, "a.gguf", FULL)
    write(tmp_path, "b.gguf", FULL)
    document = spdx(capsys, str(tmp_path))
    assert [a["name"] for a in of_type(document, "Organization")] == ["Acme", "Org A"]


def test_the_default_format_is_still_cyclonedx(tmp_path, capsys) -> None:
    assert main(["bom", write(tmp_path, "m.gguf", FULL)]) == EXIT_OK
    assert json.loads(capsys.readouterr().out)["bomFormat"] == "CycloneDX"
    assert main(["bom", "--format", "yaml", write(tmp_path, "m.gguf", FULL)]) == EXIT_USAGE
    capsys.readouterr()


def test_hostile_strings_stay_data(tmp_path, capsys) -> None:
    hostile = "\x00\x07\u202e<script>[x](http://e)\n\ud800 `\u2028"
    data = build(
        [
            ("general.architecture", s("llama")),
            ("general.name", s(hostile.encode("utf-8", "surrogatepass"))),
            ("general.organization", s("Evil\nOrg")),
            ("general.author", s("A" * 5000)),
            ("general.license", s(hostile.encode("utf-8", "surrogatepass"))),
            ("general.description", s("</div>\r\n" + hostile.replace("\ud800", ""))),
        ]
    )
    document = spdx(capsys, write(tmp_path, "h.gguf", data))
    text = json.dumps(document)
    assert "\n" not in json.dumps(document, indent=None)
    assert "\u202e" not in text and "\x00" not in text  # json.dumps escapes them
    (package,) = of_type(document, "ai_AIPackage")[:1]
    assert package["name"].startswith("\x00") or package["name"]
    assert (
        main(
            [
                "bom",
                "--format",
                "spdx",
                "--output",
                str(tmp_path / "o.json"),
                str(tmp_path / "h.gguf"),
            ]
        )
        == EXIT_OK
    )
    capsys.readouterr()
    assert spdx3_errors(json.loads((tmp_path / "o.json").read_text(encoding="utf-8"))) == []


def test_findings_are_counted_in_the_properties(tmp_path, capsys) -> None:
    data = build(
        [("general.architecture", s("llama")), ("general.description", s("https://x.invalid/"))]
    )
    package = of_type(spdx(capsys, write(tmp_path, "u.gguf", data)), "ai_AIPackage")[0]
    assert properties(package)["holup:findings-medium"] == ["1"]
    assert len(scan_bytes(data).findings) == 1


def test_errors_exit_2_and_good_files_are_still_described(tmp_path, capsys) -> None:
    good = write(tmp_path, "g.gguf", FULL)
    bad = write(tmp_path, "bad.gguf", b"not a model at all")
    document = spdx(capsys, good, bad, code=EXIT_USAGE)
    assert len(of_type(document, "ai_AIPackage")) >= 1


def test_hf_target_carries_the_hub_hash_and_download_location(server, capsys) -> None:
    hub(server, {"m-Q4.gguf": FULL, "other.gguf": MINIMAL})
    document = spdx(capsys, "hf://org/repo/m-Q4.gguf")
    (package,) = [e for e in of_type(document, "ai_AIPackage") if "/base-" not in e["spdxId"]]
    assert package["verifiedUsing"][0]["hashValue"] == hashlib.sha256(FULL).hexdigest()
    assert package["software_downloadLocation"] == f"{server.base}/org/repo/resolve/main/m-Q4.gguf"
    assert properties(package)["holup:hub-repo"] == ["org/repo"]

"""`holup lineage` and HU216 to HU219: the base-model chain from the model cards."""

import json

import pytest

from cdx_schema import schema_errors
from gguf_writer import STR, U32, arr, build, s
from holup.cli import main
from holup.licenses import license_class, license_keys
from holup.lineage import _clash
from report_schemas import spdx3_errors


def gguf(base=(), license=None) -> bytes:
    meta = [("general.architecture", s("llama")), ("general.name", s("Tiny Chat"))]
    meta.append(("tokenizer.ggml.tokens", arr(STR, ["<s>", "a"])))
    if license is not None:
        meta.append(("general.license", s(license)))
    if base:
        meta.append(("general.base_model.count", (U32, len(base))))
    for i, url in enumerate(base):
        meta.append((f"general.base_model.{i}.repo_url", s(url)))
    return build(meta)


def card(server, repo: str, bases=(), relation=None, license=None, name=None, gated=False) -> None:
    data: dict = {}
    if license:
        data["license"] = license
    if name:
        data["license_name"] = name
    if bases:
        data["base_model"] = list(bases) if len(bases) > 1 else bases[0]
    if relation:
        data["base_model_relation"] = relation
    server.cards[repo] = json.dumps({"cardData": data, "gated": gated}).encode()


def quant(server, repo="M-GGUF", parent="Org/Tuned") -> str:
    server.add_repo("quant", repo, {"m.gguf": gguf([f"{server.base}/{parent}"], "apache-2.0")})
    card(server, f"quant/{repo}", [parent], "quantized", "apache-2.0")
    return f"hf://quant/{repo}/m.gguf"


def run(capsys, *argv: str) -> tuple[int, str, str]:
    code = main(list(argv))
    out = capsys.readouterr()
    return code, out.out, out.err


def lineage(capsys, *argv: str) -> dict:
    code, out, _ = run(capsys, "lineage", "--format", "json", *argv)
    assert code == 0
    return json.loads(out)["lineages"][0]


def hits(server, repo: str) -> int:
    return len([h for h in server.hits if h.path == f"/api/models/{repo}"])


def chain(node: dict) -> list[str]:
    parents = node["base_models"]
    return [node["repo"]] + (chain(parents[0]) if parents else [])


def rule_ids(doc: dict) -> list[str]:
    return [f["rule_id"] for f in doc["findings"]]


# --- the chain ---------------------------------------------------------------------------------


def test_a_quant_of_a_fine_tune_of_a_base(server, capsys) -> None:
    target = quant(server)
    card(server, "Org/Tuned", ["Meta/Base"], "finetune", "Apache-2.0")
    card(server, "Meta/Base", license="apache-2.0")
    doc = lineage(capsys, target)
    assert chain(doc["root"]) == ["quant/M-GGUF", "Org/Tuned", "Meta/Base"]
    assert doc["depth"] == 2 and doc["nodes"] == 3
    tuned = doc["root"]["base_models"][0]
    assert tuned["relation"] == "quantized" and tuned["license_keys"] == ["apache-2.0"]
    base = tuned["base_models"][0]
    assert base["relation"] == "finetune" and base["base_models"] == []
    assert doc["findings"] == []


def test_text_output_is_a_tree(server, capsys) -> None:
    target = quant(server)
    card(server, "Org/Tuned", ["Meta/Base"], "finetune", "apache-2.0")
    card(server, "Meta/Base", license="llama3.1", gated=True)
    _, out, _ = run(capsys, "lineage", target)
    assert "quant/M-GGUF  license apache-2.0" in out
    assert "`-- quantized: Org/Tuned  license apache-2.0" in out
    assert "    `-- finetune: Meta/Base  license llama3.1 [gated]" in out


def test_the_relation_comes_from_the_hub_tag_when_the_card_has_none(server, capsys) -> None:
    target = quant(server)
    server.cards["Org/Tuned"] = json.dumps(
        {"cardData": {"license": "mit"}, "tags": ["base_model:adapter:Meta/Base"]}
    ).encode()
    card(server, "Meta/Base", license="mit")
    doc = lineage(capsys, target)
    assert doc["root"]["base_models"][0]["base_models"][0]["relation"] == "adapter"


def test_a_merge_is_a_tree_and_a_diamond_is_fetched_once(server, capsys) -> None:
    target = quant(server, parent="Org/Merged")
    card(server, "Org/Merged", ["Org/A", "Org/B"], "merge", "apache-2.0")
    card(server, "Org/A", ["Meta/Base"], "finetune", "apache-2.0")
    card(server, "Org/B", ["Meta/Base"], "finetune", "apache-2.0")
    card(server, "Meta/Base", license="apache-2.0")
    doc = lineage(capsys, target)
    merged = doc["root"]["base_models"][0]
    assert [p["repo"] for p in merged["base_models"]] == ["Org/A", "Org/B"]
    assert {p["relation"] for p in merged["base_models"]} == {"merge"}
    assert [p["base_models"][0]["repo"] for p in merged["base_models"]] == ["Meta/Base"] * 2
    assert hits(server, "Meta/Base") == 1
    assert doc["card_requests"] == 5 and doc["nodes"] == 6  # Base is listed twice, fetched once
    first, second = (p["base_models"][0] for p in merged["base_models"])
    assert (first["repeat"], second["repeat"]) == (False, True) and second["base_models"] == []
    _, out, _ = run(capsys, "lineage", target)
    assert out.count("Meta/Base") == 2 and "[ancestors listed above]" not in out  # no parents
    assert doc["findings"] == []


def test_the_file_metadata_base_that_is_also_an_ancestor_is_not_listed_twice(
    server, capsys
) -> None:
    server.add_repo("quant", "M-GGUF", {"m.gguf": gguf([f"{server.base}/Meta/Base"], "mit")})
    card(server, "quant/M-GGUF", ["Org/Tuned"], "quantized", "mit")
    card(server, "Org/Tuned", ["Meta/Base"], "finetune", "mit")
    card(server, "Meta/Base", license="mit")
    doc = lineage(capsys, "hf://quant/M-GGUF/m.gguf")
    assert [p["repo"] for p in doc["root"]["base_models"]] == ["Org/Tuned"]
    assert any("also an ancestor" in n for n in doc["notes"])


def test_a_local_file_needs_online_or_upstream(server, tmp_path, capsys) -> None:
    path = tmp_path / "m.gguf"
    path.write_bytes(gguf([f"{server.base}/Org/Tuned"], "apache-2.0"))
    card(server, "Org/Tuned", ["Meta/Base"], "finetune", "apache-2.0")
    card(server, "Meta/Base", license="apache-2.0")
    code, _, err = run(capsys, "lineage", str(path))
    assert code == 2 and "--online" in err and not server.hits
    doc = lineage(capsys, str(path), "--online")
    assert chain(doc["root"]) == ["Tiny Chat", "Org/Tuned", "Meta/Base"]
    assert doc["root"]["license"] == "apache-2.0"
    other = lineage(capsys, str(path), "--upstream", "hf://Meta/Base")
    assert chain(other["root"]) == ["Tiny Chat", "Meta/Base"]


# --- limits ------------------------------------------------------------------------------------


def long_chain(server, length: int) -> str:
    target = quant(server, parent="Org/M0")
    for i in range(length):
        parents = [f"Org/M{i + 1}"] if i + 1 < length else []
        card(server, f"Org/M{i}", parents, "finetune", "apache-2.0")
    return target


def test_depth_is_bounded(server, capsys) -> None:
    target = long_chain(server, 8)
    doc = lineage(capsys, target, "--max-depth", "3")
    assert chain(doc["root"]) == ["quant/M-GGUF", "Org/M0", "Org/M1", "Org/M2"]
    assert doc["depth"] == 3 and "depth limit of 3" in " ".join(doc["notes"])
    assert hits(server, "Org/M3") == 0


def test_requests_are_bounded_and_the_rest_is_skipped_not_reported_missing(server, capsys) -> None:
    target = long_chain(server, 8)
    doc = lineage(capsys, target, "--max-requests", "3")
    # the repository's own card and two ancestors; the third is not fetched
    leaf = doc["root"]["base_models"][0]["base_models"][0]["base_models"][0]
    assert leaf["status"] == "skipped" and "card limit of 3" in leaf["detail"]
    assert "HU218" not in rule_ids(doc)


def test_a_rate_limit_stops_the_walk(server, capsys) -> None:
    target = long_chain(server, 4)
    server.card_status["Org/M1"] = 429
    doc = lineage(capsys, target)
    assert hits(server, "Org/M2") == 0
    assert any("rate limited" in n for n in doc["notes"])


def test_each_card_is_fetched_once_across_targets(server, capsys) -> None:
    quant(server, "A-GGUF")
    quant(server, "B-GGUF")
    card(server, "Org/Tuned", license="mit")
    code, out, _ = run(
        capsys, "lineage", "hf://quant/A-GGUF", "hf://quant/B-GGUF", "--format", "json"
    )
    assert code == 0 and len(json.loads(out)["lineages"]) == 2
    assert hits(server, "Org/Tuned") == 1


# --- HU217: cycles -----------------------------------------------------------------------------


def test_a_cycle_ends_the_walk_and_is_reported(server, capsys) -> None:
    target = quant(server, parent="Org/A")
    card(server, "Org/A", ["Org/B"], "finetune", "mit")
    card(server, "Org/B", ["Org/a"], "finetune", "mit")  # the Hub ignores case
    doc = lineage(capsys, target)
    ids = rule_ids(doc)
    assert ids == ["HU217"]
    leaf = doc["root"]["base_models"][0]["base_models"][0]["base_models"][0]
    assert leaf["status"] == "cycle" and leaf["base_models"] == []
    assert "Org/A -> Org/B -> Org/a" in doc["findings"][0]["message"]


def test_a_model_that_names_itself_as_its_base(server, capsys) -> None:
    target = quant(server, parent="Org/A")
    card(server, "Org/A", ["Org/A"], "finetune", "mit")
    assert rule_ids(lineage(capsys, target)) == ["HU217"]


# --- HU218: chains that cannot be resolved -----------------------------------------------------


@pytest.mark.parametrize(
    ("status", "word", "severity"),
    [(401, "access denied", "info"), (404, "not found", "low"), (500, "unavailable", "info")],
)
def test_an_ancestor_that_cannot_be_read(server, capsys, status, word, severity) -> None:
    target = quant(server)
    card(server, "Org/Tuned", ["Meta/Base"], "finetune", "apache-2.0")
    server.card_status["Meta/Base"] = status
    doc = lineage(capsys, target)
    (finding,) = doc["findings"]
    assert finding["rule_id"] == "HU218" and finding["severity"] == severity
    assert "Meta/Base" in finding["message"] and word in finding["message"]
    assert doc["root"]["base_models"][0]["base_models"][0]["status"] in (
        "gated",
        "missing",
        "unavailable",
    )


def test_a_gated_ancestor_whose_card_is_public_is_followed(server, capsys) -> None:
    target = quant(server)
    card(server, "Org/Tuned", ["Meta/Base"], "finetune", "apache-2.0")
    card(server, "Meta/Base", ["Meta/Root"], license="llama3.1", gated=True)
    card(server, "Meta/Root", license="llama3.1")
    doc = lineage(capsys, target)
    base = doc["root"]["base_models"][0]["base_models"][0]
    assert (
        base["gated"] and base["status"] == "ok" and base["base_models"][0]["repo"] == "Meta/Root"
    )
    assert "HU218" not in rule_ids(doc)


def test_unreadable_ancestors_are_one_finding(server, capsys) -> None:
    target = quant(server, parent="Org/Merged")
    names = [f"Org/P{i}" for i in range(7)]
    card(server, "Org/Merged", names, "merge", "apache-2.0")
    doc = lineage(capsys, target)
    assert rule_ids(doc) == ["HU218"]
    assert (
        "7 ancestor cards" in doc["findings"][0]["message"]
        and "and 2 more" in doc["findings"][0]["message"]
    )


# --- HU216: licenses loosened up the chain -----------------------------------------------------


def test_a_license_that_loosens_between_ancestors(server, capsys) -> None:
    target = quant(server)
    card(server, "Org/Tuned", ["Org/Mid"], "finetune", "apache-2.0")
    card(server, "Org/Mid", ["Meta/Base"], "finetune", "mit")
    card(server, "Meta/Base", license="llama3.1")
    doc = lineage(capsys, target)
    (finding,) = doc["findings"]
    assert finding["rule_id"] == "HU216" and finding["severity"] == "medium"
    assert "Org/Mid is mit but its ancestor Meta/Base (llama3.1)" in finding["message"]


def test_the_file_against_its_direct_base_is_left_to_hu212(server, capsys) -> None:
    target = quant(server)
    card(server, "Org/Tuned", license="llama3.1")
    assert lineage(capsys, target)["findings"] == []


def test_a_license_gap_does_not_hide_a_loosened_chain(server, capsys) -> None:
    target = quant(server)
    card(server, "Org/Tuned", ["Org/Mid"], "finetune", "apache-2.0")
    card(server, "Org/Mid", ["Meta/Base"], "finetune")  # states no license
    card(server, "Meta/Base", license="other", name="Gemma Terms of Use")
    (finding,) = lineage(capsys, target)["findings"]
    assert finding["rule_id"] == "HU216"
    assert (
        "Org/Tuned is apache-2.0 but its ancestor Meta/Base (other (Gemma Terms of Use))"
        in finding["message"]
    )
    assert "through Org/Mid" in finding["message"]


@pytest.mark.parametrize(
    ("child", "parent"),
    [
        ("apache-2.0", "mit"),
        ("llama3.1", "apache-2.0"),  # tightening is fine
        ("mit", "openmdw-1.1"),  # a permissive license for models
        ("apache-2.0", "Apache License 2.0"),
    ],
)
def test_no_hu216_for_compatible_chains(server, capsys, child, parent) -> None:
    target = quant(server)
    card(server, "Org/Tuned", ["Org/Mid"], "finetune", child)
    card(server, "Org/Mid", ["Meta/Base"], "finetune", child)
    card(server, "Meta/Base", license=parent)
    assert lineage(capsys, target)["findings"] == []


# --- HU219: merges -----------------------------------------------------------------------------


def merge(server, one, two) -> str:
    target = quant(server, parent="Org/Merged")
    card(server, "Org/Merged", ["Org/A", "Org/B"], "merge", "other")
    card(server, "Org/A", license=one)
    card(server, "Org/B", license=two)
    return target


def test_a_merge_of_copyleft_and_a_restricted_license(server, capsys) -> None:
    doc = lineage(capsys, merge(server, "gpl-3.0", "llama3.1"))
    (finding,) = doc["findings"]
    assert finding["rule_id"] == "HU219" and finding["severity"] == "low"
    assert "Org/A (gpl-3.0) and Org/B (llama3.1)" in finding["message"]


@pytest.mark.parametrize(
    ("one", "two"),
    [
        ("llama3", "llama3.1"),
        ("apache-2.0", "llama3.1"),
        ("mit", "gpl-3.0"),
        ("gemma", "gemma"),
        ("llama3.1", "other"),
    ],
)
def test_merges_that_are_fine(server, capsys, one, two) -> None:
    assert lineage(capsys, merge(server, one, two))["findings"] == []


def test_a_merge_of_two_different_custom_licenses(server, capsys) -> None:
    assert rule_ids(lineage(capsys, merge(server, "gemma", "llama3.1"))) == ["HU219"]


def test_several_loosened_ancestors_are_one_finding(server, capsys) -> None:
    target = quant(server)
    card(server, "Org/Tuned", ["Meta/A", "Meta/B"], "merge", "apache-2.0")
    card(server, "Meta/A", license="llama3.1")
    card(server, "Meta/B", license="cc-by-nc-4.0")
    # the file's own repository is the child here, and its parent Org/Tuned is the merge
    card(server, "quant/M-GGUF", ["Org/Tuned"], "quantized", "apache-2.0")
    doc = lineage(capsys, target)
    assert rule_ids(doc) == ["HU216", "HU219"]  # the two parents also clash with each other
    assert (
        "Org/Tuned is apache-2.0 but its ancestors Meta/A (llama3.1), Meta/B (cc-by-nc-4.0)"
        in doc["findings"][0]["message"]
    )


def test_rail_licenses_are_one_family(server, capsys) -> None:
    assert lineage(capsys, merge(server, "creativeml-openrail-m", "openrail++"))["findings"] == []


def test_clash_is_symmetric_on_the_license_classes() -> None:
    gpl, llama, nc = (license_keys(x) for x in ("gpl-3.0", "llama3.1", "cc-by-nc-4.0"))
    assert _clash(gpl, llama) and _clash(llama, gpl) and _clash(llama, nc)
    assert not _clash(nc, nc)
    assert license_class("polyform-small-business-1.0.0") == "restricted"
    assert license_class("openmdw-1.1") == "permissive"


# --- scan, inspect and the BOMs ----------------------------------------------------------------


def test_scan_reports_the_chain_rules_for_hf_targets_only(server, tmp_path, capsys) -> None:
    target = quant(server)
    card(server, "Org/Tuned", ["Org/Mid"], "finetune", "apache-2.0")
    card(server, "Org/Mid", ["Meta/Base"], "finetune", "mit")
    card(server, "Meta/Base", license="llama3.1")
    _, out, _ = run(capsys, "scan", "--format", "json", target)
    found = [f["rule_id"] for f in json.loads(out)["files"][0]["findings"]]
    assert "HU216" in found
    path = tmp_path / "m.gguf"
    path.write_bytes(gguf([f"{server.base}/Org/Tuned"], "apache-2.0"))
    before = len(server.hits)
    _, out, _ = run(capsys, "scan", "--format", "json", str(path))
    assert len(server.hits) == before  # offline: no card is read
    assert not {f["rule_id"] for f in json.loads(out)["files"][0]["findings"]} & {"HU216"}
    _, out, _ = run(capsys, "scan", "--format", "json", "--online", str(path))
    assert "HU216" in [f["rule_id"] for f in json.loads(out)["files"][0]["findings"]]


def bom_chain(server) -> str:
    target = quant(server)
    card(server, "Org/Tuned", ["Meta/Base"], "finetune", "apache-2.0")
    card(server, "Meta/Base", license="llama3.1")
    return target


def test_cyclonedx_carries_the_whole_ancestry(server, capsys) -> None:
    code, out, _ = run(capsys, "bom", bom_chain(server))
    document = json.loads(out)
    assert code == 0 and schema_errors(document) == []
    (tuned,) = document["components"][0]["pedigree"]["ancestors"]
    assert tuned["name"].endswith("/Org/Tuned")  # named by the file's repo_url
    assert tuned["licenses"] == [{"license": {"id": "Apache-2.0"}}]
    (base,) = tuned["pedigree"]["ancestors"]
    assert base["name"] == "Meta/Base" and base["licenses"][0]["license"]["name"] == "llama3.1"
    names = {p["name"]: p["value"] for p in base["properties"]}
    assert names["holup:lineage-relation"] == "finetune"


def test_cyclonedx_without_a_walk_is_unchanged(tmp_path, capsys, server) -> None:
    path = tmp_path / "m.gguf"
    path.write_bytes(gguf([f"{server.base}/Org/Tuned"], "apache-2.0"))
    _, out, _ = run(capsys, "bom", str(path))
    (ancestor,) = json.loads(out)["components"][0]["pedigree"]["ancestors"]
    assert "pedigree" not in ancestor and not server.hits


def test_spdx_links_every_step_with_descendant_of(server, capsys) -> None:
    code, out, _ = run(capsys, "bom", "--format", "spdx", bom_chain(server))
    document = json.loads(out)
    assert code == 0 and spdx3_errors(document) == []
    graph = {e.get("spdxId"): e for e in document["@graph"]}
    packages = {
        e["name"].rsplit("/", 2)[-2:][0] + "/" + e["name"].rsplit("/", 1)[-1]
        if "://" in e["name"]
        else e["name"]: e["spdxId"]
        for e in graph.values()
        if e["type"] == "ai_AIPackage"
    }
    assert {"Org/Tuned", "Meta/Base"} <= packages.keys()
    edges = {
        (r["from"], t)
        for r in graph.values()
        if r["type"] == "Relationship" and r["relationshipType"] == "descendantOf"
        for t in r["to"]
    }
    assert (packages["Tiny Chat"], packages["Org/Tuned"]) in edges
    assert (packages["Org/Tuned"], packages["Meta/Base"]) in edges


def test_inspect_online_shows_the_tree(server, capsys) -> None:
    _, out, _ = run(capsys, "inspect", bom_chain(server))
    assert "base-model lineage:" in out
    assert "    `-- finetune: Meta/Base  license llama3.1" in out

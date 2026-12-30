import json

import pytest

from gguf_writer import STR, U32, arr, build, s
from holup.cardcheck import names_differ
from holup.cli import main
from holup.licenses import license_class, license_keys, licenses_agree


def gguf(license=None, name="Tiny Chat", base=(), license_name=None) -> bytes:
    meta = [("general.architecture", s("llama")), ("general.name", s(name))]
    meta.append(("tokenizer.ggml.tokens", arr(STR, ["<s>", "a"])))
    if license is not None:
        meta.append(("general.license", s(license)))
    if license_name is not None:
        meta.append(("general.license.name", s(license_name)))
    if base:
        meta.append(("general.base_model.count", (U32, len(base))))
    for i, url in enumerate(base):
        meta.append((f"general.base_model.{i}.repo_url", s(url)))
    return build(meta)


def card(server, repo: str, **data) -> None:
    gated = data.pop("gated", False)
    server.cards[repo] = json.dumps({"cardData": data, "gated": gated}).encode()


def run(capsys, *argv: str) -> tuple[int, str, str]:
    code = main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def ids(capsys, *argv: str) -> list[str]:
    _, out, _ = run(capsys, "scan", "--format", "json", *argv)
    return [f["rule_id"] for f in json.loads(out)["files"][0]["findings"]]


def findings(capsys, *argv: str) -> dict[str, dict]:
    _, out, _ = run(capsys, "scan", "--format", "json", *argv)
    return {f["rule_id"]: f for f in json.loads(out)["files"][0]["findings"]}


@pytest.fixture
def work(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


def quant(server, license, card_license, base_license, repo="M-GGUF", **extra) -> str:
    """A quant repo with a GGUF, its card and its base model's card on the fixture Hub."""
    base_url = f"{server.base}/Meta/Base"
    server.add_repo("quant", repo, {"m.gguf": gguf(license, base=[base_url], **extra)})
    card(server, f"quant/{repo}", license=card_license, base_model="Meta/Base")
    card(server, "Meta/Base", license=base_license)
    return f"hf://quant/{repo}/m.gguf"


# --- license names ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("one", "two"),
    [
        ("apache-2.0", "Apache-2.0"),
        ("Apache License 2.0", "apache-2.0"),
        ("GPL-3.0", "gpl-3.0-only"),
        ("llama3.1", "Llama 3.1 Community License Agreement"),
        ("MIT", "mit"),
    ],
)
def test_the_same_license_in_different_spellings(one, two) -> None:
    assert licenses_agree(license_keys(one), license_keys(two))


def test_other_resolves_through_the_license_name() -> None:
    assert license_keys("other", "Gemma Terms of Use") == license_keys("gemma")
    assert license_keys("other", "llama3.1") == license_keys("llama3.1")
    assert license_keys("other") == frozenset({"other"})
    assert license_keys("unknown") == frozenset()


def test_an_unnamed_custom_license_matches_other_custom_licenses_only() -> None:
    other = license_keys("other")
    assert licenses_agree(other, license_keys("llama3.1"))
    assert licenses_agree(other, license_keys("other", "my-own-license"))
    assert not licenses_agree(other, license_keys("apache-2.0"))
    assert not licenses_agree(license_keys("llama3"), license_keys("gemma"))


def test_spdx_expressions_and_lists_agree_on_any_shared_id() -> None:
    assert licenses_agree(license_keys("Apache-2.0 OR MIT"), license_keys(["mit"]))
    assert not licenses_agree(license_keys("Apache-2.0 OR MIT"), license_keys("gpl-3.0"))


def test_license_classes() -> None:
    kinds = {
        k: license_class(next(iter(license_keys(k))))
        for k in ("mit", "apache-2.0", "llama3.1", "gemma", "cc-by-nc-4.0", "gpl-3.0", "other")
    }
    assert kinds == {
        "mit": "permissive",
        "apache-2.0": "permissive",
        "llama3.1": "restricted",
        "gemma": "restricted",
        "cc-by-nc-4.0": "restricted",
        "gpl-3.0": "copyleft",
        "other": "restricted",
    }


def test_name_comparison_ignores_format_words() -> None:
    assert not names_differ("Qwen3 8B Instruct", "Qwen3-8B-GGUF")
    assert not names_differ("SmolLM2 135M Instruct", "SmolLM2-135M-Instruct-GGUF")
    assert names_differ("Mistral 7B", "llama-2-chat-GGUF")


# --- the rules --------------------------------------------------------------------------------


def test_matching_licenses_are_clean(server, capsys) -> None:
    target = quant(server, "apache-2.0", "apache-2.0", "apache-2.0", name="Tiny Chat")
    assert ids(capsys, target) == []


def test_gguf_license_differs_from_the_repo_card(server, capsys) -> None:
    found = findings(capsys, quant(server, "mit", "apache-2.0", "apache-2.0"))
    assert found["HU209"]["severity"] == "low"
    assert "mit" in found["HU209"]["message"] and "apache-2.0" in found["HU209"]["message"]
    assert set(found) == {"HU209"}


def test_gguf_claiming_more_than_its_card_is_medium(server, capsys) -> None:
    found = findings(capsys, quant(server, "mit", "llama3.1", "llama3.1"))
    assert found["HU209"]["severity"] == "medium"
    assert found["HU212"]["severity"] == "medium"


def test_card_license_differs_from_the_base_model(server, capsys) -> None:
    found = findings(capsys, quant(server, "mit", "mit", "cc-by-4.0"))
    assert found == {} or set(found) == {"HU210"}  # both are permissive and differ
    assert found["HU210"]["severity"] == "info"


def test_a_quantization_cannot_change_the_license(server, capsys) -> None:
    target = quant(server, "mit", "mit", "cc-by-nc-4.0")
    card(
        server,
        "quant/M-GGUF",
        license="mit",
        base_model="Meta/Base",
        base_model_relation="quantized",
    )
    found = findings(capsys, target)
    assert found["HU210"]["severity"] == "low"
    assert found["HU212"]["severity"] == "medium"


def test_permissive_claim_over_a_gated_custom_license(server, capsys) -> None:
    target = quant(server, "apache-2.0", "apache-2.0", "llama3.1")
    card(server, "Meta/Base", license="llama3.1", gated="manual")
    found = findings(capsys, target)
    assert found["HU212"]["severity"] == "medium"
    assert "gated" in found["HU212"]["message"] and "llama3.1" in found["HU212"]["message"]


def test_permissive_claim_over_a_copyleft_base(server, capsys) -> None:
    assert "HU212" in ids(capsys, quant(server, "mit", "mit", "gpl-3.0"))


def test_a_restrictive_claim_over_a_permissive_base_is_not_relicensing(server, capsys) -> None:
    assert "HU212" not in ids(capsys, quant(server, "llama3.1", "llama3.1", "apache-2.0"))


def test_family_names_and_other_with_a_name_do_not_mismatch(server, capsys) -> None:
    target = quant(server, "llama3.1", "other", "other", license_name="Llama 3.1 Community License")
    card(server, "quant/M-GGUF", license="other", license_name="llama3.1", base_model="Meta/Base")
    card(server, "Meta/Base", license="llama3.1")
    assert ids(capsys, target) == []


def test_other_without_a_name_matches_any_custom_license(server, capsys) -> None:
    assert ids(capsys, quant(server, "other", "gemma", "other")) == []


def test_other_against_a_permissive_license_is_a_mismatch(server, capsys) -> None:
    assert "HU209" in ids(capsys, quant(server, "other", "apache-2.0", "apache-2.0"))


def test_local_file_compares_with_the_base_model_when_online(server, work, capsys) -> None:
    card(server, "Meta/Base", license="llama3.1")
    path = work / "m.gguf"
    path.write_bytes(gguf("apache-2.0", base=[f"{server.base}/Meta/Base"]))
    found = findings(capsys, "--online", str(path))
    assert found["HU211"]["severity"] == "low"
    assert found["HU212"]["severity"] == "medium"
    assert "HU209" not in found


def test_local_file_with_upstream_flag(server, work, capsys) -> None:
    card(server, "Meta/Base", license="gpl-3.0")
    path = work / "m.gguf"
    path.write_bytes(gguf("mit"))
    assert "HU212" in ids(capsys, "--upstream", "hf://Meta/Base", str(path))


def test_default_local_scan_stays_offline(server, work, capsys) -> None:
    path = work / "m.gguf"
    path.write_bytes(gguf("mit", base=[f"{server.base}/Meta/Base"]))
    code, out, _ = run(capsys, "scan", "--format", "json", str(path))
    assert code == 0 and server.hits == []
    assert "card_check" not in json.loads(out)["files"][0]


def test_base_model_in_metadata_differs_from_the_card(server, capsys) -> None:
    target = quant(server, "mit", "mit", "mit")
    card(server, "quant/M-GGUF", license="mit", base_model="Other/Thing")
    found = findings(capsys, target)
    assert found["HU213"]["severity"] == "low"
    assert "Meta/Base" in found["HU213"]["message"] and "Other/Thing" in found["HU213"]["message"]


def test_base_model_listed_in_both_is_clean(server, capsys) -> None:
    target = quant(server, "mit", "mit", "mit")
    card(server, "quant/M-GGUF", license="mit", base_model=["x/y", "meta/base"])
    assert "HU213" not in ids(capsys, target)


def test_model_name_without_any_shared_word(server, capsys) -> None:
    found = findings(
        capsys, quant(server, "mit", "mit", "mit", repo="Tiny-Chat-GGUF", name="Zebra Crossing")
    )
    assert found["HU214"]["severity"] == "info"


def test_missing_gguf_license_is_reported_for_a_restrictive_card(server, capsys) -> None:
    found = findings(capsys, quant(server, None, "llama3.1", "llama3.1"))
    assert found["HU215"]["severity"] == "info"
    assert "llama3.1" in found["HU215"]["message"]


def test_missing_gguf_license_before_a_permissive_one_is_not_reported(server, capsys) -> None:
    assert ids(capsys, quant(server, None, "apache-2.0", "apache-2.0")) == []


def test_messages_show_the_license_as_written(server, capsys) -> None:
    target = quant(
        server, "other", "apache-2.0", "apache-2.0", license_name="nvidia-open-model-license"
    )
    assert "other (nvidia-open-model-license)" in findings(capsys, target)["HU209"]["message"]


def test_a_word_inside_the_squeezed_name_is_a_match() -> None:
    assert not names_differ("acestep-v15-xl-sftturbo50", "ACE-Step-1.5-GGUF")


def test_no_card_means_no_findings_and_no_warning(server, capsys) -> None:
    server.add_repo("quant", "M-GGUF", {"m.gguf": gguf("mit")})
    code, out, err = run(capsys, "scan", "hf://quant/M-GGUF/m.gguf")
    assert code == 0 and "HU2" not in out and err == ""


def test_a_card_is_fetched_once_for_a_repository_with_many_files(server, capsys) -> None:
    base_url = f"{server.base}/Meta/Base"
    files = {f"m{i}.gguf": gguf("mit", base=[base_url]) for i in range(3)}
    server.add_repo("quant", "M-GGUF", files)
    card(server, "quant/M-GGUF", license="mit", base_model="Meta/Base")
    card(server, "Meta/Base", license="mit")
    run(capsys, "scan", "hf://quant/M-GGUF")
    assert (
        len(server.hits_for("/api/models/quant/M-GGUF"))
        - len([h for h in server.hits_for("/api/models/quant/M-GGUF") if "/revision/" in h.path])
        == 1
    )
    assert len(server.hits_for("/api/models/Meta/Base")) == 1


def test_ignore_file_suppresses_a_rule(server, work, capsys) -> None:
    (work / ".holupignore").write_text("HU209\n", encoding="utf-8")
    assert "HU209" not in ids(capsys, quant(server, "mit", "apache-2.0", "apache-2.0"))


def test_json_report_carries_the_cross_check(server, capsys) -> None:
    _, out, _ = run(
        capsys, "scan", "--format", "json", quant(server, "mit", "llama3.1", "llama3.1")
    )
    doc = json.loads(out)["files"][0]["card_check"]
    assert doc["file"]["license"] == "mit"
    assert doc["repository"]["licenses"] == ["llama3.1"]
    assert doc["base_models"][0]["repo"] == "hf://Meta/Base"
    assert doc["base_models"][0]["licenses"] == ["llama3.1"]


def test_inspect_online_shows_the_cross_check(server, work, capsys) -> None:
    card(server, "Meta/Base", license="llama3.1", gated="auto")
    path = work / "m.gguf"
    path.write_bytes(gguf("apache-2.0", base=[f"{server.base}/Meta/Base"]))
    _, out, _ = run(capsys, "inspect", "--online", str(path))
    assert "model card cross-check:" in out
    assert "base model hf://Meta/Base: license llama3.1, gated" in out
    assert "HU212" in out
    _, plain, _ = run(capsys, "inspect", str(path))
    assert "cross-check" not in plain and "HU212" not in plain


def test_unreadable_card_is_shown_not_failed(server, work, capsys) -> None:
    path = work / "m.gguf"
    path.write_bytes(gguf("mit", base=[f"{server.base}/Meta/Base"]))
    code, out, _ = run(capsys, "inspect", "--online", str(path))
    assert code == 0 and "not read" in out


def test_bom_adds_the_base_model_license(server, work, capsys) -> None:
    card(server, "Meta/Base", license="llama3.1")
    server.add_repo(
        "quant", "M-GGUF", {"m.gguf": gguf("apache-2.0", base=[f"{server.base}/Meta/Base"])}
    )
    _, out, _ = run(capsys, "bom", "hf://quant/M-GGUF/m.gguf")
    ancestor = json.loads(out)["components"][0]["pedigree"]["ancestors"][0]
    assert ancestor["licenses"] == [{"license": {"name": "llama3.1"}}]


def test_bom_uses_spdx_ids_for_card_licenses(server, work, capsys) -> None:
    card(server, "Meta/Base", license="apache-2.0")
    path = work / "m.gguf"
    path.write_bytes(gguf("mit", base=[f"{server.base}/Meta/Base"]))
    _, offline, _ = run(capsys, "bom", str(path))
    assert "licenses" not in json.loads(offline)["components"][0]["pedigree"]["ancestors"][0]
    assert server.hits == []
    _, out, _ = run(capsys, "bom", "--online", str(path))
    ancestor = json.loads(out)["components"][0]["pedigree"]["ancestors"][0]
    assert ancestor["licenses"] == [{"license": {"id": "Apache-2.0"}}]


def test_rules_are_in_the_metadata_category() -> None:
    from holup.rules import rule_by_id

    for n in range(209, 216):
        rule = rule_by_id(f"HU{n}")
        assert rule is not None and rule.category == "metadata"


def test_base_model_variants_are_the_same_model(server, capsys) -> None:
    target = quant(server, "mit", "mit", "mit")
    card(server, "quant/M-GGUF", license="mit", base_model="Meta/Base-it")
    card(server, "Meta/Base-it", license="mit")
    assert "HU213" not in ids(capsys, target)


def test_metadata_naming_the_grandparent_is_the_same_lineage(server, capsys) -> None:
    target = quant(server, "mit", "mit", "mit")
    card(server, "quant/M-GGUF", license="mit", base_model="Tuner/Finetune")
    card(server, "Tuner/Finetune", license="mit", base_model="Meta/Base")
    assert "HU213" not in ids(capsys, target)


def test_quantization_labels_are_not_a_name(server, capsys) -> None:
    found = findings(capsys, quant(server, "mit", "mit", "mit", repo="Tiny-Chat-GGUF", name="Bf16"))
    assert "HU214" not in found  # a bare quantization label has no words to compare
    assert not names_differ("Q4_K_M Tiny Chat", "Tiny-Chat-GGUF")


def test_each_claim_is_checked_against_the_base(server, capsys) -> None:
    target = quant(server, "llama3.1", "apache-2.0", "llama3.1")
    found = [
        f["message"]
        for f in json.loads(run(capsys, "scan", "--format", "json", target)[1])["files"][0][
            "findings"
        ]
        if f["rule_id"] == "HU212"
    ]
    assert len(found) == 1 and found[0].startswith("the repository card claims apache-2.0")


def test_spdx_bom_adds_the_base_model_license(server, work, capsys) -> None:
    from report_schemas import spdx3_errors

    card(server, "Meta/Base", license="other", license_name="Acme License")
    server.add_repo("quant", "M-GGUF", {"m.gguf": gguf("mit", base=[f"{server.base}/Meta/Base"])})
    _, out, _ = run(capsys, "bom", "--format", "spdx", "hf://quant/M-GGUF/m.gguf")
    document = json.loads(out)
    assert spdx3_errors(document) == []
    licenses = [
        e
        for e in document["@graph"]
        if e["type"] == "simplelicensing_LicenseExpression" and "/base-0/" in e["spdxId"]
    ]
    assert [e["name"] for e in licenses] == ["Acme License"]
    base = next(e for e in document["@graph"] if e.get("spdxId", "").endswith("/base-0"))
    rels = [e for e in document["@graph"] if e.get("relationshipType") == "hasDeclaredLicense"]
    assert any(r["from"] == base["spdxId"] for r in rels)

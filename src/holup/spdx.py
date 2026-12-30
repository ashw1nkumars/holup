"""An SPDX 3.0.1 document with the AI profile, built from the same facts as the CycloneDX BOM.

One `ai_AIPackage` per file, with its supplier and author, license, hashes, download location,
base models (`ai_AIPackage` plus a `descendantOf` relationship) and datasets
(`dataset_DatasetPackage` plus `trainedOn`). Facts SPDX has no field for (the holup scan
results, quantization, tensor statistics, tags) go in `extension_CdxPropertiesExtension`, the
SPDX 3 carrier for name and value properties, with the same `holup:` names as the CycloneDX
output. Strings from a file end up in JSON as data, escaped, never as terminal text.
"""

import json
import re
import uuid
from collections.abc import Iterable
from datetime import UTC, datetime

from holup import __version__
from holup.bom import (
    MAX_LISTED,
    Source,
    _indexed,
    _prop,
    _properties,
    _tags,
    _text,
    _url,
    bom_ref,
)
from holup.cardcheck import base_card
from holup.cards import Card
from holup.engine import ScanResult
from holup.licenses import spdx_id
from holup.lineage import CYCLE, UNRESOLVED, Lineage, Node

SPEC_VERSION = "3.0.1"
CONTEXT = f"https://spdx.org/rdf/{SPEC_VERSION}/spdx-context.jsonld"
PROJECT_URL = "https://github.com/ashw1nkumars/holup"
CREATION_INFO = "_:creationInfo"
PROFILES = ["core", "software", "ai", "dataset", "simpleLicensing", "extension"]


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9.-]+", "-", text).strip("-")[:48] or "unknown"


class _Graph:
    def __init__(self, namespace: str) -> None:
        self.namespace = namespace
        self.elements: list[dict[str, object]] = []
        self._agents: dict[tuple[str, str], str] = {}

    def add(self, element: dict[str, object]) -> str:
        element["creationInfo"] = CREATION_INFO
        self.elements.append(element)
        return str(element["spdxId"])

    def agent(self, kind: str, name: str) -> str:
        key = (kind, name)
        if key not in self._agents:
            digest = re.sub(r"\W", "", name.lower())[:24] or "agent"
            spdx_id_ = f"{self.namespace}/{kind.lower()}-{len(self._agents)}-{digest}"
            self._agents[key] = self.add({"type": kind, "spdxId": spdx_id_, "name": name})
        return self._agents[key]

    def relationship(self, name: str, kind: str, source: str, targets: list[str]) -> None:
        self.add(
            {
                "type": "Relationship",
                "spdxId": f"{self.namespace}/{name}",
                "relationshipType": kind,
                "from": source,
                "to": targets,
                "completeness": "complete",
            }
        )


def _extension(properties: list[dict[str, str]]) -> list[dict[str, object]]:
    if not properties:
        return []
    return [
        {
            "type": "extension_CdxPropertiesExtension",
            "extension_cdxProperty": [
                {
                    "type": "extension_CdxPropertyEntry",
                    "extension_cdxPropName": p["name"],
                    "extension_cdxPropValue": p["value"],
                }
                for p in properties
            ],
        }
    ]


def _external_ref(kind: str, url: str, comment: str) -> dict[str, object]:
    return {"type": "ExternalRef", "externalRefType": kind, "locator": [url], "comment": comment}


def _add_license(graph: _Graph, package: str, result: ScanResult) -> list[dict[str, object]]:
    gguf = result.gguf
    declared = _text(gguf, "general.license")
    name = _text(gguf, "general.license.name")
    if declared is None and name is None:
        return []
    link = _url(gguf, "general.license.link")
    known = spdx_id(declared) if declared else None
    element: dict[str, object] = {
        "type": "simplelicensing_LicenseExpression",
        "spdxId": f"{package}/license",
    }
    if known:
        element["simplelicensing_licenseExpression"] = known
    else:
        label = name or declared or "unknown"
        ref = f"LicenseRef-{_slug(label)}"
        element["simplelicensing_licenseExpression"] = ref
        element["name"] = label
        if link:
            element["simplelicensing_customIdToUri"] = [
                {"type": "DictionaryEntry", "key": ref, "value": link}
            ]
    license_id = graph.add(element)
    graph.relationship(
        f"{package.rsplit('/', 1)[-1]}/license-rel", "hasDeclaredLicense", package, [license_id]
    )
    return [_external_ref("license", link, "general.license.link")] if link else []


def _add_card_license(graph: _Graph, package: str, card: Card, name: str) -> None:
    """The base model's license from its model card: an SPDX id, or a named LicenseRef."""
    value = card.licenses[0]
    known = spdx_id(value)
    label = card.license_name if value.lower() == "other" and card.license_name else value
    ref = f"LicenseRef-{_slug(label)}"
    element: dict[str, object] = {
        "type": "simplelicensing_LicenseExpression",
        "spdxId": f"{package}/license",
        "simplelicensing_licenseExpression": known or ref,
    }
    if not known:
        element["name"] = label
        if card.license_link:
            element["simplelicensing_customIdToUri"] = [
                {"type": "DictionaryEntry", "key": ref, "value": card.license_link}
            ]
    graph.relationship(name, "hasDeclaredLicense", package, [graph.add(element)])


def _base_models(graph: _Graph, package: str, result: ScanResult) -> None:
    ids: list[str] = []
    matched: dict[int, str] = {}  # index of a root parent in the lineage -> its element
    lineage = result.lineage if result.lineage is not None and result.lineage.resolved else None
    for n, base in _indexed(result.gguf, "base_model").items():
        name = base["name"] or base["repo_url"] or base["url"]
        if not name:
            continue
        element: dict[str, object] = {
            "type": "ai_AIPackage",
            "spdxId": f"{package}/base-{n}",
            "name": name,
            "software_primaryPurpose": "model",
        }
        if base["version"]:
            element["software_packageVersion"] = base["version"]
        if base["organization"]:
            element["suppliedBy"] = graph.agent("Organization", base["organization"])
        if base["author"]:
            element["originatedBy"] = [graph.agent("Person", base["author"])]
        refs = [
            _external_ref(kind, base[key], f"general.base_model.{n}.{key}")
            for key, kind in (("repo_url", "vcs"), ("url", "altWebPage"))
            if base[key]
        ]
        if refs:
            element["externalRef"] = refs
        base_id = graph.add(element)
        ids.append(base_id)
        card = base_card(result.card_check, n)
        if card is not None:
            short = package.rsplit("/", 1)[-1]
            _add_card_license(graph, base_id, card, f"{short}/base-{n}-license-rel")
        if lineage is not None:
            url = (base["repo_url"] or "").lower().rstrip("/")
            for index, node in enumerate(lineage.root.parents):
                if index not in matched and node.url and url.startswith(node.url.lower()):
                    matched[index] = base_id
                    break
    if lineage is not None:
        ids += _lineage_elements(graph, package, lineage, matched)
    if ids:
        short = package.rsplit("/", 1)[-1]
        graph.relationship(f"{short}/base-models", "descendantOf", package, ids)


def _lineage_elements(
    graph: _Graph, package: str, lineage: Lineage, matched: dict[int, str]
) -> list[str]:
    """Packages for the walked ancestry, linked by descendantOf. Returns the root's new parents."""
    short = package.rsplit("/", 1)[-1]
    counter = 0

    def element(node: Node) -> str:
        nonlocal counter
        counter += 1
        name = f"lineage-{counter}"
        body: dict[str, object] = {
            "type": "ai_AIPackage",
            "spdxId": f"{package}/{name}",
            "name": node.repo,
            "software_primaryPurpose": "model",
        }
        if node.commit:
            body["software_packageVersion"] = node.commit
        if node.url:
            body["externalRef"] = [_external_ref("vcs", node.url, "model card lineage")]
        if node.status != "ok":
            body["comment"] = f"lineage status: {node.status}"
        found = graph.add(body)
        if node.licenses:
            _add_card_license(graph, found, node.card, f"{short}/{name}-license-rel")
        return found

    def link(node: Node, own: str) -> None:
        kept = [p for p in node.parents if p.status not in (CYCLE, UNRESOLVED)]
        ids = [element(p) for p in kept]
        for parent, parent_id in zip(kept, ids, strict=True):
            link(parent, parent_id)
        if ids and node is not lineage.root:
            graph.relationship(
                f"{short}/{own.rsplit('/', 1)[-1]}-ancestors", "descendantOf", own, ids
            )

    new: list[str] = []
    for index, node in enumerate(lineage.root.parents):
        if node.status in (CYCLE, UNRESOLVED):
            continue
        if index in matched:
            link(node, matched[index])
        else:
            own = element(node)
            link(node, own)
            new.append(own)
    return new


def _datasets(graph: _Graph, package: str, result: ScanResult) -> None:
    ids: list[str] = []
    for n, data in _indexed(result.gguf, "dataset").items():
        url = data["repo_url"] or data["url"]
        name = data["name"] or url
        if not name:
            continue
        element: dict[str, object] = {
            "type": "dataset_DatasetPackage",
            "spdxId": f"{package}/dataset-{n}",
            "name": name,
            "software_primaryPurpose": "data",
            "dataset_datasetType": ["noAssertion"],
        }
        if url:
            element["software_downloadLocation"] = url
        ids.append(graph.add(element))
    if ids:
        short = package.rsplit("/", 1)[-1]
        graph.relationship(f"{short}/datasets", "trainedOn", package, ids)


def _package(graph: _Graph, result: ScanResult, source: Source, taken: set[str]) -> str:
    gguf = result.gguf
    ref = bom_ref(source.display, taken)
    package = f"{graph.namespace}/{ref}"
    element: dict[str, object] = {
        "type": "ai_AIPackage",
        "spdxId": package,
        "name": _text(gguf, "general.name") or source.fallback_name[:2048],
        "software_primaryPurpose": "model",
    }
    version = _text(gguf, "general.version", 256)
    if version:
        element["software_packageVersion"] = version
    description = _text(gguf, "general.description", 8192)
    if description:
        element["description"] = description
    supplier = _text(gguf, "general.organization")
    if supplier:
        element["suppliedBy"] = graph.agent("Organization", supplier)
    author = _text(gguf, "general.author")
    if author:
        element["originatedBy"] = [graph.agent("Person", author)]
    if source.distribution:
        element["software_downloadLocation"] = source.distribution
    if source.sha256:
        element["verifiedUsing"] = [
            {"type": "Hash", "algorithm": "sha256", "hashValue": source.sha256}
        ]
    arch = _text(gguf, "general.architecture", 128)
    if arch:
        element["ai_typeOfModel"] = [arch]
    refs = _add_license(graph, package, result)
    for key, kind in (
        ("general.repo_url", "vcs"),
        ("general.url", "altWebPage"),
        ("general.source.repo_url", "vcs"),
        ("general.source.url", "altWebPage"),
    ):
        url = _url(gguf, key)
        if url:
            refs.append(_external_ref(kind, url, key))
    if refs:
        element["externalRef"] = refs
    props = _properties(result, source)
    publisher = _text(gguf, "general.quantized_by")
    if publisher:
        props.append(_prop("publisher", publisher))
    props.extend(_prop("tag", tag) for tag in _tags(gguf)[:MAX_LISTED])
    element["extension"] = _extension(props)
    graph.add(element)
    _base_models(graph, package, result)
    _datasets(graph, package, result)
    return package


def build_spdx(
    items: Iterable[tuple[ScanResult, Source]], now: datetime | None = None
) -> dict[str, object]:
    stamp = (now or datetime.now(UTC)).astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    namespace = f"https://spdx.org/spdxdocs/holup-{uuid.uuid4()}"
    graph = _Graph(namespace)
    tool = graph.add(
        {"type": "Tool", "spdxId": f"{namespace}/tool", "name": f"holup {__version__}"}
    )
    holup = graph.agent("SoftwareAgent", "holup")
    taken: set[str] = set()
    packages = [_package(graph, result, source, taken) for result, source in items]
    data_license = graph.add(
        {
            "type": "simplelicensing_LicenseExpression",
            "spdxId": f"{namespace}/data-license",
            "simplelicensing_licenseExpression": "CC0-1.0",
        }
    )
    document: dict[str, object] = {
        "type": "SpdxDocument",
        "spdxId": f"{namespace}/document",
        "creationInfo": CREATION_INFO,
        "name": "holup ML-BOM",
        "profileConformance": PROFILES,
        "dataLicense": data_license,
        "rootElement": packages,
        "element": [str(e["spdxId"]) for e in graph.elements],
    }
    creation = {
        "type": "CreationInfo",
        "@id": CREATION_INFO,
        "specVersion": SPEC_VERSION,
        "created": stamp,
        "createdBy": [holup],
        "createdUsing": [tool],
    }
    return {"@context": CONTEXT, "@graph": [creation, document, *graph.elements]}


def render(document: dict[str, object]) -> str:
    return json.dumps(document, indent=2, ensure_ascii=True) + "\n"

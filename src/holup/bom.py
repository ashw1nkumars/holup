"""A CycloneDX 1.6 ML-BOM built from GGUF headers.

One `machine-learning-model` component per file. Everything comes from the header, the tensor
table and the offline scan; nothing is guessed, and a field is left out when the file does not
declare it. Every string from a file ends up in JSON as data, escaped, never as terminal text.
"""

import hashlib
import json
import re
import uuid
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from urllib.parse import urlsplit

from holup import __version__
from holup.cards import Card
from holup.engine import ScanResult
from holup.findings import Severity
from holup.ggml_types import FILE_TYPES, GGML_TYPES
from holup.gguf import ArrayValue, GGUFFile
from holup.licenses import spdx_id
from holup.lineage import CYCLE, UNRESOLVED, Lineage, Node
from holup.rules.template import TEMPLATE_KEY, extract_templates

SCHEMA_URL = "http://cyclonedx.org/schema/bom-1.6.schema.json"
MAX_TEXT = 2048
MAX_DESCRIPTION = 8192
MAX_LISTED = 64  # base models, datasets, named templates, tags
_INDEXED = re.compile(r"general\.(base_model|dataset)\.(\d+)\.(\w+)")


@dataclass(frozen=True)
class Source:
    """Facts about where a file came from that the header cannot know."""

    display: str  # how the target is named in reports
    fallback_name: str  # the component name when the file declares none
    distribution: str | None = None  # download URL without a query string, remote files only
    sha256: str | None = None
    hash_source: str | None = None  # computed, hub-lfs or ollama-blob-name
    hash_verified: bool | None = None
    properties: tuple[tuple[str, str], ...] = field(default=())


def _clip(text: str, limit: int = MAX_TEXT) -> str:
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _text(gguf: GGUFFile, key: str, limit: int = MAX_TEXT) -> str | None:
    value = gguf.get(key)
    if isinstance(value, str) and value.strip():
        return _clip(value.strip(), limit)
    return None


def _url(gguf: GGUFFile, key: str) -> str | None:
    value = gguf.get(key)
    if not isinstance(value, str) or len(value) > MAX_TEXT:
        return None
    if not value.isprintable() or any(c.isspace() for c in value):
        return None
    try:
        parts = urlsplit(value)
    except ValueError:
        return None
    return value if parts.scheme.lower() in ("http", "https") and parts.netloc else None


def _int(gguf: GGUFFile, key: str) -> int | None:
    value = gguf.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="surrogatepass")).hexdigest()


def quantization_name(file_type: int) -> str | None:
    name = FILE_TYPES.get(file_type)
    return name.removeprefix("MOSTLY_").removeprefix("ALL_") if name else None


def parameter_count(gguf: GGUFFile) -> int | None:
    """The number of tensor elements, or None when the tensor table is not complete."""
    if not gguf.complete or not gguf.tensors:
        return None
    total = 0
    for tensor in gguf.tensors:
        count = 1
        for dim in tensor.dims:
            count *= dim
        total += count
    return total


def _indexed(gguf: GGUFFile, kind: str) -> dict[int, dict[str, str | None]]:
    """`general.base_model.N.*` or `general.dataset.N.*` entries grouped by N."""
    found: dict[int, dict[str, str | None]] = {}
    count = _int(gguf, f"general.{kind}.count")
    for entry in gguf.metadata:
        match = _INDEXED.fullmatch(entry.key)
        if match and match.group(1) == kind and int(match.group(2)) < 10_000:
            found.setdefault(int(match.group(2)), {})
    for n in range(min(count or 0, MAX_LISTED)):
        found.setdefault(n, {})
    result = {}
    for n in sorted(found)[:MAX_LISTED]:
        prefix = f"general.{kind}.{n}."
        result[n] = {
            "name": _text(gguf, prefix + "name"),
            "version": _text(gguf, prefix + "version"),
            "author": _text(gguf, prefix + "author"),
            "organization": _text(gguf, prefix + "organization"),
            "url": _url(gguf, prefix + "url"),
            "repo_url": _url(gguf, prefix + "repo_url"),
        }
    return result


def _reference(url: str, kind: str, comment: str) -> dict[str, str]:
    return {"type": kind, "url": url, "comment": comment}


def _external_references(
    gguf: GGUFFile, source: Source, bases: dict[int, dict[str, str | None]]
) -> list[dict[str, str]]:
    refs: list[dict[str, str]] = []
    for key, kind in (
        ("general.repo_url", "vcs"),
        ("general.url", "website"),
        ("general.source.repo_url", "vcs"),
        ("general.source.url", "website"),
    ):
        url = _url(gguf, key)
        if url:
            refs.append(_reference(url, kind, key))
    for n, base in bases.items():
        for field_name, kind in (("repo_url", "vcs"), ("url", "website")):
            if base[field_name]:
                refs.append(
                    _reference(str(base[field_name]), kind, f"general.base_model.{n}.{field_name}")
                )
    if source.distribution:
        refs.append(_reference(source.distribution, "distribution", "where this file was fetched"))
    unique = {(r["type"], r["url"]): r for r in refs}
    return list(unique.values())


def _licenses(gguf: GGUFFile) -> list[dict[str, object]]:
    declared = _text(gguf, "general.license")
    name = _text(gguf, "general.license.name")
    if declared is None and name is None:
        return []
    known = spdx_id(declared) if declared else None
    license_: dict[str, object] = {"id": known} if known else {"name": name or declared}
    link = _url(gguf, "general.license.link")
    if link:
        license_["url"] = link
    return [{"license": license_}]


def _entity(name: str | None) -> dict[str, str] | None:
    return {"name": name} if name else None


def card_licenses(card: Card) -> list[dict[str, object]]:
    """CycloneDX license entries for a model card: SPDX ids where the card uses one."""
    entries: list[dict[str, object]] = []
    for value in card.licenses:
        known = spdx_id(value)
        if known:
            entries.append({"license": {"id": known}})
        else:
            name = card.license_name if value.lower() == "other" and card.license_name else value
            license_: dict[str, object] = {"name": name}
            if card.license_link:
                license_["url"] = card.license_link
            entries.append({"license": license_})
    return entries


def _node_component(node: Node) -> dict[str, object]:
    """An ancestor from the lineage walk, with its own ancestors nested in its pedigree."""
    item: dict[str, object] = {"type": "machine-learning-model", "name": node.repo}
    if node.commit:
        item["version"] = node.commit
    if node.licenses:
        item["licenses"] = card_licenses(node.card)
    if node.url:
        item["externalReferences"] = [{"type": "vcs", "url": node.url}]
    props = [("lineage-relation", node.relation), ("lineage-status", node.status)]
    item["properties"] = [
        _prop(k, v) for k, v in props if v and not (k.endswith("status") and v == "ok")
    ]
    below = [] if node.repeat_of is not None else _node_ancestors(node)
    if below:
        item["pedigree"] = {"ancestors": below}
    return item


def _node_ancestors(node: Node) -> list[dict[str, object]]:
    return [_node_component(p) for p in node.parents if p.status not in (CYCLE, UNRESOLVED)]


def _with_lineage(
    ancestors: list[dict[str, object]],
    bases: dict[int, dict[str, str | None]],
    lineage: Lineage,
) -> list[dict[str, object]]:
    """Add the walked ancestry: onto the metadata's base models where one matches, else new."""
    named = [n for n, base in bases.items() if base["name"] or base["repo_url"] or base["url"]]
    placed: set[int] = set()
    for item, n in zip(ancestors, named, strict=True):
        url = (bases[n]["repo_url"] or "").lower().rstrip("/")
        for index, node in enumerate(lineage.root.parents):
            if index in placed or not node.url or not url.startswith(node.url.lower()):
                continue
            placed.add(index)
            rich = _node_component(node)
            for key in ("licenses", "properties", "pedigree"):
                if key in rich and key not in item:
                    item[key] = rich[key]
            break
    extra = [
        _node_component(node)
        for index, node in enumerate(lineage.root.parents)
        if index not in placed and node.status not in (CYCLE, UNRESOLVED)
    ]
    return ancestors + extra


def _ancestors(
    bases: dict[int, dict[str, str | None]],
    cards: dict[int, Card] | None = None,
    lineage: Lineage | None = None,
) -> list[dict[str, object]]:
    ancestors: list[dict[str, object]] = []
    for n, base in bases.items():
        name = base["name"] or base["repo_url"] or base["url"]
        if not name:
            continue
        item: dict[str, object] = {"type": "machine-learning-model", "name": name}
        if base["version"]:
            item["version"] = base["version"]
        if base["organization"]:
            item["supplier"] = {"name": base["organization"]}
        if base["author"]:
            item["authors"] = [{"name": base["author"]}]
        refs = [
            {"type": kind, "url": base[key]}
            for key, kind in (("repo_url", "vcs"), ("url", "website"))
            if base[key]
        ]
        if refs:
            item["externalReferences"] = refs
        if cards and n in cards:
            item["licenses"] = card_licenses(cards[n])
        ancestors.append(item)
    if lineage is not None and lineage.resolved:
        return _with_lineage(ancestors, bases, lineage)
    return ancestors


def _datasets(gguf: GGUFFile) -> list[dict[str, object]]:
    datasets: list[dict[str, object]] = []
    for data in _indexed(gguf, "dataset").values():
        url = data["repo_url"] or data["url"]
        name = data["name"] or url
        if not name:
            continue
        item: dict[str, object] = {"type": "dataset", "name": name}
        if url:
            item["contents"] = {"url": url}
        datasets.append(item)
    return datasets


def _tags(gguf: GGUFFile) -> list[str]:
    value = gguf.get("general.tags")
    if not isinstance(value, ArrayValue) or not value.items:
        return []
    seen: dict[str, None] = {}
    for item in value.items[:MAX_LISTED]:
        if isinstance(item, str) and item.strip():
            seen.setdefault(_clip(item.strip(), 128))
    return list(seen)


def _prop(name: str, value: object) -> dict[str, str]:
    return {"name": f"holup:{name}", "value": str(value)}


def _properties(result: ScanResult, source: Source) -> list[dict[str, str]]:
    gguf = result.gguf
    props: list[dict[str, str]] = []

    def add(name: str, value: object) -> None:
        if value is not None:
            props.append(_prop(name, value))

    arch = _text(gguf, "general.architecture", 128)
    add("architecture", arch)
    file_type = _int(gguf, "general.file_type")
    add("file-type", file_type)
    add("quantization", quantization_name(file_type) if file_type is not None else None)
    add("size-label", _text(gguf, "general.size_label", 128))
    add("parameter-count", parameter_count(gguf))
    add("tensor-count", len(gguf.tensors) if gguf.complete else None)
    types = Counter(
        GGML_TYPES[t.ggml_type].name if t.ggml_type in GGML_TYPES else f"type{t.ggml_type}"
        for t in gguf.tensors
    )
    if types and gguf.complete:
        add("tensor-types", ",".join(f"{name}:{n}" for name, n in types.most_common()))
    add("context-length", _int(gguf, f"{arch}.context_length") if arch else None)
    for key, text, _ in extract_templates(gguf)[:MAX_LISTED]:
        suffix = (
            "" if key == TEMPLATE_KEY else ":" + _clip(key.removeprefix(TEMPLATE_KEY + "."), 64)
        )
        add("chat-template-sha256" + suffix, _sha(text))
    add("gguf-version", gguf.version)
    add("file-size", gguf.size)
    add("header-complete", str(gguf.complete).lower())
    if result.header_sha256:
        add("header-sha256", result.header_sha256)
        add("header-bytes", gguf.data_start)
    if gguf.problems:
        add("reader-problems", len(gguf.problems))
    counts = Counter(f.severity for f in result.findings)
    add("findings-total", len(result.findings))
    for severity in sorted(Severity, reverse=True):
        add(f"findings-{severity.label}", counts[severity])
    add("scan-scope", "header and tensor table only; tensor data not read")
    if source.hash_source:
        add("hash-source", source.hash_source)
    if source.hash_verified is not None:
        add("hash-verified", str(source.hash_verified).lower())
    props.extend(_prop(name, value) for name, value in source.properties)
    return props


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-")[:48] or "model"


def bom_ref(display: str, taken: set[str]) -> str:
    """A reference that depends only on how the target is named, unique within the BOM."""
    base = f"{_slug(display.rsplit('/', 1)[-1])}-{_sha(display)[:8]}"
    ref, n = base, 1
    while ref in taken:
        n += 1
        ref = f"{base}-{n}"
    taken.add(ref)
    return ref


def component(
    result: ScanResult,
    source: Source,
    taken: set[str],
    base_cards: dict[int, Card] | None = None,
) -> dict[str, object]:
    gguf = result.gguf
    name = _text(gguf, "general.name") or _clip(source.fallback_name)
    out: dict[str, object] = {
        "type": "machine-learning-model",
        "bom-ref": bom_ref(source.display, taken),
        "name": name,
    }
    version = _text(gguf, "general.version", 256)
    if version:
        out["version"] = version
    supplier = _entity(_text(gguf, "general.organization"))
    if supplier:
        out["supplier"] = supplier
    author = _text(gguf, "general.author")
    if author:
        out["authors"] = [{"name": author}]
    publisher = _text(gguf, "general.quantized_by")
    if publisher:
        out["publisher"] = publisher
    description = _text(gguf, "general.description", MAX_DESCRIPTION)
    if description:
        out["description"] = description
    if source.sha256:
        out["hashes"] = [{"alg": "SHA-256", "content": source.sha256}]
    licenses = _licenses(gguf)
    if licenses:
        out["licenses"] = licenses
    bases = _indexed(gguf, "base_model")
    refs = _external_references(gguf, source, bases)
    if refs:
        out["externalReferences"] = refs
    ancestors = _ancestors(bases, base_cards, result.lineage)
    if ancestors:
        out["pedigree"] = {"ancestors": ancestors}
    parameters: dict[str, object] = {}
    arch = _text(gguf, "general.architecture", 128)
    if arch:
        parameters["architectureFamily"] = arch
    datasets = _datasets(gguf)
    if datasets:
        parameters["datasets"] = datasets
    if parameters:
        out["modelCard"] = {"modelParameters": parameters}
    tags = _tags(gguf)
    if tags:
        out["tags"] = tags
    out["properties"] = _properties(result, source)
    return out


def build_bom(
    components: Iterable[dict[str, object]], now: datetime | None = None
) -> dict[str, object]:
    stamp = (now or datetime.now(UTC)).astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "$schema": SCHEMA_URL,
        "bomFormat": "CycloneDX",
        "specVersion": "1.6",
        "serialNumber": f"urn:uuid:{uuid.uuid4()}",
        "version": 1,
        "metadata": {
            "timestamp": stamp,
            "tools": {
                "components": [
                    {
                        "type": "application",
                        "name": "holup",
                        "version": __version__,
                        "externalReferences": [
                            {"type": "vcs", "url": "https://github.com/ashw1nkumars/holup"}
                        ],
                    }
                ]
            },
        },
        "components": list(components),
    }


def render(document: dict[str, object]) -> str:
    return json.dumps(document, indent=2, ensure_ascii=True) + "\n"

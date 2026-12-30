"""Validate documents against the vendored CycloneDX 1.6 schema, with no network access."""

import json
from pathlib import Path

from jsonschema import Draft7Validator
from referencing import Registry, Resource

DATA = Path(__file__).parent / "data" / "cyclonedx"
SCHEMA_FILES = ("bom-1.6.schema.json", "spdx.schema.json", "jsf-0.82.schema.json")


def _load(name: str) -> dict:
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def _validator() -> Draft7Validator:
    registry: Registry = Registry()
    for name in SCHEMA_FILES:
        schema = _load(name)
        registry = registry.with_resource(schema["$id"], Resource.from_contents(schema))
    return Draft7Validator(_load("bom-1.6.schema.json"), registry=registry)


VALIDATOR = _validator()


def schema_errors(document: object) -> list[str]:
    """Every violation, as 'path: message'. Empty means the document is valid."""
    errors = sorted(VALIDATOR.iter_errors(document), key=lambda e: list(map(str, e.path)))
    return ["/".join(map(str, e.absolute_path)) + ": " + e.message[:200] for e in errors]


def spdx_ids() -> list[str]:
    return list(_load("spdx.schema.json")["enum"])

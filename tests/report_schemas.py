"""Validate report documents against the vendored schemas, with no network access."""

import json
from pathlib import Path

import xmlschema
from jsonschema import Draft7Validator, Draft202012Validator

DATA = Path(__file__).parent / "data"
GITLAB = Draft7Validator(
    json.loads((DATA / "gitlab" / "sast-report-format-15.2.5.json").read_text(encoding="utf-8"))
)
SPDX3 = Draft202012Validator(
    json.loads((DATA / "spdx3" / "spdx-json-schema-3.0.1.json").read_text(encoding="utf-8"))
)
JUNIT = xmlschema.XMLSchema(str(DATA / "junit" / "JUnit.xsd"))


def _errors(validator, document: object) -> list[str]:
    errors = sorted(validator.iter_errors(document), key=lambda e: list(map(str, e.path)))
    return ["/".join(map(str, e.absolute_path)) + ": " + e.message[:200] for e in errors]


def gitlab_errors(document: object) -> list[str]:
    return _errors(GITLAB, document)


def spdx3_errors(document: object) -> list[str]:
    return _errors(SPDX3, document)


def junit_errors(text: str) -> list[str]:
    return [str(e).splitlines()[0][:300] for e in JUNIT.iter_errors(text)]

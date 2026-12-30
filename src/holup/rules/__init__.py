from collections.abc import Callable

from holup.findings import Finding, Rule
from holup.gguf import GGUFFile
from holup.rules import (
    adapters,
    cardcheck,
    consistency,
    intel,
    metadata,
    payload,
    policy,
    provenance,
    runtime,
    signature,
    store,
    structure,
    template,
    tokenizer,
    weights,
)

Check = Callable[[GGUFFile], list[Finding]]

ALL_RULES: tuple[Rule, ...] = (
    structure.RULES
    + template.RULES
    + metadata.RULES
    + cardcheck.RULES
    + consistency.RULES
    + adapters.RULES
    + tokenizer.RULES
    + payload.RULES
    + provenance.RULES
    + intel.RULES
    + signature.RULES
    + store.RULES
    + runtime.RULES
    + weights.RULES
    + policy.RULES
)
CHECKS: tuple[Check, ...] = (
    structure.check,
    template.check,
    metadata.check,
    consistency.check,
    adapters.check,
    tokenizer.check,
    runtime.check,
)


def rule_by_id(rule_id: str) -> Rule | None:
    return next((r for r in ALL_RULES if r.id == rule_id), None)

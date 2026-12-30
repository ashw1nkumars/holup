from collections.abc import Callable

from holup.findings import Finding, Rule
from holup.gguf import GGUFFile
from holup.rules import (
    adapters,
    cardcheck,
    consistency,
    intel,
    lineage,
    metadata,
    payload,
    policy,
    provenance,
    runtime,
    safetensors,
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
    + safetensors.RULES
    + template.RULES
    + metadata.RULES
    + cardcheck.RULES
    + lineage.RULES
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
SAFETENSORS_CHECKS: tuple[Check, ...] = (safetensors.check, metadata.check)


def checks_for(gguf: GGUFFile) -> tuple[Check, ...]:
    """The checks that apply to a file's format."""
    if gguf.format == "safetensors":
        return SAFETENSORS_CHECKS
    return CHECKS


def rule_by_id(rule_id: str) -> Rule | None:
    return next((r for r in ALL_RULES if r.id == rule_id), None)

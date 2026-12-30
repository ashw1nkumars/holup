"""Rules for problems along a model's base-model chain.

They follow the model cards from a GGUF up through fine-tunes and merges to the original
release, so they need the network, and they report only what the direct comparisons of
`holup.rules.cardcheck` (HU209 to HU215) cannot see: a problem between two ancestors, or between
the file and an ancestor more than one step away. They run from `holup.lineage` for hf://
targets and for `--online` or `--upstream`, not as part of `CHECKS`.
"""

from holup.findings import Rule, Severity

CAT = "metadata"


def _r(rule_id: str, title: str, severity: Severity, rationale: str) -> Rule:
    return Rule(rule_id, title, severity, CAT, rationale)


LICENSE_LOOSENED = _r(
    "HU216",
    "License becomes more permissive up the base-model chain",
    Severity.MEDIUM,
    "A model in the chain names a permissive license (MIT, Apache-2.0, BSD and the like) while "
    "an ancestor it was derived from, further up the chain than the file's own base model, "
    "names a custom, non-commercial or copyleft license. Nobody can grant more rights than they "
    "received, so every model below the point where the license changed carries a wrong "
    "license. One finding per model lists the ancestors it conflicts with. Ancestors whose card "
    "names no license are skipped, so a gap does not hide it. "
    "The file against its direct base model is HU212.",
)
CYCLE = _r(
    "HU217",
    "Base-model chain loops back on itself",
    Severity.LOW,
    "A model's card names as its base a model that is, further up the chain, derived from it. "
    "No such history can be true, so at least one card is wrong, and a license or lineage "
    "check that follows the cards cannot finish. The walk stops at the repeated repository.",
)
UNRESOLVED = _r(
    "HU218",
    "Base-model chain cannot be followed to its origin",
    Severity.INFO,
    "A model in the chain has a card that could not be read (gated or private, missing, or the "
    "Hub failed), so the licenses and base models above it are unknown. Low when the Hub says "
    "the repository does not exist (deleted, renamed or private), because the license of the "
    "original release cannot be confirmed; informational when access was denied or the Hub "
    "failed, which a token or a retry can fix. Set HF_TOKEN to read gated cards. One finding "
    "lists every ancestor that could not be read.",
)
MERGE_LICENSES = _r(
    "HU219",
    "Merged models have incompatible licenses",
    Severity.LOW,
    "A merge lists parents whose licenses cannot both be satisfied by one license grant: a "
    "copyleft license (GPL, CC-BY-SA) next to a license with usage restrictions, or two "
    "different custom or non-commercial licenses. The merged weights are derived from every "
    "parent, so whoever publishes them has to meet all of the terms. Permissive parents never "
    "conflict, and parents under the same license family agree.",
)

RULES = (LICENSE_LOOSENED, CYCLE, UNRESOLVED, MERGE_LICENSES)

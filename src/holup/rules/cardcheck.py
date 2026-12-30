"""Rules for the model card and license cross-check.

They compare the GGUF metadata with the Hugging Face model card of its repository and of its
base model, so they need the network. They are not part of `CHECKS`: they run from
`holup.cardcheck` for hf:// targets and for `--online` or `--upstream`.
"""

from holup.findings import Rule, Severity

CAT = "metadata"


def _r(rule_id: str, title: str, severity: Severity, rationale: str) -> Rule:
    return Rule(rule_id, title, severity, CAT, rationale)


LICENSE_VS_CARD = _r(
    "HU209",
    "GGUF license differs from its repository's model card",
    Severity.LOW,
    "general.license names one license and the model card of the repository the file is "
    "published in names another, so documentation built from either is wrong for the other. "
    "Names are compared after normalization (SPDX ids, Hugging Face ids such as llama3.1, and "
    "`other` with its license_name), and an unnamed custom license is compatible with any "
    "custom license. Medium when the GGUF claims a more permissive license than the card.",
)
CARD_VS_BASE = _r(
    "HU210",
    "Repository license differs from its base model's",
    Severity.INFO,
    "The model card of the repository names a license that is not the base model's. A fine-tune "
    "may relicense where the base allows it, so this is informational, and low for a repository "
    "whose card says it is a quantization of the base model, which cannot change the license. "
    "Moving to a more permissive license is HU212.",
)
LICENSE_VS_BASE = _r(
    "HU211",
    "GGUF license differs from its base model's",
    Severity.LOW,
    "general.license differs from the license of the base model's card, and there is no "
    "repository card to compare with (a local file, or a card without a license). Quantizing "
    "does not change the license of the weights.",
)
RELICENSED = _r(
    "HU212",
    "Permissive license claimed for a base model with a restrictive or custom license",
    Severity.MEDIUM,
    "The GGUF or its repository card claims a permissive license (MIT, Apache-2.0, BSD and the "
    "like) while the base model's card names a custom, non-commercial or copyleft license such "
    "as the Llama and Gemma licenses, CC-BY-NC or the GPL. A quantizer cannot grant more rights "
    "than the base model gives, so a compliance document built from the claimed license is "
    "wrong, and the people who reuse the file inherit the problem.",
)
BASE_VS_CARD = _r(
    "HU213",
    "Base model in the GGUF metadata differs from the model card's",
    Severity.LOW,
    "general.base_model.N.repo_url names repositories and the card's base_model names others, "
    "with none in common. One of the two is wrong, and the license, the template and the "
    "lineage that tools follow depend on which.",
)
NAME_MISMATCH = _r(
    "HU214",
    "Model name differs from the repository's",
    Severity.INFO,
    "general.name shares no words with the repository name or the card's model_name (words such "
    "as gguf, instruct and quantization levels are ignored). It can be a harmless rename, or a "
    "file copied into the wrong repository.",
)
LICENSE_MISSING = _r(
    "HU215",
    "GGUF declares no license but its card or base model names a restrictive one",
    Severity.INFO,
    "general.license is absent while the repository card or the base model's card names a "
    "custom, non-commercial or copyleft license. Anyone reading only the file cannot tell how it "
    "may be used. A missing license in front of a permissive one is common and not reported.",
)

RULES = (
    LICENSE_VS_CARD,
    CARD_VS_BASE,
    LICENSE_VS_BASE,
    RELICENSED,
    BASE_VS_CARD,
    NAME_MISMATCH,
    LICENSE_MISSING,
)

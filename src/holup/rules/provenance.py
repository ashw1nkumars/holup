"""Rules for chat-template provenance.

They need the network (the upstream model's template), so they are not part of `CHECKS`. They
run only for `scan --online` or `--upstream`, from `holup.provenance`.
"""

from holup.findings import Rule, Severity

CAT = "provenance"

DIFFERS = Rule(
    "HU113",
    "Chat template differs from the upstream model's",
    Severity.LOW,
    CAT,
    "The GGUF carries a chat template that is not the one the model it comes from ships with. "
    "Re-quantizers do fix template bugs, so a difference is a prompt for review, not proof of "
    "tampering. A match means the template is the upstream's, not that the upstream is safe.",
)
ADDS_TEXT = Rule(
    "HU114",
    "Chat template adds text the upstream template does not have",
    Severity.MEDIUM,
    CAT,
    "String constants or fixed text in the GGUF template do not appear in the upstream template. "
    "Added text becomes part of every prompt, which is how a poisoned template injects "
    "instructions. Read the added text before trusting the file.",
)

RULES = (DIFFERS, ADDS_TEXT)

"""Rules for Ollama packages.

An Ollama model is a manifest plus layers: the GGUF, and next to it a template, a system prompt
and starting messages. Those layers change how the model behaves as much as the GGUF does. The
rules need the package, not a GGUF, so they are not part of `CHECKS`; they run for `ollama://`
targets, from `holup.ollama`.
"""

from holup.findings import Rule, Severity

CAT = "store"

HIDDEN_CHARS = Rule(
    "HU501",
    "Invisible characters in an Ollama template, system prompt or messages",
    Severity.HIGH,
    CAT,
    "Zero-width, tag and bidirectional control characters make a layer read differently to a "
    "person than to the model. The template, system prompt and starting messages are all sent "
    "to the model, so hidden text in them is hidden instructions.",
)
URL_IN_PROMPT = Rule(
    "HU502",
    "URL in an Ollama system prompt or template",
    Severity.MEDIUM,
    CAT,
    "A link in the system prompt or template reaches every conversation. It can steer a model "
    "toward a site, or turn into a tracking or exfiltration link when a client renders the "
    "model's output as Markdown.",
)
SYSTEM_PROMPT = Rule(
    "HU503",
    "The Ollama package sets a system prompt",
    Severity.INFO,
    CAT,
    "A system prompt shapes every conversation with the model. Most are harmless, but the one "
    "that ships with a model you pulled is text you did not write. The finding shows where it "
    "starts so you can read the rest with `ollama show --system`. This is visibility, not a "
    "verdict.",
)
DIGEST_MISMATCH = Rule(
    "HU504",
    "A layer does not match its digest",
    Severity.HIGH,
    CAT,
    "Ollama names each blob by the SHA-256 of its content and the manifest lists the same "
    "digest. When the content hashes to something else, the layer was changed after it was "
    "pulled, or the store is damaged. Text layers are always verified; GGUF blobs only with "
    "--verify-blobs, because hashing many gigabytes is slow.",
)

RULES = (HIDDEN_CHARS, URL_IN_PROMPT, SYSTEM_PROMPT, DIGEST_MISMATCH)

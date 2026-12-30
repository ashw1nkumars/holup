"""Rules for the known-bad list (`--known-bad FILE`, see `holup.knownbad`).

They fire only when a list is given, on exact SHA-256 matches, so a hit is a statement that
this exact content is on a list someone maintains, not a guess. holup ships no list.
"""

from holup.findings import Rule, Severity

CAT = "intel"

FILE_MATCH = Rule(
    "HU801",
    "File matches a known-bad SHA-256",
    Severity.CRITICAL,
    CAT,
    "The SHA-256 of the whole file is on the known-bad list that was passed with --known-bad. "
    "The list entry says why and where it was reported. Do not load the file. A whole-file hash "
    "is only checked when it is known without a download: for Hugging Face files from the "
    "Hub's own hash, for local files with --hash-files, for Ollama blobs with --verify-blobs.",
)
TEMPLATE_MATCH = Rule(
    "HU802",
    "Chat template matches a known-bad SHA-256",
    Severity.HIGH,
    CAT,
    "The SHA-256 of a chat template in the file is on the known-bad list. Templates are small "
    "and are hashed on every scan when a list is given, so a known malicious template is found "
    "without hashing the model. Entries can also be matched ignoring layout (whitespace and "
    "line-ending changes).",
)
REGION_MATCH = Rule(
    "HU803",
    "Bytes outside the tensor data match a known-bad SHA-256",
    Severity.CRITICAL,
    CAT,
    "A byte region the GGUF structure does not account for (after the last tensor, between "
    "tensors or before the first) has a SHA-256 that is on the known-bad list. Such regions can "
    "hide an executable or an archive that a GGUF loader ignores. Regions are read from the "
    "file, over a range request for remote files, up to a size limit.",
)

RULES = (FILE_MATCH, TEMPLATE_MATCH, REGION_MATCH)

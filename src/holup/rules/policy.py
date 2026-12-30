"""Rules for the policy file.

They fire only when a policy (`holup.toml` or `[tool.holup]`) says what is allowed, so they are
not part of `CHECKS`; `holup.policy` produces them. The severity of `HU601` to `HU608` is the
policy's `violation-severity`, high unless it says otherwise; `HU609` is medium.
"""

from holup.findings import Rule, Severity

CAT = "policy"

LICENSE = Rule(
    "HU601",
    "License is not allowed by the policy",
    Severity.HIGH,
    CAT,
    "The file's `general.license` is outside the policy's allow list, on its deny list, or "
    "missing where the policy requires one. The value is compared after SPDX normalization and "
    "ignoring case. The license is what the uploader declared; holup does not check it against "
    "the model's real terms.",
)
ARCHITECTURE = Rule(
    "HU602",
    "Architecture is not allowed by the policy",
    Severity.HIGH,
    CAT,
    "The file's `general.architecture` is outside the policy's allow list or on its deny list. "
    "Teams pin architectures to the ones their runtime has been tested with.",
)
QUANTIZER = Rule(
    "HU603",
    "Quantizer is not allowed by the policy",
    Severity.HIGH,
    CAT,
    "The file's `general.quantized_by` is outside the policy's allow list, on its deny list, or "
    "not set. The field is free text written by whoever made the file, so it is a label to "
    "check, not an identity; pair it with a `sources` rule for remote files.",
)
SOURCE = Rule(
    "HU604",
    "Source is not allowed by the policy",
    Severity.HIGH,
    CAT,
    "The Hugging Face repository the file comes from is outside the policy's allow list or on "
    "its deny list, or the policy requires a known source and the file has none. Only `hf://` "
    "targets and Hugging Face cache snapshots have a known source.",
)
FILE_TYPE = Rule(
    "HU605",
    "File type is not allowed by the policy",
    Severity.HIGH,
    CAT,
    "The file's `general.file_type` (its quantization, such as Q4_K_M) is outside the policy's "
    "allow list or on its deny list, or the field is missing or unknown while an allow list "
    "is set.",
)
MAX_SIZE = Rule(
    "HU606",
    "File is larger than the policy allows",
    Severity.HIGH,
    CAT,
    "The file is bigger than the policy's `max-size`. The size is the size of the whole file, "
    "known from the file system or the Hub without downloading it.",
)
PROVENANCE = Rule(
    "HU607",
    "Provenance requirement is not met",
    Severity.HIGH,
    CAT,
    "The policy requires the chat template to match an upstream model's (`match`) or an "
    "upstream model to be known (`known`), and the comparison says otherwise. A requirement "
    "that cannot be checked, because no upstream was found or its template could not be read, is "
    "reported as not met: an unavailable check must not read as a pass.",
)
BASE_MODEL = Rule(
    "HU608",
    "Required metadata is missing",
    Severity.HIGH,
    CAT,
    "The policy requires `general.base_model.*` metadata, which says what the model was made "
    "from, and the file has none.",
)

SUPPRESSION_EXPIRED = Rule(
    "HU609",
    "A suppression has expired",
    Severity.MEDIUM,
    CAT,
    "A `[[suppress]]` entry in the policy file has passed its `expires` date. It no longer "
    "hides anything, so the findings it covered are reported again, and this finding says which "
    "entry lapsed. Fix the findings, or renew the entry with a new date and a fresh reason.",
)

RULES = (
    LICENSE,
    ARCHITECTURE,
    QUANTIZER,
    SOURCE,
    FILE_TYPE,
    MAX_SIZE,
    PROVENANCE,
    BASE_MODEL,
    SUPPRESSION_EXPIRED,
)

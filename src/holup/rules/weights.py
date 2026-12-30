"""Rules for the weights themselves (`holup scan --weights`).

These need tensor data, which the default scan never reads, so they are not part of `CHECKS`;
they run from `holup.weights` when asked for, on local files only.
"""

from holup.findings import Rule, Severity

CAT = "weights"


def _r(rule_id: str, title: str, severity: Severity, rationale: str) -> Rule:
    return Rule(rule_id, title, severity, CAT, rationale)


NONFINITE_VALUES = _r(
    "HU331",
    "NaN or infinite values in a tensor",
    Severity.HIGH,
    "A float tensor (F16, BF16, F32 or F64) holds values whose exponent bits are all ones. One "
    "NaN weight spreads through every matrix product after it and the logits come out as NaN, "
    "so the model prints garbage or nothing. Real checkpoints hold none. Common causes are a "
    "training run that diverged, an overflow while converting to F16, and edited bytes. A "
    "tensor with only infinities is reported at medium severity.",
)
NONFINITE_SCALES = _r(
    "HU332",
    "NaN or infinite quantization scale",
    Severity.HIGH,
    "A block-quantized tensor stores one or more half-precision scales per block (d, dmin, or "
    "the super-block scales of the K-quants). Every weight in a block is its small integer "
    "times that scale, so one NaN or infinite scale ruins 32 to 256 weights, and the damage "
    "spreads like a NaN weight. This is the usual signature of a broken quantization or of a "
    "file whose bytes were altered.",
)
ZERO_TENSOR = _r(
    "HU333",
    "Tensor is entirely zero",
    Severity.MEDIUM,
    "Every byte of a float tensor is zero. A projection or embedding that is all zeros makes "
    "its layer output nothing, which usually means a failed conversion or a wiped tensor. "
    "One-dimensional tensors (zero-initialised biases are legitimate) are reported at low "
    "severity.",
)
ZERO_SCALES = _r(
    "HU334",
    "Every quantization scale of a tensor is zero",
    Severity.MEDIUM,
    "All the scale fields of a block-quantized tensor are zero, so it decodes to exactly zero "
    "whatever its quantized values say. Single blocks with a zero scale are normal (a block "
    "of zero weights); a whole tensor is not.",
)
NOT_READ = _r(
    "HU335",
    "Tensor data was not read",
    Severity.INFO,
    "`--weights` reads tensor data from local files only: reading many gigabytes over the "
    "network is not what a remote scan is for. A file whose header could not be read in full, "
    "or that is big-endian, is skipped too. The scan says so instead of passing quietly.",
)
SUMMARY = _r(
    "HU336",
    "Weight check summary",
    Severity.INFO,
    "How much tensor data was read and how many tensors were checked, so a clean result can be "
    "read for what it covers. With `--weights-sample` only a fraction of each large tensor is "
    "read, and the summary says so.",
)
NOT_CHECKED = _r(
    "HU337",
    "Tensor type not checked",
    Severity.INFO,
    "holup decodes the scale fields of the block layouts it has confirmed in ggml's source "
    "(ggml-common.h) and the float types. Tensors of any other type (integer tensors, MXFP4, "
    "NVFP4, the activation-only Q8_1 and Q8_K) are left alone rather than guessed at, and "
    "listed here.",
)

RULES: tuple[Rule, ...] = (
    NONFINITE_VALUES,
    NONFINITE_SCALES,
    ZERO_TENSOR,
    ZERO_SCALES,
    NOT_READ,
    SUMMARY,
    NOT_CHECKED,
)

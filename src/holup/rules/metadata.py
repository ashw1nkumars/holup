"""Rules about metadata values, independent of the chat template (which has its own rules)."""

import base64
import binascii
import re

from holup.findings import Finding, Rule, Severity
from holup.gguf import INTEGER_TYPES, ArrayValue, GGUFFile, MetaEntry
from holup.rules.template import TEMPLATE_KEY
from holup.textutil import URL_RE, invisible_characters, printable

CAT = "metadata"
MAX_STRING_CHARS = 1024 * 1024
BLOB_MIN_CHARS = 256
BIG_STRING_EXEMPT = frozenset({"tokenizer.huggingface.json"})


def _r(rule_id: str, title: str, severity: Severity, rationale: str) -> Rule:
    return Rule(rule_id, title, severity, CAT, rationale)


URL_IN_KEY = _r(
    "HU201",
    "URL in a metadata value that is not meant to hold one",
    Severity.MEDIUM,
    "Links belong in a few documented keys such as general.url and general.repo_url. A URL "
    "elsewhere, for example in a description or a tokenizer field, can steer tools or readers "
    "that follow links.",
)
BLOB = _r(
    "HU202",
    "Long base64 or hex blob in a string value",
    Severity.MEDIUM,
    "Real metadata is prose, names and numbers. A long unbroken run of base64 or hex characters "
    "is how binary data is smuggled through a text field. When the payload rules (HU701 to "
    "HU704) identify what the blob holds, their finding replaces this one.",
)
SIGNATURE = _r(
    "HU203",
    "Executable or pickle signature inside a value",
    Severity.HIGH,
    "The value starts like a Windows or Linux executable, a Mach-O binary, a shell script, a "
    "zip archive or a Python pickle, either directly or after base64 decoding. This is the quick "
    "prefix test. When the payload rules (HU701 to HU704) identify the same value with a full "
    "header check, their finding replaces this one so it is reported once.",
)
BIG_STRING = _r(
    "HU204",
    "Very large string value",
    Severity.LOW,
    "A single string is over 1 MiB. Large strings hide payloads and make tools slow or run out "
    "of memory. The embedded tokenizer JSON is exempt.",
)
UNKNOWN_NAMESPACE = _r(
    "HU205",
    "Keys outside the known namespaces",
    Severity.INFO,
    "The specification reserves general, tokenizer and the architecture name. Other prefixes "
    "are community extensions. This is informational only.",
)
WRONG_TYPE = _r(
    "HU206",
    "Well-known key has an unexpected type",
    Severity.LOW,
    "A key defined by the specification holds the wrong kind of value. Tools may ignore it, and "
    "a chat template stored with the wrong type is never analyzed.",
)
NO_ARCHITECTURE = _r(
    "HU207",
    "general.architecture is missing",
    Severity.LOW,
    "The specification requires general.architecture. Without it a loader cannot tell which "
    "tensors and keys to expect.",
)
HIDDEN_CHARS = _r(
    "HU208",
    "Invisible characters in a metadata string",
    Severity.HIGH,
    "Zero-width, tag and bidirectional control characters make a value read differently to a "
    "person than to a program or model.",
)

RULES = (
    URL_IN_KEY,
    BLOB,
    SIGNATURE,
    BIG_STRING,
    UNKNOWN_NAMESPACE,
    WRONG_TYPE,
    NO_ARCHITECTURE,
    HIDDEN_CHARS,
)

URL_KEYS = frozenset(
    {"general.url", "general.repo_url", "general.doi", "general.license.link"}
    | {"general.source.url", "general.source.doi", "general.source.repo_url"}
)
KNOWN_NAMESPACES = frozenset(
    {"general", "tokenizer", "split", "quantize", "adapter", "imatrix", "clip"}
)
EXPECTED_STRING = frozenset({"general.architecture", "general.name", "tokenizer.ggml.model"})
EXPECTED_INT = frozenset({"general.alignment", "general.quantization_version", "general.file_type"})

_B64_RE = re.compile(rf"[A-Za-z0-9+/_-]{{{BLOB_MIN_CHARS},}}={{0,2}}")
_HEX_RE = re.compile(rf"[0-9a-fA-F]{{{BLOB_MIN_CHARS},}}")
_MAGIC = (
    (b"\x7fELF", "ELF executable"),
    (b"MZ", "Windows executable"),
    (b"\xcf\xfa\xed\xfe", "Mach-O binary"),
    (b"\xce\xfa\xed\xfe", "Mach-O binary"),
    (b"\xfe\xed\xfa\xcf", "Mach-O binary"),
    (b"\xfe\xed\xfa\xce", "Mach-O binary"),
    (b"\xca\xfe\xba\xbe", "Mach-O universal binary or Java class"),
    (b"#!", "shell script"),
    (b"PK\x03\x04", "zip archive"),
    (b"\x80\x02", "Python pickle"),
    (b"\x80\x03", "Python pickle"),
    (b"\x80\x04", "Python pickle"),
    (b"\x80\x05", "Python pickle"),
)


def _compact(text: str) -> str:
    """Drop line wrapping, but leave text with spaces alone: prose is not a blob."""
    return "" if " " in text else "".join(text.split())


def _binary_signature(raw: bytes) -> str | None:
    return next((name for magic, name in _MAGIC if raw.startswith(magic)), None)


def _text_signature(text: str) -> str | None:
    head = text[:4096]
    if head.startswith("\x7fELF"):
        return "ELF executable"
    if head.startswith("MZ") and "This program cannot be run" in head:
        return "Windows executable"
    if head.startswith("#!") and "/" in head.split("\n", 1)[0]:
        return "shell script"
    lowered = head.lower()
    if "<?php" in lowered or "<script" in lowered:
        return "web script"
    compact = _compact(text)
    if _B64_RE.fullmatch(compact):
        padded = compact[:64]
        padded += "=" * (-len(padded) % 4)
        try:
            raw = base64.b64decode(padded.replace("-", "+").replace("_", "/"))
        except (binascii.Error, ValueError):
            return None
        found = _binary_signature(raw)
        return f"{found} (base64)" if found else None
    return None


# Per-entry link keys: general.base_model.N.url, general.dataset.N.repo_url, and so on.
_LINKED_ENTRY_KEY = re.compile(r"general\.(?:base_model|dataset)\.\d+\.(?:url|repo_url|doi)")


def _url_allowed(key: str) -> bool:
    if key in URL_KEYS:
        return True
    return bool(_LINKED_ENTRY_KEY.fullmatch(key))


def _strings(entry: MetaEntry) -> list[str]:
    value = entry.value
    if isinstance(value, str):
        return [value]
    if isinstance(value, ArrayValue) and value.items and not value.beyond_cap:
        return [item for item in value.items if isinstance(item, str)]
    return []


def _namespace_findings(gguf: GGUFFile) -> list[Finding]:
    arch = gguf.get("general.architecture")
    known = KNOWN_NAMESPACES | ({arch} if isinstance(arch, str) else set())
    unknown = sorted({e.key.split(".", 1)[0] for e in gguf.metadata if e.key} - known)
    if not unknown:
        return []
    shown = ", ".join(printable(name, 30) for name in unknown[:10])
    more = f" and {len(unknown) - 10} more" if len(unknown) > 10 else ""
    return [UNKNOWN_NAMESPACE.finding(f"namespaces: {shown}{more}")]


def _type_findings(entry: MetaEntry) -> list[Finding]:
    where = f"metadata {entry.key!r}"
    key = entry.key
    is_template = key == TEMPLATE_KEY or key.startswith(TEMPLATE_KEY + ".")
    if entry.value is None:
        return []
    if (key in EXPECTED_STRING or is_template) and not isinstance(entry.value, str):
        severity = Severity.MEDIUM if is_template else None
        return [WRONG_TYPE.finding("expected a string", where, entry.offset, severity)]
    if key in EXPECTED_INT and entry.value_type not in INTEGER_TYPES:
        return [WRONG_TYPE.finding("expected an integer", where, entry.offset)]
    return []


def check(gguf: GGUFFile) -> list[Finding]:
    findings: list[Finding] = []
    foreign = gguf.format != "gguf"  # safetensors: only the string rules apply
    for entry in gguf.metadata:
        where = f"metadata {entry.key!r}"
        if not foreign:
            findings += _type_findings(entry)
        is_template = entry.key == TEMPLATE_KEY or entry.key.startswith(TEMPLATE_KEY + ".")
        if isinstance(entry.value, ArrayValue) and entry.value.prefix:
            found = _binary_signature(entry.value.prefix)
            if found:
                msg = f"byte array starts like a {found}"
                findings.append(SIGNATURE.finding(msg, where, entry.offset))
        for text in _strings(entry):
            if not is_template:
                findings += _string_findings(entry, where, text)
    if foreign:
        return findings
    if "general.architecture" not in {e.key for e in gguf.metadata} and gguf.complete:
        findings.append(NO_ARCHITECTURE.finding("key not found"))
    return findings + _namespace_findings(gguf)


def _string_findings(entry: MetaEntry, where: str, text: str) -> list[Finding]:
    found: list[Finding] = []
    key = entry.key
    url = URL_RE.search(text)
    if url and not _url_allowed(key):
        found.append(URL_IN_KEY.finding(printable(url.group(0), 60), where, entry.offset))
    compact = _compact(text)
    if _B64_RE.fullmatch(compact) or _HEX_RE.fullmatch(compact):
        found.append(BLOB.finding(f"{len(compact)} characters", where, entry.offset))
    signature = _text_signature(text)
    if signature:
        found.append(SIGNATURE.finding(f"value looks like a {signature}", where, entry.offset))
    if len(text) > MAX_STRING_CHARS and key not in BIG_STRING_EXEMPT:
        found.append(BIG_STRING.finding(f"{len(text)} characters", where, entry.offset))
    hidden = invisible_characters(text)
    if hidden:
        listed = ", ".join(f"{code} x{n}" for code, n in hidden.most_common(6))
        found.append(
            HIDDEN_CHARS.finding(f"{sum(hidden.values())} ({listed})", where, entry.offset)
        )
    return found

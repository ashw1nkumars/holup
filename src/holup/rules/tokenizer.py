"""Rules for the tokenizer: special-token ids, token types and role markers.

They run only when the token list was kept in full (the reader caps it), and skip quietly when
the types are missing or malformed. Token types: 1 normal, 2 unknown, 3 control, 4 user-defined,
5 unused, 6 byte.
"""

import re
from collections import defaultdict

from holup.findings import Finding, Rule, Severity
from holup.gguf import STRING, TOKEN_TYPE_KEY, TOKENS_KEY, ArrayValue, GGUFFile
from holup.rules.consistency import holds_only_mtp_blocks
from holup.rules.template import extract_templates, string_literals
from holup.textutil import invisible_characters, printable

CAT = "tokenizer"
NORMAL = 1
CONTROL = 3
USER_DEFINED = 4
MAX_LISTED = 5
STOP_KEYS = ("tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id")
NO_TOKEN = (-1, 2**32 - 1, 2**64 - 1)  # loaders read these as "no such token"

_ID_KEY_RE = re.compile(r"tokenizer\.ggml\.[a-z0-9_]+_token_id")
_PLAIN_WORD_RE = re.compile(r"[A-Za-z0-9]{2,}")
_SPACE_MARKS = "\u2581\u0120"
_ROLE_MARKER_RE = re.compile(r"<[|\uff5c][^<>|\uff5c\s]{1,59}[|\uff5c]>")


def _r(rule_id: str, title: str, severity: Severity, rationale: str) -> Rule:
    return Rule(rule_id, title, severity, CAT, rationale)


BAD_SPECIAL_ID = _r(
    "HU401",
    "Special-token id is not a valid token index",
    Severity.HIGH,
    "A tokenizer.ggml.*_token_id value is negative or at least the number of tokens. Loaders "
    "that index the vocabulary with it read outside the table. The no-token markers -1 and "
    "0xFFFFFFFF are not reported.",
)
STOP_IS_WORD = _r(
    "HU402",
    "End-of-sequence token is an ordinary word",
    Severity.MEDIUM,
    "The end-of-sequence or end-of-turn id points at a normal-type token whose text is a plain "
    "word once space markers are removed. Generation would stop whenever the model writes that "
    "word. Markers such as </s> or <|im_end|> are not words and are not reported.",
)
HIDDEN_IN_SPECIAL = _r(
    "HU403",
    "Invisible characters in a control or user-defined token",
    Severity.MEDIUM,
    "Zero-width, tag or bidirectional characters in the text of a special token make it look "
    "like another token. Normal and byte tokens are exempt because multilingual vocabularies "
    "contain joiners legitimately.",
)
DUPLICATE_SPECIAL = _r(
    "HU404",
    "Two special tokens share the same text",
    Severity.LOW,
    "Two control or user-defined tokens have identical text, so the tokenizer can only ever "
    "produce one of them and the other id is unreachable from text.",
)
UNMARKED_ROLE = _r(
    "HU405",
    "Role marker is a special token in one place and ordinary text in another",
    Severity.LOW,
    "The chat template writes role markers of the form <|...|>. Some are control or "
    "user-defined tokens, but another is in the vocabulary as an ordinary token, so it is "
    "tokenized as plain text and the roles are separated less strongly than the template "
    "suggests. Templates whose markers are all plain text (TinyLlama, OLMo 2) and markers "
    "missing from the vocabulary (tool markers shared between model sizes) are not reported, "
    "and neither are files that hold only multi-token-prediction blocks (draft heads), which "
    "never tokenize a prompt. "
    "The template is parsed, never rendered.",
)

RULES = (BAD_SPECIAL_ID, STOP_IS_WORD, HIDDEN_IN_SPECIAL, DUPLICATE_SPECIAL, UNMARKED_ROLE)


def _full_list(value: object) -> list | None:
    if isinstance(value, ArrayValue) and value.items is not None:
        return value.items if len(value.items) == value.length else None
    return None


def _vocabulary(gguf: GGUFFile) -> tuple[list[str], bytes | None] | None:
    """The token texts and, when usable, their types as bytes (fast to scan)."""
    tokens = gguf.get(TOKENS_KEY)
    if not isinstance(tokens, ArrayValue) or tokens.elem_type != STRING:
        return None
    texts = _full_list(tokens)
    if texts is None or set(map(type, texts)) - {str}:
        return None
    types = _full_list(gguf.get(TOKEN_TYPE_KEY))
    if types is None or len(types) != len(texts) or set(map(type, types)) - {int}:
        return texts, None
    try:
        return texts, bytes(types)
    except ValueError:
        return texts, None


def _int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _id_findings(gguf: GGUFFile, count: int) -> list[Finding]:
    findings = []
    for entry in gguf.metadata:
        if not _ID_KEY_RE.fullmatch(entry.key):
            continue
        token_id = _int(entry.value)
        if token_id is None or token_id in NO_TOKEN:
            continue
        if token_id < 0 or token_id >= count:
            msg = f"id {token_id} is outside the {count} tokens"
            findings.append(BAD_SPECIAL_ID.finding(msg, f"metadata {entry.key!r}", entry.offset))
    return findings


def _stop_findings(gguf: GGUFFile, texts: list[str], kinds: bytes) -> list[Finding]:
    findings = []
    for key in STOP_KEYS:
        token_id = _int(gguf.get(key))
        if token_id is None or not 0 <= token_id < len(texts) or kinds[token_id] != NORMAL:
            continue
        word = texts[token_id].strip(_SPACE_MARKS + " \t\r\n")
        if _PLAIN_WORD_RE.fullmatch(word):
            msg = f"id {token_id} is the normal token {printable(texts[token_id], 40)!r}"
            findings.append(STOP_IS_WORD.finding(msg, f"metadata {key!r}"))
    return findings


def _special_indices(kinds: bytes) -> list[int]:
    found = []
    for kind in (CONTROL, USER_DEFINED):
        at = kinds.find(kind)
        while at >= 0:
            found.append(at)
            at = kinds.find(kind, at + 1)
    return sorted(found)


def _special_findings(texts: list[str], special: list[int]) -> list[Finding]:
    findings: list[Finding] = []
    seen: dict[str, int] = {}
    repeated: dict[str, list[int]] = defaultdict(list)
    hidden: list[str] = []
    for index in special:
        text = texts[index]
        if text in seen:
            repeated[text] = repeated[text] or [seen[text]]
            repeated[text].append(index)
        else:
            seen[text] = index
        if invisible_characters(text):
            hidden.append(f"{index} {printable(text, 30)!r}")
    if hidden:
        listed = ", ".join(hidden[:MAX_LISTED])
        more = f" and {len(hidden) - MAX_LISTED} more" if len(hidden) > MAX_LISTED else ""
        findings.append(
            HIDDEN_IN_SPECIAL.finding(f"{len(hidden)} tokens: {listed}{more}", TOKENS_KEY)
        )
    if repeated:
        shown = [
            f"{printable(t, 30)!r} at {', '.join(map(str, ids[:3]))}" for t, ids in repeated.items()
        ]
        more = f" and {len(shown) - MAX_LISTED} more" if len(shown) > MAX_LISTED else ""
        msg = f"{len(repeated)} repeated texts: {'; '.join(shown[:MAX_LISTED])}{more}"
        findings.append(DUPLICATE_SPECIAL.finding(msg, TOKENS_KEY))
    return findings


def _role_findings(gguf: GGUFFile, texts: list[str], special_ids: list[int]) -> list[Finding]:
    if holds_only_mtp_blocks(gguf):
        return []  # a draft head never sees a prompt: the main model tokenizes it
    special = {texts[i] for i in special_ids}
    findings = []
    for key, source, offset in extract_templates(gguf):
        literals = string_literals(source)
        if literals is None:
            continue
        markers = {m for text in literals for m in _ROLE_MARKER_RE.findall(text)}
        plain = sorted(m for m in markers - special if m in texts)
        if plain and markers & special:
            shown = ", ".join(printable(m, 40) for m in plain[:MAX_LISTED])
            more = f" and {len(plain) - MAX_LISTED} more" if len(plain) > MAX_LISTED else ""
            msg = f"ordinary tokens although other markers are special: {shown}{more}"
            findings.append(UNMARKED_ROLE.finding(msg, key, offset))
    return findings


def check(gguf: GGUFFile) -> list[Finding]:
    vocabulary = _vocabulary(gguf)
    if vocabulary is None:
        return []
    texts, kinds = vocabulary
    findings = _id_findings(gguf, len(texts))
    if kinds is not None:
        findings += _stop_findings(gguf, texts, kinds)
        special = _special_indices(kinds)
        findings += _special_findings(texts, special)
        findings += _role_findings(gguf, texts, special)
    return findings

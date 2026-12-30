import re
import unicodedata
from collections import Counter

URL_RE = re.compile(r"(?i)\b(?:https?|ftp|wss?)://\S+")


def is_invisible(ch: str) -> bool:
    """Zero-width, bidirectional, tag and other control characters, except newline, CR and tab."""
    category = unicodedata.category(ch)
    return category in ("Cf", "Zl", "Zp") or (category == "Cc" and ch not in "\n\r\t")


def invisible_characters(text: str) -> Counter[str]:
    """Count zero-width, bidirectional, tag and other control characters, by code point."""
    return Counter(f"U+{ord(ch):04X}" for ch in text if is_invisible(ch))


def printable(text: str, limit: int = 80) -> str:
    """Make untrusted text safe to print: escape control and invisible characters, then cut."""
    out: list[str] = []
    for ch in text:
        if ch.isprintable():
            out.append(ch)
        elif ch == "\n":
            out.append("\\n")
        else:
            out.append(f"\\u{ord(ch):04x}" if ord(ch) <= 0xFFFF else f"\\U{ord(ch):08x}")
        if len(out) >= limit:
            out.append("...")
            break
    return "".join(out)


def _unsafe(ch: str) -> bool:
    """Characters that are invisible, or that XML 1.0 and JSON consumers may reject."""
    code = ord(ch)
    return (
        ch == "\r"
        or is_invisible(ch)
        or 0xD800 <= code <= 0xDFFF
        or code in (0xFFFE, 0xFFFF)
        or 0xFDD0 <= code <= 0xFDEF
        or (code > 0xFFFF and code & 0xFFFE == 0xFFFE)
    )


def plain_text(text: str, limit: int | None = None) -> str:
    """Untrusted text for a document format: invisible, control, surrogate and non-character
    code points become visible `\\uXXXX` escapes, so nothing is dropped silently and the result is
    valid XML text. Newlines and tabs stay. `limit` cuts the result and adds `...`."""
    out: list[str] = []
    for ch in text:
        if _unsafe(ch):
            code = ord(ch)
            out.append(f"\\u{code:04x}" if code <= 0xFFFF else f"\\U{code:08x}")
        else:
            out.append(ch)
    result = "".join(out)
    if limit is not None and len(result) > limit:
        return result[: limit - 3] + "..."
    return result


def one_line(text: str, limit: int = 200) -> str:
    """Untrusted text as a single line with single spaces: what `xs:token` accepts."""
    return " ".join(printable(text, limit).split())

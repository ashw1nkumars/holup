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

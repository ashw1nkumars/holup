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

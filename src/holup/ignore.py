"""The .holupignore file.

One rule per line: `RULE_ID` ignores a rule everywhere, `RULE_ID PATH_GLOB` only for matching
files, and `* PATH_GLOB` ignores every rule for matching files. A pattern with no slash matches
the file name, otherwise the path relative to the ignore file. `#` starts a comment.
"""

import fnmatch
from dataclasses import dataclass, field
from pathlib import Path

from holup.findings import Finding
from holup.rules import rule_by_id


def path_matches(glob: str | None, path: Path, base: Path) -> bool:
    """Ignore-file matching: no glob matches all, no slash matches the name, else the path
    relative to `base`."""
    if glob is None:
        return True
    if "/" not in glob:
        return fnmatch.fnmatchcase(path.name, glob)
    try:
        relative = path.resolve().relative_to(base.resolve())
    except ValueError:
        relative = path
    return fnmatch.fnmatchcase(relative.as_posix(), glob)


@dataclass(frozen=True)
class IgnoreEntry:
    rule_id: str  # a rule id, or "*" for every rule
    glob: str | None


@dataclass
class IgnoreRules:
    entries: list[IgnoreEntry] = field(default_factory=list)
    base: Path = field(default_factory=Path.cwd)

    def _matches(self, glob: str | None, path: Path) -> bool:
        return path_matches(glob, path, self.base)

    def suppresses(self, finding: Finding, path: str | Path) -> bool:
        target = Path(path)
        return any(
            entry.rule_id in ("*", finding.rule_id) and self._matches(entry.glob, target)
            for entry in self.entries
        )


def parse_ignore(text: str, base: Path | None = None) -> IgnoreRules:
    """Parse ignore-file text. Raises ValueError, naming the line, on anything unrecognized."""
    entries: list[IgnoreEntry] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split(None, 1)
        rule_id = parts[0].upper()
        if rule_id != "*" and rule_by_id(rule_id) is None:
            raise ValueError(f"line {number}: unknown rule {parts[0]!r}")
        glob = parts[1].strip() if len(parts) > 1 else None
        if rule_id == "*" and glob is None:
            raise ValueError(f"line {number}: '*' needs a path pattern")
        entries.append(IgnoreEntry(rule_id, glob))
    return IgnoreRules(entries, base or Path.cwd())


def load_ignore(path: str | Path) -> IgnoreRules:
    """Read an ignore file. Raises OSError or ValueError."""
    file = Path(path)
    return parse_ignore(file.read_text(encoding="utf-8"), file.resolve().parent)

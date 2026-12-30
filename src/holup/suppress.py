"""Annotated suppressions: the `[[suppress]]` entries of `holup.toml`.

Each entry names a rule (an id or a glob such as `HU2*`), optionally a path glob, and says why in
a required `reason`. An `expires` date ends it: after that day the entry stops suppressing and
the scan reports `HU609`. `.holupignore` is separate and unchanged.
"""

import fnmatch
from dataclasses import dataclass
from datetime import date

from holup.findings import Finding


@dataclass(frozen=True)
class Suppression:
    number: int  # 1-based position in the file, for messages
    rule: str  # rule id or fnmatch glob, upper case
    reason: str
    path: str | None = None
    owner: str | None = None
    expires: date | None = None

    def matches_rule(self, finding: Finding) -> bool:
        return fnmatch.fnmatchcase(finding.rule_id, self.rule)

    def expired(self, today: date) -> bool:
        """An entry is valid through its `expires` day."""
        return self.expires is not None and today > self.expires

    def describe(self) -> str:
        where = f" in {self.path}" if self.path else ""
        return f"suppress[{self.number}] ({self.rule}{where})"


@dataclass(frozen=True)
class SuppressedFinding:
    """A finding a `[[suppress]]` entry hid, with the entry's justification."""

    finding: Finding
    reason: str
    owner: str | None = None
    expires: date | None = None

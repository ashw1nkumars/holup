"""Policy as code: one file that says which models a team accepts.

`holup.toml` (a `[policy]` table) or the `[tool.holup]` table of `pyproject.toml` is read for
every scan. It sets the failure threshold, per-rule severities and what a model may be (license,
architecture, quantizer, source, file type, size, provenance). Violations are ordinary findings
(`HU601` to `HU608`), so ignore files, severities, exit codes and every report format apply.

The file is validated strictly: an unknown key, a wrong type, an unknown rule id, a bad severity,
size or glob is an error that names the key path. A typo must not turn a check off.
"""

import difflib
import fnmatch
import json
import re
import tomllib
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from datetime import date
from pathlib import Path

from holup.engine import ScanResult
from holup.findings import Finding, Rule, Severity
from holup.ggml_types import FILE_TYPES
from holup.gguf import GGUFFile
from holup.ignore import IgnoreRules, path_matches
from holup.licenses import normalize_license
from holup.provenance import DIFFERENT, MATCH, ONLY_GGUF, ProvenanceReport, label
from holup.remote import human_size
from holup.rules import ALL_RULES, rule_by_id
from holup.rules import policy as rules
from holup.signing import Trust
from holup.suppress import SuppressedFinding, Suppression
from holup.textutil import printable

POLICY_FILE = "holup.toml"
PYPROJECT_FILE = "pyproject.toml"
MAX_LISTED = 8

TOP_KEYS = (
    "fail-on",
    "online",
    "known-bad",
    "weights",
    "weights-sample",
    "violation-severity",
    "severity",
    "allow",
    "deny",
    "require",
    "signature",
)
TABLE_KEYS = (*TOP_KEYS, "override")
LIST_KEYS = ("licenses", "architectures", "quantized-by", "sources", "file-types")
REQUIRE_KEYS = ("license", "base-model", "source", "provenance", "max-size")
SIGNATURE_KEYS = (
    "require",
    "public-key",
    "certificate-chain",
    "ca-roots",
    "identity",
    "issuer",
    "trust-config",
    "staging",
)
OVERRIDE_KEYS = ("paths", "fail-on", "severity")
SUPPRESS_KEYS = ("rule", "path", "reason", "owner", "expires")
PROVENANCE_MODES = ("match", "known")


class PolicyError(ValueError):
    """The policy file is unreadable or invalid. The message names the file and the key."""


# ---------------------------------------------------------------------------------------------
# The model.


@dataclass(frozen=True)
class Lists:
    """The five value lists of `allow` or `deny`. None means the key is absent."""

    licenses: tuple[str, ...] | None = None
    architectures: tuple[str, ...] | None = None
    quantized_by: tuple[str, ...] | None = None
    sources: tuple[str, ...] | None = None
    file_types: tuple[str, ...] | None = None

    def get(self, key: str) -> tuple[str, ...] | None:
        return getattr(self, key.replace("-", "_"))


@dataclass(frozen=True)
class Require:
    license: bool = False
    base_model: bool = False
    source: bool = False
    provenance: str | None = None
    max_size: int | None = None
    max_size_text: str | None = None  # as written, for display


@dataclass(frozen=True)
class SignaturePolicy:
    """What a `model.sig` next to a model is checked against (`[policy.signature]`)."""

    trust: Trust  # paths are already relative to the working directory or absolute
    require: bool = False  # a file with no signature is a violation (HU816)


@dataclass(frozen=True)
class Override:
    paths: tuple[str, ...]
    fail_on: str | None = None  # a severity label or "none"
    severity: dict[str, Severity | None] = field(default_factory=dict)  # None means off


@dataclass(frozen=True)
class Policy:
    origin: str  # the file as the user named or found it
    base: Path  # globs in overrides are relative to this directory
    root: str = "policy"  # the table that held it, for messages
    fail_on: str | None = None
    online: bool = False
    known_bad: str | None = None  # a known-bad list, relative to the policy file
    weights: bool = False  # read tensor data of local files (rules HU331 to HU337)
    weights_sample: int | None = None  # percent of each large tensor; None reads all
    violation_severity: Severity = Severity.HIGH
    severity: dict[str, Severity | None] = field(default_factory=dict)
    allow: Lists = field(default_factory=Lists)
    deny: Lists = field(default_factory=Lists)
    require: Require = field(default_factory=Require)
    signature: SignaturePolicy | None = None
    overrides: tuple[Override, ...] = ()
    suppressions: tuple[Suppression, ...] = ()

    @property
    def runs_provenance(self) -> bool:
        """Whether a scan under this policy must compare templates with the upstream."""
        return self.online or self.require.provenance is not None

    def _matching(self, path: str | Path) -> Iterable[Override]:
        target = Path(path)
        return (
            o for o in self.overrides if any(path_matches(g, target, self.base) for g in o.paths)
        )

    def severities_for(self, path: str | Path) -> dict[str, Severity | None]:
        """Rule id to severity (None for off) for one file: the base table, then each matching
        override in file order."""
        merged = dict(self.severity)
        for override in self._matching(path):
            merged.update(override.severity)
        return merged

    def fail_on_for(self, path: str | Path) -> str | None:
        """The policy's own threshold for a file ("none" or a severity label), if it sets one."""
        value = self.fail_on
        for override in self._matching(path):
            if override.fail_on is not None:
                value = override.fail_on
        return value


# ---------------------------------------------------------------------------------------------
# Reading and validating.


class _Reader:
    def __init__(self, origin: str, root: str) -> None:
        self.origin = origin
        self.root = root

    def error(self, where: str, message: str) -> PolicyError:
        return PolicyError(f"{self.origin}: {self.root}{where}: {message}")

    def table(self, value: object, where: str, what: str = "a table") -> dict[str, object]:
        if not isinstance(value, dict):
            raise self.error(where, f"expected {what}, found {_kind(value)}")
        return value

    def keys(self, table: dict[str, object], allowed: tuple[str, ...], where: str) -> None:
        for key in table:
            if key not in allowed:
                near = difflib.get_close_matches(key, allowed, n=1)
                hint = f", did you mean {near[0]!r}?" if near else f" (known: {', '.join(allowed)})"
                raise self.error(f"{where}.{key}" if where else f".{key}", f"unknown key{hint}")

    def boolean(self, value: object, where: str) -> bool:
        if not isinstance(value, bool):
            raise self.error(where, f"expected true or false, found {_kind(value)}")
        return value

    def percent(self, value: object, where: str) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 100:
            raise self.error(where, f"expected a whole number from 1 to 100, found {_kind(value)}")
        return value

    def text(self, value: object, where: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise self.error(where, f"expected a non-empty string, found {_kind(value)}")
        return value

    def strings(self, value: object, where: str) -> tuple[str, ...]:
        if not isinstance(value, list):
            raise self.error(where, f"expected a list of strings, found {_kind(value)}")
        return tuple(self.text(item, f"{where}[{n}]") for n, item in enumerate(value, start=1))

    def severity(self, value: object, where: str, *, off: bool = False, none: bool = False):
        extra = (["off"] if off else []) + (["none"] if none else [])
        choices = ", ".join([s.label for s in Severity] + extra)
        if not isinstance(value, str):
            raise self.error(where, f"expected one of {choices}, found {_kind(value)}")
        word = value.strip().lower()
        if off and word == "off":
            return None
        if none and word == "none":
            return "none"
        try:
            level = Severity.parse(word)
        except ValueError:
            raise self.error(where, f"unknown severity {value!r}, choose from {choices}") from None
        return level.label if none else level

    def rule_levels(self, value: object, where: str) -> dict[str, Severity | None]:
        table = self.table(value, where)
        levels: dict[str, Severity | None] = {}
        for raw, level in table.items():
            rule_id = raw.upper()
            if rule_by_id(rule_id) is None:
                raise self.error(f"{where}.{raw}", f"unknown rule {raw!r}")
            if rule_id in levels:
                raise self.error(f"{where}.{raw}", f"rule {rule_id} is set twice")
            levels[rule_id] = self.severity(level, f"{where}.{raw}", off=True)
        return levels

    def globs(self, value: object, where: str, prefix: str | None = None) -> tuple[str, ...]:
        found = self.strings(value, where)
        if not found:
            raise self.error(where, "expected at least one pattern")
        for number, glob in enumerate(found, start=1):
            problem = _glob_problem(glob)
            if problem is None and prefix and not glob.lower().startswith(prefix):
                problem = f"must start with {prefix}"
            if problem:
                raise self.error(f"{where}[{number}]", f"bad pattern {glob!r}: {problem}")
        return found


def _kind(value: object) -> str:
    names = {
        bool: "a boolean",
        int: "an integer",
        float: "a number",
        str: "a string",
        list: "a list",
        dict: "a table",
    }
    return names.get(type(value), type(value).__name__)


def _glob_problem(glob: str) -> str | None:
    if not glob.strip():
        return "it is empty"
    if "\x00" in glob:
        return "it contains a NUL character"
    i = 0
    while i < len(glob):
        if glob[i] == "[":
            j = i + 1
            if j < len(glob) and glob[j] == "!":
                j += 1
            if j < len(glob) and glob[j] == "]":
                j += 1
            while j < len(glob) and glob[j] != "]":
                j += 1
            if j >= len(glob):
                return "a '[' is never closed"
            members = glob[i + 1 : j].lstrip("!")
            for k in range(1, len(members) - 1):
                if members[k] == "-" and members[k - 1] > members[k + 1]:
                    return f"the range {members[k - 1]}-{members[k + 1]} is reversed"
            i = j
        i += 1
    try:
        re.compile(fnmatch.translate(glob))
    except re.error as exc:
        return f"it does not compile ({exc})"
    return None


_SIZE = re.compile(r"(\d+(?:\.\d+)?)\s*([kmgt]?)(?:i?b)?", re.IGNORECASE)
_SCALE = {"": 1, "k": 1 << 10, "m": 1 << 20, "g": 1 << 30, "t": 1 << 40}


def parse_size(value: object) -> int:
    """Bytes from `20G`, `512M`, `1.5GiB` or a plain integer. Suffixes are powers of 1024.
    Raises ValueError."""
    if isinstance(value, bool) or not isinstance(value, int | str):
        raise ValueError(f'expected a size such as "20G", found {_kind(value)}')
    if isinstance(value, int):
        count = value
    else:
        match = _SIZE.fullmatch(value.strip())
        if match is None:
            raise ValueError(f"not a size: {value!r} (use a number with K, M, G or T)")
        count = int(float(match.group(1)) * _SCALE[match.group(2).lower()])
    if count < 1:
        raise ValueError("a size must be at least 1 byte")
    return count


def file_type_name(number: object) -> str | None:
    """The short quantization name for a `general.file_type` number: Q4_K_M, F16, BF16."""
    if isinstance(number, bool) or not isinstance(number, int):
        return None
    name = FILE_TYPES.get(number)
    return None if name is None else _short_type(name)


def _short_type(name: str) -> str:
    return re.sub(r"^(MOSTLY|ALL)_", "", name.upper())


_KNOWN_TYPES = {_short_type(name): name for name in FILE_TYPES.values()}


def _parse_lists(reader: _Reader, value: object, where: str, *, allow: bool) -> Lists:
    table = reader.table(value, where)
    reader.keys(table, LIST_KEYS, where)
    found: dict[str, tuple[str, ...]] = {}
    for key, raw in table.items():
        here = f"{where}.{key}"
        items = reader.strings(raw, here)
        if key == "sources" and items:
            reader.globs(list(items), here, "hf://")
        if key == "file-types":
            for number, item in enumerate(items, start=1):
                if _short_type(item) not in _KNOWN_TYPES:
                    near = difflib.get_close_matches(_short_type(item), list(_KNOWN_TYPES), n=1)
                    hint = f", did you mean {near[0]!r}?" if near else ""
                    raise reader.error(f"{here}[{number}]", f"unknown file type {item!r}{hint}")
        if allow and not items:
            raise reader.error(
                here, "an empty allow list would reject every file, remove the key instead"
            )
        found[key.replace("-", "_")] = items
    return Lists(**found)


def _parse_require(reader: _Reader, value: object, where: str) -> Require:
    table = reader.table(value, where)
    reader.keys(table, REQUIRE_KEYS, where)
    fields: dict[str, object] = {}
    for key in ("license", "base-model", "source"):
        if key in table:
            fields[key.replace("-", "_")] = reader.boolean(table[key], f"{where}.{key}")
    if "provenance" in table:
        mode = table["provenance"]
        if not isinstance(mode, str) or mode not in PROVENANCE_MODES:
            raise reader.error(
                f"{where}.provenance",
                f'expected "match" or "known", found {mode!r}'
                if isinstance(mode, str)
                else f'expected "match" or "known", found {_kind(mode)}',
            )
        fields["provenance"] = mode
    if "max-size" in table:
        try:
            fields["max_size"] = parse_size(table["max-size"])
        except ValueError as exc:
            raise reader.error(f"{where}.max-size", str(exc)) from None
        fields["max_size_text"] = str(table["max-size"])
    return Require(**fields)  # type: ignore[arg-type]


def _parse_signature(reader: _Reader, value: object, where: str, base: Path) -> SignaturePolicy:
    table = reader.table(value, where)
    reader.keys(table, SIGNATURE_KEYS, where)
    require = reader.boolean(table["require"], f"{where}.require") if "require" in table else False

    def path(key: str, item: object) -> Path:
        text = reader.text(item, f"{where}.{key}")
        return base / text

    fields: dict[str, object] = {}
    if "public-key" in table:
        fields["public_key"] = path("public-key", table["public-key"])
    if "certificate-chain" in table:
        names = reader.strings(table["certificate-chain"], f"{where}.certificate-chain")
        if not names:
            raise reader.error(f"{where}.certificate-chain", "expected at least one file")
        fields["certificate_chain"] = tuple(base / n for n in names)
    if "ca-roots" in table:
        fields["ca_roots"] = reader.boolean(table["ca-roots"], f"{where}.ca-roots")
    for key in ("identity", "issuer"):
        if key in table:
            fields[key] = reader.text(table[key], f"{where}.{key}")
    if "trust-config" in table:
        fields["trust_config"] = path("trust-config", table["trust-config"])
    if "staging" in table:
        fields["staging"] = reader.boolean(table["staging"], f"{where}.staging")
    trust = Trust(**fields)  # type: ignore[arg-type]
    try:
        trust.check()
    except ValueError as exc:
        raise reader.error(where, str(exc)) from None
    if (trust.trust_config or trust.staging) and trust.identity is None:
        raise reader.error(where, "trust-config and staging only apply to a Sigstore identity")
    return SignaturePolicy(trust, require)


def _parse_override(reader: _Reader, value: object, where: str) -> Override:
    table = reader.table(value, where)
    reader.keys(table, OVERRIDE_KEYS, where)
    if "paths" not in table:
        raise reader.error(where, "missing key 'paths'")
    if "fail-on" not in table and "severity" not in table:
        raise reader.error(where, "an override needs 'fail-on' or 'severity', or it does nothing")
    paths = reader.globs(table["paths"], f"{where}.paths")
    fail_on = None
    if "fail-on" in table:
        fail_on = reader.severity(table["fail-on"], f"{where}.fail-on", none=True)
    levels = (
        reader.rule_levels(table["severity"], f"{where}.severity") if "severity" in table else {}
    )
    return Override(paths, fail_on, levels)


def _parse_suppress(reader: _Reader, value: object, where: str, number: int) -> Suppression:
    table = reader.table(value, where)
    reader.keys(table, SUPPRESS_KEYS, where)
    for key in ("rule", "reason"):
        if key not in table:
            raise reader.error(where, f"missing key {key!r}: every suppression needs a reason")
    rule = reader.text(table["rule"], f"{where}.rule").strip().upper()
    problem = _glob_problem(rule)
    if problem is not None:
        raise reader.error(f"{where}.rule", f"bad pattern {rule!r}: {problem}")
    if not any(fnmatch.fnmatchcase(r.id, rule) for r in ALL_RULES):
        raise reader.error(f"{where}.rule", f"{rule!r} matches no rule")
    reason = reader.text(table["reason"], f"{where}.reason").strip()
    path = owner = expires = None
    if "path" in table:
        (path,) = reader.globs([table["path"]], f"{where}.path")
    if "owner" in table:
        owner = reader.text(table["owner"], f"{where}.owner").strip()
    if "expires" in table:
        raw = table["expires"]
        if isinstance(raw, date) and not hasattr(raw, "hour"):
            expires = raw
        elif isinstance(raw, str):
            try:
                expires = date.fromisoformat(raw.strip())
            except ValueError:
                raise reader.error(
                    f"{where}.expires", f"not an ISO date (YYYY-MM-DD): {raw!r}"
                ) from None
        else:
            raise reader.error(
                f"{where}.expires", f"expected a date such as 2027-01-31, found {_kind(raw)}"
            )
    return Suppression(number, rule, reason, path, owner, expires)


def _parse_suppressions(origin: str, prefix: str, value: object) -> tuple[Suppression, ...]:
    reader = _Reader(origin, prefix)
    if not isinstance(value, list):
        raise reader.error("", "expected an array of tables, write [[suppress]] for each")
    return tuple(
        _parse_suppress(reader, item, f"[{n}]", n) for n, item in enumerate(value, start=1)
    )


def parse_policy(
    document: dict[str, object],
    origin: str,
    base: Path,
    root: str,
    suppress: object = None,
    suppress_prefix: str = "suppress",
) -> Policy:
    """Validate the `[policy]` table (as a dict). Raises PolicyError naming the key.

    `suppress` is the raw `[[suppress]]` array, which lives beside the policy table."""
    reader = _Reader(origin, root)
    reader.keys(document, TABLE_KEYS, "")
    fields: dict[str, object] = {}
    if "fail-on" in document:
        fields["fail_on"] = reader.severity(document["fail-on"], ".fail-on", none=True)
    if "online" in document:
        fields["online"] = reader.boolean(document["online"], ".online")
    if "known-bad" in document:
        fields["known_bad"] = reader.text(document["known-bad"], ".known-bad")
    if "weights" in document:
        fields["weights"] = reader.boolean(document["weights"], ".weights")
    if "weights-sample" in document:
        fields["weights_sample"] = reader.percent(document["weights-sample"], ".weights-sample")
    if "violation-severity" in document:
        fields["violation_severity"] = reader.severity(
            document["violation-severity"], ".violation-severity"
        )
    if "severity" in document:
        fields["severity"] = reader.rule_levels(document["severity"], ".severity")
    if "allow" in document:
        fields["allow"] = _parse_lists(reader, document["allow"], ".allow", allow=True)
    if "deny" in document:
        fields["deny"] = _parse_lists(reader, document["deny"], ".deny", allow=False)
    if "require" in document:
        fields["require"] = _parse_require(reader, document["require"], ".require")
    if "signature" in document:
        fields["signature"] = _parse_signature(reader, document["signature"], ".signature", base)
    if "override" in document:
        items = document["override"]
        if not isinstance(items, list):
            raise reader.error(
                ".override", "expected an array of tables, write [[policy.override]] for each"
            )
        fields["overrides"] = tuple(
            _parse_override(reader, item, f".override[{n}]") for n, item in enumerate(items, 1)
        )
    if suppress is not None:
        fields["suppressions"] = _parse_suppressions(origin, suppress_prefix, suppress)
    return Policy(origin=origin, base=base, root=root, **fields)  # type: ignore[arg-type]


def load_policy(path: str | Path, explicit: bool = True) -> Policy | None:
    """Read and validate a policy file. Raises PolicyError.

    A `pyproject.toml` is read from its `[tool.holup]` table; any other file from `[policy]`.
    None means a `pyproject.toml` that has no such table and was not asked for by name.
    """
    file = Path(path)
    shown = str(path)
    try:
        text = file.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise PolicyError(
            f"{shown}: cannot read: {getattr(exc, 'strerror', None) or exc}"
        ) from None
    try:
        document = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise PolicyError(f"{shown}: not valid TOML: {exc}") from None
    base = file.resolve().parent
    if file.name == PYPROJECT_FILE:
        tool = document.get("tool")
        table = tool.get("holup") if isinstance(tool, dict) else None
        if table is None:
            if explicit:
                raise PolicyError(f"{shown}: no [tool.holup] table")
            return None
        body = dict(_as_table(table, shown, "tool.holup"))
        suppress = body.pop("suppress", None)
        return parse_policy(body, shown, base, "tool.holup", suppress, "tool.holup.suppress")
    for key in document:
        if key not in ("policy", "suppress"):
            raise PolicyError(
                f"{shown}: {key}: unknown key (only [policy] and [[suppress]] are recognized)"
            )
    return parse_policy(
        _as_table(document.get("policy", {}), shown, "policy"),
        shown,
        base,
        "policy",
        document.get("suppress"),
    )


def _as_table(value: object, shown: str, name: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise PolicyError(f"{shown}: {name}: expected a table, found {_kind(value)}")
    return value


def discover(directory: Path | None = None) -> Policy | None:
    """`holup.toml` in the directory, else `[tool.holup]` in its `pyproject.toml`, else None."""
    base = directory or Path()
    first = base / POLICY_FILE
    if first.is_file():
        return load_policy(first)
    second = base / PYPROJECT_FILE
    if second.is_file():
        return load_policy(second, explicit=False)
    return None


# ---------------------------------------------------------------------------------------------
# Evaluating.


def _norm(value: str) -> str:
    return value.strip().casefold()


def _listed(values: Iterable[str]) -> str:
    items = list(values)
    shown = ", ".join(items[:MAX_LISTED])
    return shown + (f" and {len(items) - MAX_LISTED} more" if len(items) > MAX_LISTED else "")


def _text(gguf: GGUFFile, key: str) -> str | None:
    value = gguf.get(key)
    return value.strip() if isinstance(value, str) and value.strip() else None


def _value_findings(
    rule: Rule,
    severity: Severity,
    key: str,
    noun: str,
    value: str | None,
    norm,
    allow: tuple[str, ...] | None,
    deny: tuple[str, ...] | None,
    required: bool = False,
) -> list[Finding]:
    """The findings for one metadata value against an allow list, a deny list and `required`."""
    if value is None:
        if required:
            return [
                rule.finding(f"{key} is missing and the policy requires it", key, None, severity)
            ]
        if allow is not None:
            msg = f"{key} is not set, so it cannot be matched against allow.{_list_key(noun)}"
            return [rule.finding(msg, key, None, severity)]
        return []
    shown = printable(value, 80)
    if deny and norm(value) in {norm(d) for d in deny}:
        msg = f"{noun} {shown!r} is denied by deny.{_list_key(noun)}"
        return [rule.finding(msg, key, None, severity)]
    if allow is not None and norm(value) not in {norm(a) for a in allow}:
        msg = f"{noun} {shown!r} is not in allow.{_list_key(noun)} ({_listed(allow)})"
        return [rule.finding(msg, key, None, severity)]
    return []


def _list_key(noun: str) -> str:
    return {
        "license": "licenses",
        "architecture": "architectures",
        "quantizer": "quantized-by",
        "file type": "file-types",
    }[noun]


def _source_findings(policy: Policy, source: str | None, severity: Severity) -> list[Finding]:
    if source is None:
        if policy.require.source:
            msg = (
                "the source is unknown (it is not an hf:// target or a Hugging Face cache "
                "file) and the policy requires one"
            )
            return [rules.SOURCE.finding(msg, None, None, severity)]
        return []
    low = source.lower()

    def hit(globs: tuple[str, ...] | None) -> bool:
        return bool(globs) and any(fnmatch.fnmatchcase(low, g.lower()) for g in globs or ())

    if hit(policy.deny.sources):
        return [
            rules.SOURCE.finding(f"source {source} is denied by deny.sources", None, None, severity)
        ]
    allow = policy.allow.sources
    if allow is not None and not hit(allow):
        msg = f"source {source} is not in allow.sources ({_listed(allow)})"
        return [rules.SOURCE.finding(msg, None, None, severity)]
    return []


def _provenance_findings(
    policy: Policy,
    report: ProvenanceReport | None,
    failed: str | None,
    severity: Severity,
) -> list[Finding]:
    mode = policy.require.provenance
    if mode is None:
        return []

    def found(message: str) -> list[Finding]:
        return [rules.PROVENANCE.finding(message, None, None, severity)]

    if failed is not None:
        return found(
            f"require.provenance = {mode!r} could not be checked ({failed}), so it is not met"
        )
    if report is None:
        return []
    if mode == "known":
        if report.upstreams:
            return []
        return found("no upstream model could be identified (require.provenance = 'known')")
    if not report.ours or report.status == MATCH:
        return []
    differing = [
        label(t.name) for t in report.ours if report.outcome(t.name) in (DIFFERENT, ONLY_GGUF)
    ]
    if differing:
        return found(
            f"chat template {', '.join(differing)} does not match the upstream model's "
            "(require.provenance = 'match')"
        )
    if not report.upstreams:
        return found(
            "no upstream model was found, so the chat template could not be compared; "
            "require.provenance = 'match' counts that as not met"
        )
    return found(
        "the upstream model's chat template was unavailable, so the chat template could not be "
        "compared; require.provenance = 'match' counts that as not met"
    )


def evaluate(
    policy: Policy,
    gguf: GGUFFile,
    source: str | None = None,
    report: ProvenanceReport | None = None,
    provenance_failed: str | None = None,
) -> list[Finding]:
    """Policy findings for one file.

    `source` is the `hf://ORG/REPO` the file comes from, None when it has none. `report` is the
    provenance comparison, None when it was not run (`provenance_failed` says why it failed).
    A file that is not a GGUF at all gets none: the structure rules already say so.
    """
    if gguf.version is None:
        return []
    severity = policy.violation_severity
    allow, deny, need = policy.allow, policy.deny, policy.require
    out: list[Finding] = []
    license_ = _text(gguf, "general.license")
    out += _value_findings(
        rules.LICENSE, severity, "general.license", "license", license_,
        normalize_license, allow.licenses, deny.licenses, need.license,
    )  # fmt: skip
    out += _value_findings(
        rules.ARCHITECTURE, severity, "general.architecture", "architecture",
        _text(gguf, "general.architecture"), _norm, allow.architectures, deny.architectures,
    )  # fmt: skip
    out += _value_findings(
        rules.QUANTIZER, severity, "general.quantized_by", "quantizer",
        _text(gguf, "general.quantized_by"), _norm, allow.quantized_by, deny.quantized_by,
    )  # fmt: skip
    out += _source_findings(policy, source, severity)
    raw_type = gguf.get("general.file_type")
    kind = file_type_name(raw_type)
    if kind is None and raw_type is not None and allow.file_types is not None:
        kind = f"unknown({raw_type})"
    out += _value_findings(
        rules.FILE_TYPE, severity, "general.file_type", "file type", kind,
        lambda v: _short_type(v).casefold(), allow.file_types, deny.file_types,
    )  # fmt: skip
    if need.max_size is not None and gguf.size > need.max_size:
        msg = (
            f"file is {human_size(gguf.size)} ({gguf.size} bytes), over max-size "
            f"{need.max_size_text} ({need.max_size} bytes)"
        )
        out.append(rules.MAX_SIZE.finding(msg, None, None, severity))
    out += _provenance_findings(policy, report, provenance_failed, severity)
    if need.base_model and not any(e.key.startswith("general.base_model.") for e in gguf.metadata):
        msg = "no general.base_model.* metadata and the policy requires it"
        out.append(rules.BASE_MODEL.finding(msg, "general.base_model", None, severity))
    return out


def adjust(policy: Policy, path: str, findings: list[Finding]) -> list[Finding]:
    """Apply the severity table and the matching overrides: drop what is off, retag the rest."""
    levels = policy.severities_for(path)
    kept: list[Finding] = []
    for finding in findings:
        if finding.rule_id not in levels:
            kept.append(finding)
        elif levels[finding.rule_id] is not None:
            kept.append(replace(finding, severity=levels[finding.rule_id]))
    return kept


def apply_policy(
    policy: Policy,
    result: ScanResult,
    source: str | None = None,
    report: ProvenanceReport | None = None,
    provenance_failed: str | None = None,
    ignore: IgnoreRules | None = None,
) -> None:
    """Add the policy's findings to a scan result and apply its severities, in place."""
    new = evaluate(policy, result.gguf, source, report, provenance_failed)
    if ignore is not None:
        kept = [f for f in new if not ignore.suppresses(f, result.path)]
        result.suppressed += len(new) - len(kept)
        new = kept
    result.findings = adjust(policy, result.path, result.findings + new)


def apply_suppressions(policy: Policy, result: ScanResult, today: date | None = None) -> None:
    """Hide the findings `[[suppress]]` entries cover, recording each with its reason, in place.

    An expired entry hides nothing. It adds one `HU609` finding per file it would have matched.
    """
    if not policy.suppressions:
        return
    day = today or date.today()
    target = Path(result.path)
    live = [
        s
        for s in policy.suppressions
        if s.path is None or path_matches(s.path, target, policy.base)
    ]
    kept: list[Finding] = []
    lapsed: dict[int, tuple[Suppression, int]] = {}
    for finding in result.findings:
        hit = None
        for entry in live:
            if not entry.matches_rule(finding):
                continue
            if entry.expired(day):
                seen = lapsed.get(entry.number, (entry, 0))[1]
                lapsed[entry.number] = (entry, seen + 1)
            elif hit is None:
                hit = entry
        if hit is None:
            kept.append(finding)
        else:
            result.suppressions.append(
                SuppressedFinding(finding, hit.reason, hit.owner, hit.expires)
            )
    for number in sorted(lapsed):
        entry, count = lapsed[number]
        noun = "finding" if count == 1 else "findings"
        owner = f", owner {printable(entry.owner, 80)}" if entry.owner else ""
        message = (
            f"{entry.describe()} expired on {entry.expires}{owner}, so {count} {noun} "
            f"in this file {'is' if count == 1 else 'are'} reported again; reason was: "
            f"{printable(entry.reason, 200)}"
        )
        kept += adjust(
            policy,
            result.path,
            [rules.SUPPRESSION_EXPIRED.finding(message, f"suppress[{number}]")],
        )
    result.findings = kept


# ---------------------------------------------------------------------------------------------
# Showing it.


def _toml_value(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, list | tuple):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    return json.dumps(value)


def _level(level: Severity | None) -> str:
    return "off" if level is None else level.label


def effective_toml(policy: Policy) -> str:
    """The policy with defaults filled in, as `holup.toml` text that loads back to the same."""
    need = policy.require
    lines = [
        f"# effective policy from {printable(policy.origin, 200)}",
        "[policy]",
        f"fail-on = {_toml_value(policy.fail_on or 'medium')}",
        f"online = {_toml_value(policy.runs_provenance)}",
        f"violation-severity = {_toml_value(policy.violation_severity.label)}",
    ]
    if policy.known_bad:
        lines.insert(3, f"known-bad = {_toml_value(policy.known_bad)}")
    if policy.weights:
        lines.insert(3, "weights = true")
    if policy.weights_sample:
        lines.insert(3, f"weights-sample = {policy.weights_sample}")
    if policy.severity:
        lines += ["", "[policy.severity]"]
        lines += [f"{k} = {_toml_value(_level(v))}" for k, v in sorted(policy.severity.items())]
    for name, lists in (("allow", policy.allow), ("deny", policy.deny)):
        present = [(k, lists.get(k)) for k in LIST_KEYS if lists.get(k) is not None]
        if present:
            lines += ["", f"[policy.{name}]"]
            lines += [f"{k} = {_toml_value(list(v or ()))}" for k, v in present]
    lines += [
        "",
        "[policy.require]",
        f"license = {_toml_value(need.license)}",
        f"base-model = {_toml_value(need.base_model)}",
        f"source = {_toml_value(need.source)}",
    ]
    if need.provenance:
        lines.append(f"provenance = {_toml_value(need.provenance)}")
    if need.max_size is not None:
        text = need.max_size_text or str(need.max_size)
        lines.append(f"max-size = {_toml_value(text if not text.isdigit() else need.max_size)}")
    if policy.signature is not None:
        sig = policy.signature
        trust = sig.trust
        lines += ["", "[policy.signature]", f"require = {_toml_value(sig.require)}"]
        if trust.public_key:
            lines.append(f"public-key = {_toml_value(trust.public_key.as_posix())}")
        if trust.certificate_chain:
            chain = [p.as_posix() for p in trust.certificate_chain]
            lines.append(f"certificate-chain = {_toml_value(chain)}")
        if trust.ca_roots:
            lines.append("ca-roots = true")
        if trust.identity:
            lines.append(f"identity = {_toml_value(trust.identity)}")
            lines.append(f"issuer = {_toml_value(trust.issuer)}")
        if trust.trust_config:
            lines.append(f"trust-config = {_toml_value(trust.trust_config.as_posix())}")
        if trust.staging:
            lines.append("staging = true")
    for override in policy.overrides:
        lines += ["", "[[policy.override]]", f"paths = {_toml_value(list(override.paths))}"]
        if override.fail_on is not None:
            lines.append(f"fail-on = {_toml_value(override.fail_on)}")
        if override.severity:
            body = ", ".join(
                f"{k} = {_toml_value(_level(v))}" for k, v in override.severity.items()
            )
            lines.append(f"severity = {{ {body} }}")
    for entry in policy.suppressions:
        lines += ["", "[[suppress]]", f"rule = {_toml_value(entry.rule)}"]
        if entry.path is not None:
            lines.append(f"path = {_toml_value(entry.path)}")
        lines.append(f"reason = {_toml_value(entry.reason)}")
        if entry.owner is not None:
            lines.append(f"owner = {_toml_value(entry.owner)}")
        if entry.expires is not None:
            lines.append(f"expires = {entry.expires.isoformat()}")
    return "\n".join(lines) + "\n"


def effective_dict(policy: Policy) -> dict[str, object]:
    loaded = tomllib.loads(effective_toml(policy))
    out: dict[str, object] = {"origin": policy.origin, "policy": loaded["policy"]}
    if "suppress" in loaded:
        out["suppress"] = [
            {k: v.isoformat() if isinstance(v, date) else v for k, v in e.items()}
            for e in loaded["suppress"]
        ]
    return out


# ---------------------------------------------------------------------------------------------
# The starter file for `holup policy init`.

STARTER = """\
# holup policy. holup reads this file from the working directory on every scan, or from
# --policy FILE. Unknown keys, wrong types, unknown rule ids and bad sizes or globs are errors,
# so a typo cannot quietly turn a check off. Everything below is optional.
[policy]
# Exit 1 at or above this severity: info, low, medium, high, critical or none.
# The --fail-on flag, when given, overrides this and every override below.
fail-on = "medium"
# Compare chat templates with the upstream model's (needs network). Implied by
# require.provenance.
# online = false
# A known-bad list of SHA-256 values (rules HU801 to HU803), relative to this file. The
# --known-bad flag overrides it.
# known-bad = "known-bad.toml"
# Read the tensor data of local files and look for NaN or infinite values, zeroed tensors and
# broken quantization scales (rules HU331 to HU337). Slow on large models; `weights-sample`
# reads only that percentage of each large tensor. The --weights flag turns it on too.
# weights = false
# weights-sample = 100
# The severity of the policy findings HU601 to HU608.
# violation-severity = "high"

# Change the severity of any rule, or switch it off with "off".
# [policy.severity]
# HU205 = "off"
# HU111 = "critical"

# If a list is present, a value outside it is a violation. An empty list is an error.
# Licenses are compared after SPDX normalization, ignoring case.
# [policy.allow]
# licenses = ["Apache-2.0", "MIT"]
# architectures = ["llama", "qwen3", "gemma3"]
# quantized-by = ["Unsloth", "bartowski"]
# sources = ["hf://Qwen/*", "hf://unsloth/*"]   # hf:// repositories, glob matched
# file-types = ["Q4_K_M", "Q6_K", "Q8_0"]

# A value in a deny list is a violation, even when the allow list names it.
# [policy.deny]
# licenses = ["AGPL-3.0-only"]
# architectures = []
# quantized-by = []
# sources = []
# file-types = []

# [policy.require]
# license = true            # general.license must be present
# base-model = true         # general.base_model.* must be present
# source = false            # the file must have a known hf:// source
# provenance = "match"      # "match": templates equal the upstream's; "known": an upstream exists
# max-size = "20G"          # K, M, G, T suffixes, powers of 1024

# Check the `model.sig` (OpenSSF model signing) next to each file (rules HU811 to HU817).
# Name exactly one way to trust it: a public key, a list of trusted certificates
# (certificate-chain), or a Sigstore identity with its issuer (identity and issuer). Paths are
# relative to this file. Needs `pip install 'holup[signing]'`. Sigstore also needs network
# access for its trust root unless trust-config is given.
# [policy.signature]
# require = true            # a file with no model.sig is a violation (HU816)
# public-key = "keys/publisher.pub"

# Later entries win. paths use .holupignore matching, relative to this file.
# [[policy.override]]
# paths = ["models/experimental/*"]
# fail-on = "high"
# severity = { HU111 = "critical" }

# Accept one known finding, with a reason. `rule` is an id or a glob, `path` is optional and
# matches like an override path. After `expires` (an ISO date) the entry stops suppressing and
# the scan reports HU609. This table sits at the top level of holup.toml, outside [policy].
# [[suppress]]
# rule = "HU205"
# path = "models/legacy/*"
# reason = "vendor template, reviewed in SEC-123"
# owner = "ml-platform"
# expires = 2027-06-30
"""

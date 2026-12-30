"""Find the GGUF runtimes on this machine, read their versions and match published advisories.

A runtime is a llama.cpp program (`llama`, `llama-server`, `llama-cli` and friends) or Ollama. The
only thing ever run is `PROGRAM --version`, with a short timeout, no input and a captured output.
What the program prints is untrusted text: it is searched for a version with regular expressions
and otherwise ignored. Output that holds no version is "version unknown", never an error.

The advisory table is `data/runtime_advisories.json`: GGUF and model-loading vulnerabilities, each
read from NVD or the project's own security advisory, with the date it was last checked.
"""

import json
import os
import re
import shutil
import subprocess
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from pathlib import Path

from holup.findings import Finding, Severity
from holup.rules import runtime as rules
from holup.textutil import printable

LLAMACPP = "llama.cpp"
OLLAMA = "ollama"
ADVISORY_FILE = "runtime_advisories.json"
VERSION_FLAG = "--version"
TIMEOUT = 5.0
MAX_OUTPUT = 16 * 1024

# Program names searched for on PATH.
LLAMACPP_NAMES = ("llama", "llama-server", "llama-cli", "llama-run", "llama-mtmd-cli")
OLLAMA_NAMES = ("ollama",)
# Where Ollama's installers put it when it is not on PATH.
OLLAMA_FALLBACKS = (
    "/usr/local/bin/ollama",
    "/Applications/Ollama.app/Contents/Resources/ollama",
)

Run = Callable[[Sequence[str], float], str | None]


class AdvisoryError(ValueError):
    """The advisory table is not the shape this code expects."""


# ---------------------------------------------------------------------------------------------
# Versions.


def llamacpp_build(text: str) -> int | None:
    """The build number in a llama.cpp `--version` output, or None.

    Reads `(build 12826, commit ...)`, the older `version: 3427 (07283b1a)` and a bare `b5662`.
    """
    for pattern in (
        r"\bbuild[ :=]+b?(\d{1,7})\b(?!\.)",
        r"\bversion:\s*b?(\d{1,7})\b(?!\.)",
        r"(?m)^\s*(?:llama\.cpp\s+)?b(\d{3,7})\s*$",
    ):
        found = re.search(pattern, text)
        if found:
            return int(found.group(1))
    return None


_SEMVER = re.compile(r"v?(\d{1,4})\.(\d{1,4})\.(\d{1,4})(?:-([0-9A-Za-z.-]{1,32}))?")


def parse_semver(text: str) -> tuple[int, int, int, int] | None:
    """(major, minor, patch, release) with release 0 for a pre-release and 1 for a release, so a
    plain tuple comparison puts 0.17.1-rc0 before 0.17.1. None when `text` has no x.y.z."""
    found = _SEMVER.search(text)
    if not found:
        return None
    major, minor, patch, pre = found.groups()
    return int(major), int(minor), int(patch), 0 if pre else 1


def ollama_versions(text: str) -> tuple[str | None, str | None]:
    """(server, client) versions from `ollama --version`: `ollama version is X` is the server the
    client reached, `client version is Y` is printed when it differs or no server answered."""
    server = re.search(r"ollama version is\s+(\S+)", text, re.IGNORECASE)
    client = re.search(r"client version is\s+(\S+)", text, re.IGNORECASE)
    return (server.group(1) if server else None, client.group(1) if client else None)


def _build_label(number: int) -> str:
    return f"b{number}"


# ---------------------------------------------------------------------------------------------
# The advisory table.


@dataclass(frozen=True)
class Advisory:
    id: str
    runtime: str
    severity: Severity
    introduced: str | None
    fixed: str | None
    last_affected: str | None
    summary: str
    url: str

    def affects(self, runtime: str, version: str) -> bool:
        """Whether `version` (a build like b5662, or semver) is in the affected range."""
        if runtime != self.runtime:
            return False
        key = _version_key(runtime, version)
        if key is None:
            return False
        if self.introduced is not None:
            start = _version_key(runtime, self.introduced)
            if start is not None and key < start:
                return False
        if self.fixed is not None:
            end = _version_key(runtime, self.fixed)
            return end is not None and key < end
        if self.last_affected is not None:
            last = _version_key(runtime, self.last_affected)
            return last is not None and key[:3] <= last[:3]
        return True

    @property
    def remedy(self) -> str:
        if self.fixed:
            return f"fixed in {self.fixed}"
        return "no fixed version recorded; update to the latest release"


def _version_key(runtime: str, version: str) -> tuple[int, ...] | None:
    if runtime == LLAMACPP:
        found = re.fullmatch(r"b(\d{1,7})", version)
        return (int(found.group(1)),) if found else None
    return parse_semver(version)


@dataclass(frozen=True)
class AdvisoryTable:
    checked: str
    advisories: tuple[Advisory, ...]


def parse_advisories(document: object) -> AdvisoryTable:
    if not isinstance(document, dict) or document.get("format") != 1:
        raise AdvisoryError("not a holup runtime advisory table")
    checked, rows = document.get("checked"), document.get("advisories")
    if not isinstance(checked, str) or not isinstance(rows, list) or not rows:
        raise AdvisoryError("the advisory table has no date or no entries")
    out: list[Advisory] = []
    for row in rows:
        try:
            advisory = Advisory(
                row["id"],
                row["runtime"],
                Severity.parse(row["severity"]),
                row.get("introduced"),
                row.get("fixed"),
                row.get("last_affected"),
                row["summary"],
                row["url"],
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise AdvisoryError(f"bad advisory entry: {exc!r}") from None
        if advisory.runtime not in (LLAMACPP, OLLAMA):
            raise AdvisoryError(f"{advisory.id}: unknown runtime {advisory.runtime!r}")
        if not (advisory.fixed or advisory.last_affected):
            raise AdvisoryError(f"{advisory.id}: neither fixed nor last_affected")
        for version in (advisory.introduced, advisory.fixed, advisory.last_affected):
            if version is not None and _version_key(advisory.runtime, version) is None:
                raise AdvisoryError(f"{advisory.id}: unreadable version {version!r}")
        out.append(advisory)
    return AdvisoryTable(checked, tuple(out))


@lru_cache(maxsize=1)
def load_advisories() -> AdvisoryTable:
    body = resources.files("holup").joinpath("data", ADVISORY_FILE).read_text(encoding="utf-8")
    return parse_advisories(json.loads(body))


# ---------------------------------------------------------------------------------------------
# Finding and probing programs.


@dataclass(frozen=True)
class Runtime:
    name: str  # the program's file name without .exe
    path: str
    kind: str  # LLAMACPP or OLLAMA
    version: str | None  # "b12826" or "0.17.1"; None when it could not be read
    detail: str = ""  # why it is unknown, or a note such as a client and server mismatch
    advisories: tuple[Advisory, ...] = ()

    @property
    def shown_version(self) -> str:
        return self.version or "version unknown"


def run_version(argv: Sequence[str], timeout: float = TIMEOUT) -> str | None:
    """Run `argv` (always `[program, "--version"]`) and return what it printed, both streams
    together. None when it did not start, timed out or printed nothing."""
    if len(argv) != 2 or argv[1] != VERSION_FLAG:
        raise ValueError("only the version flag may be run")
    try:
        done = subprocess.run(
            list(argv),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    text = done.stdout[:MAX_OUTPUT].decode("utf-8", errors="replace")
    return text or None


def kind_of(program: str) -> str | None:
    """Which runtime a program name belongs to, or None."""
    name = Path(program).name.lower()
    for suffix in (".exe", ".cmd", ".bat"):
        name = name.removesuffix(suffix)
    if name == "ollama":
        return OLLAMA
    if name == "llama" or name.startswith(("llama-", "llama_")):
        return LLAMACPP
    return None


def _is_program(path: str) -> bool:
    return os.path.isfile(path) and os.access(path, os.X_OK)


def resolve(program: str, env: Mapping[str, str] | None = None) -> str | None:
    """The file `program` would run: a path as given, or the first match on PATH."""
    if os.sep in program or (os.altsep and os.altsep in program):
        return program if _is_program(program) else None
    path = None if env is None else env.get("PATH")
    return shutil.which(program, path=path)


def probe(path: str, kind: str, run: Run = run_version) -> Runtime:
    """Read the version of one program by running its version flag."""
    name = Path(path).name
    base = name.lower()
    for suffix in (".exe", ".cmd", ".bat"):
        base = base.removesuffix(suffix)
    output = run([path, VERSION_FLAG], TIMEOUT)
    if output is None:
        return Runtime(base, path, kind, None, f"{VERSION_FLAG} printed nothing or did not run")
    if kind == LLAMACPP:
        number = llamacpp_build(output)
        if number is None:
            return Runtime(base, path, kind, None, "no build number in the output")
        return Runtime(base, path, kind, _build_label(number))
    server, client = ollama_versions(output)
    chosen = server or client
    if chosen is None or parse_semver(chosen) is None:
        return Runtime(base, path, kind, None, "no version in the output")
    detail = ""
    if server and client and client != server:
        detail = f"client {client}, server {server}"
    elif not server:
        detail = "no running server answered; this is the client's version"
    return Runtime(base, path, kind, chosen.removeprefix("v"), detail)


def with_advisories(runtime: Runtime, table: AdvisoryTable | None = None) -> Runtime:
    table = table or load_advisories()
    if runtime.version is None:
        return runtime
    hits = tuple(a for a in table.advisories if a.affects(runtime.kind, runtime.version))
    return Runtime(runtime.name, runtime.path, runtime.kind, runtime.version, runtime.detail, hits)


def find_runtimes(
    extra_dirs: Iterable[str] = (),
    env: Mapping[str, str] | None = None,
    run: Run = run_version,
    table: AdvisoryTable | None = None,
) -> list[Runtime]:
    """Every llama.cpp and Ollama program on PATH (and in `extra_dirs`), probed once each."""
    candidates: list[tuple[str, str]] = []
    search = os.pathsep.join([*extra_dirs, (os.environ if env is None else env).get("PATH", "")])
    for names, kind in ((LLAMACPP_NAMES, LLAMACPP), (OLLAMA_NAMES, OLLAMA)):
        for name in names:
            candidates += [(p, kind) for p in _all_on_path(name, search)]
    if env is None:  # a test or caller that passes its own environment wants only that PATH
        candidates += [(p, OLLAMA) for p in OLLAMA_FALLBACKS if _is_program(p)]
        local = os.environ.get("LOCALAPPDATA")
        fallback = str(Path(local) / "Programs" / "Ollama" / "ollama.exe") if local else ""
        if fallback and _is_program(fallback):
            candidates.append((fallback, OLLAMA))
    seen: set[str] = set()
    found: list[Runtime] = []
    for path, kind in candidates:
        real = os.path.normcase(os.path.realpath(path))
        if real in seen:
            continue
        seen.add(real)
        found.append(with_advisories(probe(path, kind, run), table))
    return found


def _all_on_path(name: str, search: str) -> list[str]:
    """Every directory entry in `search` that is `name`, in order."""
    out: list[str] = []
    for directory in search.split(os.pathsep):
        if not directory:
            continue
        hit = shutil.which(name, path=directory)
        if hit and hit not in out:
            out.append(hit)
    return out


# ---------------------------------------------------------------------------------------------
# Findings and reports.

_RULE_FOR = {LLAMACPP: rules.LLAMACPP_ADVISORY, OLLAMA: rules.OLLAMA_ADVISORY}


def runtime_findings(
    runtime: Runtime,
    levels: Mapping[str, Severity | None] | None = None,
) -> list[Finding]:
    """HU901 to HU903 for one runtime. `levels` is a policy's rule-to-severity table; a rule set
    to off (None) yields nothing."""
    levels = levels or {}
    findings: list[Finding] = []
    where = f"{runtime.name} {runtime.shown_version}"
    if runtime.version is None:
        rule = rules.VERSION_UNKNOWN
        if rule.id in levels and levels[rule.id] is None:
            return []
        msg = f"{where} ({printable(runtime.path, 200)}): {runtime.detail}"
        return [rule.finding(msg, runtime.path, severity=levels.get(rule.id))]
    rule = _RULE_FOR[runtime.kind]
    if rule.id in levels and levels[rule.id] is None:
        return []
    for advisory in runtime.advisories:
        msg = (
            f"{where} is affected by {advisory.id} ({advisory.severity.label}, "
            f"{advisory.remedy}): {advisory.summary} {advisory.url}"
        )
        severity = levels.get(rule.id) or advisory.severity
        findings.append(rule.finding(msg, runtime.path, severity=severity))
    return findings


def render_text(runtimes: Sequence[Runtime], table: AdvisoryTable, searched: str = "") -> str:
    lines = [
        f"advisory table checked {table.checked}, {len(table.advisories)} entries "
        "(GGUF and model-loading bugs in llama.cpp and Ollama)"
    ]
    if not runtimes:
        lines.append(f"no llama.cpp or Ollama program found{searched}")
        return "\n".join(lines) + "\n"
    for runtime in runtimes:
        shown = f"{runtime.name}  {runtime.kind} {runtime.shown_version}"
        count = len(runtime.advisories)
        status = (
            f"{count} known advisor{'y' if count == 1 else 'ies'}"
            if runtime.advisories
            else ("version unknown" if runtime.version is None else "no known advisories")
        )
        lines.append(f"{shown}  [{status}]")
        lines.append(f"  {Path(runtime.path).as_posix()}")
        if runtime.detail:
            lines.append(f"  {runtime.detail}")
        for advisory in runtime.advisories:
            lines.append(
                f"  {advisory.id}  {advisory.severity.label}, {advisory.remedy}\n"
                f"    {advisory.summary}\n    {advisory.url}"
            )
    return "\n".join(lines) + "\n"


def to_dict(runtimes: Sequence[Runtime], table: AdvisoryTable) -> dict[str, object]:
    return {
        "advisories_checked": table.checked,
        "runtimes": [
            {
                "name": r.name,
                "path": Path(r.path).as_posix(),
                "runtime": r.kind,
                "version": r.version,
                "detail": r.detail,
                "advisories": [
                    {
                        "id": a.id,
                        "severity": a.severity.label,
                        "fixed": a.fixed,
                        "last_affected": a.last_affected,
                        "summary": a.summary,
                        "url": a.url,
                    }
                    for a in r.advisories
                ],
            }
            for r in runtimes
        ],
    }


def worst(
    runtimes: Sequence[Runtime], levels: Mapping[str, Severity | None] | None = None
) -> Severity | None:
    return max((f.severity for r in runtimes for f in runtime_findings(r, levels)), default=None)


def check_command(
    command: Sequence[str],
    env: Mapping[str, str] | None = None,
    run: Run = run_version,
    table: AdvisoryTable | None = None,
) -> Runtime | None:
    """The runtime a guarded command starts, probed with its version flag. None when the command
    is not a llama.cpp or Ollama program, or the program cannot be found."""
    if not command:
        return None
    kind = kind_of(command[0])
    if kind is None:
        return None
    path = resolve(command[0], env)
    if path is None:
        return None
    return with_advisories(probe(path, kind, run), table)

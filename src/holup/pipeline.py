"""The scan pipeline shared by the command line and the Python API.

Turn targets into files, scan each one, add the provenance and policy findings and decide
whether any file fails its threshold. Nothing here prints unless a caller hands it a printer.
"""

import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from holup.baseline import Baseline, apply_baseline
from holup.engine import ScanResult, scan_path, scan_remote
from holup.findings import Severity
from holup.gguf import ByteCapReached, GGUFFile, Limits
from holup.ignore import IgnoreRules, load_ignore
from holup.policy import Policy, apply_policy, apply_suppressions, discover, load_policy
from holup.provenance import ProvenanceReport
from holup.remote import (
    HfTarget,
    RemoteFile,
    RemoteOptions,
    hf_files,
    is_remote,
    parse_hf,
    url_file,
)
from holup.stores import StoreItem, expand_store, has_gguf_magic, is_store, store_findings
from holup.textutil import printable

Item = Path | RemoteFile | StoreItem
Say = Callable[[str], None]


def report_failure(message: str) -> None:
    print(f"holup: {message}", file=sys.stderr)


def report_note(message: str) -> None:
    print(f"holup: note: {message}", file=sys.stderr)


def quiet(message: str) -> None:
    pass


def local_files(raw: str, expand_dirs: bool, by_magic: bool = False) -> Iterator[Path]:
    path = Path(raw)
    if expand_dirs and path.is_dir():
        found = (p for p in path.rglob("*") if p.is_file() and not p.is_symlink())
        yield from sorted(
            p for p in found if p.suffix.lower() == ".gguf" or (by_magic and has_gguf_magic(p))
        )
    else:
        yield path


def display(item: Item) -> str:
    if isinstance(item, Path):
        return item.as_posix()  # one form in every report, whatever the OS
    return item.display


def expand(
    targets: list[str],
    options: RemoteOptions,
    scanning: bool,
    fail: Callable[[str], None],
    by_magic: bool = False,
    note: Callable[[str], None] | None = None,
) -> list[Item]:
    """Turn targets into files. Anything that cannot be resolved is reported through `fail`."""
    items: list[Item] = []
    for raw in targets:
        if is_store(raw):
            items.extend(expand_store(raw, by_magic, fail, note or report_note))
        elif raw.lower().startswith("hf://"):
            try:
                items.extend(hf_files(parse_hf(raw), options))
            except (ValueError, OSError) as exc:
                fail(f"{printable(raw, 200)}: {exc}")
        elif is_remote(raw):
            items.append(url_file(raw))
        elif scanning and not Path(raw).exists():
            fail(f"no such file or directory: {raw}")
        else:
            items.extend(local_files(raw, expand_dirs=scanning, by_magic=by_magic))
    return items


def scan_item(
    item: Item,
    limits: Limits,
    ignore: IgnoreRules | None,
    options: RemoteOptions,
    verify: bool = False,
    on_hash: Callable[[StoreItem], None] | None = None,
    header_hash: bool = False,
) -> ScanResult:
    if isinstance(item, RemoteFile):
        return scan_remote(item, options, limits, ignore, header_hash)
    if isinstance(item, StoreItem):
        if item.path is None:
            result = ScanResult(item.display, GGUFFile(size=0, path=item.display))
        else:
            result = scan_path(item.path, limits, header_hash=header_hash)
        result.path = item.display
        result.findings.extend(store_findings(item, verify, on_hash))
        if ignore is not None:
            kept = [f for f in result.findings if not ignore.suppresses(f, item.display)]
            result.suppressed = len(result.findings) - len(kept)
            result.findings = kept
        return result
    return scan_path(item, limits, ignore, header_hash)


def policy_source(item: Item) -> str | None:
    """The hf://ORG/REPO a file is known to come from: hf:// targets and Hub cache files."""
    if isinstance(item, RemoteFile) and item.repo is not None:
        return f"hf://{item.repo.org}/{item.repo.repo}"
    if isinstance(item, StoreItem) and item.hub is not None:
        return f"hf://{item.hub.org}/{item.hub.repo}"
    return None


def scan_error(item: Item, exc: OSError) -> str:
    if isinstance(item, StoreItem):
        return f"{printable(item.display, 300)}: {exc.strerror or exc}"
    if isinstance(item, RemoteFile):
        hint = "; raise --max-remote-bytes to allow more" if isinstance(exc, ByteCapReached) else ""
        return f"{printable(item.display, 300)}: {exc}{hint}"
    return f"cannot read {item}: {exc.strerror or exc}"


def add_provenance(
    result: ScanResult,
    item: Item,
    upstream: HfTarget | None,
    options: RemoteOptions,
    ignore: IgnoreRules | None,
    warn: Say = report_failure,
) -> tuple[ProvenanceReport | None, str | None]:
    """Add HU113 and HU114 to a scan result. An unavailable upstream is a note, not a finding.

    Returns the comparison, or None and the reason when it failed.
    """
    from holup.provenance import OK, check_provenance, provenance_findings

    repo = item.repo if isinstance(item, RemoteFile) else None
    shown = printable(result.path, 200)
    try:
        report = check_provenance(
            result.gguf, options, path=result.path, explicit=upstream, repo=repo
        )
    except OSError as exc:
        reason = printable(str(exc), 200)
        warn(f"{shown}: provenance check failed: {reason}")
        return None, reason
    for comp in report.comparisons:
        if comp.fetched.status != OK and comp.fetched.detail != "upstream has no chat template":
            ref = printable(comp.upstream.ref, 200)
            warn(f"{shown}: upstream {ref} unavailable: {comp.fetched.detail}")
    if report.ours and not report.comparisons:
        warn(f"{shown}: no upstream model found to compare the chat template with")
    findings = provenance_findings(report)
    if ignore is not None:
        kept = [f for f in findings if not ignore.suppresses(f, result.path)]
        result.suppressed += len(findings) - len(kept)
        findings = kept
    result.findings.extend(findings)
    return report, None


def fails(result: ScanResult, cli: str | None, policy: Policy | None) -> bool:
    """Whether a file has a finding at or above its threshold: --fail-on, else the policy's
    (base, then overrides for the path), else medium."""
    word = cli
    if word is None and policy is not None:
        word = policy.fail_on_for(result.path)
    word = (word or "medium").lower()
    if word == "none":
        return False
    threshold = Severity.parse(word)
    return any(f.severity >= threshold for f in result.findings)


def parse_upstream(text: str) -> HfTarget:
    """hf://ORG/REPO[@REV] for an upstream. Raises ValueError."""
    if not text.lower().startswith("hf://"):
        raise ValueError("expected hf://ORG/REPO[@REVISION]")
    target = parse_hf(text)
    if target.pattern is not None:
        raise ValueError("expected a repository, without a file path")
    return target


def resolve_policy(policy: "Policy | str | Path | bool | None") -> Policy | None:
    """The policy in force. None discovers `holup.toml` or `[tool.holup]`, False means none, a
    path loads that file and a parsed Policy is used as given. Raises PolicyError."""
    if policy is False:
        return None
    if policy is None or policy is True:
        return discover()
    if isinstance(policy, Policy):
        return policy
    return load_policy(policy)


def resolve_ignore(ignore: "IgnoreRules | str | Path | None") -> IgnoreRules | None:
    """An ignore file by name, else `.holupignore` in the working directory if there is one."""
    if isinstance(ignore, IgnoreRules):
        return ignore
    if ignore:
        return load_ignore(ignore)
    default = Path(".holupignore")
    return load_ignore(default) if default.is_file() else None


@dataclass
class ScanSettings:
    options: RemoteOptions
    limits: Limits = field(default_factory=Limits)
    ignore: IgnoreRules | None = None
    policy: Policy | None = None
    baseline: Baseline | None = None
    today: date | None = None  # for expiring suppressions; None means today
    fail_on: str | None = None
    online: bool = False
    upstream: HfTarget | None = None
    by_magic: bool = False
    verify_blobs: bool = False
    on_hash: Callable[[StoreItem], None] | None = None
    warn: Say = quiet
    note: Say = quiet

    def __post_init__(self) -> None:
        if self.fail_on is not None and self.fail_on.lower() != "none":
            Severity.parse(self.fail_on)

    @property
    def runs_provenance(self) -> bool:
        policy = self.policy
        return self.online or self.upstream is not None or bool(policy and policy.runs_provenance)


@dataclass(frozen=True)
class ScanError:
    target: str
    message: str


@dataclass
class Outcome:
    results: list[ScanResult] = field(default_factory=list)
    errors: list[ScanError] = field(default_factory=list)


def run_scan(targets: list[str], settings: ScanSettings, on_error: Say = quiet) -> Outcome:
    """Scan every target: expand, scan, add provenance and policy findings.

    A target that cannot be resolved or read is an error in the outcome (and goes to `on_error`),
    never a finding. The other targets are still scanned.
    """
    outcome = Outcome()
    options = settings.options

    def failing(target: str) -> Say:
        def fail(message: str) -> None:
            outcome.errors.append(ScanError(target, message))
            on_error(message)

        return fail

    for raw in targets:
        fail = failing(raw)
        for item in expand([raw], options, True, fail, settings.by_magic, settings.note):
            try:
                result = scan_item(
                    item,
                    settings.limits,
                    settings.ignore,
                    options,
                    settings.verify_blobs,
                    settings.on_hash,
                )
            except OSError as exc:
                failing(display(item))(scan_error(item, exc))
                continue
            report, reason = None, None
            if settings.runs_provenance:
                report, reason = add_provenance(
                    result, item, settings.upstream, options, settings.ignore, settings.warn
                )
            if settings.policy is not None:
                apply_policy(
                    settings.policy, result, policy_source(item), report, reason, settings.ignore
                )
                apply_suppressions(settings.policy, result, settings.today)
            outcome.results.append(result)
    if settings.baseline is not None:
        apply_baseline(settings.baseline, outcome.results)
    return outcome

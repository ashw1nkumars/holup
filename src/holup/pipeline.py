"""The scan pipeline shared by the command line and the Python API.

Turn targets into files, scan each one, add the provenance and policy findings and decide
whether any file fails its threshold. Nothing here prints unless a caller hands it a printer.
"""

import sys
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from holup.baseline import Baseline, apply_baseline
from holup.cardcheck import CardCheck
from holup.cards import CardCache
from holup.engine import ScanResult, scan_path, scan_remote
from holup.findings import Finding, Severity
from holup.gguf import ByteCapReached, GGUFFile, Limits
from holup.ignore import IgnoreRules, load_ignore
from holup.knownbad import (
    MAX_REGION_BYTES,
    Indicator,
    KnownBad,
    Region,
    load_known_bad,
    region_digests,
    template_matches,
    unclaimed_regions,
)
from holup.ollama import sha256_file
from holup.policy import Policy, apply_policy, apply_suppressions, discover, load_policy
from holup.progress import Meter
from holup.provenance import ProvenanceReport, label
from holup.remote import (
    MODEL_SUFFIXES,
    HfTarget,
    HubListing,
    RemoteFile,
    RemoteOptions,
    fetch_range,
    hf_blobs,
    hf_files,
    is_remote,
    parse_hf,
    url_file,
)
from holup.rules.intel import FILE_MATCH, REGION_MATCH, TEMPLATE_MATCH
from holup.rules.template import TEMPLATE_KEY, extract_templates
from holup.rules.weights import NOT_READ as WEIGHTS_NOT_READ
from holup.signing import TrustError
from holup.stores import StoreItem, expand_store, has_model_magic, is_store, store_findings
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
            p
            for p in found
            if p.suffix.lower() in MODEL_SUFFIXES or (by_magic and has_model_magic(p))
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
        digests: dict[str, str] = {}
        result.findings.extend(store_findings(item, verify, on_hash, digests))
        result.file_sha256 = digests.get(item.display)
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


def wants_card_check(item: Item, asked: bool) -> bool:
    """The cross-check runs when network access was asked for, or for an hf:// file."""
    return asked or (isinstance(item, RemoteFile) and item.repo is not None)


def add_card_check(
    result: ScanResult,
    item: Item,
    upstream: HfTarget | None,
    options: RemoteOptions,
    ignore: IgnoreRules | None,
    cards: CardCache,
    warn: Say = report_failure,
    asked: bool = True,
) -> CardCheck | None:
    """Add HU209 to HU219 to a scan result. A card that cannot be read is listed in the report
    (`holup inspect --online`, the JSON), not a finding and not a warning."""
    from holup.cardcheck import card_findings, check_cards
    from holup.lineage import lineage_findings, trace

    repo = item.repo if isinstance(item, RemoteFile) else None
    shown = printable(result.path, 200)
    try:
        check = check_cards(
            result.gguf, options, cards, path=result.path, explicit=upstream, repo=repo
        )
    except OSError as exc:
        if asked:
            warn(f"{shown}: card check failed: {printable(str(exc), 200)}")
        return None
    findings = card_findings(check)
    lineage = trace(result.gguf, options, cards, path=result.path, explicit=upstream, repo=repo)
    findings += lineage_findings(lineage)
    result.lineage = lineage
    if ignore is not None:
        kept = [f for f in findings if not ignore.suppresses(f, result.path)]
        result.suppressed += len(findings) - len(kept)
        findings = kept
    result.findings.extend(findings)
    result.card_check = check
    return check


def source_repo(item: "Item") -> str | None:
    """ORG/REPO a file is known to come from, or None."""
    found = policy_source(item)
    return found[len("hf://") :] if found else None


def add_offline_provenance(
    result: ScanResult, ignore: IgnoreRules | None, source: str | None = None
) -> ProvenanceReport:
    """Identify the chat templates against the offline database and add HU113 and HU114 for a
    confident difference. Needs no network."""
    from holup.provenance import check_offline, provenance_findings

    report = check_offline(result.gguf, path=result.path, source_repo=source)
    result.identities = report.identities
    findings = provenance_findings(report)
    if ignore is not None:
        kept = [f for f in findings if not ignore.suppresses(f, result.path)]
        result.suppressed += len(findings) - len(kept)
        findings = kept
    result.findings.extend(findings)
    return report


def identify_templates(result: ScanResult, source: str | None = None) -> None:
    """Fill `result.identities` without adding findings."""
    from holup.fingerprints import identify

    result.identities = identify(result.gguf, source_repo=source)


# ---------------------------------------------------------------------------------------------
# The known-bad list.


def resolve_known_bad(
    value: "KnownBad | str | Path | None", policy: Policy | None
) -> KnownBad | None:
    """The list in force: an explicit one, else the policy's `known-bad`. Raises KnownBadError."""
    if isinstance(value, KnownBad):
        return value
    if value:
        return load_known_bad(value)
    if policy is not None and policy.known_bad:
        return load_known_bad(policy.base / policy.known_bad)
    return None


def _hit_message(what: str, hit: Indicator) -> str:
    return (
        f"{what} matches known-bad {hit.sha256[:12]}: {printable(hit.description, 200)} "
        f"(reference: {printable(hit.reference, 200)})"
    )


def _region_bytes(item: Item, region: Region, options: RemoteOptions) -> bytes:
    if isinstance(item, RemoteFile):
        return fetch_range(item.url, options, region.start, region.size)
    path = item.path if isinstance(item, StoreItem) else item
    if path is None:
        raise OSError("no file to read")
    with open(path, "rb") as handle:
        handle.seek(region.start)
        data = handle.read(region.size)
    if len(data) != region.size:
        raise OSError("the file is shorter than its header says")
    return data


def _file_digest(
    item: Item,
    result: ScanResult,
    settings: "ScanSettings",
    hub: dict[tuple[str, str, str], object],
) -> str | None:
    """The SHA-256 of the whole file if it is known without a download, or if the user asked
    for local files to be hashed."""
    if result.file_sha256:
        return result.file_sha256
    if isinstance(item, RemoteFile):
        if item.repo is None or item.path is None:
            return None
        key = (item.repo.org, item.repo.repo, item.repo.revision)
        if key not in hub:
            try:
                hub[key] = hf_blobs(item.repo, settings.options)
            except OSError:
                hub[key] = None
        listing = hub[key]
        found = listing.files.get(item.path) if isinstance(listing, HubListing) else None
        return found.sha256 if found is not None else None
    path = item.path if isinstance(item, StoreItem) else item
    if settings.hash_files and path is not None:
        try:
            return sha256_file(path)
        except OSError:
            return None
    return None


def add_known_bad(
    result: ScanResult,
    item: Item,
    known: KnownBad,
    settings: "ScanSettings",
    hub: dict[tuple[str, str, str], object],
    notes: set[str],
) -> None:
    """Check templates (always), unclaimed regions and the whole file against the list."""
    findings: list[Finding] = []
    shown = printable(result.path, 200)
    for key, source, offset in extract_templates(result.gguf):
        hit = template_matches(known, source)
        if hit is not None:
            name = label(key[len(TEMPLATE_KEY) :].lstrip("."))
            findings.append(
                TEMPLATE_MATCH.finding(_hit_message(f"template {name}", hit), key, offset)
            )
    if known.regions:
        for region in unclaimed_regions(result.gguf):
            limit = min(MAX_REGION_BYTES, settings.options.max_bytes)
            if region.size > limit:
                notes.add(
                    f"{shown}: {region.size} bytes {region.where} are over the {limit} "
                    "byte limit, not checked against the known-bad list"
                )
                continue
            try:
                data = _region_bytes(item, region, settings.options)
            except OSError as exc:
                notes.add(
                    f"{shown}: could not read the bytes {region.where}: {printable(str(exc), 100)}"
                )
                continue
            for digest in region_digests(data):
                hit = known.regions.get(digest)
                if hit is not None:
                    what = f"{region.size} bytes {region.where}"
                    findings.append(
                        REGION_MATCH.finding(_hit_message(what, hit), None, region.start)
                    )
                    break
    if known.files:
        digest = _file_digest(item, result, settings, hub)
        if digest is None:
            notes.add(
                f"{shown}: not hashed, so whole-file known-bad entries were not checked "
                "(--hash-files hashes local files in full)"
            )
        else:
            result.file_sha256 = digest
            hit = known.files.get(digest)
            if hit is not None:
                findings.append(FILE_MATCH.finding(_hit_message("the file", hit)))
    if settings.ignore is not None:
        kept = [f for f in findings if not settings.ignore.suppresses(f, result.path)]
        result.suppressed += len(findings) - len(kept)
        findings = kept
    result.findings.extend(findings)


def add_signature(
    result: ScanResult, path: Path, settings: "ScanSettings", cache: dict[object, object]
) -> None:
    """HU811 to HU817 from the `model.sig` beside a local file. Raises OSError when the check
    could not run (a file or the Sigstore trust root could not be read)."""
    from holup.signing import scan_findings

    wanted = settings.policy.signature if settings.policy is not None else None
    trust = wanted.trust if wanted is not None else None
    findings = scan_findings(path, trust, bool(wanted and wanted.require), cache)
    if settings.ignore is not None:
        kept = [f for f in findings if not settings.ignore.suppresses(f, result.path)]
        result.suppressed += len(findings) - len(kept)
        findings = kept
    result.findings.extend(findings)


def add_weights(result: ScanResult, item: Item, settings: "ScanSettings") -> None:
    """HU331 to HU337: read the tensor data of a local file. Remote files are skipped with a
    note. Raises OSError when the file cannot be read."""
    from holup.weights import scan_weights

    path = item.path if isinstance(item, StoreItem) else item
    shown = printable(result.path, 200)
    if not isinstance(path, Path):
        settings.note(f"{shown}: --weights reads local files only, tensor data was not read")
        result.findings.append(
            WEIGHTS_NOT_READ.finding("tensor data was not read: --weights checks local files only")
        )
        return
    meter = settings.meter
    findings, _ = scan_weights(
        str(path),
        result.gguf,
        settings.sample_percent,
        meter.update if meter else None,
        (lambda total: meter.begin(result.path, total, "reading")) if meter else None,
    )
    if meter:
        meter.end()
    if settings.ignore is not None:
        kept = [f for f in findings if not settings.ignore.suppresses(f, result.path)]
        result.suppressed += len(findings) - len(kept)
        findings = kept
    result.findings.extend(findings)


def check_signing_ready(policy: Policy | None) -> None:
    """Raises SigningUnavailable when the policy asks for verification and the extra is missing,
    so a scan that cannot check what the policy requires fails instead of passing quietly."""
    from holup.signing import SigningUnavailable, available

    if policy is not None and policy.signature is not None and not available():
        raise SigningUnavailable


def threshold_for(path: str, cli: str | None, policy: Policy | None) -> Severity | None:
    """The severity at or above which a file fails: --fail-on, else the policy's (base, then
    overrides for the path), else medium. None means `none`."""
    word = cli
    if word is None and policy is not None:
        word = policy.fail_on_for(path)
    word = (word or "medium").lower()
    return None if word == "none" else Severity.parse(word)


def fails(result: ScanResult, cli: str | None, policy: Policy | None) -> bool:
    """Whether a file has a finding at or above its threshold."""
    threshold = threshold_for(result.path, cli, policy)
    return threshold is not None and any(f.severity >= threshold for f in result.findings)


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
    fingerprints: bool = True
    known_bad: KnownBad | None = None
    hash_files: bool = False
    by_magic: bool = False
    verify_blobs: bool = False
    weights: bool = False
    weights_sample: int | None = None  # percent of each large tensor to read; None is all
    meter: "Meter | None" = None
    on_hash: Callable[[StoreItem], None] | None = None
    warn: Say = quiet
    note: Say = quiet

    def __post_init__(self) -> None:
        if self.fail_on is not None and self.fail_on.lower() != "none":
            Severity.parse(self.fail_on)
        if self.weights_sample is not None and not 1 <= self.weights_sample <= 100:
            raise ValueError("weights-sample is a percentage from 1 to 100")

    @property
    def runs_weights(self) -> bool:
        policy = self.policy
        return self.weights or self.weights_sample is not None or bool(policy and policy.weights)

    @property
    def sample_percent(self) -> int:
        policy = self.policy
        if self.weights_sample is not None:
            return self.weights_sample
        return (policy.weights_sample if policy else None) or 100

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


@dataclass
class Scanned:
    """A file scanned but not yet judged: provenance and known-bad are in, policy is not."""

    item: Item
    result: ScanResult
    report: "ProvenanceReport | None" = None
    reason: str | None = None
    role: str | None = None  # base, adapter or projector, when the target was named as one


def scan_targets(
    targets: list[str],
    settings: ScanSettings,
    on_error: Say = quiet,
    roles: Mapping[str, str] | None = None,
) -> tuple[list[Scanned], list[ScanError]]:
    """Expand and scan every target, adding the provenance and known-bad findings.

    A target that cannot be resolved or read is an error, never a finding. The other targets
    are still scanned. `roles` says which targets are an adapter or a projector (or the base
    model they go with), for `finish`.
    """
    scanned: list[Scanned] = []
    errors: list[ScanError] = []
    options = settings.options
    hub: dict[tuple[str, str, str], object] = {}
    known_notes: set[str] = set()
    signature_cache: dict[object, object] = {}
    cards = CardCache()

    def failing(target: str) -> Say:
        def fail(message: str) -> None:
            errors.append(ScanError(target, message))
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
                if settings.fingerprints:
                    identify_templates(result, source_repo(item))
                report, reason = add_provenance(
                    result, item, settings.upstream, options, settings.ignore, settings.warn
                )
            elif settings.fingerprints:
                add_offline_provenance(result, settings.ignore, source_repo(item))
            asked = settings.runs_provenance
            if wants_card_check(item, asked):
                add_card_check(
                    result,
                    item,
                    settings.upstream,
                    options,
                    settings.ignore,
                    cards,
                    settings.warn,
                    asked,
                )
            if settings.known_bad is not None and not settings.known_bad.empty:
                add_known_bad(result, item, settings.known_bad, settings, hub, known_notes)
            if isinstance(item, Path):
                try:
                    add_signature(result, item, settings, signature_cache)
                except (OSError, TrustError) as exc:
                    reason = printable(getattr(exc, "strerror", None) or str(exc), 200)
                    failing(display(item))(f"{printable(result.path, 200)}: signature: {reason}")
            if settings.runs_weights:
                try:
                    add_weights(result, item, settings)
                except OSError as exc:
                    reason = printable(getattr(exc, "strerror", None) or str(exc), 200)
                    failing(display(item))(f"{printable(result.path, 200)}: weights: {reason}")
            scanned.append(Scanned(item, result, report, reason, (roles or {}).get(raw)))
    for message in sorted(known_notes):
        settings.note(message)
    return scanned, errors


def finish(scanned: list[Scanned], settings: ScanSettings) -> list[ScanResult]:
    """Pair adapters and projectors with their base model, then apply the policy and the
    baseline. Returns the results."""
    if any(s.role for s in scanned):
        from holup.pairing import apply_pairs

        apply_pairs(scanned, settings.ignore, settings.note)
    results: list[ScanResult] = []
    for entry in scanned:
        if settings.policy is not None:
            apply_policy(
                settings.policy,
                entry.result,
                policy_source(entry.item),
                entry.report,
                entry.reason,
                settings.ignore,
            )
            apply_suppressions(settings.policy, entry.result, settings.today)
        results.append(entry.result)
    if settings.baseline is not None:
        apply_baseline(settings.baseline, results)
    return results


def run_scan(
    targets: list[str],
    settings: ScanSettings,
    on_error: Say = quiet,
    roles: Mapping[str, str] | None = None,
) -> Outcome:
    """Scan every target: expand, scan, add provenance and policy findings.

    A target that cannot be resolved or read is an error in the outcome (and goes to `on_error`),
    never a finding. The other targets are still scanned. With `roles`, naming the base model
    and the adapters and projectors that go with it, the pairs are checked as well.
    """
    scanned, errors = scan_targets(targets, settings, on_error, roles)
    return Outcome(finish(scanned, settings), errors)

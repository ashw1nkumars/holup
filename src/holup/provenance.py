"""Chat-template provenance: does a GGUF's template match the one its source model ships with?

A re-quantizer can change a template, and a poisoned template is a known way to backdoor a
model. This module finds the upstream repository (explicit, GGUF metadata or model card), fetches
its chat templates through the remote layer and compares them. Everything fetched is untrusted
data: it is parsed, never rendered or executed, and printed only through `printable`.
"""

import difflib
import json
import re
from collections import Counter
from collections.abc import Collection, Iterable
from dataclasses import dataclass, field, replace
from urllib.parse import SplitResult, quote, unquote, urlsplit

from holup import __version__
from holup import fingerprints as fp
from holup.findings import Finding
from holup.fingerprints import Database, Entry, Identity, identify, identity_dict, load_database
from holup.gguf import GGUFFile
from holup.remote import (
    HfTarget,
    RemoteError,
    RemoteOptions,
    fetch_bytes,
    fetch_json,
    hf_resolve_url,
    parse_hf,
)
from holup.rules.provenance import ADDS_TEXT, DIFFERS
from holup.rules.template import (
    MAX_TEMPLATE_BYTES,
    TEMPLATE_KEY,
    analyze_template,
    extract_templates,
    string_literals,
    visible_text,
)
from holup.textutil import printable

MIN_LITERAL_CHARS = 8
MIN_LETTER_SHARE = 0.6  # of the non-space characters
MIN_SINGLE_WORD_LETTERS = 8
MAX_DIFF_LINES = 200
MAX_DIFF_INPUT_LINES = 4000
MAX_UPSTREAMS = 8
DEFAULT_NAME = ""  # the key of the unnamed (default) template

IDENTICAL, EQUIVALENT, DIFFERENT = "identical", "equivalent", "different"
ONLY_GGUF, ONLY_UPSTREAM = "only-gguf", "only-upstream"
MATCHING = (IDENTICAL, EQUIVALENT)

_NAME_SAFE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_LINE_NO = re.compile(r" at line \d+")
_STRUCTURAL = re.compile(r"[{}\[\]:,\"=]")
_KEY_LIKE = re.compile(r"[A-Za-z_][A-Za-z0-9_.:-]*")
SIMILAR = 0.85  # ratio above which an added and a removed string count as one edited string
MAX_PAIRING = 100  # strings per side considered for pairing
MAX_PAIRING_CHARS = 4000


def label(name: str) -> str:
    return name or "default"


# ---------------------------------------------------------------------------------------------
# Comparing two templates. This part has no network access and is reused by `holup diff`.


@dataclass(frozen=True)
class TemplateComparison:
    """How `ours` differs from `theirs`. `added` is text in ours only, `removed` in theirs only.

    A string that changed a little is listed once in `modified`, not in `added` and `removed`.
    """

    status: str  # identical, equivalent or different
    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    modified: tuple[tuple[str, str], ...] = ()  # (before, after) for small edits of one string
    introduced: tuple[Finding, ...] = ()  # template-rule findings that only `ours` has
    diff: tuple[str, ...] = ()  # unified diff, theirs to ours, escaped and capped
    diff_lines: int = 0  # lines in the full diff, before the cap
    literals_checked: bool = True  # False when a side could not be parsed

    @property
    def matches(self) -> bool:
        return self.status in MATCHING


def normalize_template(text: str) -> str:
    """CRLF to LF, trailing whitespace off each line, leading and trailing blank lines off."""
    lines = [line.rstrip() for line in text.replace("\r\n", "\n").split("\n")]
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)


def _is_prose(text: str) -> bool:
    """Text a model could read as language: mostly letters, and at least two words (or one long
    word with no structural punctuation, for scripts written without spaces). JSON-schema
    fragments such as `,properties:{` are punctuation around one identifier and do not count."""
    squeezed = "".join(text.split())
    letters = sum(ch.isalpha() for ch in squeezed)
    if not squeezed or letters / len(squeezed) < MIN_LETTER_SHARE:
        return False
    words = sum(sum(ch.isalpha() for ch in token) >= 2 for token in text.split())
    if words >= 2:
        return True
    return letters >= MIN_SINGLE_WORD_LETTERS and not _STRUCTURAL.search(text)


def template_literals(source: str) -> list[str] | None:
    """Significant literal text in a template, in order and without repeats.

    Role and special-token markers are removed first. Strings with fewer than eight characters
    left, that are not prose (see `_is_prose`) or that are one identifier-like token (a
    dictionary key or a test argument) are ignored, and so is text only used in error messages
    passed to raise_exception. None means the template did not parse.
    """
    raw = string_literals(source, with_errors=False)
    if raw is None:
        return None
    found: dict[str, None] = {}
    for text in raw:
        visible = visible_text(text)
        if (
            len(visible) >= MIN_LITERAL_CHARS
            and _is_prose(visible)
            and not _KEY_LIKE.fullmatch(visible)
        ):
            found.setdefault(visible)
    return list(found)


def pair_modified(
    added: list[str], removed: list[str]
) -> tuple[list[str], list[str], list[tuple[str, str]]]:
    """Pair each added string with its most similar removed one (ratio of at least 0.85).

    Returns (still added, still removed, [(before, after)]).
    """
    free = list(removed)
    modified: list[tuple[str, str]] = []
    unpaired: list[str] = []
    for index, new in enumerate(added):
        best, best_ratio = None, SIMILAR
        if index < MAX_PAIRING and len(new) <= MAX_PAIRING_CHARS:
            for old in free[:MAX_PAIRING]:
                if len(old) > MAX_PAIRING_CHARS:
                    continue
                matcher = difflib.SequenceMatcher(None, old, new, autojunk=False)
                if matcher.real_quick_ratio() < best_ratio or matcher.quick_ratio() < best_ratio:
                    continue
                ratio = matcher.ratio()
                if ratio >= best_ratio:
                    best, best_ratio = old, ratio
        if best is None:
            unpaired.append(new)
        else:
            free.remove(best)
            modified.append((best, new))
    return unpaired, free, modified


def unified_diff(
    ours: str,
    theirs: str,
    ours_label: str = "gguf",
    theirs_label: str = "upstream",
    max_lines: int = MAX_DIFF_LINES,
) -> tuple[tuple[str, ...], int]:
    """An escaped unified diff from theirs to ours, and its full length before the cap."""
    a = normalize_template(theirs).split("\n")
    b = normalize_template(ours).split("\n")
    if len(a) > MAX_DIFF_INPUT_LINES or len(b) > MAX_DIFF_INPUT_LINES:
        note = f"(too many lines to diff: {len(a)} and {len(b)})"
        return (note,), 1
    lines = [
        printable(line, 300)
        for line in difflib.unified_diff(a, b, theirs_label, ours_label, n=2, lineterm="")
    ]
    return tuple(lines[:max_lines]), len(lines)


def _finding_key(finding: Finding) -> tuple[str, str]:
    return finding.rule_id, _LINE_NO.sub("", finding.message)


def introduced_findings(ours: str, theirs: str, key: str = TEMPLATE_KEY) -> tuple[Finding, ...]:
    """Template-rule findings on `ours` that `theirs` does not have (line numbers ignored)."""
    seen = Counter(_finding_key(f) for f in analyze_template(key, theirs))
    new: list[Finding] = []
    for finding in analyze_template(key, ours):
        k = _finding_key(finding)
        if seen[k] > 0:
            seen[k] -= 1
        else:
            new.append(finding)
    return tuple(new)


def compare_templates(
    ours: str,
    theirs: str,
    *,
    ours_label: str = "gguf",
    theirs_label: str = "upstream",
    key: str = TEMPLATE_KEY,
) -> TemplateComparison:
    """Compare two template sources. Parses them, never renders them."""
    if ours == theirs:
        return TemplateComparison(IDENTICAL)
    if normalize_template(ours) == normalize_template(theirs):
        return TemplateComparison(EQUIVALENT)
    ours_lits, theirs_lits = template_literals(ours), template_literals(theirs)
    added: list[str] = []
    removed: list[str] = []
    modified: list[tuple[str, str]] = []
    if ours_lits is not None and theirs_lits is not None:
        ours_set, theirs_set = set(ours_lits), set(theirs_lits)
        added = [t for t in ours_lits if t not in theirs_set]
        removed = [t for t in theirs_lits if t not in ours_set]
        added, removed, modified = pair_modified(added, removed)
    diff, total = unified_diff(ours, theirs, ours_label, theirs_label)
    return TemplateComparison(
        DIFFERENT,
        tuple(added),
        tuple(removed),
        tuple(modified),
        introduced_findings(ours, theirs, key),
        diff,
        total,
        ours_lits is not None and theirs_lits is not None,
    )


# ---------------------------------------------------------------------------------------------
# Finding the upstream repositories.


@dataclass(frozen=True)
class Upstream:
    target: HfTarget
    source: str  # explicit, metadata or card

    @property
    def ref(self) -> str:
        return self.target.display()


def _repo_id(text: object, source: str) -> Upstream | None:
    """`ORG/REPO` to an upstream, or None when it is not a plain repository id."""
    if not isinstance(text, str) or text.count("/") != 1 or "@" in text:
        return None
    try:
        target = parse_hf("hf://" + text.strip())
    except ValueError:
        return None
    return Upstream(target, source)


def _endpoint_key(parts: SplitResult) -> tuple[str, int | None]:
    try:
        port = parts.port
    except ValueError:
        port = None
    default = {"https": 443, "http": 80}.get(parts.scheme.lower())
    return (parts.hostname or "").lower(), port or default


def upstream_from_url(url: object, endpoint: str) -> Upstream | None:
    """A model URL on the Hugging Face endpoint host, with an optional `/tree/REV`."""
    if not isinstance(url, str) or len(url) > 2048:
        return None
    try:
        parts = urlsplit(url.strip())
        ours = urlsplit(endpoint)
    except ValueError:
        return None
    if parts.scheme.lower() not in ("http", "https") or not parts.hostname:
        return None
    if _endpoint_key(parts) != _endpoint_key(ours):
        return None
    segments = [unquote(s) for s in parts.path.split("/") if s]
    if len(segments) < 2 or segments[0] in ("datasets", "spaces", "api"):
        return None
    revision = None
    if len(segments) > 2:
        if segments[2] != "tree" or len(segments) < 4:
            return None
        revision = "/".join(segments[3:])
    spec = f"hf://{quote(segments[0], safe='')}/{quote(segments[1], safe='')}"
    if revision:
        spec += "@" + quote(revision, safe="")
    try:
        target = parse_hf(spec)
    except ValueError:
        return None
    return Upstream(target, "metadata")


def _metadata_upstreams(gguf: GGUFFile, endpoint: str) -> tuple[list[Upstream], list[str]]:
    found: list[Upstream] = []
    notes: list[str] = []
    count = gguf.get("general.base_model.count")
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        return found, notes
    for i in range(min(count, MAX_UPSTREAMS)):
        url = gguf.get(f"general.base_model.{i}.repo_url")
        if url is None:
            continue
        upstream = upstream_from_url(url, endpoint)
        if upstream is not None:
            found.append(upstream)
        else:
            shown = printable(url, 100) if isinstance(url, str) else "a non-string value"
            notes.append(f"ignored base model {i} repo_url, not a model on the endpoint: {shown}")
    return found, notes


def _card_upstreams(repo: HfTarget, options: RemoteOptions) -> tuple[list[Upstream], list[str]]:
    url = f"{options.endpoint}/api/models/{quote(repo.org, safe='')}/{quote(repo.repo, safe='')}"
    try:
        document = fetch_json(url, options)
    except OSError as exc:
        return [], [
            f"could not read the model card of {repo.display()}: {printable(str(exc), 120)}"
        ]
    card = document.get("cardData") if isinstance(document, dict) else None
    value = card.get("base_model") if isinstance(card, dict) else None
    items = value if isinstance(value, list) else [value]
    found = [u for u in (_repo_id(item, "card") for item in items[:MAX_UPSTREAMS]) if u]
    return found, []


def find_upstreams(
    gguf: GGUFFile,
    options: RemoteOptions,
    *,
    explicit: HfTarget | None = None,
    repo: HfTarget | None = None,
) -> tuple[list[Upstream], list[str]]:
    """Upstream repositories, de-duplicated, and notes about anything ignored.

    An explicit upstream is used alone. Otherwise the GGUF's own metadata comes first, then the
    model card of `repo` (the GGUF's repository, for hf:// targets).
    """
    if explicit is not None:
        return [Upstream(explicit, "explicit")], []
    found, notes = _metadata_upstreams(gguf, options.endpoint)
    if repo is not None:
        card, card_notes = _card_upstreams(repo, options)
        found += card
        notes += card_notes
    unique: dict[tuple[str, str, str], Upstream] = {}
    for upstream in found:
        t = upstream.target
        unique.setdefault((t.org.lower(), t.repo.lower(), t.revision), upstream)
    return list(unique.values())[:MAX_UPSTREAMS], notes


# ---------------------------------------------------------------------------------------------
# Fetching the upstream templates.

OK, NO_TEMPLATE, UNAVAILABLE, ERROR = "ok", "no-template", "unavailable", "error"
TEMPLATE_FILES = ("chat_template.jinja", "chat_template.json", "tokenizer_config.json")
EXTRA_DIR = "additional_chat_templates"


@dataclass
class UpstreamTemplates:
    upstream: Upstream
    status: str  # ok, no-template, unavailable or error
    detail: str = ""
    origin: str | None = None  # the file the default template came from
    templates: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def _from_value(value: object, notes: list[str]) -> dict[str, str]:
    """A `chat_template` value: a string, or a list of {name, template}."""
    found: dict[str, str] = {}
    if isinstance(value, str):
        found[DEFAULT_NAME] = value
    elif isinstance(value, list):
        for item in value:
            if not isinstance(item, dict):
                continue
            name, text = item.get("name"), item.get("template")
            if isinstance(name, str) and isinstance(text, str):
                found.setdefault(DEFAULT_NAME if name == "default" else name, text)
    kept: dict[str, str] = {}
    for name, text in found.items():
        if len(text.encode("utf-8", "replace")) > MAX_TEMPLATE_BYTES:
            notes.append(f"upstream template {label(name)!r} is larger than the analysis limit")
        elif text.strip():
            kept[name] = text
    return kept


def _parse_file(name: str, body: bytes, notes: list[str]) -> dict[str, str]:
    if name.endswith(".jinja"):
        return _from_value(body.decode("utf-8", "replace"), notes)
    try:
        document = json.loads(body)
    except (ValueError, RecursionError):
        notes.append(f"{name} is not valid JSON")
        return {}
    if not isinstance(document, dict):
        return {}
    return _from_value(document.get("chat_template"), notes)


def _fetch_file(upstream: Upstream, path: str, options: RemoteOptions, limit: int) -> bytes | None:
    """The file's bytes, or None for a 404. Other failures raise RemoteError."""
    url = hf_resolve_url(upstream.target, path, options)
    try:
        return fetch_bytes(url, options, limit)
    except RemoteError as exc:
        if exc.status == 404:
            return None
        raise


def fetch_upstream_templates(
    upstream: Upstream, options: RemoteOptions, want_named: Collection[str] = ()
) -> UpstreamTemplates:
    """Fetch the upstream's templates: the first source that has one, in the documented order.

    When the GGUF has named templates that source lacks, the other sources and
    `additional_chat_templates/NAME.jinja` are tried for those names.
    """
    result = UpstreamTemplates(upstream, NO_TEMPLATE)
    wanted = {n for n in want_named if n}
    try:
        for name in TEMPLATE_FILES:
            limit = MAX_TEMPLATE_BYTES if name.endswith(".jinja") else 8 << 20
            body = _fetch_file(upstream, name, options, limit)
            found = _parse_file(name, body, result.notes) if body is not None else {}
            if found:
                if result.origin is None:
                    result.origin = name
                for key, text in found.items():
                    result.templates.setdefault(key, text)
                if not wanted - result.templates.keys():
                    break
        for name in sorted(wanted - result.templates.keys()):
            if not _NAME_SAFE.fullmatch(name):
                continue
            body = _fetch_file(upstream, f"{EXTRA_DIR}/{name}.jinja", options, MAX_TEMPLATE_BYTES)
            found = _parse_file(f"{name}.jinja", body, result.notes) if body is not None else {}
            if found:
                result.templates[name] = found[DEFAULT_NAME]
    except RemoteError as exc:
        if exc.status in (401, 403):
            hint = "access denied" if options.token else "gated or private, set HF_TOKEN"
            result.status, result.detail = UNAVAILABLE, hint
        else:
            result.status, result.detail = ERROR, printable(str(exc), 200)
        result.templates.clear()
        return result
    if result.templates:
        result.status = OK
    else:
        result.detail = "upstream has no chat template"
    return result


# ---------------------------------------------------------------------------------------------
# The report for one GGUF.


@dataclass(frozen=True)
class OurTemplate:
    key: str
    name: str
    source: str
    offset: int


@dataclass(frozen=True)
class PairResult:
    name: str
    status: str  # identical, equivalent, different, only-gguf or only-upstream
    comparison: TemplateComparison | None = None


@dataclass
class UpstreamComparison:
    fetched: UpstreamTemplates
    pairs: list[PairResult] = field(default_factory=list)

    @property
    def upstream(self) -> Upstream:
        return self.fetched.upstream


MATCH, DIFFERS_STATUS, NOTHING = "match", "different", "nothing"


@dataclass
class ProvenanceReport:
    path: str
    ours: list[OurTemplate] = field(default_factory=list)
    comparisons: list[UpstreamComparison] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    upstreams: list[Upstream] = field(default_factory=list)  # every upstream that was named
    identities: list["Identity"] = field(default_factory=list)  # offline fingerprint matches
    offline: bool = False  # compared against the fingerprint database, not the network

    def outcome(self, name: str) -> str:
        """For one GGUF template: identical, equivalent, different or only-gguf (or "")."""
        pairs = [
            p
            for c in self.comparisons
            if c.fetched.status == OK
            for p in c.pairs
            if p.name == name and p.status != ONLY_UPSTREAM
        ]
        for status in (IDENTICAL, EQUIVALENT, DIFFERENT, ONLY_GGUF):
            if any(p.status == status for p in pairs):
                return status
        return ""

    @property
    def status(self) -> str:
        if not self.ours or not any(c.fetched.status == OK for c in self.comparisons):
            return NOTHING
        outcomes = [self.outcome(t.name) for t in self.ours]
        if self.offline:  # templates the database cannot place are not a difference
            outcomes = [o for o in outcomes if o]
        return MATCH if all(o in MATCHING for o in outcomes) else DIFFERS_STATUS

    @property
    def exit_code(self) -> int:
        return {MATCH: 0, DIFFERS_STATUS: 1, NOTHING: 2}[self.status]


def _pair(upstream: UpstreamTemplates, ours: list[OurTemplate]) -> list[PairResult]:
    pairs: list[PairResult] = []
    for template in ours:
        theirs = upstream.templates.get(template.name)
        if theirs is None:
            # The upstream ships templates but not this one: all its text is new.
            cmp = compare_templates(template.source, "", key=template.key)
            pairs.append(PairResult(template.name, ONLY_GGUF, cmp))
            continue
        cmp = compare_templates(
            template.source,
            theirs,
            key=template.key,
        )
        pairs.append(PairResult(template.name, cmp.status, cmp))
    have = {t.name for t in ours}
    pairs += [PairResult(n, ONLY_UPSTREAM) for n in sorted(upstream.templates) if n not in have]
    return pairs


def our_templates(gguf: GGUFFile) -> list[OurTemplate]:
    return [
        OurTemplate(key, key[len(TEMPLATE_KEY) :].lstrip("."), source, offset)
        for key, source, offset in extract_templates(gguf)
    ]


def check_provenance(
    gguf: GGUFFile,
    options: RemoteOptions,
    *,
    path: str = "",
    explicit: HfTarget | None = None,
    repo: HfTarget | None = None,
) -> ProvenanceReport:
    """Compare the GGUF's chat templates with those of its upstream repositories (network)."""
    report = ProvenanceReport(path or gguf.path or "")
    report.ours = our_templates(gguf)
    upstreams, report.notes = find_upstreams(gguf, options, explicit=explicit, repo=repo)
    report.upstreams = upstreams
    if not report.ours:
        return report
    named = [t.name for t in report.ours if t.name]
    for upstream in upstreams:
        fetched = fetch_upstream_templates(upstream, options, named)
        pairs = _pair(fetched, report.ours) if fetched.status == OK else []
        report.comparisons.append(UpstreamComparison(fetched, pairs))
    return report


# ---------------------------------------------------------------------------------------------
# Offline: the same comparison against the shipped fingerprint database.

DATABASE = "database"


def _database_upstream(entry: Entry) -> Upstream:
    org, repo = entry.repo.split("/", 1)
    return Upstream(HfTarget(org, repo, entry.revision, True, None), DATABASE)


def _family_literals(db: Database, family: str, skip: str) -> set[str]:
    """Literal text of every database template of `family` except the one with hash `skip`."""
    pool: set[str] = set()
    for sha in {e.sha256 for e in db.family_entries(family) if e.sha256 != skip}:
        pool.update(template_literals(db.texts[sha]) or ())
    return pool


def _without_family_text(cmp: TemplateComparison, pool: set[str]) -> TemplateComparison:
    """Added text that another official template of the family also contains is not new."""
    kept = tuple(t for t in cmp.added if t not in pool)
    return replace(cmp, added=kept) if len(kept) != len(cmp.added) else cmp


def check_offline(
    gguf: GGUFFile, *, path: str = "", db: Database | None = None, source_repo: str | None = None
) -> ProvenanceReport:
    """Compare the GGUF's chat templates with the official ones in the fingerprint database.

    Only confident matches are compared (see `holup.fingerprints.identify_template`). A template
    the database cannot place is listed in `identities` and produces no finding.
    """
    report = ProvenanceReport(path or gguf.path or "", offline=True)
    report.ours = our_templates(gguf)
    if not report.ours:
        return report
    db = db or load_database()
    report.identities = identify(gguf, db, source_repo)
    for template, identity in zip(report.ours, report.identities, strict=True):
        best = identity.best
        if best is None or not identity.confident:
            continue
        upstream = _database_upstream(best)
        theirs = {
            e.name: db.text(e) for e in db.repo_entries(best.repo) if e.revision == best.revision
        }
        fetched = UpstreamTemplates(upstream, OK, origin="fingerprint database", templates=theirs)
        pairs = [p for p in _pair(fetched, [template]) if p.status != ONLY_UPSTREAM]
        if not identity.matched:
            pool = _family_literals(db, best.family, best.sha256)
            pairs = [
                PairResult(p.name, p.status, _without_family_text(p.comparison, pool))
                if p.comparison is not None
                else p
                for p in pairs
            ]
        report.upstreams.append(upstream)
        report.comparisons.append(UpstreamComparison(fetched, pairs))
    return report


# ---------------------------------------------------------------------------------------------
# Rules.


def _ref_text(upstream: Upstream) -> str:
    if upstream.source != DATABASE:
        return upstream.ref
    t = upstream.target
    return f"hf://{t.org}/{t.repo} at {t.revision[:8]} (offline database)"


def provenance_findings(report: ProvenanceReport) -> list[Finding]:
    """HU113 and HU114 for a report. Nothing is reported for an upstream that was unavailable."""
    findings: list[Finding] = []
    for template in report.ours:
        results = [
            (c.upstream, p.comparison, p.status)
            for c in report.comparisons
            if c.fetched.status == OK
            for p in c.pairs
            if p.name == template.name and p.comparison is not None
        ]
        if not results or any(cmp.matches for _, cmp, _ in results):
            continue
        refs = ", ".join(_ref_text(u) for u, _, _ in results)
        if all(status == ONLY_GGUF for _, _, status in results):
            what = f"template {label(template.name)} does not exist in upstream {refs}"
        else:
            what = f"template {label(template.name)} differs from upstream {refs}"
        findings.append(DIFFERS.finding(what, template.key, template.offset))
        closest = min(results, key=lambda item: len(item[1].added))[1]
        if closest.added:
            first = printable(closest.added[0], 60)
            msg = (
                f"template {label(template.name)} adds {len(closest.added)} text "
                f"string(s) the upstream lacks, first: {first!r}"
            )
            findings.append(ADDS_TEXT.finding(msg, template.key, template.offset))
    return findings


# ---------------------------------------------------------------------------------------------
# Output.

SOURCE_TEXT = {
    "explicit": "from --upstream",
    "metadata": "from the GGUF metadata",
    "card": "from the model card",
    DATABASE: "from the offline fingerprint database",
}
MAX_LITERALS_TEXT = 8
MAX_LITERALS_JSON = 100


def literal_lines(heading: str, items: Iterable[str]) -> list[str]:
    items = list(items)
    if not items:
        return []
    lines = [f"    {heading} ({len(items)}):"]
    lines += [f"      {printable(item, 100)!r}" for item in items[:MAX_LITERALS_TEXT]]
    if len(items) > MAX_LITERALS_TEXT:
        lines.append(f"      ... and {len(items) - MAX_LITERALS_TEXT} more")
    return lines


def pair_text(pair: PairResult, show_diff: bool) -> list[str]:
    name = label(pair.name)
    heading = {
        ONLY_GGUF: "only in the GGUF, the upstream has no template of this name",
        ONLY_UPSTREAM: "only in the upstream, the GGUF has no template of this name",
    }.get(pair.status, pair.status)
    lines = [f"  {printable(name, 60)}: {heading}"]
    cmp = pair.comparison
    if cmp is None or cmp.status != DIFFERENT:
        return lines
    if pair.status == ONLY_GGUF:
        return lines + literal_lines("added text", cmp.added)
    if not cmp.literals_checked:
        lines.append("    (a template did not parse, so added and removed text is not listed)")
    if cmp.literals_checked and not (cmp.added or cmp.removed or cmp.modified):
        lines.append("    no added or removed text, only template logic or layout changed")
    lines += literal_lines("added text", cmp.added)
    lines += literal_lines("removed text", cmp.removed)
    if cmp.modified:
        lines.append(f"    edited text ({len(cmp.modified)}):")
        for before, after in cmp.modified[:MAX_LITERALS_TEXT]:
            lines += [f"      - {printable(before, 100)!r}", f"      + {printable(after, 100)!r}"]
        if len(cmp.modified) > MAX_LITERALS_TEXT:
            lines.append(f"      ... and {len(cmp.modified) - MAX_LITERALS_TEXT} more")
    if cmp.introduced:
        lines.append(f"    findings only in the GGUF template ({len(cmp.introduced)}):")
        for f in sorted(cmp.introduced, key=lambda f: -f.severity):
            lines.append(f"      {f.rule_id} {f.severity.label:<8} {printable(f.message, 160)}")
    if show_diff:
        lines.append("    diff (upstream to GGUF):")
        lines += [f"      {line}" for line in cmp.diff]
        if cmp.diff_lines > len(cmp.diff):
            lines.append(f"      ... {cmp.diff_lines - len(cmp.diff)} more diff lines not shown")
    return lines


def _upstream_text(comp: UpstreamComparison, show_diff: bool) -> list[str]:
    fetched = comp.fetched
    source = SOURCE_TEXT[fetched.upstream.source]
    ref = fetched.upstream.ref
    if fetched.upstream.source == DATABASE:
        ref = _ref_text(fetched.upstream).replace(" (offline database)", "")
    lines = [f"upstream {printable(ref, 200)} ({source})"]
    if fetched.status != OK:
        lines.append(f"  {fetched.status}: {fetched.detail}")
        return lines
    if fetched.upstream.source != DATABASE:
        lines[0] += f", template from {fetched.origin}"
    for pair in comp.pairs:
        lines += pair_text(pair, show_diff)
    lines += [f"  note: {printable(n, 160)}" for n in fetched.notes]
    return lines


RESULT_TEXT = {
    MATCH: "every chat template is the upstream's (identical or whitespace-only changes)",
    DIFFERS_STATUS: "a chat template differs from the upstream's (--diff shows how), review it",
    NOTHING: "nothing to compare against",
}


def identity_text(identity: Identity) -> str:
    """One line: what the fingerprint database says about a template."""
    name = printable(label(identity.name), 60)
    best = identity.best
    if identity.status == fp.EXACT and best is not None:
        more = len({e.repo for e in identity.matches}) - 1
        extra = f" and {more} other repositories" if more > 0 else ""
        return f"{name}: identical to the official {best.family} template of {best.repo}{extra}"
    if identity.status == fp.EQUIVALENT and best is not None:
        return f"{name}: the official {best.family} template of {best.repo}, layout changes only"
    if best is None:
        return f"{name}: no official template of this name in the database"
    near = f"{best.repo} ({best.family}), similarity {identity.similarity:.2f}"
    if identity.confident:
        return f"{name}: a modified copy of the official template of {near}"
    return f"{name}: not an official template; closest is {near}, but no base model names it"


def render_text(reports: list[ProvenanceReport], show_diff: bool = False) -> str:
    out: list[str] = []
    for number, report in enumerate(reports):
        if number:
            out.append("")
        out.append(printable(report.path, 200))
        if not report.ours:
            out.append("  no chat template in this file")
        out += [f"  note: {printable(n, 160)}" for n in report.notes]
        out += [f"  {identity_text(i)}" for i in report.identities]
        if report.ours and not report.comparisons and not report.offline:
            out.append("  no upstream found (no base model metadata or card, no --upstream)")
        for comp in report.comparisons:
            out += ["  " + line for line in _upstream_text(comp, show_diff)]
        if report.offline and report.status == NOTHING and report.ours:
            out.append("  (offline: no official template matched with confidence; --online asks")
            out.append("  the model's upstream repository instead)")
        out.append(f"result: {RESULT_TEXT[report.status]}")
    return "\n".join(out) + "\n"


def comparison_dict(cmp: TemplateComparison, show_diff: bool) -> dict[str, object]:
    document: dict[str, object] = {
        "added": [t[:1000] for t in cmp.added[:MAX_LITERALS_JSON]],
        "added_count": len(cmp.added),
        "removed": [t[:1000] for t in cmp.removed[:MAX_LITERALS_JSON]],
        "removed_count": len(cmp.removed),
        "modified": [
            {"before": b[:1000], "after": a[:1000]} for b, a in cmp.modified[:MAX_LITERALS_JSON]
        ],
        "modified_count": len(cmp.modified),
        "literals_checked": cmp.literals_checked,
        "introduced_findings": [
            {"rule_id": f.rule_id, "severity": f.severity.label, "message": f.message}
            for f in cmp.introduced
        ],
    }
    if show_diff:
        document["diff"] = list(cmp.diff)
        document["diff_lines"] = cmp.diff_lines
    return document


def _upstream_dict(comp: UpstreamComparison, show_diff: bool) -> dict[str, object]:
    fetched = comp.fetched
    return {
        "upstream": fetched.upstream.ref,
        "revision": fetched.upstream.target.revision,
        "source": fetched.upstream.source,
        "status": fetched.status,
        "detail": fetched.detail,
        "template_file": fetched.origin,
        "notes": fetched.notes,
        "templates": [
            {
                "name": label(p.name),
                "status": p.status,
                **(comparison_dict(p.comparison, show_diff) if p.comparison else {}),
            }
            for p in comp.pairs
        ],
    }


def render_json(reports: list[ProvenanceReport], show_diff: bool = False) -> str:
    files = [
        {
            "path": r.path,
            "result": r.status,
            "templates": [label(t.name) for t in r.ours],
            "notes": r.notes,
            "mode": "offline" if r.offline else "online",
            "identities": [identity_dict(i) for i in r.identities],
            "upstreams": [_upstream_dict(c, show_diff) for c in r.comparisons],
            "findings": [
                {"rule_id": f.rule_id, "severity": f.severity.label, "message": f.message}
                for f in provenance_findings(r)
            ],
        }
        for r in reports
    ]
    document = {"tool": "holup", "version": __version__, "files": files}
    return json.dumps(document, indent=2, ensure_ascii=True) + "\n"

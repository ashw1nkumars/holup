"""Scan the most-downloaded GGUF repositories on Hugging Face with every holup rule.

    uv run python scripts/corpus.py --limit 200

For each repository it scans one representative file (Q4_K_M if there is one, else the smallest
single file, else the first shard of the smallest split model) and the repository's mmproj file
if it has one, over HTTP range requests, so only headers are fetched. Each file is scanned with
the offline rules, then with the provenance rules (`--online`) so the two can be told apart.

Everything it reads is untrusted and is only parsed. Only metadata and holup's own escaped
messages are written: never template bodies or model data. Output is appended as JSON lines and
repositories already in the output are skipped, so an interrupted run resumes.
"""

import argparse
import contextlib
import dataclasses
import json
import re
import subprocess
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import parse_qs, quote, urlsplit

import holup
import holup.remote as remote
from holup.cardcheck import check_dict
from holup.cards import CardCache
from holup.engine import ScanResult, scan_remote
from holup.findings import Finding, Severity
from holup.pipeline import add_card_check, add_provenance
from holup.provenance import label
from holup.remote import (
    HfTarget,
    RemoteError,
    RemoteFile,
    RemoteOptions,
    hf_blobs,
    hf_resolve_url,
    parse_hf,
)
from holup.textutil import printable

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = ROOT / "docs" / "corpus" / "results.jsonl"
SELECTION = "filter=gguf&sort=downloads&direction=-1"
PAGE = 100
MAX_WORKERS = 4
MAX_LISTING_BYTES = 8 << 20
GATED = (401, 403)

SHARD = re.compile(r"^(?P<stem>.*)-(?P<n>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE)
Q4_K_M = re.compile(r"(?<![a-z0-9])q4_k_m(?![a-z0-9])")
LINK_NEXT = re.compile(r'<([^>]*)>\s*;\s*rel="?next"?', re.IGNORECASE)


# ---------------------------------------------------------------------------------------------
# Requests: one place that counts them, enforces the budget and backs off.


class BudgetExceeded(OSError):
    """The request budget is spent."""


class Gate:
    """Wraps `holup.remote._open` so every request is counted, budgeted and retried politely.

    HTTP 429 and 5xx are retried with exponential backoff, longer if the server says how long.
    """

    def __init__(
        self,
        budget: int,
        retries: int = 5,
        base_delay: float = 1.0,
        max_delay: float = 300.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.budget = budget
        self.retries = retries
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.sleep = sleep
        self.requests = 0
        self.retried = 0
        self.slept = 0.0
        self._lock = threading.Lock()
        self._real = remote._open

    @property
    def exhausted(self) -> bool:
        return self.requests >= self.budget

    def delay(self, resp: object, attempt: int) -> float:
        wait = self.base_delay * 2**attempt
        header = getattr(resp, "header", None)
        if header is not None:
            for text, pattern in (
                (header("Retry-After"), r"\s*(\d{1,6})\s*"),
                (header("RateLimit"), r".*;\s*t=(\d{1,6})\s*"),
            ):
                match = re.fullmatch(pattern, text or "")
                if match:
                    wait = max(wait, float(match.group(1)))
        return min(wait, self.max_delay)

    def __call__(self, url: str, headers: dict[str, str], options: RemoteOptions) -> object:
        for attempt in range(self.retries + 1):
            with self._lock:
                if self.requests >= self.budget:
                    raise BudgetExceeded("request budget exhausted")
                self.requests += 1
            resp = self._real(url, headers, options)
            if resp.status != 429 and resp.status < 500:
                return resp
            if attempt == self.retries:
                return resp
            wait = self.delay(resp, attempt)
            resp.close()
            with self._lock:
                self.retried += 1
                self.slept += wait
            self.sleep(wait)
        raise AssertionError("unreachable")

    @contextlib.contextmanager
    def installed(self) -> Iterator["Gate"]:
        remote._open = self  # type: ignore[assignment]
        try:
            yield self
        finally:
            remote._open = self._real  # type: ignore[assignment]


# ---------------------------------------------------------------------------------------------
# Selecting repositories.


def valid_repo(text: object) -> str | None:
    """`ORG/REPO` if it is a plain repository id, else None. The listing is untrusted."""
    if not isinstance(text, str) or text.count("/") != 1 or "@" in text:
        return None
    try:
        target = parse_hf("hf://" + text)
    except ValueError:
        return None
    return f"{target.org}/{target.repo}" if target.pattern is None else None


def parse_listing(body: object) -> list[tuple[str, int | None]]:
    """(repo id, downloads) for each usable entry in one page of the model listing."""
    if not isinstance(body, list):
        return []
    found: list[tuple[str, int | None]] = []
    for item in body:
        if not isinstance(item, dict):
            continue
        repo = valid_repo(item.get("id"))
        if repo is None or item.get("private") is True:
            continue
        downloads = item.get("downloads")
        found.append((repo, downloads if type(downloads) is int and downloads >= 0 else None))
    return found


def next_cursor(link: str | None) -> str | None:
    """The `cursor` of the `rel="next"` entry of a Link header. Only the cursor is used, so the
    next request always goes to our own endpoint, whatever host the header names."""
    match = LINK_NEXT.search(link or "")
    if not match:
        return None
    try:
        values = parse_qs(urlsplit(match.group(1)).query).get("cursor")
    except ValueError:
        return None
    return values[0] if values and 0 < len(values[0]) <= 2048 else None


def fetch_page(url: str, options: RemoteOptions) -> tuple[object, str | None]:
    """One listing page: its JSON body and Link header. Raises RemoteError."""
    resp = remote._open(url, {"Accept": "application/json"}, options)
    try:
        if resp.status != 200:
            raise remote._http_error(resp, False)
        body = resp.read(MAX_LISTING_BYTES + 1)
        link = resp.header("Link")
    finally:
        resp.close()
    if len(body) > MAX_LISTING_BYTES:
        raise RemoteError("listing page is too large")
    try:
        return json.loads(body), link
    except ValueError:
        raise RemoteError("listing page is not JSON") from None


def select_repos(
    options: RemoteOptions, limit: int, offset: int = 0
) -> list[tuple[int, str, int | None]]:
    """(rank, repo, downloads) for the `limit` repositories after the first `offset`.

    Rank is the 1-based position in the downloads ordering. A repository that appears on two
    pages is listed once.
    """
    chosen: list[tuple[int, str, int | None]] = []
    if limit <= 0:
        return chosen
    seen: set[str] = set()
    position = 0
    cursor: str | None = None
    for _ in range((offset + limit) // 10 + 10):  # a hard stop if the server loops
        url = f"{options.endpoint}/api/models?{SELECTION}&limit={PAGE}"
        if cursor:
            url += f"&cursor={quote(cursor, safe='')}"
        body, link = fetch_page(url, options)
        for repo, downloads in parse_listing(body):
            key = repo.lower()
            if key in seen:
                continue
            seen.add(key)
            position += 1
            if position > offset:
                chosen.append((position, repo, downloads))
            if len(chosen) >= limit:
                return chosen
        cursor = next_cursor(link)
        if cursor is None:
            break
    return chosen


# ---------------------------------------------------------------------------------------------
# Picking the files of one repository.


@dataclass(frozen=True)
class Pick:
    role: str  # model or mmproj
    name: str


@dataclass(frozen=True)
class _Group:
    key: str
    first: str
    size: int | None
    split: bool


def _is_mmproj(name: str) -> bool:
    return name.rsplit("/", 1)[-1].lower().startswith("mmproj")


def _groups(files: dict[str, int | None]) -> list[_Group]:
    """Single files and split models (all shards together), by total size."""
    singles: list[_Group] = []
    shards: dict[str, dict[int, tuple[str, int | None]]] = {}
    for name, size in files.items():
        match = SHARD.match(name)
        if match:
            shards.setdefault(match["stem"], {})[int(match["n"])] = (name, size)
        else:
            singles.append(_Group(name, name, size, False))
    out = singles
    for stem, parts in shards.items():
        if 1 not in parts:
            continue  # the first shard is missing, so there is no complete model to read
        sizes = [size for _, size in parts.values()]
        total = None if any(s is None for s in sizes) else sum(s for s in sizes if s is not None)
        out.append(_Group(stem, parts[1][0], total, True))
    return out


def _order(group: _Group) -> tuple[int, int, str]:
    return (group.split, group.size if group.size is not None else 1 << 62, group.first)


def _largest(group: _Group) -> tuple[int, str]:
    return (-(group.size if group.size is not None else -1), group.first)


def pick_files(files: dict[str, int | None]) -> list[Pick]:
    """The files to scan in a repository: one model file, then one mmproj file if there is one.

    The model is a Q4_K_M quant if there is one (the largest, so a draft or
    assistant model in a subfolder is not taken for the main one), else the
    smallest single file, else the first shard of the smallest split model. `files` maps a path
    to its size, or None when unknown.
    """
    ggufs = {n: s for n, s in files.items() if n.lower().endswith(".gguf")}
    picks: list[Pick] = []
    models = _groups({n: s for n, s in ggufs.items() if not _is_mmproj(n)})
    if models:
        preferred = [g for g in models if Q4_K_M.search(g.key.lower())]
        best = min(preferred, key=_largest) if preferred else min(models, key=_order)
        picks.append(Pick("model", best.first))
    projectors = {n: s for n, s in ggufs.items() if _is_mmproj(n)}
    if projectors:
        best_proj = min(_groups(projectors), key=_order)
        picks.append(Pick("mmproj", best_proj.first))
    return picks


# ---------------------------------------------------------------------------------------------
# Scanning one file.


def finding_dict(finding: Finding) -> dict[str, object]:
    out: dict[str, object] = {
        "rule": finding.rule_id,
        "severity": finding.severity.label,
        "message": printable(finding.message, 400),
    }
    if finding.location:
        out["location"] = printable(finding.location, 200)
    return out


def provenance_dict(report: object, reason: str | None, notes: list[str]) -> dict[str, object]:
    """Per-template provenance status and per-upstream availability. Counts only, no text."""
    from holup.provenance import OK, ProvenanceReport

    if not isinstance(report, ProvenanceReport):
        return {"status": "error", "error": printable(reason or "failed", 200), "notes": notes}
    templates = []
    for template in report.ours:
        pairs = []
        for comp in report.comparisons:
            if comp.fetched.status != OK:
                continue
            for pair in comp.pairs:
                if pair.name != template.name or pair.status == "only-upstream":
                    continue
                cmp = pair.comparison
                entry: dict[str, object] = {"upstream": printable(comp.upstream.ref, 200)}
                entry["status"] = pair.status
                if cmp is not None:
                    entry.update(
                        added=len(cmp.added),
                        removed=len(cmp.removed),
                        modified=len(cmp.modified),
                        introduced=sorted({f.rule_id for f in cmp.introduced}),
                        diff_lines=cmp.diff_lines,
                    )
                pairs.append(entry)
        templates.append(
            {"name": label(template.name), "outcome": report.outcome(template.name), "pairs": pairs}
        )
    return {
        "status": report.status,
        "upstreams": [
            {
                "ref": printable(c.upstream.ref, 200),
                "source": c.upstream.source,
                "status": c.fetched.status,
                "detail": printable(c.fetched.detail, 120),
            }
            for c in report.comparisons
        ],
        "templates": templates,
        "notes": [printable(n, 200) for n in [*report.notes, *notes]],
    }


def scan_file(
    repo: str, name: str, commit: str | None, options: RemoteOptions, cards: CardCache | None = None
) -> tuple[dict[str, object], bool]:
    """Scan one file. Returns its record and whether the request budget ran out mid-way."""
    org, _, short = repo.partition("/")
    target = HfTarget(org, short, commit or "main", commit is not None)
    item = RemoteFile(target.display(name), hf_resolve_url(target, name, options), target, name)
    record: dict[str, object] = {"file": name}
    try:
        result: ScanResult = scan_remote(item, options)
    except OSError as exc:
        record["status"] = "gated" if getattr(exc, "status", None) in GATED else "error"
        record["errors"] = [printable(str(exc), 300)]
        return record, isinstance(exc, BudgetExceeded)
    arch = result.gguf.get("general.architecture")
    record.update(
        status="scanned",
        architecture=printable(arch, 128) if isinstance(arch, str) else None,
        size=result.gguf.size,
        fetched=result.fetched,
        tail_fetched=result.tail_fetched,
        errors=[],
        findings_offline=[finding_dict(f) for f in result.findings],
    )
    notes: list[str] = []
    report, reason = add_provenance(
        result, item, None, options, None, lambda m: notes.append(printable(m, 200))
    )
    check = add_card_check(result, item, None, options, None, cards or CardCache(), asked=False)
    if check is not None:
        record["card_check"] = check_dict(check)
    offline = len(record["findings_offline"])  # type: ignore[arg-type]
    record["findings_online"] = [finding_dict(f) for f in result.findings[offline:]]
    record["fetched"] = result.fetched
    record["provenance"] = provenance_dict(report, reason, notes)
    return record, False


# ---------------------------------------------------------------------------------------------
# Results file.


class ResultsWriter:
    """Appends one JSON line per record and tells which repositories are already done."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size:
            with path.open("rb") as handle:
                handle.seek(-1, 2)
                if handle.read(1) != b"\n":  # a run that died mid-line
                    with path.open("ab") as out:
                        out.write(b"\n")

    def append(self, record: dict[str, object]) -> None:
        line = json.dumps(record, ensure_ascii=True, separators=(",", ":"))
        with self._lock, self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def done(self) -> set[str]:
        return {str(r["repo"]).lower() for r in read_records(self.path) if "repo" in r}


def read_records(path: Path) -> list[dict[str, object]]:
    """Every parsable line of a results file. A damaged line is skipped."""
    if not path.exists():
        return []
    records: list[dict[str, object]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict):
            records.append(record)
    return records


# ---------------------------------------------------------------------------------------------
# One repository.


@dataclass
class Run:
    options: RemoteOptions
    writer: ResultsWriter
    gate: Gate
    progress: Callable[[str], None] = lambda message: None
    scanned: int = 0
    cards: CardCache = field(default_factory=CardCache)
    lock: threading.Lock = field(default_factory=threading.Lock)


def process_repo(run: Run, rank: int, repo: str, downloads: int | None) -> None:
    base: dict[str, object] = {"rank": rank, "repo": repo, "downloads": downloads}
    org, _, short = repo.partition("/")
    try:
        listing = hf_blobs(HfTarget(org, short), run.options)
    except OSError as exc:
        if run.gate.exhausted:
            return
        status = "gated" if getattr(exc, "status", None) in GATED else "error"
        run.writer.append({**base, "status": status, "errors": [printable(str(exc), 300)]})
        return
    base["revision"] = listing.commit
    picks = pick_files({n: f.size for n, f in listing.files.items()})
    if not picks:
        run.writer.append({**base, "status": "no-gguf", "errors": []})
        return
    for pick in picks:
        record, stop = scan_file(repo, pick.name, listing.commit, run.options, run.cards)
        if stop or run.gate.exhausted:
            return  # not recorded, so a rerun scans this repository again
        run.writer.append({**base, "role": pick.role, **record})
        with run.lock:
            run.scanned += 1
        run.progress(f"{rank:>4} {repo} {pick.name}: {record['status']}")
        if record["status"] == "gated":
            return


# ---------------------------------------------------------------------------------------------
# Summaries.


def _worst_at_least(findings: Iterable[dict[str, object]], threshold: Severity) -> bool:
    return any(Severity.parse(str(f["severity"])) >= threshold for f in findings)


def summarize(records: list[dict[str, object]]) -> dict[str, object]:
    """Counts over a results file. A file fails when it has a finding at medium or above."""
    medium = Severity.parse("medium")
    files = [r for r in records if r.get("status") == "scanned"]
    per_rule: dict[str, dict[str, object]] = {}
    for r in files:
        offline = list(r.get("findings_offline") or [])  # type: ignore[call-overload]
        online = list(r.get("findings_online") or [])  # type: ignore[call-overload]
        for source, findings in (("offline", offline), ("online", online)):
            for rule in {str(f["rule"]) for f in findings}:
                entry = per_rule.setdefault(rule, {"files": 0, "severity": None, "source": source})
                entry["files"] = int(entry["files"]) + 1  # type: ignore[call-overload]
                sev = {str(f["severity"]) for f in findings if f["rule"] == rule}
                entry["severity"] = sorted(sev)[0] if len(sev) == 1 else "/".join(sorted(sev))
    outcomes: Counter[str] = Counter()
    upstreams: Counter[str] = Counter()
    for r in files:
        prov = r.get("provenance")
        if not isinstance(prov, dict):
            continue
        for t in prov.get("templates", []):
            outcomes[str(t.get("outcome") or "no-comparison")] += 1
        for u in prov.get("upstreams", []):
            upstreams[str(u.get("status"))] += 1
    return {
        "repos": len({str(r["repo"]).lower() for r in records if "repo" in r}),
        "files_scanned": len(files),
        "files_with_errors": sum(1 for r in records if r.get("status") == "error"),
        "repos_gated": sum(1 for r in records if r.get("status") == "gated"),
        "repos_without_gguf": sum(1 for r in records if r.get("status") == "no-gguf"),
        "files_with_findings_offline": sum(1 for r in files if r.get("findings_offline")),
        "files_with_findings_online": sum(
            1 for r in files if r.get("findings_offline") or r.get("findings_online")
        ),
        "files_failing_offline": sum(
            1
            for r in files
            if _worst_at_least(r.get("findings_offline") or [], medium)  # type: ignore[arg-type]
        ),
        "files_failing_online": sum(
            1
            for r in files
            if _worst_at_least(
                [*(r.get("findings_offline") or []), *(r.get("findings_online") or [])],  # type: ignore[misc]
                medium,
            )
        ),
        "bytes_fetched": sum(int(r.get("fetched") or 0) for r in files),  # type: ignore[call-overload]
        "tail_bytes_fetched": sum(int(r.get("tail_fetched") or 0) for r in files),  # type: ignore[call-overload]
        "per_rule": dict(sorted(per_rule.items())),
        "template_outcomes": dict(sorted(outcomes.items())),
        "upstream_statuses": dict(sorted(upstreams.items())),
    }


def markdown_summary(summary: dict[str, object]) -> str:
    lines = [
        "## Corpus run",
        "",
        f"- repositories: {summary['repos']}",
        f"- files scanned: {summary['files_scanned']}, with errors: {summary['files_with_errors']}",
        f"- gated repositories skipped: {summary['repos_gated']}",
        f"- files with any finding: {summary['files_with_findings_offline']} offline, "
        f"{summary['files_with_findings_online']} with provenance",
        f"- files that would fail at medium: {summary['files_failing_offline']} offline, "
        f"{summary['files_failing_online']} with provenance",
        f"- bytes fetched: {summary['bytes_fetched']}, of which for unclaimed regions: "
        f"{summary['tail_bytes_fetched']}",
        "",
        "| rule | files | severity |",
        "| --- | ---: | --- |",
    ]
    per_rule: dict[str, dict[str, object]] = summary["per_rule"]  # type: ignore[assignment]
    lines += [f"| {r} | {v['files']} | {v['severity']} |" for r, v in per_rule.items()]
    lines += [
        "",
        "This measures false positives on popular models. It is not a detection rate.",
        "",
    ]
    return "\n".join(lines)


def git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return out if re.fullmatch(r"[0-9a-f]{40}", out) else None


def write_meta(path: Path, args: argparse.Namespace, run: Run | None, wall: float) -> None:
    summary = summarize(read_records(args.output))
    meta = {
        "date": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "holup_version": holup.__version__,
        "holup_commit": git_commit(),
        "selection_query": f"/api/models?{SELECTION}",
        "per_repo_files": "largest Q4_K_M, else smallest single file, else first shard of the "
        "smallest split model; plus one mmproj file when present",
        "limit": args.limit,
        "offset": args.offset,
        "last_run": {
            "wall_seconds": round(wall, 1),
            "requests": run.gate.requests if run else 0,
            "retried": run.gate.retried if run else 0,
            "seconds_backing_off": round(run.gate.slept, 1) if run else 0,
            "files_scanned": run.scanned if run else 0,
        },
        "counts": {k: v for k, v in summary.items() if not isinstance(v, dict)},
        "template_outcomes": summary["template_outcomes"],
        "upstream_statuses": summary["upstream_statuses"],
    }
    path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------------------------
# Command line.


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--limit", type=int, default=200, help="repositories to scan (default 200)")
    p.add_argument("--offset", type=int, default=0, help="skip this many top repositories")
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="results JSON lines file")
    p.add_argument("--workers", type=int, default=MAX_WORKERS, help="threads, at most 4")
    p.add_argument("--max-requests", type=int, default=20000, help="overall request budget")
    p.add_argument("--retries", type=int, default=5, help="retries for HTTP 429 and 5xx")
    p.add_argument("--summary", type=Path, help="also write a short markdown summary here")
    p.add_argument("--summarize", action="store_true", help="only summarize --output, no scan")
    return p


def run_corpus(args: argparse.Namespace, sleep: Callable[[float], None] = time.sleep) -> int:
    if args.limit < 0 or args.offset < 0 or args.max_requests < 1:
        print("corpus: --limit, --offset and --max-requests must be positive", file=sys.stderr)
        return 2
    workers = max(1, min(args.workers, MAX_WORKERS))
    started = time.monotonic()
    # No token on purpose: the corpus measures what anyone sees, and gated repos are skipped.
    options = dataclasses.replace(RemoteOptions.from_env(), token=None)
    writer = ResultsWriter(args.output)
    gate = Gate(args.max_requests, retries=args.retries, sleep=sleep)
    run = Run(options, writer, gate, lambda m: print(m, file=sys.stderr, flush=True))
    with gate.installed():
        try:
            repos = select_repos(options, args.limit, args.offset)
        except OSError as exc:
            print(f"corpus: cannot list repositories: {printable(str(exc), 300)}", file=sys.stderr)
            return 1
        done = writer.done()
        todo = [r for r in repos if r[1].lower() not in done]
        print(
            f"corpus: {len(repos)} repositories selected, {len(repos) - len(todo)} already done",
            file=sys.stderr,
            flush=True,
        )

        def work(entry: tuple[int, str, int | None]) -> None:
            if gate.exhausted:
                return
            try:
                process_repo(run, *entry)
            except Exception as exc:  # one repository must not stop the run
                if not gate.exhausted:
                    writer.append(
                        {
                            "rank": entry[0],
                            "repo": entry[1],
                            "status": "error",
                            "errors": [printable(f"{type(exc).__name__}: {exc}", 300)],
                        }
                    )

        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(work, todo))
    wall = time.monotonic() - started
    write_meta(args.output.with_name("meta.json"), args, run, wall)
    summary = summarize(read_records(args.output))
    if args.summary:
        args.summary.write_text(markdown_summary(summary), encoding="utf-8")
    print(
        f"corpus: {run.scanned} files scanned in {wall:.0f}s, {gate.requests} requests",
        file=sys.stderr,
    )
    if gate.exhausted:
        print("corpus: the request budget ran out; run again to resume", file=sys.stderr)
        return 3
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.summarize:
        print(json.dumps(summarize(read_records(args.output)), indent=2))
        return 0
    return run_corpus(args)


if __name__ == "__main__":
    sys.exit(main())

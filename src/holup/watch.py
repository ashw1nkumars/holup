"""`holup watch`: notice when a Hugging Face GGUF repository changes and whether it matters.

A run asks the Hub once per repository for its commit and file list. A repository whose commit
matches the state file costs nothing more. For one that moved, only files that are new or whose
size or Hub hash changed are scanned (header bytes only), and the result is compared with what
the state file recorded: files added and removed, chat templates changed, findings new and gone.
The first run for a repository only records a baseline.
"""

import json
import os
import re
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import parse_qs, quote, urlsplit

from holup import __version__
from holup.engine import ScanResult, scan_remote
from holup.findings import Finding, Severity
from holup.fingerprints import fingerprint, identity_dict, sha256_text
from holup.gguf import GGUFFile, Limits
from holup.pipeline import add_offline_provenance
from holup.provenance import compare_templates, comparison_dict, label
from holup.remote import (
    HfTarget,
    HubFile,
    RemoteError,
    RemoteFile,
    RemoteOptions,
    hf_blobs,
    hf_resolve_url,
    parse_hf,
)
from holup.rules.template import TEMPLATE_KEY, extract_templates
from holup.textutil import printable

STATE_FORMAT = 1
MAX_TEMPLATE_CHARS = 200_000  # longer templates are tracked by hash only
MAX_STATE_BYTES = 256 << 20
MAX_LISTING_BYTES = 8 << 20
LISTING_PAGE = 100
DEFAULT_MAX_REPOS = 200
WEBHOOK_TIMEOUT = 10.0
RETRIES = 4
MAX_BACKOFF = 120.0
_LINK_NEXT = re.compile(r'<([^>]*)>\s*;\s*rel="?next"?', re.IGNORECASE)
_ORG = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}")

Doc = dict[str, object]


class WatchError(Exception):
    """Bad input or an unusable state file. The message is safe to print."""


# ---------------------------------------------------------------------------------------------
# What to watch.


def repo_id(text: str) -> str:
    """`ORG/REPO` from `hf://ORG/REPO` or `ORG/REPO`. Revisions and paths are refused."""
    spec = text.strip()
    if not spec.lower().startswith("hf://"):
        spec = "hf://" + spec
    try:
        target = parse_hf(spec)
    except ValueError:
        raise WatchError(f"not a repository: {printable(text, 100)}") from None
    if target.explicit_revision or target.pattern is not None:
        raise WatchError(f"{printable(text, 100)}: watch follows main; give hf://ORG/REPO only")
    return f"{target.org}/{target.repo}"


def read_repo_file(path: str) -> list[str]:
    try:
        with open(path, encoding="utf-8") as handle:
            lines = handle.read(1 << 20).splitlines()
    except (OSError, UnicodeError) as exc:
        raise WatchError(f"cannot read {printable(path, 200)}: {exc}") from None
    return [repo_id(line) for line in (x.split("#", 1)[0].strip() for x in lines) if line]


def _next_cursor(link: str | None) -> str | None:
    match = _LINK_NEXT.search(link or "")
    if not match:
        return None
    try:
        values = parse_qs(urlsplit(match.group(1)).query).get("cursor")
    except ValueError:
        return None
    return values[0] if values and 0 < len(values[0]) <= 2048 else None


def list_org(org: str, options: RemoteOptions, max_repos: int, hub: "Hub") -> list[str]:
    """Every public GGUF repository of an organization. More than `max_repos` is an error."""
    if not _ORG.fullmatch(org):
        raise WatchError(f"not an organization name: {printable(org, 100)}")
    found: list[str] = []
    cursor: str | None = None
    for _ in range(max_repos // 10 + 10):
        url = f"{options.endpoint}/api/models?author={quote(org, safe='')}&filter=gguf"
        url += f"&limit={LISTING_PAGE}"
        if cursor:
            url += f"&cursor={quote(cursor, safe='')}"
        body, link = hub.call(lambda url=url: _listing_page(url, options))
        if not isinstance(body, list):
            raise WatchError(f"the listing for {org} has an unexpected shape")
        for item in body:
            name = item.get("id") if isinstance(item, dict) else None
            if not isinstance(name, str) or item.get("private") is True:
                continue
            head, _, _ = name.partition("/")
            if head.lower() != org.lower():
                continue
            try:
                found.append(repo_id(name))
            except WatchError:
                continue
            if len(found) > max_repos:
                raise WatchError(
                    f"{org} has more than {max_repos} GGUF repositories; "
                    "raise --max-repos to watch them all"
                )
        cursor = _next_cursor(link)
        if cursor is None:
            break
    return found


def _listing_page(url: str, options: RemoteOptions) -> tuple[object, str | None]:
    from holup import remote

    resp = remote._open(url, {"Accept": "application/json"}, options)
    try:
        if resp.status != 200:
            raise remote._http_error(resp, options)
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


# ---------------------------------------------------------------------------------------------
# Talking to the Hub politely.


@dataclass
class Hub:
    """Counts the Hub API calls and retries HTTP 429 with a growing pause."""

    sleep: Callable[[float], None] = time.sleep
    calls: int = 0
    waited: float = 0.0
    retried: int = 0

    def call[T](self, action: Callable[[], T], api: bool = True) -> T:
        """Run `action`; `api` says whether it is a Hub API call (as opposed to a file read)."""
        for attempt in range(RETRIES + 1):
            self.calls += api
            try:
                return action()
            except RemoteError as exc:
                if exc.status != 429 or attempt == RETRIES:
                    raise
                pause = min(max(exc.retry_after or 0.0, 2.0**attempt), MAX_BACKOFF)
                self.retried += 1
                self.waited += pause
                self.sleep(pause)
        raise AssertionError("unreachable")


# ---------------------------------------------------------------------------------------------
# The state file.


def empty_state() -> Doc:
    return {"tool": "holup", "format": STATE_FORMAT, "repos": {}}


def load_state(path: str) -> Doc:
    if not os.path.exists(path):
        return empty_state()
    try:
        if os.path.getsize(path) > MAX_STATE_BYTES:
            raise WatchError(f"{printable(path, 200)} is too large to be a state file")
        with open(path, encoding="utf-8") as handle:
            document = json.load(handle)
    except (OSError, ValueError, RecursionError) as exc:
        raise WatchError(f"cannot read the state file {printable(path, 200)}: {exc}") from None
    if (
        not isinstance(document, dict)
        or document.get("format") != STATE_FORMAT
        or not isinstance(document.get("repos"), dict)
    ):
        raise WatchError(f"{printable(path, 200)} is not a holup watch state file (format 1)")
    return document


def save_state(path: str, state: Doc) -> None:
    """Write sorted, indented JSON through a temporary file, so a crash never half-writes it."""
    text = json.dumps(state, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    target = Path(path)
    temp = target.with_name(target.name + ".tmp")
    try:
        with open(temp, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        os.replace(temp, target)
    except OSError as exc:
        raise WatchError(f"cannot write the state file {printable(path, 200)}: {exc}") from None


def _finding_dict(f: Finding) -> Doc:
    return {
        "rule_id": f.rule_id,
        "severity": f.severity.label,
        "category": f.category,
        "message": f.message,
        "location": f.location,
        "offset": f.offset,
    }


def _finding_from(item: object) -> Finding | None:
    if not isinstance(item, dict):
        return None
    try:
        offset = item.get("offset")
        location = item.get("location")
        return Finding(
            str(item["rule_id"]),
            Severity.parse(str(item["severity"])),
            str(item.get("category", "")),
            str(item["message"]),
            location if isinstance(location, str) else None,
            offset if isinstance(offset, int) else None,
        )
    except (KeyError, ValueError):
        return None


def _findings_of(entry: Doc | None) -> list[Finding]:
    items = entry.get("findings") if entry else None
    found = [_finding_from(i) for i in items] if isinstance(items, list) else []
    return [f for f in found if f is not None]


# ---------------------------------------------------------------------------------------------
# Scanning the files of one repository.


@dataclass
class Scanner:
    options: RemoteOptions
    hub: Hub
    limits: Limits = field(default_factory=Limits)
    fingerprints: bool = True
    scanned: int = 0

    def file(self, org: str, repo: str, commit: str, name: str, hub_file: HubFile) -> Doc:
        """Scan one file at one commit, header bytes only. Returns its state entry."""
        pinned = HfTarget(org, repo, commit, True)
        remote_file = RemoteFile(
            f"hf://{org}/{repo}/{name}",
            hf_resolve_url(pinned, name, self.options),
            HfTarget(org, repo),
            name,
        )

        def action() -> ScanResult:
            return scan_remote(remote_file, self.options, self.limits, None, header_hash=True)

        result = self.hub.call(action, api=False)
        if self.fingerprints:
            add_offline_provenance(result, None, f"{org}/{repo}")
        self.scanned += 1
        return _entry(result, hub_file)


def _entry(result: ScanResult, hub_file: HubFile) -> Doc:
    identities = {label(i.name): i for i in result.identities}
    templates: dict[str, Doc] = {}
    sources: dict[str, str] = {}
    for key, source, _ in extract_templates(result.gguf):
        name = "default" if key == TEMPLATE_KEY else key[len(TEMPLATE_KEY) + 1 :]
        digest = sha256_text(source)
        row: Doc = {"sha256": digest, "fingerprint": fingerprint(source), "length": len(source)}
        identity = identities.get(name)
        if identity is not None:
            row["identity"] = _short_identity(identity_dict(identity))
        templates[name] = row
        if len(source) <= MAX_TEMPLATE_CHARS:
            sources[digest] = source
    return {
        "size": hub_file.size if hub_file.size is not None else result.gguf.size,
        "sha256": hub_file.sha256,
        "header_sha256": result.header_sha256,
        "findings": [_finding_dict(f) for f in result.findings],
        "templates": templates,
        "_sources": sources,  # moved into the repository's pool by `Watcher`
    }


def _short_identity(doc: Doc) -> Doc:
    return {k: doc[k] for k in ("status", "family", "repo", "confident") if k in doc}


def identity_line(identity: object) -> str:
    if not isinstance(identity, dict):
        return "no fingerprint data"
    status = str(identity.get("status", "unknown"))
    family, repo = identity.get("family"), identity.get("repo")
    if status in ("exact", "equivalent") and family and repo:
        layout = ", layout changes only" if status == "equivalent" else ""
        return f"the official {family} template of {repo}{layout}"
    if family and repo:
        near = "a modified copy of" if identity.get("confident") else "not official; closest is"
        return f"{near} the {family} template of {repo}"
    return "not an official template (nothing close in the database)"


# ---------------------------------------------------------------------------------------------
# One repository.


def _is_gguf(name: str) -> bool:
    return name.lower().endswith(".gguf")


def _unchanged_file(old: Doc | None, hub_file: HubFile) -> bool:
    """True when the Hub says the file is byte-identical to the one that was scanned."""
    return bool(
        old
        and hub_file.sha256
        and old.get("sha256") == hub_file.sha256
        and old.get("size") == hub_file.size
        and old.get("header_sha256")
    )


def _group_templates(rows: list[Doc]) -> list[Doc]:
    grouped: dict[tuple, Doc] = {}
    for row in rows:
        key = (row["name"], row["status"], row.get("sha256_before"), row.get("sha256_after"))
        into = grouped.setdefault(key, {**row, "files": []})
        into["files"].append(row.pop("file"))  # type: ignore[union-attr]
    for row in grouped.values():
        row.pop("file", None)
        row["files"] = sorted(row["files"])  # type: ignore[arg-type]
    return sorted(grouped.values(), key=lambda r: (str(r["name"]), str(r["status"])))


def _template_rows(
    name: str,
    old: Doc,
    new: Doc,
    old_pool: dict[str, str],
    new_pool: dict[str, str],
    show_diff: bool,
) -> list[Doc]:
    before: dict = old.get("templates") or {}
    after: dict = new.get("templates") or {}
    rows: list[Doc] = []
    for tname in sorted(set(before) | set(after)):
        a, b = before.get(tname), after.get(tname)
        if a and b and a.get("sha256") == b.get("sha256"):
            continue
        row: Doc = {
            "file": name,
            "name": tname,
            "sha256_before": a.get("sha256") if a else None,
            "sha256_after": b.get("sha256") if b else None,
            "fingerprint_before": a.get("fingerprint") if a else None,
            "fingerprint_after": b.get("fingerprint") if b else None,
            "identity_before": identity_line(a.get("identity")) if a else None,
            "identity_after": identity_line(b.get("identity")) if b else None,
        }
        if a and b:
            text_a = old_pool.get(str(a.get("sha256")))
            text_b = new_pool.get(str(b.get("sha256")))
            row["status"] = "changed"
            row["layout_only"] = a.get("fingerprint") == b.get("fingerprint")
            if text_a is not None and text_b is not None:
                cmp = compare_templates(text_b, text_a, ours_label="after", theirs_label="before")
                row["comparison"] = {"status": cmp.status, **comparison_dict(cmp, show_diff)}
        else:
            row["status"] = "added" if b else "removed"
        rows.append(row)
    return rows


def _rows(findings: list[Finding], file: str) -> list[Doc]:
    return [
        {"file": file, "rule_id": f.rule_id, "severity": f.severity.label, "message": f.message}
        for f in findings
    ]


@dataclass
class Watcher:
    options: RemoteOptions
    hub: Hub
    scanner: Scanner
    show_diff: bool = False

    def check(self, repo: str, previous: Doc | None) -> tuple[Doc, Doc | None]:
        """Returns (the repository's part of the report, its new state or None on error)."""
        org, name = repo.split("/", 1)
        report: Doc = {"repo": repo, "url": f"hf://{repo}", "status": "unchanged"}
        try:
            listing = self.hub.call(lambda: hf_blobs(HfTarget(org, name), self.options))
        except OSError as exc:
            return {**report, "status": "error", "error": _reason(exc)}, None
        commit = listing.commit
        if commit is None:
            return {**report, "status": "error", "error": "the Hub reported no commit"}, None
        old_commit = previous.get("commit") if previous else None
        report["commit_before"] = old_commit
        report["commit_after"] = commit
        if previous is not None and old_commit == commit:
            return report, previous
        gguf = {n: f for n, f in listing.files.items() if _is_gguf(n)}
        old_files: dict = (previous or {}).get("files") or {}
        old_pool: dict = (previous or {}).get("templates") or {}
        files: dict[str, Doc] = {}
        pool: dict[str, str] = {}
        change = {"added": [], "removed": [], "changed": [], "scanned": 0}
        templates: list[Doc] = []
        new_findings: list[Doc] = []
        gone: list[Doc] = []
        try:
            for fname in sorted(gguf):
                hub_file = gguf[fname]
                old = old_files.get(fname)
                if previous is not None and _unchanged_file(old, hub_file):
                    files[fname] = old
                    pool.update(_pool_for(old, old_pool))
                    continue
                entry = self.scanner.file(org, name, commit, fname, hub_file)
                change["scanned"] += 1  # type: ignore[operator]
                sources = entry.pop("_sources")
                pool.update(sources)
                files[fname] = entry
                if previous is None:
                    continue
                if old is None:
                    change["added"].append(fname)  # type: ignore[attr-defined]
                    new_findings += _rows(_findings_of(entry), fname)
                    continue
                change["changed"].append(  # type: ignore[attr-defined]
                    {
                        "name": fname,
                        "header_changed": old.get("header_sha256") != entry.get("header_sha256"),
                        "size_before": old.get("size"),
                        "size_after": entry.get("size"),
                    }
                )
                templates += _template_rows(fname, old, entry, old_pool, pool, self.show_diff)
                before, after = _findings_of(old), _findings_of(entry)
                from holup.diff import _only_in

                new_findings += _file_rows(_only_in(after, before), fname)
                gone += _file_rows(_only_in(before, after), fname)
        except OSError as exc:
            return {**report, "status": "error", "error": _reason(exc)}, None
        if previous is not None:
            change["removed"] = sorted(set(old_files) - set(files))
        state: Doc = {"commit": commit, "files": files, "templates": dict(sorted(pool.items()))}
        report["files"] = change
        report["templates"] = _group_templates(templates)
        report["findings"] = {"new": new_findings, "gone": gone}
        if previous is None:
            report["status"] = "baseline"
            report["findings"] = {"new": [], "gone": [], "baseline": _baseline_rows(files)}
        elif (
            change["added"]
            or change["removed"]
            or change["changed"]
            or new_findings
            or gone
            or templates
        ):
            report["status"] = "changed"
        else:
            report["status"] = "updated"
        return report, state


def _pool_for(entry: Doc, old_pool: dict) -> dict[str, str]:
    keep = {}
    for row in (entry.get("templates") or {}).values():
        text = old_pool.get(row.get("sha256"))
        if isinstance(text, str):
            keep[row["sha256"]] = text
    return keep


def _file_rows(rows: list[Doc], file: str) -> list[Doc]:
    return [{"file": file, **row} for row in rows]


def _baseline_rows(files: dict[str, Doc]) -> list[Doc]:
    out: list[Doc] = []
    for fname in sorted(files):
        out += _file_rows(
            [
                {"rule_id": f.rule_id, "severity": f.severity.label, "message": f.message}
                for f in _findings_of(files[fname])
            ],
            fname,
        )
    return out


def _reason(exc: OSError) -> str:
    return printable(str(exc), 300)


# ---------------------------------------------------------------------------------------------
# The whole run.


@dataclass
class WatchResult:
    doc: Doc
    state: Doc
    failed: bool  # a new finding at or above the threshold
    errors: int


def run_watch(
    repos: list[str],
    state: Doc,
    options: RemoteOptions,
    fail_on: Severity | None,
    *,
    hub: Hub | None = None,
    show_diff: bool = False,
    fingerprints: bool = True,
    on_note: Callable[[str], None] = lambda message: None,
) -> WatchResult:
    hub = hub or Hub()
    watcher = Watcher(options, hub, Scanner(options, hub, fingerprints=fingerprints), show_diff)
    known: dict = dict(state.get("repos") or {})  # type: ignore[arg-type]
    reports: list[Doc] = []
    for repo in sorted(set(repos), key=str.lower):
        previous = known.get(repo)
        report, new_state = watcher.check(repo, previous if isinstance(previous, dict) else None)
        reports.append(report)
        if new_state is not None:
            known[repo] = new_state
        on_note(f"{repo}: {report['status']}")
    new_total = [
        f
        for r in reports
        for f in (r.get("findings") or {}).get("new", [])  # type: ignore[attr-defined]
    ]
    failed = fail_on is not None and any(
        Severity.parse(str(f["severity"])) >= fail_on for f in new_total
    )
    errors = sum(1 for r in reports if r["status"] == "error")
    counts = Counter(str(r["status"]) for r in reports)
    doc: Doc = {
        "tool": "holup",
        "version": __version__,
        "command": "watch",
        "fail_on": fail_on.label if fail_on is not None else "none",
        "repos": reports,
        "summary": {
            "repos": len(reports),
            "baseline": counts["baseline"],
            "unchanged": counts["unchanged"],
            "updated": counts["updated"],
            "changed": counts["changed"],
            "errors": errors,
            "new_findings": len(new_total),
            "files_scanned": watcher.scanner.scanned,
            "hub_api_calls": hub.calls,
            "rate_limit_retries": hub.retried,
            "failed": failed,
        },
    }
    return WatchResult(doc, {**state, "repos": dict(sorted(known.items()))}, failed, errors)


# ---------------------------------------------------------------------------------------------
# Reports.

FORMATS = ("text", "json", "sarif", "markdown")


def worth_reporting(doc: Doc) -> bool:
    """Whether there is something to tell someone: a repository changed or could not be read."""
    return any(r["status"] in ("changed", "error") for r in doc["repos"])  # type: ignore[attr-defined]


def render_json(doc: Doc) -> str:
    return json.dumps(doc, indent=2, ensure_ascii=True) + "\n"


def _line(label_text: str, value: object, limit: int = 160) -> str:
    return f"{label_text}{printable(str(value), limit)}"


def _short(commit: object) -> str:
    return str(commit)[:8] if commit else "none"


def render_text(doc: Doc) -> str:
    out: list[str] = []
    for r in doc["repos"]:  # type: ignore[attr-defined]
        head = _line("hf://", r["repo"], 200)
        status = r["status"]
        if status == "error":
            out.append(f"{head}: error: {printable(str(r['error']), 300)}")
            continue
        if status == "baseline":
            files = r["files"]["scanned"]
            out.append(f"{head}: baseline recorded at {_short(r['commit_after'])}, {files} files")
            continue
        if status == "unchanged":
            out.append(f"{head}: unchanged at {_short(r['commit_after'])}")
            continue
        move = f"{_short(r['commit_before'])} -> {_short(r['commit_after'])}"
        out.append(f"{head}: {status} ({move})")
        out += _change_lines(r)
    s = doc["summary"]
    out.append("")
    out.append(
        f"{s['repos']} repositories: {s['changed']} changed, {s['updated']} moved without a "
        f"GGUF change, {s['unchanged']} unchanged, {s['baseline']} baselined, {s['errors']} "
        f"errors; {s['new_findings']} new findings; {s['files_scanned']} files scanned; "
        f"Hub API calls: {s['hub_api_calls']}"
    )
    return "\n".join(out) + "\n"


def _change_lines(r: Doc) -> list[str]:
    out: list[str] = []
    files = r["files"]
    for n in files["added"]:
        out.append(_line("  file added: ", n))
    for n in files["removed"]:
        out.append(_line("  file removed: ", n))
    for c in files["changed"]:
        what = "header changed" if c["header_changed"] else "tensor data changed, header same"
        out.append(f"  file changed ({what}): {printable(c['name'], 160)}")
    for t in r["templates"]:
        names = ", ".join(printable(f, 80) for f in t["files"][:3])
        more = f" and {len(t['files']) - 3} more" if len(t["files"]) > 3 else ""
        out.append(
            f"  chat template {printable(str(t['name']), 60)} {t['status']} in {names}{more}"
            + (" (layout only)" if t.get("layout_only") else "")
        )
        if t["identity_before"]:
            out.append(f"    before: {printable(str(t['identity_before']), 200)}")
        if t["identity_after"]:
            out.append(f"    after:  {printable(str(t['identity_after']), 200)}")
        cmp = t.get("comparison")
        if cmp:
            out.append(f"    comparison: {cmp['status']}")
            for lit in cmp["added"][:3]:
                out.append(f"    added text: {printable(lit, 120)}")
            for lit in cmp["removed"][:3]:
                out.append(f"    removed text: {printable(lit, 120)}")
            for mod in cmp["modified"][:3]:
                out.append(
                    f"    edited: {printable(mod['before'], 80)} -> {printable(mod['after'], 80)}"
                )
            for f in cmp["introduced_findings"][:5]:
                out.append(
                    f"    introduced {f['rule_id']} ({f['severity']}): "
                    f"{printable(f['message'], 160)}"
                )
            for line in cmp.get("diff", [])[:40]:
                out.append(f"    {printable(line, 200)}")
    for f in r["findings"]["new"]:
        out.append(
            f"  new finding {f['rule_id']} ({f['severity']}) in {printable(f['file'], 120)}: "
            f"{printable(f['message'], 200)}"
        )
    for f in r["findings"]["gone"]:
        out.append(
            f"  finding gone {f['rule_id']} in {printable(f['file'], 120)}: "
            f"{printable(f['message'], 200)}"
        )
    return out


def render_markdown(doc: Doc) -> str:
    from holup.report_markdown import code

    s = doc["summary"]
    errors, new = s["errors"], s["new_findings"]
    verdict = (
        "error" if errors else "failing" if s["failed"] else "changed" if s["changed"] else "ok"
    )
    lines = [
        "### holup watch",
        "",
        f"**Verdict: {verdict}.** {s['repos']} repositories: {s['changed']} changed, "
        f"{s['updated']} moved without a GGUF change, {s['unchanged']} unchanged, "
        f"{s['baseline']} baselined, {errors} errors; {new} new findings.",
        "",
    ]
    for r in doc["repos"]:  # type: ignore[attr-defined]
        if r["status"] in ("unchanged", "updated"):
            continue
        lines.append(f"#### {code(r['repo'], 120)}: {r['status']}")
        if r["status"] == "error":
            lines += ["", f"- {code(str(r['error']), 300)}", ""]
            continue
        if r["status"] == "baseline":
            lines += ["", f"- baseline recorded at `{_short(r['commit_after'])}`", ""]
            continue
        lines += [
            "",
            f"Commit `{_short(r['commit_before'])}` to `{_short(r['commit_after'])}`.",
            "",
        ]
        files = r["files"]
        for n in files["added"]:
            lines.append(f"- file added: {code(n, 120)}")
        for n in files["removed"]:
            lines.append(f"- file removed: {code(n, 120)}")
        for c in files["changed"]:
            kind = "header changed" if c["header_changed"] else "tensor data only"
            lines.append(f"- file changed ({kind}): {code(c['name'], 120)}")
        for t in r["templates"]:
            names = ", ".join(code(f, 80) for f in t["files"][:3])
            lines.append(f"- chat template {code(str(t['name']), 60)} {t['status']} in {names}")
            if t["identity_before"]:
                lines.append(f"  - before: {code(str(t['identity_before']), 200)}")
            if t["identity_after"]:
                lines.append(f"  - after: {code(str(t['identity_after']), 200)}")
            cmp = t.get("comparison")
            for f in (cmp or {}).get("introduced_findings", [])[:5]:
                lines.append(
                    f"  - introduces **{f['severity']}** {f['rule_id']}: {code(f['message'])}"
                )
        for f in r["findings"]["new"]:
            lines.append(
                f"- new **{f['severity']}** {f['rule_id']} in {code(f['file'], 120)}: "
                f"{code(f['message'])}"
            )
        for f in r["findings"]["gone"]:
            lines.append(f"- gone {f['rule_id']} in {code(f['file'], 120)}: {code(f['message'])}")
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def render_sarif(doc: Doc) -> str:
    """SARIF with the new findings only, one result each, located at hf://ORG/REPO/FILE."""
    from holup.report import render_sarif as sarif

    results: list[ScanResult] = []
    for r in doc["repos"]:  # type: ignore[attr-defined]
        by_file: dict[str, list[Finding]] = {}
        for f in (r.get("findings") or {}).get("new", []):
            by_file.setdefault(f["file"], []).append(
                Finding(f["rule_id"], Severity.parse(f["severity"]), "", f["message"])
            )
        for fname, found in by_file.items():
            path = f"hf://{r['repo']}/{fname}"
            results.append(ScanResult(path, GGUFFile(size=0, path=path), found))
    return sarif(results)


def render(doc: Doc, fmt: str) -> str:
    if fmt == "json":
        return render_json(doc)
    if fmt == "sarif":
        return render_sarif(doc)
    if fmt == "markdown":
        return render_markdown(doc)
    return render_text(doc)


# ---------------------------------------------------------------------------------------------
# The webhook.


def check_webhook_url(url: str) -> str:
    """The URL if it is https (plain http only for localhost). Raises WatchError."""
    try:
        parts = urlsplit(url)
    except ValueError:
        raise WatchError("--webhook is not a valid URL") from None
    host = (parts.hostname or "").lower()
    secure = parts.scheme.lower() == "https"
    local = parts.scheme.lower() == "http" and host in ("localhost", "127.0.0.1", "::1")
    if not host or not (secure or local):
        raise WatchError("--webhook must be an https URL")
    if parts.username or parts.password:
        raise WatchError("--webhook must not contain a user name or password")
    return url


def post_webhook(url: str, body: str, timeout: float = WEBHOOK_TIMEOUT) -> None:
    """POST the JSON report. No token, no redirects. Raises RemoteError on any failure."""
    import http.client

    parts = urlsplit(url)
    conn_class = (
        http.client.HTTPSConnection
        if parts.scheme.lower() == "https"
        else http.client.HTTPConnection
    )
    conn = conn_class(parts.hostname, parts.port, timeout=min(timeout, WEBHOOK_TIMEOUT))
    target = parts.path or "/"
    if parts.query:
        target += "?" + parts.query
    headers = {
        "User-Agent": f"holup/{__version__}",
        "Content-Type": "application/json; charset=utf-8",
    }
    where = f"{parts.scheme}://{parts.hostname}"
    try:
        conn.request("POST", target, body=body.encode("utf-8"), headers=headers)
        resp = conn.getresponse()
        resp.read(1 << 16)
        status = resp.status
    except (OSError, http.client.HTTPException) as exc:
        raise RemoteError(f"webhook {where} failed: {exc}") from None
    finally:
        conn.close()
    if 300 <= status < 400:
        raise RemoteError(f"webhook {where} answered a redirect (HTTP {status}); not followed")
    if not 200 <= status < 300:
        raise RemoteError(f"webhook {where} answered HTTP {status}")


# ---------------------------------------------------------------------------------------------
# The command.


def add_parser(sub) -> None:  # noqa: ANN001
    from holup.cli import _add_remote_flags

    parser = sub.add_parser(
        "watch",
        help="notice when Hugging Face GGUF repositories change, and whether it matters",
        description="Check repositories against a state file. The first run records a baseline. "
        "Later runs scan only new or changed files (header bytes only) and report files added "
        "and removed, chat templates changed, and findings new and gone. Exit codes: 0 nothing "
        "new at or above --fail-on, 1 new findings at or above it, 2 errors.",
    )
    parser.add_argument(
        "--repo", action="append", default=[], metavar="ORG/REPO", help="a repository (repeatable)"
    )
    parser.add_argument(
        "--repos-file", metavar="FILE", help="a file with one hf://ORG/REPO per line (# comments)"
    )
    parser.add_argument(
        "--org",
        action="append",
        default=[],
        metavar="NAME",
        help="every GGUF repository of an organization (repeatable)",
    )
    parser.add_argument(
        "--max-repos",
        type=int,
        default=DEFAULT_MAX_REPOS,
        metavar="N",
        help=f"with --org, refuse an organization with more than N repositories "
        f"(default {DEFAULT_MAX_REPOS})",
    )
    parser.add_argument(
        "--state", required=True, metavar="FILE", help="the JSON state file (created if missing)"
    )
    parser.add_argument("--format", choices=FORMATS, default="text")
    parser.add_argument("--output", help="write the report to this file instead of stdout")
    parser.add_argument(
        "--fail-on",
        metavar="SEVERITY",
        default="medium",
        help="exit 1 when a new finding is at or above this severity: info, low, medium "
        "(default), high, critical or none",
    )
    parser.add_argument(
        "--diff", action="store_true", help="include the unified diff of changed chat templates"
    )
    parser.add_argument(
        "--no-fingerprints",
        action="store_true",
        help="skip the comparison of chat templates with the official ones",
    )
    parser.add_argument(
        "--webhook",
        metavar="URL",
        help="POST the JSON change report to this https URL when a repository changed or could "
        "not be read. This sends scan results to that URL. No token is sent, redirects are not "
        "followed",
    )
    _add_remote_flags(parser)


def cmd_watch(args) -> int:  # noqa: ANN001
    import sys

    from holup.cli import EXIT_FINDINGS, EXIT_OK, EXIT_USAGE
    from holup.pipeline import report_failure, report_note

    def usage(message: str) -> int:
        print(f"holup: {message}", file=sys.stderr)
        return EXIT_USAGE

    try:
        options = RemoteOptions.from_env(
            args.max_remote_bytes, args.timeout, max_tail_bytes=args.max_tail_bytes
        )
    except ValueError as exc:
        return usage(str(exc))
    try:
        if args.max_repos < 1:
            raise WatchError("--max-repos must be at least 1")
        fail_on = None if args.fail_on.lower() == "none" else Severity.parse(args.fail_on)
        if args.webhook:
            check_webhook_url(args.webhook)
        repos = [repo_id(r) for r in args.repo]
        if args.repos_file:
            repos += read_repo_file(args.repos_file)
        hub = Hub()
        for org in args.org:
            repos += list_org(org, options, args.max_repos, hub)
        if not repos:
            raise WatchError("nothing to watch: give --repo, --repos-file or --org")
        state = load_state(args.state)
    except (WatchError, ValueError, OSError) as exc:
        return usage(str(exc))
    result = run_watch(
        repos,
        state,
        options,
        fail_on,
        hub=hub,
        show_diff=args.diff,
        fingerprints=not args.no_fingerprints,
        on_note=report_note,
    )
    for r in result.doc["repos"]:  # type: ignore[attr-defined]
        if r["status"] == "error":
            report_failure(f"hf://{r['repo']}: {printable(str(r['error']), 300)}")
    try:
        save_state(args.state, result.state)
    except WatchError as exc:
        return usage(str(exc))
    text = render(result.doc, args.format)
    if args.output:
        try:
            with open(args.output, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(text)
        except OSError as exc:
            return usage(f"cannot write {printable(args.output, 200)}: {exc}")
    else:
        sys.stdout.write(text)
    errors = result.errors
    if args.webhook and worth_reporting(result.doc):
        try:
            post_webhook(args.webhook, render_json(result.doc), options.timeout)
        except OSError as exc:
            report_failure(printable(str(exc), 300))
            errors += 1
    if errors:
        return EXIT_USAGE
    return EXIT_FINDINGS if result.failed else EXIT_OK

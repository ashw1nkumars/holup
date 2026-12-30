"""Offline chat-template fingerprints: which official template is this GGUF's template?

The database in `holup/data/template_fingerprints.json` holds the chat templates of official
upstream repositories (see `scripts/make_fingerprints.py`). A template is matched by exact
SHA-256, then by a layout-insensitive fingerprint, then by similarity of its token stream.
Only a confident match may produce a finding (see `identify`). Templates are only compared as
text here, never rendered.
"""

import difflib
import hashlib
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import resources
from pathlib import Path

from holup.gguf import GGUFFile

FORMAT = 1
DATA_FILE = "template_fingerprints.json"
HF_PREFIX = "https://huggingface.co/"

EXACT, EQUIVALENT, SIMILAR, UNKNOWN = "exact", "equivalent", "similar", "unknown"
MATCHING = (EXACT, EQUIVALENT)

ANCHORED_MIN = 0.70  # similarity to the named base model's template that still counts as a variant
MAX_SOURCE_CHARS = 512 * 1024
SHINGLE = 4
CANDIDATES = 3  # templates compared in full after the shingle prefilter
_TOKEN = re.compile(r"\w+|[^\w\s]")
_SPACES = re.compile(r"[ \t\f\v]+")


def layout_normalize(text: str) -> str:
    """Line endings, indentation, trailing space, runs of spaces and blank lines folded away."""
    lines = (_SPACES.sub(" ", line.strip()) for line in text.replace("\r\n", "\n").split("\n"))
    return "\n".join(line for line in lines if line)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="surrogatepass")).hexdigest()


def fingerprint(text: str) -> str:
    """SHA-256 of the layout-normalized text: equal for templates that differ only in layout."""
    return sha256_text(layout_normalize(text))


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(text)


def _shingles(toks: list[str]) -> frozenset[int]:
    if len(toks) < SHINGLE:
        return frozenset({hash(tuple(toks))})
    return frozenset(hash(tuple(toks[i : i + SHINGLE])) for i in range(len(toks) - SHINGLE + 1))


@dataclass(frozen=True)
class Entry:
    family: str
    repo: str  # ORG/REPO
    revision: str  # commit sha
    name: str  # "" for the default template
    sha256: str
    fingerprint: str

    @property
    def ref(self) -> str:
        return f"hf://{self.repo}"


@dataclass(frozen=True)
class _Prepared:
    toks: list[str]
    shingles: frozenset[int]


class Database:
    def __init__(self, entries: list[Entry], texts: dict[str, str], generated: str = "") -> None:
        self.entries = entries
        self.texts = texts
        self.generated = generated
        self.by_sha: dict[str, list[Entry]] = {}
        self.by_fingerprint: dict[str, list[Entry]] = {}
        self.by_repo: dict[str, list[Entry]] = {}
        for entry in entries:
            self.by_sha.setdefault(entry.sha256, []).append(entry)
            self.by_fingerprint.setdefault(entry.fingerprint, []).append(entry)
            self.by_repo.setdefault(entry.repo.lower(), []).append(entry)
        self._prepared: dict[str, _Prepared] = {}

    def text(self, entry: Entry) -> str:
        return self.texts[entry.sha256]

    def repo_entries(self, repo: str) -> list[Entry]:
        return self.by_repo.get(repo.lower(), [])

    def prepared(self, sha: str) -> _Prepared:
        found = self._prepared.get(sha)
        if found is None:
            toks = tokens(self.texts[sha])
            found = self._prepared[sha] = _Prepared(toks, _shingles(toks))
        return found

    def family_entries(self, family: str) -> list[Entry]:
        return [e for e in self.entries if e.family == family]


class DatabaseError(ValueError):
    pass


def parse_database(document: object) -> Database:
    if not isinstance(document, dict) or document.get("format") != FORMAT:
        raise DatabaseError("not a holup template fingerprint database")
    raw_texts, raw_entries = document.get("templates"), document.get("entries")
    if not isinstance(raw_texts, dict) or not isinstance(raw_entries, list):
        raise DatabaseError("the database has no templates or entries")
    texts = {k: v for k, v in raw_texts.items() if isinstance(k, str) and isinstance(v, str)}
    entries: list[Entry] = []
    for item in raw_entries:
        try:
            entry = Entry(
                item["family"],
                item["repo"],
                item["revision"],
                item["name"],
                item["sha256"],
                item["fingerprint"],
            )
        except (KeyError, TypeError) as exc:
            raise DatabaseError(f"bad database entry: {exc!r}") from None
        if entry.sha256 not in texts:
            raise DatabaseError(f"the database has no template text for {entry.repo}")
        entries.append(entry)
    generated = document.get("generated")
    return Database(entries, texts, generated if isinstance(generated, str) else "")


@lru_cache(maxsize=1)
def load_database() -> Database:
    """The shipped database (cached)."""
    body = resources.files("holup").joinpath("data", DATA_FILE).read_text(encoding="utf-8")
    return parse_database(json.loads(body))


def read_database(path: str | Path) -> Database:
    return parse_database(json.loads(Path(path).read_text(encoding="utf-8")))


def similarity(a: list[str], b: list[str]) -> float:
    """Ratio of matching tokens, 0 to 1. Slow for long inputs, so callers prefilter."""
    if not a and not b:
        return 1.0
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


@dataclass(frozen=True)
class Identity:
    """What the database says about one chat template of a GGUF."""

    name: str  # template name, "" for the default
    sha256: str
    status: str  # exact, equivalent, similar or unknown
    matches: tuple[Entry, ...] = ()  # entries with this exact text (or layout-equivalent text)
    nearest: Entry | None = None  # closest entry when nothing matches
    similarity: float = 0.0
    anchored: bool = False  # the GGUF names a base model that is in the database
    confident: bool = False  # strong enough to report a difference
    base_models: tuple[str, ...] = field(default=())  # base repos named by the GGUF

    @property
    def matched(self) -> bool:
        return self.status in MATCHING

    @property
    def best(self) -> Entry | None:
        """The entry this template is reported against."""
        if self.matches:
            anchored = [e for e in self.matches if e.repo.lower() in self.base_models]
            return (anchored or list(self.matches))[0]
        return self.nearest


def base_model_repos(gguf: GGUFFile) -> tuple[str, ...]:
    """Lowercase ORG/REPO of each Hugging Face base model the metadata names."""
    from holup.provenance import MAX_UPSTREAMS, upstream_from_url

    count = gguf.get("general.base_model.count")
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        return ()
    found: list[str] = []
    for i in range(min(count, MAX_UPSTREAMS)):
        upstream = upstream_from_url(
            gguf.get(f"general.base_model.{i}.repo_url"), "https://huggingface.co"
        )
        if upstream is not None:
            found.append(f"{upstream.target.org}/{upstream.target.repo}".lower())
    return tuple(dict.fromkeys(found))


def _repo_without_gguf(repo: str | None) -> str | None:
    if not repo:
        return None
    trimmed = re.sub(r"[-_.]gguf$", "", repo.strip().lower())
    return trimmed if trimmed != repo.strip().lower() else None


def _best_by_similarity(
    db: Database, text: str, candidates: list[Entry]
) -> tuple[Entry | None, float]:
    """The most similar entry among `candidates`: a shingle prefilter, then a full comparison."""
    if not candidates or len(text) > MAX_SOURCE_CHARS:
        return None, 0.0
    ours = tokens(text)
    ours_shingles = _shingles(ours)
    by_sha: dict[str, Entry] = {}
    for entry in candidates:
        by_sha.setdefault(entry.sha256, entry)
    scored = []
    for sha, entry in sorted(by_sha.items()):
        theirs = db.prepared(sha).shingles
        union = len(ours_shingles | theirs)
        scored.append((len(ours_shingles & theirs) / union if union else 1.0, sha, entry))
    scored.sort(key=lambda item: (-item[0], item[1]))
    best, best_ratio = None, -1.0
    for _, sha, entry in scored[:CANDIDATES]:
        ratio = similarity(ours, db.prepared(sha).toks)
        if ratio > best_ratio:
            best, best_ratio = entry, ratio
    return best, max(best_ratio, 0.0)


def identify_template(
    name: str,
    source: str,
    base_models: tuple[str, ...] = (),
    db: Database | None = None,
) -> Identity:
    """Match one template against the database.

    Exact and layout-equivalent matches are always confident. A template that differs is
    confident only when something names a base model that is in the database (`base_models`)
    and the template is still a variant of that model's (similarity of at least ANCHORED_MIN).
    A template that is merely close to some official one is reported as the closest, never as
    a difference: fine-tunes legitimately edit templates, and similarity alone cannot tell.
    """
    db = db or load_database()
    sha = sha256_text(source)
    exact = db.by_sha.get(sha)
    if exact:
        return Identity(name, sha, EXACT, tuple(exact), exact[0], 1.0, True, True, base_models)
    equivalent = db.by_fingerprint.get(fingerprint(source))
    if equivalent:
        return Identity(
            name, sha, EQUIVALENT, tuple(equivalent), equivalent[0], 1.0, True, True, base_models
        )
    named = [e for e in db.entries if e.name == name]
    anchored = [e for e in named if e.repo.lower() in base_models]
    nearest, ratio = _best_by_similarity(db, source, anchored)
    if nearest is not None and ratio >= ANCHORED_MIN:
        return Identity(name, sha, SIMILAR, (), nearest, ratio, True, True, base_models)
    nearest, ratio = _best_by_similarity(db, source, named)
    if nearest is None:
        return Identity(name, sha, UNKNOWN, base_models=base_models, anchored=bool(anchored))
    return Identity(name, sha, UNKNOWN, (), nearest, ratio, bool(anchored), False, base_models)


def identify(
    gguf: GGUFFile, db: Database | None = None, source_repo: str | None = None
) -> list[Identity]:
    """One Identity per chat template in the GGUF.

    `source_repo` is the ORG/REPO the file was read from, if known: `Qwen/Qwen3-4B-GGUF` names
    `Qwen/Qwen3-4B` as the base model when the database has it.
    """
    from holup.provenance import our_templates

    templates = our_templates(gguf)
    if not templates:
        return []
    db = db or load_database()
    bases = base_model_repos(gguf)
    guess = _repo_without_gguf(source_repo)
    if guess and guess not in bases and db.repo_entries(guess):
        bases += (guess,)
    return [identify_template(t.name, t.source, bases, db) for t in templates]


def identity_dict(identity: Identity) -> dict[str, object]:
    """The JSON form used in reports."""
    best = identity.best
    document: dict[str, object] = {
        "name": identity.name or "default",
        "sha256": identity.sha256,
        "status": identity.status,
        "confident": identity.confident,
    }
    if best is not None:
        document.update(
            {
                "family": best.family,
                "repo": best.repo,
                "revision": best.revision,
                "similarity": round(identity.similarity, 4),
            }
        )
    if identity.matches:
        document["matching_repos"] = sorted({e.repo for e in identity.matches})[:20]
    return document

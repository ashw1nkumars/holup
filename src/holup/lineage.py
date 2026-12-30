"""Base-model lineage: the chain from a GGUF through fine-tunes and merges to the original release.

The walk starts at the GGUF (its general.base_model.N metadata, its repository's card) and follows
each parent's model card upward until a model with no base, a repeated repository, a card that
cannot be read, or a limit. It is a tree: a merge has several parents. Everything fetched is
untrusted data: it is compared as plain strings and printed only through `printable`. Cards come
from `holup.cards`, once per repository per run, and the number of requests is bounded.
"""

from dataclasses import dataclass, field, replace

from holup.cards import Card, CardCache, Failure
from holup.findings import Finding, Severity
from holup.gguf import GGUFFile
from holup.licenses import OTHER, license_class, license_keys
from holup.provenance import Upstream, _repo_id, find_upstreams
from holup.remote import HfTarget, RemoteOptions
from holup.rules import lineage as rules
from holup.textutil import printable

DEFAULT_DEPTH = 6
DEFAULT_FETCHES = 32
MAX_NODES = 64
MAX_REPORTED = 5  # findings per rule

OK, GATED, MISSING, UNAVAILABLE = "ok", "gated", "missing", "unavailable"
CYCLE, UNRESOLVED, SKIPPED = "cycle", "unresolved", "skipped"
UNREADABLE = (GATED, MISSING, UNAVAILABLE)


@dataclass
class Node:
    """One model in the chain. `relation` is how the model below it was derived from this one."""

    repo: str  # ORG/REPO, or the text of a base_model entry that is not a repository id
    revision: str | None = None
    relation: str | None = None  # quantized, finetune, merge, adapter, or None when not stated
    status: str = OK  # ok, gated, missing, unavailable, cycle, unresolved or skipped
    detail: str | None = None
    licenses: tuple[str, ...] = ()
    license_name: str | None = None
    gated: bool = False  # the card says the repository is gated (it may still be readable)
    commit: str | None = None
    license_link: str | None = None
    url: str | None = None  # the repository page on the endpoint
    stopped: str | None = None  # why the walk did not go above this node
    parents: list["Node"] = field(default_factory=list)
    repeat_of: "Node | None" = None  # an earlier node for the same repository; parents are shared

    @property
    def keys(self) -> frozenset[str]:
        return license_keys(self.licenses, self.license_name) if self.licenses else frozenset()

    @property
    def license(self) -> str | None:
        if not self.licenses:
            return None
        text = ", ".join(self.licenses)
        if self.license_name and "other" in text.lower():
            text += f" ({self.license_name})"
        return text

    @property
    def card(self) -> Card:
        """The license part of the node as a card, for the BOM writers."""
        return Card(self.repo, self.licenses, self.license_name, self.license_link)


@dataclass
class Lineage:
    path: str
    root: Node
    notes: list[str] = field(default_factory=list)
    fetches: int = 0  # card requests made for this walk

    def walk(self) -> list[tuple[Node, int]]:
        """Every node with its depth, parents after children."""
        out: list[tuple[Node, int]] = []

        def visit(node: Node, depth: int) -> None:
            out.append((node, depth))
            if node.repeat_of is None:  # a repeated model is listed once, with its ancestry
                for parent in node.parents:
                    visit(parent, depth + 1)

        visit(self.root, 0)
        return out

    @property
    def depth(self) -> int:
        return max(d for _, d in self.walk())

    @property
    def resolved(self) -> bool:
        """True when at least one ancestor was found."""
        return bool(self.root.parents)


def _text(value: object) -> str | None:
    return value.strip()[:200] if isinstance(value, str) and value.strip() else None


def _parent_ids(card: Card) -> list[str]:
    if card.base_models:
        return list(card.base_models)
    return list(dict.fromkeys(repo for _, repo in card.tag_bases))


def _relation(card: Card | None, repo: str) -> str | None:
    """The relation a card states for one of its bases: the field, else the Hub's tag."""
    if card is None:
        return None
    listed = {x.lower() for x in _parent_ids(card)}
    if card.relation and repo.lower() in listed:
        return card.relation
    for relation, tagged in card.tag_bases:
        if tagged.lower() == repo.lower() and relation:
            return relation
    return None


class _Walker:
    def __init__(self, options: RemoteOptions, cards: CardCache, depth: int, fetches: int) -> None:
        self.options, self.cards = options, cards
        self.max_depth, self.max_fetches = depth, fetches
        self.start = cards.fetches
        self.nodes = 1  # the root
        self.seen: dict[str, Node] = {}  # repositories already expanded, by lowercase id
        self.halted: str | None = None

    def used(self) -> int:
        return self.cards.fetches - self.start

    def child(self, text: str, relation: str | None, path: tuple[str, ...], depth: int) -> Node:
        upstream = _repo_id(text, "card")
        if upstream is None:
            return Node(printable(text, 100), relation=relation, status=UNRESOLVED,
                        detail="not a repository id")  # fmt: skip
        return self.visit(upstream, relation, path, depth)

    def visit(
        self, upstream: Upstream, relation: str | None, path: tuple[str, ...], depth: int
    ) -> Node:
        target = upstream.target
        repo = f"{target.org}/{target.repo}"
        node = Node(repo, target.revision, relation, url=f"{self.options.endpoint}/{repo}")
        lowered = [x.lower() for x in path]
        if repo.lower() in lowered:
            node.status = CYCLE
            node.detail = " -> ".join([*path[lowered.index(repo.lower()) :], repo])
            return node
        self.nodes += 1
        first = self.seen.get(repo.lower())
        if first is not None:
            copy = replace(first, relation=relation, revision=target.revision, repeat_of=first)
            copy.repeat_of = first.repeat_of or first
            return copy
        spent = self.halted or self.used() >= self.max_fetches
        if spent and not self.cards.cached(target, self.options):
            node.status = SKIPPED
            node.detail = self.halted or f"card limit of {self.max_fetches} reached"
            return node
        card, failure = self.cards.read(target, self.options)
        if card is None:
            self.fail(node, failure)
            return node
        self.fill(node, card)
        self.seen[repo.lower()] = node
        if depth >= self.max_depth:
            if _parent_ids(card):
                node.stopped = f"depth limit of {self.max_depth}"
            return node
        self.expand(node, card, path + (repo,), depth)
        return node

    def fail(self, node: Node, failure: Failure | None) -> None:
        status = failure.status if failure else None
        node.status = GATED if status in (401, 403) else MISSING if status == 404 else UNAVAILABLE
        node.detail = failure.reason if failure else "unavailable"
        if status == 429:
            self.halted = "stopped after the Hub rate limited the requests"

    @staticmethod
    def fill(node: Node, card: Card) -> None:
        node.licenses, node.license_name = card.licenses, card.license_name
        node.license_link = card.license_link
        node.gated, node.commit = card.gated, card.sha

    def expand(self, node: Node, card: Card, path: tuple[str, ...], depth: int) -> None:
        for text in _parent_ids(card):
            if self.nodes >= MAX_NODES:
                node.stopped = f"node limit of {MAX_NODES}"
                break
            relation = _relation(card, text)
            node.parents.append(self.child(text, relation, path, depth + 1))


def _stopped_notes(lineage: Lineage) -> list[str]:
    reasons: dict[str, int] = {}
    for node, _ in lineage.walk():
        if node.stopped:
            reasons[node.stopped] = reasons.get(node.stopped, 0) + 1
        elif node.status == SKIPPED and node.detail:
            reasons[node.detail] = reasons.get(node.detail, 0) + 1
    return [
        f"{n} model{'s' if n > 1 else ''} not followed: {printable(why, 100)}"
        for why, n in reasons.items()
    ]


def _repos(node: Node) -> set[str]:
    return {p.repo.lower() for p in node.parents} | {r for p in node.parents for r in _repos(p)}


def _drop_covered(lineage: Lineage) -> None:
    """The file's metadata often names the original model while its card names the fine-tune it
    was quantized from. When a base model of the file is also an ancestor of another one, keep
    the longer path and say so."""
    parents = lineage.root.parents
    for parent in list(parents):
        others = [q for q in parents if q is not parent]
        via = next((q for q in others if parent.repo.lower() in _repos(q)), None)
        if via is not None and parent.status == OK:
            parents.remove(parent)
            lineage.notes.append(
                f"{printable(parent.repo, 100)} is named as a base model by the file and is "
                f"also an ancestor through {printable(via.repo, 100)}"
            )


def trace(
    gguf: GGUFFile,
    options: RemoteOptions,
    cards: CardCache,
    *,
    path: str = "",
    explicit: HfTarget | None = None,
    repo: HfTarget | None = None,
    depth: int = DEFAULT_DEPTH,
    fetches: int = DEFAULT_FETCHES,
) -> Lineage:
    """Walk the base-model chain of a GGUF (network). Reads the card of `repo` and of every
    ancestor, at most `fetches` requests beyond those already cached, `depth` steps up."""
    walker = _Walker(options, cards, depth, fetches)
    shown = path or gguf.path or ""
    if repo is not None:
        name = f"{repo.org}/{repo.repo}"
        root = Node(name, repo.revision, url=f"{options.endpoint}/{name}")
        card, failure = cards.read(repo, options)
        if card is not None:
            walker.fill(root, card)
        else:
            walker.fail(root, failure)
    else:
        card = None
        name = gguf.get("general.name")
        root = Node(printable(name if isinstance(name, str) and name else shown or "?", 200))
        license_ = _text(gguf.get("general.license"))
        if license_:
            root.licenses = (license_,)
            root.license_name = _text(gguf.get("general.license.name"))
    upstreams, notes = find_upstreams(gguf, options, explicit=explicit, repo=repo, cards=cards)
    lineage = Lineage(shown, root, list(notes))
    if root.status == OK or repo is None:
        for upstream in upstreams:
            t = upstream.target
            text = f"{t.org}/{t.repo}"
            node = walker.visit(upstream, _relation(card, text), (root.repo,), 1)
            lineage.root.parents.append(node)
    _drop_covered(lineage)
    lineage.fetches = walker.used()
    if walker.halted:
        lineage.notes.append(walker.halted)
    lineage.notes += _stopped_notes(lineage)
    return lineage


# ---------------------------------------------------------------------------------------------
# Rules.


def _restrictive(keys: frozenset[str]) -> bool:
    return bool(keys) and all(license_class(k) in ("restricted", "copyleft") for k in keys)


def _permissive_claim(keys: frozenset[str], above: frozenset[str]) -> bool:
    return (
        any(license_class(k) == "permissive" for k in keys)
        and not keys & above
        and not any(license_class(k) == "permissive" for k in above)
    )


def _nearest_known(node: Node, gap: tuple[str, ...] = ()) -> list[tuple[Node, tuple[str, ...]]]:
    """The first ancestors on each path that name a license, and the repos skipped to reach them."""
    found: list[tuple[Node, tuple[str, ...]]] = []
    for parent in node.parents:
        if parent.status in (CYCLE, UNRESOLVED, SKIPPED):
            continue
        if parent.keys:
            found.append((parent, gap))
        else:
            found += _nearest_known(parent, (*gap, parent.repo))
    return found


def _say(node: Node) -> str:
    return printable(node.license or "none", 80)


def _loosened(lineage: Lineage) -> list[Finding]:
    found: list[Finding] = []
    seen: set[str] = set()
    for node, _ in lineage.walk():
        if node.status != OK or not node.keys or node.repo.lower() in seen:
            continue
        above: list[tuple[Node, tuple[str, ...]]] = []
        for ancestor, gap in _nearest_known(node):
            direct = node is lineage.root and not gap
            if direct or not _restrictive(ancestor.keys):
                continue
            if _permissive_claim(node.keys, ancestor.keys) and all(
                ancestor.repo.lower() != a.repo.lower() for a, _ in above
            ):
                above.append((ancestor, gap))
        if not above:
            continue
        seen.add(node.repo.lower())
        named = ", ".join(f"{printable(a.repo, 100)} ({_say(a)})" for a, _ in above[:3])
        more = f" and {len(above) - 3} more" if len(above) > 3 else ""
        gaps = sorted({g for _, gap in above for g in gap})
        via = f", through {printable(', '.join(gaps[:3]), 100)} (no license stated)" if gaps else ""
        found.append(
            rules.LICENSE_LOOSENED.finding(
                f"{printable(node.repo, 100)} is {_say(node)} but its "
                f"ancestor{'s' if len(above) > 1 else ''} {named}{more}{via}",
                "lineage",
            )
        )
    return found[:MAX_REPORTED]


def _cycles(lineage: Lineage) -> list[Finding]:
    return [
        rules.CYCLE.finding(
            f"the base-model chain loops: {printable(node.detail or node.repo, 200)}", "lineage"
        )
        for node, _ in lineage.walk()
        if node.status == CYCLE
    ][:MAX_REPORTED]


def _unresolved(lineage: Lineage) -> list[Finding]:
    gone: dict[str, tuple[Node, int]] = {}
    for node, depth in lineage.walk():
        if depth > 0 and node.status in UNREADABLE:
            gone.setdefault(node.repo.lower(), (node, depth))
    if not gone:
        return []
    kinds = {GATED: "access denied", MISSING: "not found or private"}
    shown = ", ".join(
        f"{printable(n.repo, 100)} ({kinds.get(n.status, 'unavailable')}, depth {d})"
        for n, d in list(gone.values())[:MAX_REPORTED]
    )
    more = f" and {len(gone) - MAX_REPORTED} more" if len(gone) > MAX_REPORTED else ""
    missing = any(n.status == MISSING for n, _ in gone.values())
    return [
        rules.UNRESOLVED.finding(
            f"{len(gone)} ancestor card{'s' if len(gone) > 1 else ''} could not be read, so the "
            f"chain above {'them' if len(gone) > 1 else 'it'} is unknown: {shown}{more}",
            "lineage",
            severity=Severity.LOW if missing else None,
        )
    ]


def _unnamed(keys: frozenset[str]) -> bool:
    return OTHER in keys


def _families(keys: frozenset[str]) -> frozenset[str]:
    """A license key without its version: llama3 and llama3.1 are one family, as are the RAIL
    licenses."""
    return frozenset(
        "llama"
        if k.startswith("llama")
        else "openrail"
        if k.startswith("openrail") or "-openrail" in k
        else k
        for k in keys
    )


def _clash(a: frozenset[str], b: frozenset[str]) -> bool:
    """True when no single license grant can satisfy both: copyleft against a license with usage
    restrictions or another copyleft license, or two different restricted licenses."""
    if a & b or _families(a) & _families(b) or _unnamed(a) or _unnamed(b):
        return False
    one, two = {license_class(k) for k in a}, {license_class(k) for k in b}
    if "permissive" in one or "permissive" in two or "unknown" in one | two:
        return False
    if one == two == {"restricted"}:
        return not (all(k.startswith("llama") for k in a) and all(k.startswith("llama") for k in b))
    return True


def _merges(lineage: Lineage) -> list[Finding]:
    found: list[Finding] = []
    for node, _ in lineage.walk():
        parents = [p for p in node.parents if p.status == OK and p.keys]
        if len(parents) < 2 or node.repeat_of is not None:
            continue
        for i, a in enumerate(parents):
            clash = next((b for b in parents[i + 1 :] if _clash(a.keys, b.keys)), None)
            if clash is not None:
                found.append(
                    rules.MERGE_LICENSES.finding(
                        f"{printable(node.repo, 100)} is derived from {printable(a.repo, 100)} "
                        f"({_say(a)}) and {printable(clash.repo, 100)} ({_say(clash)})",
                        "lineage",
                    )
                )
                break
    return found[:MAX_REPORTED]


def lineage_findings(lineage: Lineage) -> list[Finding]:
    return _loosened(lineage) + _cycles(lineage) + _unresolved(lineage) + _merges(lineage)


# ---------------------------------------------------------------------------------------------
# Output.


def _flags(node: Node) -> str:
    bits: list[str] = []
    if node.gated and node.status == OK:
        bits.append("gated")
    if node.status in UNREADABLE:
        bits.append(f"card unavailable: {node.status}")
    if node.status == CYCLE:
        bits.append("cycle")
    if node.status in (UNRESOLVED, SKIPPED):
        bits.append(f"not followed: {printable(node.detail or node.status, 80)}")
    if node.stopped:
        bits.append(f"stopped: {node.stopped}")
    return f" [{'; '.join(bits)}]" if bits else ""


def _line(node: Node) -> str:
    rev = f"@{printable(node.revision, 40)}" if node.revision and node.revision != "main" else ""
    lic = f"  license {printable(node.license, 80)}" if node.license else ""
    if node.status == OK and not node.licenses:
        lic = "  license none stated"
    relation = f"{printable(node.relation, 20)}: " if node.relation else ""
    return f"{relation}{printable(node.repo, 100)}{rev}{lic}{_flags(node)}"


def text_lines(lineage: Lineage) -> list[str]:
    lines = [_line(lineage.root)]

    def add(node: Node, prefix: str) -> None:
        for i, parent in enumerate(node.parents):
            last = i == len(node.parents) - 1
            again = " [ancestors listed above]" if parent.repeat_of and parent.parents else ""
            lines.append(f"{prefix}{'`-- ' if last else '|-- '}{_line(parent)}{again}")
            if parent.repeat_of is None:
                add(parent, prefix + ("    " if last else "|   "))

    add(lineage.root, "")
    if not lineage.root.parents:
        lines.append("  no base model found")
    lines += [f"note: {printable(n, 160)}" for n in lineage.notes]
    return lines


def node_dict(node: Node) -> dict[str, object]:
    return {
        "repo": node.repo,
        "revision": node.revision,
        "commit": node.commit,
        "url": node.url,
        "relation": node.relation,
        "status": node.status,
        "detail": node.detail,
        "gated": node.gated,
        "license": node.license,
        "license_keys": sorted(node.keys),
        "stopped": node.stopped,
        "repeat": node.repeat_of is not None,
        "base_models": [] if node.repeat_of is not None else [node_dict(p) for p in node.parents],
    }


def lineage_dict(lineage: Lineage) -> dict[str, object]:
    nodes = lineage.walk()
    return {
        "path": lineage.path,
        "depth": lineage.depth,
        "nodes": len(nodes),
        "card_requests": lineage.fetches,
        "root": node_dict(lineage.root),
        "notes": list(lineage.notes),
    }

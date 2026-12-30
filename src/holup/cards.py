"""Model card data from the Hub API, fetched once per repository per run.

Everything here is untrusted data from the network: it is read as plain strings and lists and
printed only through `printable`.
"""

import time
from dataclasses import dataclass, field
from urllib.parse import quote

from holup.remote import HfTarget, RemoteError, RemoteOptions, fetch_json
from holup.textutil import printable

MAX_ITEMS = 8
DEFAULT_PAUSE = 0.15  # seconds between requests to the Hub
MAX_TEXT = 200


@dataclass(frozen=True)
class Card:
    """The fields of a repository's card and listing that the cross-check uses."""

    repo: str  # ORG/REPO as requested
    licenses: tuple[str, ...] = ()  # card `license`, a string or a list
    license_name: str | None = None
    license_link: str | None = None
    base_models: tuple[str, ...] = ()  # card `base_model`, ORG/REPO ids
    relation: str | None = None  # card `base_model_relation`
    model_name: str | None = None
    gated: bool = False
    has_card: bool = False
    tag_bases: tuple[
        tuple[str | None, str], ...
    ] = ()  # (relation, ORG/REPO) from `base_model:` tags
    sha: str | None = None  # the commit the Hub listed the repository at


@dataclass(frozen=True)
class Failure:
    """A card that could not be read: a printable reason and the HTTP status, if any."""

    reason: str
    status: int | None = None


@dataclass
class CardCache:
    """Cards by repository for one run. A failed fetch is cached too, so it is tried once.

    `pause` is a delay in seconds before each request after the first one, to stay polite to the
    Hub when a walk fetches many cards. `fetches` counts the requests made.
    """

    cards: dict[tuple[str, str, str], Card | Failure] = field(default_factory=dict)
    pause: float = field(default_factory=lambda: DEFAULT_PAUSE)
    fetches: int = 0

    @staticmethod
    def _key(repo: HfTarget, options: RemoteOptions) -> tuple[str, str, str]:
        return (options.endpoint, repo.org.lower(), repo.repo.lower())

    def cached(self, repo: HfTarget, options: RemoteOptions) -> bool:
        return self._key(repo, options) in self.cards

    def get(self, repo: HfTarget, options: RemoteOptions) -> tuple[Card | None, str | None]:
        """The card, or None and why it could not be read."""
        card, failure = self.read(repo, options)
        return (card, None) if card is not None else (None, failure.reason if failure else None)

    def read(self, repo: HfTarget, options: RemoteOptions) -> tuple[Card | None, Failure | None]:
        key = self._key(repo, options)
        if key not in self.cards:
            if self.pause > 0 and self.fetches:
                time.sleep(self.pause)
            self.fetches += 1
            self.cards[key] = _fetch(repo, options)
        found = self.cards[key]
        return (found, None) if isinstance(found, Card) else (None, found)


def _strings(value: object) -> tuple[str, ...]:
    items = value if isinstance(value, list) else [value]
    out = [x.strip()[:MAX_TEXT] for x in items[:MAX_ITEMS] if isinstance(x, str) and x.strip()]
    return tuple(out)


def _text(value: object) -> str | None:
    return value.strip()[:MAX_TEXT] if isinstance(value, str) and value.strip() else None


def card_from_document(repo: str, document: object) -> Card:
    if not isinstance(document, dict):
        return Card(repo)
    raw = document.get("cardData")
    card = raw if isinstance(raw, dict) else {}
    licenses = _strings(card.get("license"))
    if not licenses:  # the Hub also lists it as a `license:ID` tag
        tags = document.get("tags")
        tags = tags if isinstance(tags, list) else []
        tagged = [t[8:] for t in tags if isinstance(t, str) and t.startswith("license:")]
        licenses = _strings(tagged[:1])
    tags = document.get("tags")
    return Card(
        repo,
        licenses,
        _text(card.get("license_name")),
        _text(card.get("license_link")),
        _strings(card.get("base_model")),
        _text(card.get("base_model_relation")),
        _text(card.get("model_name")),
        bool(document.get("gated")),
        bool(card),
        _tag_bases(tags if isinstance(tags, list) else []),
        _commit(document.get("sha")),
    )


def _commit(value: object) -> str | None:
    ok = (
        isinstance(value, str)
        and 7 <= len(value) <= 64
        and all(c in "0123456789abcdef" for c in value)
    )
    return value if ok else None


def _tag_bases(tags: list[object]) -> tuple[tuple[str | None, str], ...]:
    """`base_model:ID` and `base_model:RELATION:ID` tags, which the Hub derives from the card."""
    found: list[tuple[str | None, str]] = []
    for tag in tags[:200]:
        if not isinstance(tag, str) or not tag.startswith("base_model:"):
            continue
        parts = tag[len("base_model:") :].split(":", 1)
        relation, repo = (None, parts[0]) if len(parts) == 1 else (parts[0], parts[1])
        if repo.count("/") == 1 and len(repo) <= MAX_TEXT and (relation, repo) not in found:
            found.append((relation, repo))
        if len(found) >= MAX_ITEMS:
            break
    return tuple(found)


def _fetch(repo: HfTarget, options: RemoteOptions) -> Card | Failure:
    name = f"{repo.org}/{repo.repo}"
    url = f"{options.endpoint}/api/models/{quote(repo.org, safe='')}/{quote(repo.repo, safe='')}"
    try:
        document = fetch_json(url, options)
    except OSError as exc:
        status = exc.status if isinstance(exc, RemoteError) else None
        return Failure(printable(str(exc), 120), status)
    return card_from_document(name, document)

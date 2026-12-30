"""Model card data from the Hub API, fetched once per repository per run.

Everything here is untrusted data from the network: it is read as plain strings and lists and
printed only through `printable`.
"""

from dataclasses import dataclass, field
from urllib.parse import quote

from holup.remote import HfTarget, RemoteOptions, fetch_json
from holup.textutil import printable

MAX_ITEMS = 8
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


@dataclass
class CardCache:
    """Cards by repository for one run. A failed fetch is cached too, so it is tried once."""

    cards: dict[tuple[str, str, str], Card | str] = field(default_factory=dict)

    def get(self, repo: HfTarget, options: RemoteOptions) -> tuple[Card | None, str | None]:
        """The card, or None and why it could not be read."""
        key = (options.endpoint, repo.org.lower(), repo.repo.lower())
        if key not in self.cards:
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
    )


def _fetch(repo: HfTarget, options: RemoteOptions) -> Card | str:
    name = f"{repo.org}/{repo.repo}"
    url = f"{options.endpoint}/api/models/{quote(repo.org, safe='')}/{quote(repo.repo, safe='')}"
    try:
        document = fetch_json(url, options)
    except OSError as exc:
        return printable(str(exc), 120)
    return card_from_document(name, document)

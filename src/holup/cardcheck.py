"""Model card and license cross-check: what a GGUF claims against what the Hub says.

The GGUF metadata (general.license, general.base_model.N.*, general.name) is compared with the
model card of the repository the file is published in and with the card of its base model.
Everything fetched is untrusted data: it is compared as plain strings and printed only through
`printable`. The network is used only through `holup.cards`, once per repository per run.
"""

import re
from dataclasses import dataclass, field

from holup.cards import Card, CardCache
from holup.findings import Finding, Severity
from holup.gguf import GGUFFile
from holup.licenses import (
    license_class,
    license_keys,
    licenses_agree,
)
from holup.provenance import MAX_UPSTREAMS, Upstream, find_upstreams, upstream_from_url
from holup.remote import HfTarget, RemoteOptions
from holup.rules import cardcheck as rules
from holup.textutil import printable

MAX_TEXT = 200
_WORD = re.compile(r"[a-z]+|\d+(?:\.\d+)?")
_QUANT_LABEL = re.compile(r"(?:bf|fp|f)\d+\w*|i?q\d\w*|\d+bit|mxfp\d+\w*|nvfp\d+\w*")
_FILLER = frozenset(
    [
        "gguf",
        "ggml",
        "imatrix",
        "i1",
        "instruct",
        "instruction",
        "chat",
        "it",
        "base",
        "hf",
        "awq",
        "gptq",
        "mlx",
        "exl2",
        "bf16",
        "fp16",
        "f16",
        "f32",
        "model",
        "models",
        "the",
        "a",
        "of",
        "and",
        "b",
        "q",
        "k",
        "m",
        "s",
        "l",
        "xl",
        "xs",
        "ud",
        "dynamic",
        "quant",
        "quants",
        "quantized",
        "quantization",
        "iq",
        "bit",
        "bnb",
        "4bit",
        "8bit",
        "preview",
        "latest",
    ]
)


@dataclass(frozen=True)
class GgufClaims:
    """The metadata values the check compares."""

    license: str | None
    license_name: str | None
    name: str | None
    bases: tuple[tuple[str | None, str | None], ...]  # (name, repo id) per base model


@dataclass
class BaseCard:
    upstream: Upstream
    card: Card | None
    error: str | None = None


@dataclass
class CardCheck:
    path: str
    claims: GgufClaims
    repo: HfTarget | None = None
    repo_card: Card | None = None
    repo_error: str | None = None
    bases: list[BaseCard] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def compared(self) -> bool:
        """True when at least one card was read."""
        return self.repo_card is not None or any(b.card for b in self.bases)


def _str(gguf: GGUFFile, key: str) -> str | None:
    value = gguf.get(key)
    return value.strip()[:MAX_TEXT] if isinstance(value, str) and value.strip() else None


def gguf_claims(gguf: GGUFFile, endpoint: str) -> GgufClaims:
    count = gguf.get("general.base_model.count")
    bases: list[tuple[str | None, str | None]] = []
    if isinstance(count, int) and not isinstance(count, bool) and count > 0:
        for i in range(min(count, MAX_UPSTREAMS)):
            upstream = upstream_from_url(gguf.get(f"general.base_model.{i}.repo_url"), endpoint)
            repo = f"{upstream.target.org}/{upstream.target.repo}" if upstream else None
            bases.append((_str(gguf, f"general.base_model.{i}.name"), repo))
    return GgufClaims(
        _str(gguf, "general.license"),
        _str(gguf, "general.license.name"),
        _str(gguf, "general.name"),
        tuple(bases),
    )


def check_cards(
    gguf: GGUFFile,
    options: RemoteOptions,
    cards: CardCache,
    *,
    path: str = "",
    explicit: HfTarget | None = None,
    repo: HfTarget | None = None,
) -> CardCheck:
    """Read the cards of the GGUF's repository (when known) and of its base models (network)."""
    check = CardCheck(path or gguf.path or "", gguf_claims(gguf, options.endpoint), repo)
    if repo is not None:
        check.repo_card, check.repo_error = cards.get(repo, options)
    upstreams, check.notes = find_upstreams(
        gguf, options, explicit=explicit, repo=repo, cards=cards
    )
    for upstream in upstreams:
        card, error = cards.get(upstream.target, options)
        check.bases.append(BaseCard(upstream, card, error))
    return check


# ---------------------------------------------------------------------------------------------
# Comparing.


def _gguf_keys(claims: GgufClaims) -> frozenset[str]:
    return license_keys(claims.license, claims.license_name) if claims.license else frozenset()


def _card_keys(card: Card | None) -> frozenset[str]:
    return license_keys(card.licenses, card.license_name) if card and card.licenses else frozenset()


def _say(licenses: tuple[str, ...] | list[str], name: str | None) -> str:
    """A license statement as written: `other (llama3.1)` or `apache-2.0, mit`."""
    text = ", ".join(licenses)
    return printable(f"{text} ({name})" if name and "other" in text.lower() else text, 100)


def _gguf_say(claims: GgufClaims) -> str:
    return _say([claims.license or ""], claims.license_name)


def _card_say(card: Card) -> str:
    return _say(card.licenses, card.license_name)


def _more_permissive(claimed: frozenset[str], other: frozenset[str]) -> bool:
    return any(license_class(k) == "permissive" for k in claimed) and not any(
        license_class(k) == "permissive" for k in other
    )


def _ref(card: Card) -> str:
    return printable(card.repo, 100)


def _words(text: str) -> set[str]:
    chunks = [c for c in re.split(r"[\s_-]+", text.lower()) if not _QUANT_LABEL.fullmatch(c)]
    return {w for c in chunks for w in _WORD.findall(c) if w not in _FILLER}


def names_differ(name: str, other: str) -> bool:
    """True when two model names share no word (ignoring quantization and format words)."""
    a, b = _words(name), _words(other)
    if not a or not b:
        return False
    squeezed = [re.sub(r"[^a-z0-9]", "", s.lower()) for s in (name, other)]
    if squeezed[0] in squeezed[1] or squeezed[1] in squeezed[0]:
        return False
    if any(len(w) >= 4 and w in squeezed[1] for w in a) or any(
        len(w) >= 4 and w in squeezed[0] for w in b
    ):
        return False
    return not (a & b)


def card_findings(check: CardCheck) -> list[Finding]:
    claims, repo_card = check.claims, check.repo_card
    found: list[Finding] = []
    gguf_keys, card_keys = _gguf_keys(claims), _card_keys(repo_card)
    base_cards = [b for b in check.bases if b.card is not None]
    base_keys = [(b.card, _card_keys(b.card)) for b in base_cards]
    base_keys = [(card, keys) for card, keys in base_keys if card is not None and keys]

    if (
        repo_card is not None
        and gguf_keys
        and card_keys
        and not licenses_agree(gguf_keys, card_keys)
    ):
        severity = Severity.MEDIUM if _more_permissive(gguf_keys, card_keys) else None
        found.append(
            rules.LICENSE_VS_CARD.finding(
                f"general.license is {_gguf_say(claims)} but the card of "
                f"{_ref(repo_card)} says {_card_say(repo_card)}",
                "general.license",
                severity=severity,
            )
        )

    if card_keys and base_keys and not any(licenses_agree(card_keys, k) for _, k in base_keys):
        card, keys = base_keys[0]
        quantized = repo_card is not None and repo_card.relation == "quantized"
        found.append(
            rules.CARD_VS_BASE.finding(
                f"the card of {_ref(repo_card)} says {_card_say(repo_card)} but the "
                f"base model {_ref(card)} says {_card_say(card)}",
                "general.license",
                severity=Severity.LOW if quantized else None,
            )
        )
    elif (
        gguf_keys
        and not card_keys
        and base_keys
        and not any(licenses_agree(gguf_keys, k) for _, k in base_keys)
    ):
        card, keys = base_keys[0]
        found.append(
            rules.LICENSE_VS_BASE.finding(
                f"general.license is {_gguf_say(claims)} but the base model "
                f"{_ref(card)} says {_card_say(card)}",
                "general.license",
            )
        )

    for card, keys in base_keys:
        restrictive = {k for k in keys if license_class(k) in ("restricted", "copyleft")}
        if not restrictive or keys != restrictive:
            continue
        claims_by_source = (
            ("general.license", gguf_keys, _gguf_say(claims)),
            ("the repository card", card_keys, _card_say(repo_card) if repo_card else ""),
        )
        for who, claimed, said in claims_by_source:
            if claimed and not claimed & keys and _more_permissive(claimed, keys):
                gated = ", a gated repository" if card.gated else ""
                found.append(
                    rules.RELICENSED.finding(
                        f"{who} claims {said} but the base model "
                        f"{_ref(card)} is under {_card_say(card)}{gated}",
                        "general.license",
                    )
                )
        if any(f.rule_id == rules.RELICENSED.id for f in found):
            break

    sources = [("the card", repo_card, card_keys)] if repo_card else []
    sources += [(f"the base model {_ref(c)}", c, k) for c, k in base_keys]
    for where, source, keys in sources:
        if not claims.license and source and any(license_class(k) != "permissive" for k in keys):
            found.append(
                rules.LICENSE_MISSING.finding(
                    f"no general.license, {where} says {_card_say(source)}", "general.license"
                )
            )
            break

    found += _base_findings(check)
    return found


_VARIANT = re.compile(r"base|bf16|fp16|fp8|f16|unquantized|qat|it|instruct|hf|gguf|q\d\w*")


def _family(repo: str) -> tuple[str, ...]:
    """A repository id without variant words, so `x/m-base` and `x/m-it` name the same model."""
    parts = re.split(r"[\s_/-]+", repo.lower())
    return tuple(p for p in parts if not _VARIANT.fullmatch(p))


def _same_lineage(named: str, listed: list[str], check: CardCheck) -> bool:
    """True when the GGUF's base is one of the card's bases, a variant of it, or the card's base
    is a derivative of it (a quantization of a fine-tune names the fine-tune, the metadata may
    name the model the fine-tune started from)."""
    parents = {
        f"{b.upstream.target.org}/{b.upstream.target.repo}".lower(): b.card.base_models
        for b in check.bases
        if b.card is not None
    }
    for item in listed:
        if _family(named) == _family(item):
            return True
        if any(_family(named) == _family(p) for p in parents.get(item.lower(), ())):
            return True
    return False


def _base_findings(check: CardCheck) -> list[Finding]:
    claims, card = check.claims, check.repo_card
    found: list[Finding] = []
    named = {repo.lower(): repo for _, repo in claims.bases if repo}
    listed = {item.lower(): item for item in card.base_models} if card else {}
    if (
        card is not None
        and named
        and listed
        and not named.keys() & listed.keys()
        and not any(_same_lineage(n, list(listed.values()), check) for n in named.values())
    ):
        found.append(
            rules.BASE_VS_CARD.finding(
                f"general.base_model names {printable(', '.join(named.values()), 100)} but the "
                f"card of {_ref(card)} says {printable(', '.join(listed.values()), 100)}",
                "general.base_model.0.repo_url",
            )
        )
    if claims.name and check.repo is not None:
        others = [check.repo.repo] + ([card.model_name] if card and card.model_name else [])
        if all(names_differ(claims.name, other) for other in others):
            found.append(
                rules.NAME_MISMATCH.finding(
                    f"general.name {printable(claims.name, 80)!r} shares no word with the "
                    f"repository {printable(check.repo.repo, 80)!r}",
                    "general.name",
                )
            )
    return found


# ---------------------------------------------------------------------------------------------
# Output.


def _card_line(label: str, card: Card | None, error: str | None) -> str:
    if card is None:
        return f"  {label}: not read ({printable(error or 'unavailable', 120)})"
    if not card.has_card and not card.licenses:
        return f"  {label}: no model card data"
    shown = ", ".join(card.licenses) or "none"
    if card.license_name:
        shown += f" ({card.license_name})"
    base = f", base_model {', '.join(card.base_models)}" if card.base_models else ""
    gated = ", gated" if card.gated else ""
    return f"  {label}: license {printable(shown, 120)}{printable(base, 160)}{gated}"


def text_lines(check: CardCheck) -> list[str]:
    c = check.claims
    lic = c.license or "none"
    if c.license_name:
        lic += f" ({c.license_name})"
    lines = [f"  file: license {printable(lic, 120)}, name {printable(c.name or 'none', 80)}"]
    if c.bases:
        names = [printable(repo or name or "?", 80) for name, repo in c.bases]
        lines.append("  file base models: " + ", ".join(names))
    if check.repo is not None:
        lines.append(
            _card_line(f"card of {check.repo.display()}", check.repo_card, check.repo_error)
        )
    for b in check.bases:
        lines.append(_card_line(f"base model {b.upstream.ref}", b.card, b.error))
    lines += [f"  note: {printable(n, 160)}" for n in check.notes]
    return lines


def _card_dict(card: Card | None, error: str | None = None) -> dict[str, object]:
    if card is None:
        return {"status": "unavailable", "detail": error}
    return {
        "status": "ok",
        "licenses": list(card.licenses),
        "license_name": card.license_name,
        "base_model": list(card.base_models),
        "base_model_relation": card.relation,
        "model_name": card.model_name,
        "gated": card.gated,
    }


def check_dict(check: CardCheck) -> dict[str, object]:
    claims = check.claims
    return {
        "file": {
            "license": claims.license,
            "license_name": claims.license_name,
            "name": claims.name,
            "base_models": [{"name": n, "repo": r} for n, r in claims.bases],
        },
        "repository": {
            "repo": check.repo.display() if check.repo else None,
            **(_card_dict(check.repo_card, check.repo_error) if check.repo else {}),
        },
        "base_models": [
            {"repo": b.upstream.ref, "source": b.upstream.source, **_card_dict(b.card, b.error)}
            for b in check.bases
        ],
        "notes": list(check.notes),
    }


def base_card(check: CardCheck | None, n: int) -> Card | None:
    """The card of base model `n` of the GGUF (matched by its repo_url), for the BOM."""
    if check is None or n >= len(check.claims.bases):
        return None
    repo = check.claims.bases[n][1]
    if repo is None:
        return None
    for b in check.bases:
        t = b.upstream.target
        if f"{t.org}/{t.repo}".lower() == repo.lower() and b.card and b.card.licenses:
            return b.card
    return None

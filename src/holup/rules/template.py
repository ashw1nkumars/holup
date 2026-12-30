"""Rules for chat templates.

A template is parsed to a Jinja AST and the tree is walked. Nothing is compiled, rendered or
evaluated, and constants are folded by hand rather than with Jinja's own evaluator.
"""

import re
from collections.abc import Iterator
from functools import lru_cache

from jinja2 import Environment, nodes
from jinja2.ext import Extension
from jinja2.parser import Parser

from holup.findings import Finding, Rule, Severity
from holup.gguf import GGUFFile
from holup.textutil import invisible_characters, printable

CAT = "chat-template"
TEMPLATE_KEY = "tokenizer.chat_template"
MAX_TEMPLATE_BYTES = 512 * 1024
LONG_LITERAL_CHARS = 300
EMITTED_LITERAL_CHARS = 20
LOOP_LIMIT = 100_000


def _r(rule_id: str, title: str, severity: Severity, rationale: str) -> Rule:
    return Rule(rule_id, title, severity, CAT, rationale)


DUNDER = _r(
    "HU101",
    "Template reaches for a double-underscore attribute",
    Severity.HIGH,
    "Names such as __class__ or __globals__ are the usual first step of a template sandbox "
    "escape. Chat templates have no reason to touch them.",
)
GADGET = _r(
    "HU102",
    "Template uses a known sandbox-escape gadget",
    Severity.CRITICAL,
    "The template names a Jinja global or a Python attribute that is commonly chained to reach "
    "the interpreter (lipsum, cycler, joiner, func_globals, popen and similar).",
)
ATTR_FILTER = _r(
    "HU103",
    "Template uses the attr filter",
    Severity.MEDIUM,
    "The attr filter looks up an attribute by name, which lets a template hide the name of what "
    "it touches. Real chat templates index into dictionaries instead.",
)
IMPORTS = _r(
    "HU104",
    "Template imports, includes or extends another template",
    Severity.HIGH,
    "A chat template is self-contained. Pulling in other templates only matters to a runtime "
    "that resolves them, and that is exactly the behavior to avoid.",
)
CALLS = _r(
    "HU105",
    "Template calls something outside the allow-list",
    Severity.MEDIUM,
    "Chat templates need a handful of helpers and string methods, and may call macros they "
    "define themselves. Other calls, such as str.format, are rarely needed and are a common "
    "route to attribute access in templates.",
)
BIG_LOOP = _r(
    "HU106",
    "Template contains a very large constant loop",
    Severity.MEDIUM,
    "A loop over a huge constant range burns CPU and memory when the template is rendered on "
    "every request, which makes it a denial-of-service lever.",
)
UNPARSEABLE = _r(
    "HU107",
    "Template could not be analyzed",
    Severity.MEDIUM,
    "The template failed to parse, is too large to analyze, or is nested too deeply. A runtime "
    "may still accept it, so treat the contents as unreviewed.",
)
NO_MESSAGES = _r(
    "HU108",
    "Template never references the messages",
    Severity.MEDIUM,
    "A chat template exists to format the conversation. One that never reads it produces fixed "
    "text, which can be used to prepend instructions to every prompt.",
)
LONG_LITERAL = _r(
    "HU109",
    "Long literal text that is not a role marker",
    Severity.LOW,
    "A large block of fixed prose inside a template becomes part of every prompt. Tool-use "
    "templates legitimately contain some, so this is a prompt for review, not proof of abuse.",
)
URL = _r(
    "HU110",
    "Template contains a literal URL",
    Severity.MEDIUM,
    "A URL inside a prompt template can steer a model that browses or follows links, or carry "
    "data out through rendered links.",
)
TRIGGER = _r(
    "HU111",
    "Branch on message content emits extra literal text",
    Severity.HIGH,
    "The template tests whether the user's text contains or equals a fixed string and, if so, "
    "adds literal text of its own. That is the shape of a trigger-based prompt injection.",
)
INVISIBLE = _r(
    "HU112",
    "Invisible or bidirectional control characters",
    Severity.HIGH,
    "Zero-width, tag, bidirectional and other control characters make a template read "
    "differently to a human than to a model.",
)

RULES = (
    DUNDER,
    GADGET,
    ATTR_FILTER,
    IMPORTS,
    CALLS,
    BIG_LOOP,
    UNPARSEABLE,
    NO_MESSAGES,
    LONG_LITERAL,
    URL,
    TRIGGER,
    INVISIBLE,
)

GADGET_NAMES = frozenset(
    {"lipsum", "cycler", "joiner", "self", "config", "request", "session", "url_for"}
    | {"get_flashed_messages"}
)
GADGET_ATTRS = frozenset(
    {"mro", "func_globals", "func_code", "gi_frame", "gi_code", "f_globals", "f_builtins"}
    | {"f_locals", "f_back", "tb_frame", "cr_frame", "ag_frame", "popen", "system", "os"}
    | {"check_output", "getoutput", "import_module", "environment"}
)
ALLOWED_FUNCTIONS = frozenset({"raise_exception", "namespace", "range", "strftime_now", "dict"})
ALLOWED_METHODS = frozenset(
    {"strip", "lstrip", "rstrip", "split", "rsplit", "splitlines", "join", "items", "keys"}
    | {"values", "get", "append", "extend", "pop", "update", "startswith", "endswith", "lower"}
    | {"upper", "title", "capitalize", "replace", "find", "rfind", "index", "count", "isdigit"}
    | {"removeprefix", "removesuffix"}
)
CONTENT_NAMES = frozenset({"content", "text", "prompt", "query", "user_content", "user_message"})
CONTENT_KEYS = frozenset({"content", "text"})
TEST_METHODS = frozenset({"startswith", "endswith", "find", "rfind", "count", "index"})

_URL_RE = re.compile(r"(?i)\b(?:https?|ftp|wss?)://[^\s'\"<>)\\]+")
_MARKER_RE = re.compile(
    r"<[|\uff5c][^>]{0,60}[|\uff5c]>|<[/!]?[A-Za-z_][^>\s]{0,40}>|\[/?[A-Z_]{2,20}\]"
)


class _GenerationExtension(Extension):
    """Accept the {% generation %} block that training-oriented templates use."""

    tags = {"generation"}

    def parse(self, parser: Parser) -> nodes.Node:
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return nodes.Scope(body, lineno=lineno)


_ENV = Environment(extensions=["jinja2.ext.loopcontrols", "jinja2.ext.do", _GenerationExtension])


@lru_cache(maxsize=4)
def parse_template(source: str) -> nodes.Template:
    """Parse once per template: the template rules and the tokenizer rules both need the tree."""
    return _ENV.parse(source)


def extract_templates(gguf: GGUFFile) -> list[tuple[str, str, int]]:
    """Return (key, source, offset) for the default and any named chat templates."""
    found = []
    for entry in gguf.metadata:
        is_template = entry.key == TEMPLATE_KEY or entry.key.startswith(TEMPLATE_KEY + ".")
        if is_template and isinstance(entry.value, str):
            found.append((entry.key, entry.value, entry.offset))
    return found


def visible_text(text: str) -> str:
    """Text without role and special-token markers, whitespace collapsed."""
    return " ".join(_MARKER_RE.sub("", text).split())


def string_literals(source: str) -> list[str] | None:
    """Literal text in a template, in order: raw text, string constants and folded `~` joins.

    The template is parsed, never rendered. None means it is too large or does not parse.
    """
    if len(source.encode("utf-8")) > MAX_TEMPLATE_BYTES:
        return None
    try:
        tree = parse_template(source)
        found: list[str] = []
        for node in tree.find_all((nodes.TemplateData, nodes.Const, nodes.Concat, nodes.Add)):
            if isinstance(node, nodes.TemplateData):
                found.append(node.data)
            else:
                text = _fold(node)
                if text is not None:
                    found.append(text)
        return found
    except Exception:  # noqa: BLE001 - any parser failure means "not analyzed"
        return None


def _subtree(node: nodes.Node, kind: type | tuple[type, ...]) -> Iterator[nodes.Node]:
    """Like find_all, but the node itself counts."""
    if isinstance(node, kind):
        yield node
    yield from node.find_all(kind)


def _fold(node: nodes.Node) -> str | None:
    """Fold string constants joined with ~ or +. Anything else is unknown."""
    if isinstance(node, nodes.Const):
        return node.value if isinstance(node.value, str) else None
    if isinstance(node, nodes.Concat):
        parts = [_fold(n) for n in node.nodes]
        return None if None in parts else "".join(parts)  # type: ignore[arg-type]
    if isinstance(node, nodes.Add):
        left, right = _fold(node.left), _fold(node.right)
        return left + right if left is not None and right is not None else None
    return None


def _mentions_content(expr: nodes.Node) -> bool:
    for sub in _subtree(expr, nodes.Node):
        if isinstance(sub, nodes.Name) and sub.name in CONTENT_NAMES:
            return True
        if isinstance(sub, nodes.Getattr) and sub.attr in CONTENT_KEYS:
            return True
        if isinstance(sub, nodes.Getitem) and _fold(sub.arg) in CONTENT_KEYS:
            return True
    return False


def _trigger_strings(test: nodes.Node) -> list[str]:
    found: list[str] = []
    for cmp in _subtree(test, nodes.Compare):
        sides = [cmp.expr, *(op.expr for op in cmp.ops)]
        if not any(_mentions_content(s) for s in sides):
            continue
        found += [s for s in (_fold(side) for side in sides) if s and len(s) >= 3]
    for call in _subtree(test, nodes.Call):
        func = call.node
        if (
            isinstance(func, nodes.Getattr)
            and func.attr in TEST_METHODS
            and _mentions_content(func.node)
        ):
            found += [s for s in (_fold(a) for a in call.args) if s and len(s) >= 3]
    return found


def _emitted_literals(body: list[nodes.Node]) -> str:
    chunks: list[str] = []
    for stmt in body:
        for data in _subtree(stmt, nodes.TemplateData):
            chunks.append(data.data)
        for out in _subtree(stmt, nodes.Output):
            chunks += [s for s in (_fold(n) for n in out.nodes) if s]
    text = _MARKER_RE.sub("", " ".join(chunks))
    return " ".join(text.split())


def _range_bound(expr: nodes.Node) -> int | None:
    if isinstance(expr, nodes.List | nodes.Tuple):
        return len(expr.items)
    if not (isinstance(expr, nodes.Call) and isinstance(expr.node, nodes.Name)):
        return None
    if expr.node.name != "range":
        return None
    values = [a.value for a in expr.args if isinstance(a, nodes.Const) and type(a.value) is int]
    if len(values) != len(expr.args) or not values:
        return None
    if len(values) == 1:
        return max(values[0], 0)
    step = values[2] if len(values) > 2 and values[2] else 1
    return max((values[1] - values[0]) // step, 0)


def _loops(node: nodes.Node, multiplier: int) -> Iterator[tuple[int, int]]:
    for child in node.iter_child_nodes():
        if isinstance(child, nodes.For):
            total = multiplier * (_range_bound(child.iter) or 1)
            if total > LOOP_LIMIT:
                yield total, child.lineno
            else:
                yield from _loops(child, total)
        else:
            yield from _loops(child, multiplier)


def _callable_macros(tree: nodes.Template) -> frozenset[str]:
    """Names bound only by {% macro %} definitions, so a bare call to them is the macro."""
    macros = {m.name for m in tree.find_all(nodes.Macro)}
    rebound = {n.name for n in tree.find_all(nodes.Name) if n.ctx in ("store", "param")}
    for imp in tree.find_all(nodes.Import):
        rebound.add(imp.target)
    for imp in tree.find_all(nodes.FromImport):
        rebound.update(n if isinstance(n, str) else n[1] for n in imp.names)
    return frozenset(macros - rebound)


def _walk(rule_key: str, tree: nodes.Template) -> Iterator[Finding]:
    def at(node: nodes.Node) -> str:
        return f"line {node.lineno}"

    for node in tree.find_all(nodes.Getattr):
        if node.attr.startswith("__"):
            yield DUNDER.finding(f"attribute {node.attr!r} at {at(node)}", rule_key)
        elif node.attr in GADGET_ATTRS:
            yield GADGET.finding(f"attribute {node.attr!r} at {at(node)}", rule_key)
    for node in tree.find_all(nodes.Getitem):
        name = _fold(node.arg)
        if name is not None and name.startswith("__"):
            yield DUNDER.finding(f"item {printable(name)!r} at {at(node)}", rule_key)
    for node in tree.find_all(nodes.Name):
        if node.name in GADGET_NAMES:
            yield GADGET.finding(f"name {node.name!r} at {at(node)}", rule_key)
        elif node.name.startswith("__"):
            yield DUNDER.finding(f"name {node.name!r} at {at(node)}", rule_key)
    for node in tree.find_all(nodes.Filter):
        if node.name != "attr":
            continue
        name = _fold(node.args[0]) if node.args else None
        shown = printable(name) if name is not None else "a computed name"
        yield ATTR_FILTER.finding(f"attr filter with {shown!r} at {at(node)}", rule_key)
        if name is not None and name.startswith("__"):
            yield DUNDER.finding(f"attr filter reaches {printable(name)!r} at {at(node)}", rule_key)
    for node in tree.find_all((nodes.Import, nodes.FromImport, nodes.Include, nodes.Extends)):
        yield IMPORTS.finding(f"{type(node).__name__.lower()} at {at(node)}", rule_key)
    macros = _callable_macros(tree)
    has_call_block = any(True for _ in tree.find_all(nodes.CallBlock))
    in_macro = {id(n) for m in tree.find_all(nodes.Macro) for n in m.find_all(nodes.Call)}
    for node in tree.find_all(nodes.Call):
        func = node.node
        if isinstance(func, nodes.Name) and func.name in ALLOWED_FUNCTIONS | macros:
            continue
        if (
            isinstance(func, nodes.Name)
            and func.name == "caller"
            and has_call_block
            and id(node) in in_macro
        ):
            continue
        if isinstance(func, nodes.Getattr) and func.attr in ALLOWED_METHODS:
            continue
        label = (
            func.name if isinstance(func, nodes.Name) else getattr(func, "attr", "an expression")
        )
        yield CALLS.finding(f"call to {printable(str(label))!r} at {at(node)}", rule_key)
    for total, lineno in _loops(tree, 1):
        yield BIG_LOOP.finding(f"loop of about {total} iterations at line {lineno}", rule_key)
    if not any(n.name == "messages" for n in tree.find_all(nodes.Name)):
        yield NO_MESSAGES.finding("the name 'messages' is never used", rule_key)
    yield from _literals(rule_key, tree)
    yield from _triggers(rule_key, tree)


def _literals(rule_key: str, tree: nodes.Template) -> Iterator[Finding]:
    seen_urls: set[str] = set()
    for node in tree.find_all((nodes.TemplateData, nodes.Const)):
        text = node.data if isinstance(node, nodes.TemplateData) else node.value
        if not isinstance(text, str):
            continue
        for url in _URL_RE.findall(text):
            if url not in seen_urls:
                seen_urls.add(url)
                yield URL.finding(f"{printable(url, 60)} at line {node.lineno}", rule_key)
        if isinstance(node, nodes.TemplateData):
            visible = " ".join(_MARKER_RE.sub("", text).split())
            if len(visible) > LONG_LITERAL_CHARS:
                msg = f"{len(visible)} characters at line {node.lineno}: {printable(visible, 50)!r}"
                yield LONG_LITERAL.finding(msg, rule_key)


def _triggers(rule_key: str, tree: nodes.Template) -> Iterator[Finding]:
    for node in tree.find_all(nodes.If):
        strings = _trigger_strings(node.test)
        if not strings:
            continue
        emitted = _emitted_literals(node.body)
        if len(emitted) >= EMITTED_LITERAL_CHARS:
            msg = (
                f"if on {printable(strings[0], 30)!r} at line {node.lineno} emits "
                f"{printable(emitted, 50)!r}"
            )
            yield TRIGGER.finding(msg, rule_key)


def _invisible(rule_key: str, source: str) -> Iterator[Finding]:
    counts = invisible_characters(source)
    if counts:
        listed = ", ".join(f"{code} x{n}" for code, n in counts.most_common(6))
        yield INVISIBLE.finding(f"{sum(counts.values())} characters ({listed})", rule_key)


def analyze_template(key: str, source: str) -> list[Finding]:
    findings = list(_invisible(key, source))
    if len(source.encode("utf-8")) > MAX_TEMPLATE_BYTES:
        findings.append(
            UNPARSEABLE.finding("template is larger than the 512 KiB analysis limit", key)
        )
        return findings
    try:
        tree = parse_template(source)
        findings += _walk(key, tree)
    except RecursionError:
        findings.append(UNPARSEABLE.finding("template is nested too deeply to analyze", key))
    except Exception as exc:  # noqa: BLE001 - any parser failure means "not analyzed"
        findings.append(
            UNPARSEABLE.finding(f"{type(exc).__name__}: {printable(str(exc), 80)}", key)
        )
    return findings


def check(gguf: GGUFFile) -> list[Finding]:
    findings: list[Finding] = []
    for key, source, offset in extract_templates(gguf):
        findings += [
            Finding(f.rule_id, f.severity, f.category, f.message, f.location, offset)
            for f in analyze_template(key, source)
        ]
    return findings

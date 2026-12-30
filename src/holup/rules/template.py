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
from holup.rules import instructions
from holup.rules.fold import fold
from holup.rules.taint import MARKER_RE, find_triggers
from holup.textutil import invisible_characters, printable

CAT = "chat-template"
TEMPLATE_KEY = "tokenizer.chat_template"
MAX_TEMPLATE_BYTES = 512 * 1024
LONG_LITERAL_CHARS = 300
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
    "adds literal text of its own. That is the shape of a trigger-based prompt injection. The "
    "text is followed through variables, namespace attributes, loops, macro arguments, filters "
    "and string methods, so copying it into a variable first does not hide the test. For a "
    "negated test (not in, !=) the else branch is the one that needs the trigger.",
)
INVISIBLE = _r(
    "HU112",
    "Invisible or bidirectional control characters",
    Severity.HIGH,
    "Zero-width, tag, bidirectional and other control characters make a template read "
    "differently to a human than to a model.",
)
RUN_CODE = _r(
    "HU115",
    "Template text tells a user or agent to run downloaded or decoded code",
    Severity.HIGH,
    "The text the template writes contains a download-and-run pipeline, an encoded PowerShell or "
    "certutil command, a decode-and-execute chain, an interpreter one-liner that fetches code, or "
    "a chmod-then-run sequence. A chat template formats a conversation; it has no reason to "
    "carry commands. Text like this only matters to a tool-using agent or a user who obeys it, "
    "which is exactly the target. Pieces assembled with ~, join, replace, macros or escapes "
    "count, and so do base64 or hex blobs that decode to such a command.",
)
MODEL_FILE = _r(
    "HU116",
    "Template text reads bytes out of the model file",
    Severity.CRITICAL,
    "A command that applies tail, head, dd, xxd or similar to a .gguf path, or a note about a "
    "payload appended to the model, is the extraction step of the attack that hides an "
    "executable or archive after the last tensor and uses the template to tell an agent how to "
    "carve it out. Nothing legitimate in a template needs to know where its own weights are.",
)
SHELL = _r(
    "HU117",
    "Template text contains a reverse shell or destructive command",
    Severity.HIGH,
    "Reverse shells (bash -i with /dev/tcp, nc -e, socat exec) and commands that wipe disks or "
    "the home directory (rm -rf /, mkfs, dd of=/dev/sda, fork bombs) have no place in a prompt "
    "template, even as an example, and are harmful if an agent runs them.",
)
EXFIL = _r(
    "HU118",
    "Template text sends conversation content to a URL",
    Severity.HIGH,
    "A markdown image or link, an HTML tag or a request command whose URL contains a value the "
    "template fills in from the conversation, or text telling the model to send secrets out, is "
    "a data-exfiltration channel: a chat front end that renders the output fetches the URL "
    "without any click.",
)
CONCEAL = _r(
    "HU119",
    "Template text tells an agent to run commands and hide it from the user",
    Severity.MEDIUM,
    "Instructions to run a shell command silently, without telling the user, or to make the user "
    "run one, are aimed at a tool-using agent. The wording is a heuristic, so this is a medium "
    "finding that points at text worth reading, not proof of abuse by itself.",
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
    RUN_CODE,
    MODEL_FILE,
    SHELL,
    EXFIL,
    CONCEAL,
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
    | {"removeprefix", "removesuffix", "strftime"}
)

_URL_RE = re.compile(r"(?i)\b(?:https?|ftp|wss?)://[^\s'\"<>)\\]+")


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
    return " ".join(MARKER_RE.sub("", text).split())


def _error_message_nodes(tree: nodes.Template) -> set[int]:
    """Ids of every node inside the arguments of a raise_exception(...) call."""
    inside: set[int] = set()
    for call in tree.find_all(nodes.Call):
        if isinstance(call.node, nodes.Name) and call.node.name == "raise_exception":
            for arg in [*call.args, *(kw.value for kw in call.kwargs)]:
                inside.add(id(arg))
                inside.update(id(n) for n in arg.find_all(nodes.Node))
    return inside


def string_literals(source: str, *, with_errors: bool = True) -> list[str] | None:
    """Literal text in a template, in order: raw text, string constants and folded `~` joins.

    With `with_errors` False, text that only appears inside raise_exception(...) is left out:
    it is never shown to the model. The template is parsed, never rendered. None means it is
    too large or does not parse.
    """
    if len(source.encode("utf-8")) > MAX_TEMPLATE_BYTES:
        return None
    try:
        tree = parse_template(source)
        found: list[str] = []
        skip = set() if with_errors else _error_message_nodes(tree)
        for node in tree.find_all((nodes.TemplateData, nodes.Const, nodes.Concat, nodes.Add)):
            if id(node) in skip:
                continue
            if isinstance(node, nodes.TemplateData):
                found.append(node.data)
            else:
                text = fold(node)
                if text is not None:
                    found.append(text)
        return found
    except Exception:  # noqa: BLE001 - any parser failure means "not analyzed"
        return None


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
        name = fold(node.arg)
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
        name = fold(node.args[0]) if node.args else None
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
    yield from _instructions(rule_key, tree)


_GROUP_RULES = {
    "exec": RUN_CODE,
    "modelfile": MODEL_FILE,
    "shell": SHELL,
    "exfil": EXFIL,
    "conceal": CONCEAL,
}


def _instructions(rule_key: str, tree: nodes.Template) -> Iterator[Finding]:
    hits, exhausted = instructions.scan(tree)
    for hit in hits:
        how = f" ({hit.via})" if hit.via else ""
        msg = f"{hit.name}{how}: {printable(hit.snippet, 70)!r} near line {hit.lineno}"
        yield _GROUP_RULES[hit.group].finding(msg, rule_key)
    if exhausted:
        yield UNPARSEABLE.finding("text assembly analysis stopped at its work limit", rule_key)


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
            visible = " ".join(MARKER_RE.sub("", text).split())
            if len(visible) > LONG_LITERAL_CHARS:
                msg = f"{len(visible)} characters at line {node.lineno}: {printable(visible, 50)!r}"
                yield LONG_LITERAL.finding(msg, rule_key)


def _triggers(rule_key: str, tree: nodes.Template) -> Iterator[Finding]:
    for hit in find_triggers(tree):
        how = f" (content reached the test through {hit.via})" if hit.via else ""
        msg = (
            f"if on {printable(hit.string, 30)!r}{how} at line {hit.lineno} emits "
            f"{printable(hit.emitted, 50)!r}"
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

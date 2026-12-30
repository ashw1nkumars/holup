"""Rules about the runtimes that load a GGUF file.

Two kinds. HU901 to HU903 are about the program: a llama.cpp or Ollama version with a known GGUF
parser advisory, or one whose version could not be read. They run from `holup runtimes` and
`holup guard`, not from a scan, because a scan looks at a file and not at the machine.

HU904 to HU906 are about the file: a chat template construct or an architecture name that
llama.cpp, at the commit recorded in `data/llamacpp_compat.json`, does not accept. Those run in
every scan. Only constructs read out of that commit's source are reported. Nothing is rendered.
"""

import json
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources

from jinja2 import nodes

from holup.findings import Finding, Rule, Severity
from holup.gguf import GGUFFile
from holup.rules.template import (
    _ENV,
    GADGET_ATTRS,
    GADGET_NAMES,
    extract_templates,
    parse_template,
)
from holup.textutil import printable

CAT = "runtime"
COMPAT_FILE = "llamacpp_compat.json"


def _r(rule_id: str, title: str, severity: Severity, rationale: str) -> Rule:
    return Rule(rule_id, title, severity, CAT, rationale)


LLAMACPP_ADVISORY = _r(
    "HU901",
    "llama.cpp version has a known GGUF parser advisory",
    Severity.HIGH,
    "The llama.cpp build found on this machine, or named by the command `guard` wraps, is older "
    "than the build that fixed a published vulnerability in how llama.cpp reads GGUF files "
    "(CVE or GitHub security advisory). A crafted model can crash the loader or corrupt "
    "memory, so a clean scan does not make an old runtime safe. The finding names each "
    "advisory, the build that fixed it and the primary source. The severity is the advisory's.",
)
OLLAMA_ADVISORY = _r(
    "HU902",
    "Ollama version has a known GGUF loader advisory",
    Severity.HIGH,
    "The Ollama version found on this machine, or named by the command `guard` wraps, is "
    "affected by a published vulnerability in how Ollama reads GGUF files when a model is "
    "created or pulled. Some entries have no fixed version recorded; update to the latest "
    "release. The severity is the advisory's.",
)
VERSION_UNKNOWN = _r(
    "HU903",
    "Runtime version could not be determined",
    Severity.INFO,
    "holup ran the program's version flag, with a short timeout, and could not read a version "
    "from what it printed (or it did not answer). Advisories cannot be matched, so no claim is "
    "made either way. This is visibility, not a verdict.",
)
TEMPLATE_SYNTAX = _r(
    "HU904",
    "Chat template uses syntax llama.cpp's template engine cannot parse",
    Severity.MEDIUM,
    "llama.cpp has its own Jinja engine (common/jinja). It parses set, if, for, macro, call, "
    "filter, break and continue, and nothing else: no do, with, block, extends, include, "
    "import, autoescape or raw, no `**`, no recursive loops. A template that uses one fails to "
    "parse, so llama-server --jinja refuses to start with it, and Ollama is unaffected because "
    "it uses another engine. Only constructs confirmed in the engine's source at the commit "
    "recorded in the finding are reported.",
)
TEMPLATE_BUILTIN = _r(
    "HU905",
    "Chat template uses a filter, test, method or function llama.cpp's engine lacks",
    Severity.LOW,
    "The template calls a filter, `is` test, method or global function that no value type in "
    "llama.cpp's template engine provides, such as the escape filter or str.find. It parses, "
    "and fails with an error the first time a request reaches it, or silently renders "
    "something else for an undefined value. Low because the construct may sit in a branch that "
    "is never taken. Only names missing from the engine's source at the commit recorded in the "
    "finding are reported.",
)
ARCHITECTURE_UNKNOWN = _r(
    "HU906",
    "Architecture is not one llama.cpp knows",
    Severity.INFO,
    "general.architecture names an architecture that is not in llama.cpp's table at the commit "
    "recorded in the finding. A llama.cpp build from before the architecture was added, or "
    "from after it was removed, refuses to load the file; files meant for other tools that "
    "use GGUF (image models, for example) show up here too. Information only: a newer llama.cpp "
    "may know it.",
)

RULES = (
    LLAMACPP_ADVISORY,
    OLLAMA_ADVISORY,
    VERSION_UNKNOWN,
    TEMPLATE_SYNTAX,
    TEMPLATE_BUILTIN,
    ARCHITECTURE_UNKNOWN,
)


class CompatError(ValueError):
    """The compatibility table is not the shape this code expects."""


@dataclass(frozen=True)
class Compat:
    commit: str
    tag: str
    generated: str
    statements: frozenset[str]
    filters: frozenset[str]
    filter_aliases: dict[str, str]
    tolerated: frozenset[str]
    tests: frozenset[str]
    globals: frozenset[str]
    loop_attributes: frozenset[str]
    architectures: frozenset[str]

    @property
    def pinned(self) -> str:
        return f"llama.cpp {self.tag} ({self.commit[:9]})"


def parse_compat(document: object) -> Compat:
    if not isinstance(document, dict) or document.get("format") != 1:
        raise CompatError("not a holup llama.cpp compatibility table")

    def names(key: str) -> frozenset[str]:
        value = document.get(key)
        if not isinstance(value, list) or not value or not all(isinstance(v, str) for v in value):
            raise CompatError(f"the compatibility table has no usable {key!r}")
        return frozenset(value)

    aliases = document.get("filter_aliases")
    if not isinstance(aliases, dict):
        raise CompatError("the compatibility table has no filter_aliases")
    tolerated = document.get("tolerated")
    if not isinstance(tolerated, dict):
        raise CompatError("the compatibility table has no tolerated names")
    commit, tag = document.get("commit"), document.get("tag")
    if not isinstance(commit, str) or not isinstance(tag, str):
        raise CompatError("the compatibility table does not say which commit it was read at")
    return Compat(
        commit,
        tag,
        str(document.get("generated", "")),
        names("statements"),
        names("filters"),
        {str(k): str(v) for k, v in aliases.items()},
        frozenset(str(k) for k in tolerated),
        names("tests"),
        names("globals"),
        names("loop_attributes"),
        names("architectures"),
    )


@lru_cache(maxsize=1)
def load_compat() -> Compat:
    body = resources.files("holup").joinpath("data", COMPAT_FILE).read_text(encoding="utf-8")
    return parse_compat(json.loads(body))


# Jinja tags the engine has no parser for, by the AST node holup sees and the tag's name.
_TAGS: tuple[tuple[type[nodes.Node], str], ...] = (
    (nodes.ExprStmt, "do"),
    (nodes.With, "with"),
    (nodes.Block, "block"),
    (nodes.Extends, "extends"),
    (nodes.Include, "include"),
    (nodes.Import, "import"),
    (nodes.FromImport, "from"),
    (nodes.ScopedEvalContextModifier, "autoescape"),
)


def _syntax(tree: nodes.Template, source: str, compat: Compat) -> list[tuple[str, int]]:
    """(what, line) for each construct the engine's parser rejects, one per distinct what."""
    found: list[tuple[str, int]] = []
    for node_type, tag in _TAGS:
        if tag in compat.statements:
            continue
        found += [(f"{{% {tag} %}}", n.lineno) for n in tree.find_all(node_type)]
    if "raw" not in compat.statements:
        found += [
            ("{% raw %}", lineno) for lineno, kind, _ in _ENV.lex(source) if kind == "raw_begin"
        ]
    found += [("the ** operator", n.lineno) for n in tree.find_all(nodes.Pow)]
    found += [("a recursive for loop", n.lineno) for n in tree.find_all(nodes.For) if n.recursive]
    return found


def _bound_names(tree: nodes.Template) -> frozenset[str]:
    """Names the template itself binds: macros, assignments, loop and macro parameters."""
    bound = {m.name for m in tree.find_all(nodes.Macro)}
    bound |= {n.name for n in tree.find_all(nodes.Name) if n.ctx in ("store", "param")}
    bound |= {i.target for i in tree.find_all(nodes.Import)}
    for imp in tree.find_all(nodes.FromImport):
        bound.update(n if isinstance(n, str) else n[1] for n in imp.names)
    return frozenset(bound)


def _probed(tree: nodes.Template) -> frozenset[str]:
    """Names the template tests with `is defined` and the like before it uses them: feature
    detection, which the engine answers with undefined, so the guarded code is not reached."""
    probes = {"defined", "undefined", "none", "callable"}
    probed: set[str] = set()
    for node in tree.find_all(nodes.Test):
        if node.name in probes and isinstance(node.node, nodes.Getattr | nodes.Name):
            probed.add(node.node.attr if isinstance(node.node, nodes.Getattr) else node.node.name)
    return frozenset(probed)


def _builtins(tree: nodes.Template, compat: Compat) -> list[tuple[str, int]]:
    """(what, line) for each filter, test, method or function the engine does not provide."""
    found: list[tuple[str, int]] = []
    probed = _probed(tree)
    known = compat.filters | compat.tolerated | probed
    for node in tree.find_all(nodes.Filter):
        name = compat.filter_aliases.get(node.name, node.name)
        if name not in known:
            found.append((f"the {node.name} filter", node.lineno))
    for node in tree.find_all(nodes.Test):
        if node.name not in compat.tests:
            found.append((f"the {node.name!r} test", node.lineno))
    bound = _bound_names(tree)
    has_call_block = any(True for _ in tree.find_all(nodes.CallBlock))
    for node in tree.find_all(nodes.Call):
        func = node.node
        if isinstance(func, nodes.Name):
            if func.name == "loop":
                if "loop" not in bound:
                    found.append(("a recursive loop(...) call", node.lineno))
            elif func.name not in compat.globals | bound | probed | GADGET_NAMES and not (
                func.name == "caller" and has_call_block
            ):
                found.append((f"the function {func.name}()", node.lineno))
        elif isinstance(func, nodes.Getattr):
            owner = func.node
            if isinstance(owner, nodes.Name) and owner.name == "loop" and "loop" not in bound:
                if func.attr not in compat.loop_attributes:
                    found.append((f"loop.{func.attr}()", node.lineno))
            elif func.attr not in known | GADGET_ATTRS:
                found.append((f"the method .{func.attr}()", node.lineno))
    return found


def analyze_compat(key: str, source: str, compat: Compat | None = None) -> list[Finding]:
    """HU904 and HU905 findings for one chat template. A template that does not parse is
    HU107's business, not this one's."""
    compat = compat or load_compat()
    try:
        tree = parse_template(source)
    except Exception:  # noqa: BLE001 - any parser failure means "not analyzed"
        return []
    out: list[Finding] = []
    for rule, items, effect in (
        (TEMPLATE_SYNTAX, _syntax(tree, source, compat), "it does not parse there"),
        (TEMPLATE_BUILTIN, _builtins(tree, compat), "it fails there when the line is reached"),
    ):
        seen: set[str] = set()
        for what, lineno in sorted(items, key=lambda item: item[1]):
            if what in seen:
                continue
            seen.add(what)
            msg = f"{printable(what, 60)} at line {lineno}: {effect} ({compat.pinned})"
            out.append(rule.finding(msg, key))
    return out


def _architecture(gguf: GGUFFile, compat: Compat) -> list[Finding]:
    arch = gguf.get("general.architecture")
    kind = gguf.get("general.type")
    if not isinstance(arch, str) or not arch or (kind not in (None, "model")):
        return []
    if arch in compat.architectures:
        return []
    if any(e.key.startswith("clip.") for e in gguf.metadata):
        return []  # a projector: llama.cpp's multimodal loader does not look at the architecture
    msg = f"{printable(arch, 60)!r} is not in the table of {compat.pinned}"
    return [ARCHITECTURE_UNKNOWN.finding(msg, "general.architecture")]


def check(gguf: GGUFFile) -> list[Finding]:
    compat = load_compat()
    findings = _architecture(gguf, compat)
    for key, source, offset in extract_templates(gguf):
        findings += [
            Finding(f.rule_id, f.severity, f.category, f.message, f.location, offset)
            for f in analyze_compat(key, source, compat)
        ]
    return findings

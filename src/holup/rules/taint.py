"""Follow message content through a chat template, for rule HU111.

The template is only parsed. Message content is a taint source; assignments, loops, macro
arguments, filters and methods carry it along; a comparison of a tainted value with a constant
string is a sink. A branch that tests a sink and then writes literal text of its own is a trigger.

The analysis is flow-insensitive: a name that is tainted anywhere in its scope stays tainted. It
iterates to a fixpoint under hard caps on rounds and on work, so a hostile template cannot make
it slow. Nothing is rendered or evaluated.
"""

import re
from collections.abc import Iterator
from dataclasses import dataclass, field

from jinja2 import nodes

CONTENT_NAMES = frozenset({"content", "text", "prompt", "query", "user_content", "user_message"})
CONTENT_KEYS = frozenset({"content", "text"})
TEST_METHODS = frozenset({"startswith", "endswith", "find", "rfind", "count", "index"})
MARKER_RE = re.compile(
    r"<[|\uff5c][^>]{0,60}[|\uff5c]>|<[/!]?[A-Za-z_][^>\s]{0,40}>|\[/?[A-Z_]{2,20}\]"
)

MIN_TRIGGER_CHARS = 3
EMITTED_LITERAL_CHARS = 20
MAX_ROUNDS = 10
MAX_STEPS = 400_000
MAX_MACRO_DEPTH = 3

# Filters and methods whose result is a number or a flag, not text derived from the content.
SCALAR_FILTERS = frozenset({"length", "count", "int", "float", "bool", "random"})
SCALAR_METHODS = frozenset(TEST_METHODS | {"isdigit", "isalpha", "isspace", "isupper", "islower"})
MUTATORS = frozenset({"append", "extend", "update", "insert", "add", "setdefault"})
EQUAL_TESTS = frozenset({"equalto", "eq", "==", "sameas", "ne", "!=", "in", "startingwith"})
NEGATIVE_TESTS = frozenset({"ne", "!="})
COMPARE_OPS = {"eq": False, "ne": True, "in": False, "notin": True}
PLAIN_CALLS = frozenset({"dict", "list", "tuple", "set", "string", "reverse", "sort"})


def subtree(node: nodes.Node, kind: type | tuple[type, ...]) -> Iterator[nodes.Node]:
    """Like find_all, but the node itself counts."""
    if isinstance(node, kind):
        yield node
    yield from node.find_all(kind)


def fold(node: nodes.Node) -> str | None:
    """Fold string constants joined with ~ or +. Anything else is unknown."""
    if isinstance(node, nodes.Const):
        return node.value if isinstance(node.value, str) else None
    if isinstance(node, nodes.Concat):
        parts = [fold(n) for n in node.nodes]
        return None if None in parts else "".join(parts)  # type: ignore[arg-type]
    if isinstance(node, nodes.Add):
        left, right = fold(node.left), fold(node.right)
        return left + right if left is not None and right is not None else None
    return None


def mentions_content(expr: nodes.Node) -> bool:
    """True when the expression names the message content directly."""
    for sub in subtree(expr, nodes.Node):
        if isinstance(sub, nodes.Name) and sub.name in CONTENT_NAMES:
            return True
        if isinstance(sub, nodes.Getattr) and sub.attr in CONTENT_KEYS:
            return True
        if isinstance(sub, nodes.Getitem) and fold(sub.arg) in CONTENT_KEYS:
            return True
    return False


def _constants(expr: nodes.Node) -> list[str]:
    """Constant strings an expression stands for: one string, or the items of a literal list."""
    if isinstance(expr, nodes.List | nodes.Tuple):
        items = [fold(i) for i in expr.items]
        return [i for i in items if i is not None and len(i) >= MIN_TRIGGER_CHARS]
    text = fold(expr)
    return [text] if text is not None and len(text) >= MIN_TRIGGER_CHARS else []


@dataclass(frozen=True)
class Trigger:
    lineno: int
    string: str
    via: str  # how the content reached the test; empty when it is named directly
    emitted: str


@dataclass
class _Sink:
    text: str
    via: str
    negated: bool


@dataclass
class _Scope:
    parent: "_Scope | None" = None
    declared: set[str] = field(default_factory=set)
    tainted: dict[str, str] = field(default_factory=dict)  # name -> kind of binding

    def lookup(self, name: str) -> str | None:
        scope: _Scope | None = self
        while scope is not None:
            if name in scope.tainted:
                return f"{scope.tainted[name]} {name!r}"
            if name in scope.declared:
                return None
            scope = scope.parent
        return None


class _OutOfSteps(Exception):
    pass


class _Taint:
    def __init__(self, tree: nodes.Template) -> None:
        self.macros: dict[str, list[nodes.Macro]] = {}
        for macro in tree.find_all(nodes.Macro):
            self.macros.setdefault(macro.name, []).append(macro)
        self.root = _Scope()
        self.scopes: dict[int, _Scope] = {}
        self.namespaces: set[str] = set()  # "ns.attr" keys that hold content
        self.returns: dict[str, str] = {}  # macro name -> how content shows in its output
        self.changed = False
        self.steps = 0
        self.found: list[Trigger] | None = None
        self.macro_stack: list[str] = []

    def scope_for(self, node: nodes.Node, parent: _Scope) -> _Scope:
        return self.scopes.setdefault(id(node), _Scope(parent))

    def _step(self) -> None:
        self.steps += 1
        if self.steps > MAX_STEPS:
            raise _OutOfSteps

    def taint(self, scope: _Scope, name: str, kind: str) -> None:
        scope.declared.add(name)
        if name not in scope.tainted:
            scope.tainted[name] = kind
            self.changed = True

    def taint_namespace(self, key: str) -> None:
        if key not in self.namespaces:
            self.namespaces.add(key)
            self.changed = True

    # expressions: None means untainted, "" means named directly, else how it was reached

    def expr(self, e: nodes.Node | None, sc: _Scope) -> str | None:
        if e is None:
            return None
        self._step()
        if isinstance(e, nodes.Name):
            if e.name in CONTENT_NAMES:
                return ""
            return sc.lookup(e.name)
        if isinstance(e, nodes.Getattr):
            return self._getattr(e, sc)
        if isinstance(e, nodes.Getitem):
            base = self.expr(e.node, sc)
            key = fold(e.arg)
            if key is not None:
                return (base or "") if key in CONTENT_KEYS else None
            return base
        if isinstance(e, nodes.Filter):
            return self._filter(e, sc)
        if isinstance(e, nodes.Call):
            return self._call(e, sc)
        if isinstance(e, nodes.CondExpr):
            return self._first(sc, e.expr1, e.expr2)
        if isinstance(e, nodes.Concat):
            return self._first(sc, *e.nodes)
        if isinstance(e, nodes.BinExpr):
            return self._first(sc, e.left, e.right)
        if isinstance(e, nodes.List | nodes.Tuple):
            return self._first(sc, *e.items)
        if isinstance(e, nodes.Dict):
            return self._first(sc, *(p.value for p in e.items))
        if isinstance(e, nodes.UnaryExpr) and not isinstance(e, nodes.Not):
            return self.expr(e.node, sc)
        if isinstance(e, nodes.MarkSafe | nodes.MarkSafeIfAutoescape):
            return self.expr(e.expr, sc)
        return None

    def _first(self, sc: _Scope, *items: nodes.Node | None) -> str | None:
        for item in items:
            via = self.expr(item, sc)
            if via is not None:
                return via
        return None

    def _getattr(self, e: nodes.Getattr, sc: _Scope) -> str | None:
        if isinstance(e.node, nodes.Name) and f"{e.node.name}.{e.attr}" in self.namespaces:
            return f"namespace attribute '{e.node.name}.{e.attr}'"
        base = self.expr(e.node, sc)
        return (base or "") if e.attr in CONTENT_KEYS else None

    def _filter(self, e: nodes.Filter, sc: _Scope) -> str | None:
        if e.name == "map":
            for kw in e.kwargs:
                if kw.key == "attribute" and fold(kw.value) in CONTENT_KEYS:
                    return ""
            if e.args and fold(e.args[0]) in CONTENT_KEYS:
                return ""
        if e.name in SCALAR_FILTERS:
            return None
        return self._first(sc, e.node, *e.args, *(k.value for k in e.kwargs))

    def _call(self, e: nodes.Call, sc: _Scope) -> str | None:
        func = e.node
        args = [*e.args, *(k.value for k in e.kwargs), e.dyn_args, e.dyn_kwargs]
        if isinstance(func, nodes.Name):
            if func.name in self.macros:
                bound = self._bind(func.name, e, sc)
                known = bound is not None or func.name in self.returns
                return f"macro {func.name!r}" if known else None
            if func.name == "namespace":
                return None
            return self._first(sc, *args) if func.name in PLAIN_CALLS else None
        if isinstance(func, nodes.Getattr):
            method = func.attr
            if method == "get" and e.args and fold(e.args[0]) in CONTENT_KEYS:
                return ""
            if method in SCALAR_METHODS or method in MUTATORS:
                return None
            base = self.expr(func.node, sc)
            return base if base is not None else self._first(sc, *args)
        return None

    def _bind(self, name: str, call: nodes.Call, sc: _Scope) -> str | None:
        """Taint macro parameters from a call. Returns the first tainted argument's origin."""
        first: str | None = None
        dyn = self._first(sc, call.dyn_args, call.dyn_kwargs)
        for macro in self.macros[name]:
            inner = self.scope_for(macro, self.root)
            params = [a.name for a in macro.args]
            pairs = list(zip(params, call.args, strict=False))
            pairs += [(k.key, k.value) for k in call.kwargs if k.key in params]
            for param, arg in pairs:
                via = self.expr(arg, sc)
                if via is not None:
                    first = first if first is not None else via
                    self.taint(inner, param, "macro parameter")
            if dyn is not None:
                first = first if first is not None else dyn
                for param in params:
                    self.taint(inner, param, "macro parameter")
        return first

    # statements

    def stmts(self, body: list[nodes.Node], sc: _Scope) -> str | None:
        """Walk statements. Returns how content shows in what they output, if it does."""
        out: str | None = None
        for stmt in body:
            via = self.stmt(stmt, sc)
            if via is not None and out is None:
                out = via
        return out

    def stmt(self, st: nodes.Node, sc: _Scope) -> str | None:  # noqa: C901 - one case per node
        self._step()
        if isinstance(st, nodes.Output):
            out = None
            for n in st.nodes:
                self.check_inline(n, sc)
                via = self.expr(n, sc)
                self.mutate(n, sc)
                out = out if out is not None else via
            return out
        if isinstance(st, nodes.Assign):
            self.check_inline(st.node, sc)
            self.mutate(st.node, sc)
            self.assign(st.target, self.expr(st.node, sc), sc, st.node)
            return None
        if isinstance(st, nodes.AssignBlock):
            via = self.stmts(st.body, sc)
            self.assign(st.target, via, sc, None)
            return None
        if isinstance(st, nodes.ExprStmt):
            self.check_inline(st.node, sc)
            self.mutate(st.node, sc)
            self.expr(st.node, sc)
            return None
        if isinstance(st, nodes.If):
            return self.if_stmt(st, sc)
        if isinstance(st, nodes.For):
            return self.for_stmt(st, sc)
        if isinstance(st, nodes.Macro):
            self.macro(st)
            return None
        if isinstance(st, nodes.CallBlock):
            self.check_inline(st.call, sc)
            self.expr(st.call, sc)
            inner = self.scope_for(st, sc)
            for arg in st.args:
                inner.declared.add(arg.name)
            return self.stmts(st.body, inner)
        out = None
        inner = self.scope_for(st, sc) if isinstance(st, nodes.Scope | nodes.With) else sc
        if isinstance(st, nodes.With):
            for target, value in zip(st.targets, st.values, strict=False):
                self.assign(target, self.expr(value, sc), inner, value)
        for child in st.iter_child_nodes():
            if isinstance(child, nodes.Stmt):
                via = self.stmt(child, inner)
                out = out if out is not None else via
        return out

    def assign(
        self, target: nodes.Node, via: str | None, sc: _Scope, value: nodes.Node | None
    ) -> None:
        if isinstance(target, nodes.Name):
            sc.declared.add(target.name)
            if via is not None:
                self.taint(sc, target.name, "variable")
            if isinstance(value, nodes.Call) and getattr(value.node, "name", "") == "namespace":
                for kw in value.kwargs:
                    if self.expr(kw.value, sc) is not None:
                        self.taint_namespace(f"{target.name}.{kw.key}")
        elif isinstance(target, nodes.NSRef):
            if via is not None:
                self.taint_namespace(f"{target.name}.{target.attr}")
        elif isinstance(target, nodes.Tuple):
            for item in target.items:
                self.assign(item, via, sc, None)

    def mutate(self, e: nodes.Node, sc: _Scope) -> None:
        """x.append(content) and friends taint x."""
        for call in subtree(e, nodes.Call):
            assert isinstance(call, nodes.Call)
            func = call.node
            if not (isinstance(func, nodes.Getattr) and func.attr in MUTATORS):
                continue
            if self._first(sc, *call.args, *(k.value for k in call.kwargs)) is None:
                continue
            owner = func.node
            if isinstance(owner, nodes.Name):
                self.taint(sc, owner.name, "variable")
            elif isinstance(owner, nodes.Getattr) and isinstance(owner.node, nodes.Name):
                self.taint_namespace(f"{owner.node.name}.{owner.attr}")

    def macro(self, m: nodes.Macro) -> None:
        inner = self.scope_for(m, self.root)
        for arg in m.args:
            inner.declared.add(arg.name)
        defaults = m.defaults
        for arg, default in zip(m.args[len(m.args) - len(defaults) :], defaults, strict=False):
            if self.expr(default, self.root) is not None:
                self.taint(inner, arg.name, "macro parameter")
        via = self.stmts(m.body, inner)
        if via is not None and m.name not in self.returns:
            self.returns[m.name] = via
            self.changed = True

    def for_stmt(self, st: nodes.For, sc: _Scope) -> str | None:
        inner = self.scope_for(st, sc)
        via = self.expr(st.iter, sc)
        self.declare(st.target, inner, via is not None)
        if st.test is not None:
            self.check_inline(st.test, inner)
            if self.found is not None:
                self.report(st.test, st.body, st.lineno, inner, [])
        out = self.stmts(st.body, inner)
        self.stmts(st.else_, sc)
        return out

    def declare(self, target: nodes.Node, sc: _Scope, tainted: bool) -> None:
        if isinstance(target, nodes.Name):
            sc.declared.add(target.name)
            if tainted:
                self.taint(sc, target.name, "loop variable")
        elif isinstance(target, nodes.Tuple):
            for item in target.items:
                self.declare(item, sc, tainted)

    def if_stmt(self, st: nodes.If, sc: _Scope) -> str | None:
        self.check_inline(st.test, sc)
        self.expr(st.test, sc)
        if self.found is not None:
            self.report(st.test, st.body, st.lineno, sc, [*st.elif_, *st.else_])
        out = self.stmts(st.body, sc)
        for branch in st.elif_:
            via = self.if_stmt(branch, sc)
            out = out if out is not None else via
        via = self.stmts(st.else_, sc)
        return out if out is not None else via

    # sinks and findings

    def check_inline(self, e: nodes.Node, sc: _Scope) -> None:
        """Inline conditionals: `{{ 'text' if 'x' in content else '' }}`."""
        if self.found is None:
            return
        for cond in subtree(e, nodes.CondExpr):
            assert isinstance(cond, nodes.CondExpr)
            sinks = self.sinks(cond.test, sc)
            if not sinks:
                continue
            wanted = []
            if any(not s.negated for s in sinks):
                wanted.append(cond.expr1)
            if any(s.negated for s in sinks) and cond.expr2 is not None:
                wanted.append(cond.expr2)
            text = self.clean(["".join(self.literals(b, 0)) for b in wanted])
            self.record(cond.lineno, sinks, text)

    def report(
        self,
        test: nodes.Node,
        body: list[nodes.Node],
        lineno: int,
        sc: _Scope,
        else_: list[nodes.Node],
    ) -> None:
        sinks = self.sinks(test, sc)
        if not sinks:
            return
        # The branch that runs when the trigger is present: the body for a positive test, the
        # else side for a negated one. The other side is the default and says nothing.
        chunks: list[str] = []
        if any(not s.negated for s in sinks):
            chunks += self.emitted(body, 0)
        if any(s.negated for s in sinks):
            chunks += self.emitted(else_, 0)
        self.record(lineno, sinks, self.clean(chunks))

    def record(self, lineno: int, sinks: list[_Sink], emitted: str) -> None:
        if len(emitted) >= EMITTED_LITERAL_CHARS and self.found is not None:
            first = sinks[0]
            self.found.append(Trigger(lineno, first.text, first.via, emitted))

    @staticmethod
    def clean(chunks: list[str]) -> str:
        text = MARKER_RE.sub("", " ".join(chunks))
        return " ".join(text.split())

    def sinks(self, node: nodes.Node, sc: _Scope, negated: bool = False) -> list[_Sink]:
        self._step()
        found: list[_Sink] = []
        if isinstance(node, nodes.Not):
            return self.sinks(node.node, sc, not negated)
        if isinstance(node, nodes.Compare):
            sides = [node.expr, *(op.expr for op in node.ops)]
            for i, op in enumerate(node.ops):
                if op.op not in COMPARE_OPS:
                    continue
                neg = negated != COMPARE_OPS[op.op]
                for tainted, other in ((sides[i], sides[i + 1]), (sides[i + 1], sides[i])):
                    via = self.content_via(tainted, sc)
                    if via is not None:
                        found += [_Sink(s, via, neg) for s in _constants(other)]
        elif isinstance(node, nodes.Call):
            func = node.node
            if isinstance(func, nodes.Getattr) and func.attr in TEST_METHODS:
                via = self.content_via(func.node, sc)
                if via is not None:
                    for arg in node.args:
                        found += [_Sink(s, via, negated) for s in _constants(arg)]
        elif isinstance(node, nodes.Test) and node.name in EQUAL_TESTS:
            via = self.content_via(node.node, sc)
            if via is not None:
                neg = negated != (node.name in NEGATIVE_TESTS)
                for arg in node.args:
                    found += [_Sink(s, via, neg) for s in _constants(arg)]
        elif isinstance(node, nodes.Filter) and node.name in {
            "select",
            "reject",
            "selectattr",
            "rejectattr",
        }:
            found += self.select_sinks(node, sc, negated)
        for child in node.iter_child_nodes():
            found += self.sinks(child, sc, negated)
        return found

    def select_sinks(self, node: nodes.Filter, sc: _Scope, negated: bool) -> list[_Sink]:
        by_attr = node.name.endswith("attr")
        args = node.args
        via: str | None
        if by_attr:
            via = "" if args and fold(args[0]) in CONTENT_KEYS else None
            args = args[1:]
        else:
            via = self.content_via(node.node, sc)
        if via is None or not args:
            return []
        test = fold(args[0])
        if test not in EQUAL_TESTS:
            return []
        neg = negated != node.name.startswith("reject") != (test in NEGATIVE_TESTS)
        return [_Sink(s, via, neg) for arg in args[1:] for s in _constants(arg)]

    def content_via(self, e: nodes.Node, sc: _Scope) -> str | None:
        via = self.expr(e, sc)
        if via is None and mentions_content(e):
            return ""
        return via

    # text a branch writes

    def emitted(self, body: list[nodes.Node], depth: int) -> list[str]:
        chunks: list[str] = []
        for st in body:
            self._step()
            if isinstance(st, nodes.TemplateData):
                chunks.append(st.data)
            elif isinstance(st, nodes.Output):
                for n in st.nodes:
                    if isinstance(n, nodes.TemplateData):
                        chunks.append(n.data)
                    else:
                        chunks.append("".join(self.literals(n, depth)))
            elif isinstance(st, nodes.If):
                chunks += self.emitted(st.body, depth)
                for branch in st.elif_:
                    chunks += self.emitted([branch], depth)
                chunks += self.emitted(st.else_, depth)
            elif isinstance(st, nodes.For):
                chunks += self.emitted(st.body, depth) + self.emitted(st.else_, depth)
            elif isinstance(st, nodes.Scope | nodes.With | nodes.FilterBlock | nodes.CallBlock):
                chunks += self.emitted(st.body, depth)
        return chunks

    def literals(self, e: nodes.Node | None, depth: int) -> list[str]:
        """Constant text an output expression can write. Calls to raise_exception write none."""
        if e is None:
            return []
        if isinstance(e, nodes.Const):
            return [e.value] if isinstance(e.value, str) else []
        if isinstance(e, nodes.Concat):
            return [p for n in e.nodes for p in self.literals(n, depth)]
        if isinstance(e, nodes.Add):
            return self.literals(e.left, depth) + self.literals(e.right, depth)
        if isinstance(e, nodes.CondExpr):
            return self.literals(e.expr1, depth) + self.literals(e.expr2, depth)
        if isinstance(e, nodes.Filter):
            return self.literals(e.node, depth)
        if isinstance(e, nodes.Call) and isinstance(e.node, nodes.Name):
            name = e.node.name
            if name in self.macros and depth < MAX_MACRO_DEPTH and name not in self.macro_stack:
                self.macro_stack.append(name)
                try:
                    parts = [p for n in e.args for p in self.literals(n, depth)]
                    for macro in self.macros[name]:
                        parts += self.emitted(macro.body, depth + 1)
                    return parts
                finally:
                    self.macro_stack.pop()
        return []


@dataclass(frozen=True)
class Analysis:
    triggers: list[Trigger]
    rounds: int  # fixpoint rounds run
    steps: int  # most evaluation steps either phase used
    exhausted: bool  # the step cap stopped a phase early


def analyze(tree: nodes.Template) -> Analysis:
    """Run the analysis and report how much work it did."""
    taint = _Taint(tree)
    rounds = 0
    exhausted = False
    try:
        for _ in range(MAX_ROUNDS):
            rounds += 1
            taint.changed = False
            taint.stmts(tree.body, taint.root)
            if not taint.changed:
                break
    except _OutOfSteps:
        exhausted = True
    steps = taint.steps
    taint.steps = 0
    taint.found = []
    try:
        taint.stmts(tree.body, taint.root)
    except _OutOfSteps:
        exhausted = True
    return Analysis(taint.found, rounds, max(steps, taint.steps), exhausted)


def find_triggers(tree: nodes.Template) -> list[Trigger]:
    """Branches that test message content against a constant and then write literal text."""
    return analyze(tree).triggers

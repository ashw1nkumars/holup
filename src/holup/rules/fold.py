"""Constant folding and symbolic output for chat templates.

The template is only parsed. `Folder` walks the tree with a small evaluator that knows string
building (`~`, `+`, `%`, `*`, join, replace, reverse, slices, format, case filters, macros,
namespaces, set blocks, loops over constant lists) and treats everything else, such as message
content or the date, as an unknown hole. It records the text the template can write, so rules can
look at what a model or an agent would be shown after the pieces are put together.

Branches are all followed and their variable bindings are merged as alternatives; a hard step cap
and caps on alternatives and string length keep a hostile template cheap. Nothing is rendered
with Jinja and no template code runs.
"""

from dataclasses import dataclass, field

from jinja2 import nodes

HOLE = "\ue000"  # stands for any value the template cannot know
MAX_ALTS = 6
MAX_STR = 50_000
MAX_STEPS = 150_000
MAX_UNROLL = 64
MAX_DEPTH = 4
MAX_RANGE = 256
MIN_PIECE = 6


class OutOfSteps(Exception):
    pass


@dataclass
class Namespace:
    attrs: dict[str, list] = field(default_factory=dict)


@dataclass(frozen=True)
class Segment:
    alts: tuple[str, ...]
    lineno: int


Env = dict[str, list]


def _dedupe(values: list) -> list:
    out: list = []
    for v in values:
        if not any(type(v) is type(o) and v == o for o in out):
            out.append(v)
        if len(out) >= MAX_ALTS:
            break
    return out or [HOLE]


def _text(value: object) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "True" if value else "False"
    if value is None:
        return ""
    if isinstance(value, int | float):
        return str(value)
    return HOLE


def _product(parts: list[list]) -> list[tuple]:
    combos: list[tuple] = [()]
    for alts in parts:
        combos = [(*c, a) for c in combos for a in alts][:MAX_ALTS]
    return combos


def _format(template: str, args: list, kwargs: dict) -> str:
    out, i, auto = [], 0, 0
    while i < len(template):
        ch = template[i]
        if ch == "{" and template[i : i + 2] == "{{":
            out.append("{")
            i += 2
        elif ch == "}" and template[i : i + 2] == "}}":
            out.append("}")
            i += 2
        elif ch == "{":
            end = template.find("}", i)
            if end < 0:
                return HOLE
            field_name = template[i + 1 : end].split(":")[0].split("!")[0]
            if field_name == "":
                value = args[auto] if auto < len(args) else HOLE
                auto += 1
            elif field_name.isdigit():
                value = args[int(field_name)] if int(field_name) < len(args) else HOLE
            else:
                value = kwargs.get(field_name, HOLE)
            out.append(_text(value))
            i = end + 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _percent(template: str, arg: object) -> str:
    items = list(arg) if isinstance(arg, tuple | list) else [arg]
    out, i, used = [], 0, 0
    while i < len(template):
        if template[i] != "%":
            out.append(template[i])
            i += 1
            continue
        spec = template[i + 1 : i + 2]
        if spec == "%":
            out.append("%")
        elif spec in "sdr" and spec:
            out.append(_text(items[used]) if used < len(items) else HOLE)
            used += 1
        else:
            return HOLE
        i += 2
    return "".join(out)


def _clone(value: object, memo: dict[int, object]) -> object:
    """Copy mutable template values, keeping aliases that point at one object."""
    if isinstance(value, str | int | float | bool | None):
        return value
    seen = memo.get(id(value))
    if seen is not None:
        return seen
    clone: object
    if isinstance(value, list):
        clone = []
        memo[id(value)] = clone
        clone.extend(_clone(v, memo) for v in value)
    elif isinstance(value, tuple):
        clone = tuple(_clone(v, memo) for v in value)
    elif isinstance(value, dict):
        clone = {}
        memo[id(value)] = clone
        clone.update({k: _clone(v, memo) for k, v in value.items()})
    elif isinstance(value, Namespace):
        clone = Namespace()
        memo[id(value)] = clone
        clone.attrs = {k: [_clone(v, memo) for v in vs] for k, vs in value.attrs.items()}
    else:
        clone = value
    return clone


def _canon(value: object) -> object:
    """A cache key part: values that hold an unknown piece all look alike."""
    if isinstance(value, str):
        return HOLE if HOLE in value else value
    if isinstance(value, list | tuple):
        return [_canon(v) for v in value]
    if isinstance(value, dict):
        return {k: _canon(v) for k, v in value.items()}
    if isinstance(value, Namespace):
        return {k: _canon(v) for k, v in value.attrs.items()}
    return value


class Folder:
    def __init__(self, tree: nodes.Template | None = None, max_steps: int = MAX_STEPS) -> None:
        self.macros: dict[str, nodes.Macro] = {}
        if tree is not None:
            for macro in tree.find_all(nodes.Macro):
                self.macros.setdefault(macro.name, macro)
        self.max_steps = max_steps
        self.steps = 0
        self.out: list[Segment] = []
        self.pieces: list[tuple[str, int]] = []
        self.called: set[str] = set()
        self.depth = 0
        self.cache: dict[tuple, list] = {}
        self.active: set[tuple] = set()
        self.callers: list[tuple[list[nodes.Node], Env]] = []

    def copy(self, env: Env) -> Env:
        self.steps += len(env) // 4
        self._step()
        memo: dict[int, object] = {}
        return {name: [_clone(v, memo) for v in alts] for name, alts in env.items()}

    def _step(self) -> None:
        self.steps += 1
        if self.steps > self.max_steps:
            raise OutOfSteps

    # expressions: each returns up to MAX_ALTS alternative values

    def ev(self, e: nodes.Node | None, env: Env) -> list:  # noqa: C901 - one case per node
        if e is None:
            return [""]
        self._step()
        if isinstance(e, nodes.Const):
            return [e.value]
        if isinstance(e, nodes.TemplateData):
            return [e.data]
        if isinstance(e, nodes.Name):
            return list(env.get(e.name, [HOLE]))
        if isinstance(e, nodes.Concat):
            combos = _product([self.ev(n, env) for n in e.nodes])
            return _dedupe([self._cap("".join(_text(v) for v in c)) for c in combos])
        if isinstance(e, nodes.CondExpr):
            return _dedupe(self.ev(e.expr1, env) + self.ev(e.expr2, env))
        if isinstance(e, nodes.And | nodes.Or):
            return _dedupe(self.ev(e.left, env) + self.ev(e.right, env))
        if isinstance(e, nodes.BinExpr):
            return self._binary(e, env)
        if isinstance(e, nodes.List | nodes.Tuple):
            made = list if isinstance(e, nodes.List) else tuple
            return _dedupe([made(c) for c in _product([self.ev(i, env) for i in e.items])])
        if isinstance(e, nodes.Dict):
            result = {}
            for pair in e.items:
                key, value = self.ev(pair.key, env)[0], self.ev(pair.value, env)[0]
                if isinstance(key, str | int):
                    result[key] = value
            return [result]
        if isinstance(e, nodes.Getattr):
            return self._getattr(e, env)
        if isinstance(e, nodes.Getitem):
            return self._getitem(e, env)
        if isinstance(e, nodes.Filter):
            return self._filter(e, env)
        if isinstance(e, nodes.Call):
            return self._call(e, env)
        if isinstance(e, nodes.MarkSafe | nodes.MarkSafeIfAutoescape):
            return self.ev(e.expr, env)
        if isinstance(e, nodes.Neg):
            return _dedupe([-v if isinstance(v, int) else HOLE for v in self.ev(e.node, env)])
        return [HOLE]

    @staticmethod
    def _cap(text: str) -> str:
        return text if len(text) <= MAX_STR else text[:MAX_STR]

    def _binary(self, e: nodes.BinExpr, env: Env) -> list:
        op = type(e)
        if op not in (nodes.Add, nodes.Sub, nodes.Mul, nodes.Mod):
            return [HOLE]
        out: list = []
        for a in self.ev(e.left, env):
            for b in self.ev(e.right, env):
                out.append(self._arith(op, a, b))
        return _dedupe(out)

    def _arith(self, op: type, a: object, b: object) -> object:  # noqa: C901
        if op is nodes.Add:
            if isinstance(a, str) and isinstance(b, str):
                return self._cap(a + b)
            if isinstance(a, list | tuple) and isinstance(b, type(a)):
                return a + b
            if isinstance(a, int) and isinstance(b, int):
                return a + b
        elif op is nodes.Sub and isinstance(a, int) and isinstance(b, int):
            return a - b
        elif op is nodes.Mul:
            if isinstance(a, str) and isinstance(b, int) and 0 <= b <= 200:
                return self._cap(a * b)
            if isinstance(a, int) and isinstance(b, int):
                return a * b
            if isinstance(a, list) and isinstance(b, int) and 0 <= b <= MAX_UNROLL:
                return a * b
        elif op is nodes.Mod and isinstance(a, str):
            return self._cap(_percent(a, b))
        return HOLE

    def _getattr(self, e: nodes.Getattr, env: Env) -> list:
        out: list = []
        for base in self.ev(e.node, env):
            if isinstance(base, Namespace):
                out += base.attrs.get(e.attr, [HOLE])
            elif isinstance(base, dict) and e.attr in base:
                out.append(base[e.attr])
            else:
                out.append(HOLE)
        return _dedupe(out)

    def _getitem(self, e: nodes.Getitem, env: Env) -> list:
        out: list = []
        for base in self.ev(e.node, env):
            if isinstance(e.arg, nodes.Slice):
                out.append(self._slice(base, e.arg, env))
                continue
            for key in self.ev(e.arg, env):
                out.append(self._index(base, key))
        return _dedupe(out)

    def _slice(self, base: object, sl: nodes.Slice, env: Env) -> object:
        if not isinstance(base, str | list | tuple):
            return HOLE
        bounds = [
            self.ev(x, env)[0] if x is not None else None for x in (sl.start, sl.stop, sl.step)
        ]
        if any(b is not None and not isinstance(b, int) for b in bounds):
            return HOLE
        try:
            return base[slice(*bounds)] if bounds[2] != 0 else HOLE
        except (ValueError, TypeError):
            return HOLE

    @staticmethod
    def _index(base: object, key: object) -> object:
        try:
            if isinstance(base, str | list | tuple) and isinstance(key, int):
                return base[key]
            if isinstance(base, dict) and isinstance(key, str | int):
                return base.get(key, HOLE)
            if isinstance(base, Namespace) and isinstance(key, str):
                return (base.attrs.get(key) or [HOLE])[0]
        except IndexError:
            pass
        return HOLE

    def _filter(self, e: nodes.Filter, env: Env) -> list:
        args = [self.ev(a, env)[0] for a in e.args]
        kwargs = {k.key: self.ev(k.value, env)[0] for k in e.kwargs}
        if e.node is None:
            return [HOLE]
        return _dedupe([self.apply(e.name, v, args, kwargs) for v in self.ev(e.node, env)])

    def apply(self, name: str, value: object, args: list, kwargs: dict) -> object:  # noqa: C901
        text = value if isinstance(value, str) else None
        if name in ("safe", "e", "escape", "trim_blocks", "forceescape"):
            return value
        if name in ("lower", "upper", "title", "capitalize") and text is not None:
            return getattr(text, name)()
        if name in ("trim", "striptags") and text is not None:
            return text.strip()
        if name == "string":
            return _text(value)
        pair = len(args) >= 2 and all(isinstance(a, str) for a in args[:2])
        if name == "replace" and text is not None and pair:
            return self._cap(text.replace(args[0], args[1]))
        if name == "reverse":
            return value[::-1] if isinstance(value, str | list | tuple) else HOLE
        if name == "list":
            if isinstance(value, str):
                return list(value[:MAX_RANGE])
            return list(value) if isinstance(value, list | tuple) else HOLE
        if name == "join" and isinstance(value, str | list | tuple):
            sep = args[0] if args and isinstance(args[0], str) else kwargs.get("d", "")
            return self._cap(_text(sep).join(_text(v) for v in value))
        if name in ("first", "last") and isinstance(value, str | list | tuple) and value:
            return value[0] if name == "first" else value[-1]
        if name == "format" and text is not None:
            return self._cap(_percent(text, tuple(args)))
        if name in ("d", "default") and value == HOLE and args:
            return args[0]
        if name == "map" and isinstance(value, list | tuple) and args and isinstance(args[0], str):
            return [self.apply(args[0], v, args[1:], {}) for v in value]
        if name in ("unique", "sort") and isinstance(value, list | tuple):
            return list(value)
        if name == "length" and isinstance(value, str | list | tuple | dict):
            return len(value)
        return HOLE

    def _call(self, e: nodes.Call, env: Env) -> list:  # noqa: C901
        func = e.node
        if isinstance(func, nodes.Name):
            return self._named_call(func.name, e, env)
        if isinstance(func, nodes.Getattr):
            return _dedupe([self._method(func.attr, b, e, env) for b in self.ev(func.node, env)])
        return [HOLE]

    def _named_call(self, name: str, e: nodes.Call, env: Env) -> list:
        if name == "namespace":
            ns = Namespace()
            for kw in e.kwargs:
                ns.attrs[kw.key] = self.ev(kw.value, env)
            return [ns]
        if name == "dict":
            return [{kw.key: self.ev(kw.value, env)[0] for kw in e.kwargs}]
        if name == "range":
            bounds = [self.ev(a, env)[0] for a in e.args]
            if bounds and all(isinstance(b, int) for b in bounds) and len(bounds) <= 3:
                try:
                    r = range(*bounds)
                    return [list(r[:MAX_RANGE])]
                except ValueError:
                    pass
            return [HOLE]
        if name == "caller" and self.callers and self.depth <= MAX_DEPTH:
            body, cenv = self.callers[-1]
            return self.capture(body, self.copy(cenv))
        if name in self.macros and name not in env:
            return self.macro_call(self.macros[name], e, env)
        return [HOLE]

    def _method(self, name: str, base: object, e: nodes.Call, env: Env) -> object:  # noqa: C901
        args = [self.ev(a, env)[0] for a in e.args]
        kwargs = {k.key: self.ev(k.value, env)[0] for k in e.kwargs}
        if isinstance(base, str):
            if name == "format":
                return self._cap(_format(base, args, kwargs))
            if name == "join" and args and isinstance(args[0], list | tuple):
                return self._cap(base.join(_text(v) for v in args[0]))
            if name == "replace" and len(args) >= 2 and all(isinstance(a, str) for a in args[:2]):
                return self._cap(base.replace(args[0], args[1]))
            if name in ("upper", "lower", "title", "capitalize", "strip", "lstrip", "rstrip"):
                return getattr(base, name)()
            if name in ("removeprefix", "removesuffix") and args and isinstance(args[0], str):
                return getattr(base, name)(args[0])
            if name in ("split", "rsplit", "splitlines"):
                sep = args[0] if args and isinstance(args[0], str) and args[0] else None
                return base.splitlines() if name == "splitlines" else base.split(sep)
        elif isinstance(base, list) and name in ("append", "extend") and args:
            if name == "append":
                base.append(args[0])
            elif isinstance(args[0], list | tuple):
                base.extend(args[0])
            return ""
        elif isinstance(base, dict) and name == "get" and args and isinstance(args[0], str | int):
            return base.get(args[0], args[1] if len(args) > 1 else "")
        elif isinstance(base, Namespace):
            return HOLE
        return HOLE

    def macro_call(self, macro: nodes.Macro, call: nodes.Call, env: Env) -> list:
        if self.depth >= MAX_DEPTH:
            return [HOLE]
        self.called.add(macro.name)
        key = (
            macro.name,
            repr([_canon(self.ev(a, env)) for a in call.args]),
            repr([(k.key, _canon(self.ev(k.value, env))) for k in call.kwargs]),
        )
        if key in self.cache:
            return self.cache[key]
        if key in self.active:
            return [HOLE]
        self.active.add(key)
        try:
            result = self._run_macro(macro, call, env)
        finally:
            self.active.discard(key)
        self.cache[key] = result
        return result

    def _run_macro(self, macro: nodes.Macro, call: nodes.Call, env: Env) -> list:
        inner: Env = self.copy(env)
        names = [a.name for a in macro.args]
        first = len(names) - len(macro.defaults)
        for i, name in enumerate(names):
            if i < len(call.args):
                inner[name] = self.ev(call.args[i], env)
            elif any(k.key == name for k in call.kwargs):
                inner[name] = self.ev(next(k.value for k in call.kwargs if k.key == name), env)
            elif i >= first:
                inner[name] = self.ev(macro.defaults[i - first], inner)
            else:
                inner[name] = [HOLE]
        extra = call.args[len(names) :]
        inner["varargs"] = [[self.ev(a, env)[0] for a in extra]]
        inner["kwargs"] = [HOLE]
        self.depth += 1
        try:
            return self.capture(macro.body, inner)
        finally:
            self.depth -= 1

    # statements

    def capture(self, body: list[nodes.Node], env: Env) -> list:
        """Run a body into a separate buffer and return the text it writes as alternatives."""
        saved, self.out = self.out, []
        try:
            self.run(body, env)
            segments = self.out
        finally:
            self.out = saved
        return _dedupe(self.join(segments))

    @staticmethod
    def join(segments: list[Segment]) -> list[str]:
        combos = [""]
        for seg in segments:
            combos = [(c + a)[:MAX_STR] for c in combos for a in seg.alts][:MAX_ALTS]
        return combos

    def emit(self, alts: list[str], lineno: int) -> None:
        alts = [a for a in dict.fromkeys(alts)][:MAX_ALTS]
        self.out.append(Segment(tuple(alts), lineno))
        for a in alts:
            if len(a) >= MIN_PIECE:
                self.pieces.append((a, lineno))

    def run(self, body: list[nodes.Node], env: Env) -> None:
        for st in body:
            self.stmt(st, env)

    def stmt(self, st: nodes.Node, env: Env) -> None:  # noqa: C901 - one case per node
        self._step()
        if isinstance(st, nodes.Output):
            for n in st.nodes:
                if isinstance(n, nodes.TemplateData):
                    self.emit([n.data], n.lineno)
                else:
                    self.emit([_text(v) for v in self.ev(n, env)], n.lineno)
        elif isinstance(st, nodes.Assign):
            self.assign(st.target, self.ev(st.node, env), env, st.lineno)
        elif isinstance(st, nodes.AssignBlock):
            alts = self.capture(st.body, self.copy(env))
            if st.filter is not None:
                alts = _dedupe([self.apply(st.filter.name, v, [], {}) for v in alts])
            self.assign(st.target, alts, env, st.lineno)
            for a in alts:
                if isinstance(a, str) and len(a) >= MIN_PIECE:
                    self.pieces.append((a, st.lineno))
        elif isinstance(st, nodes.ExprStmt):
            self.ev(st.node, env)
        elif isinstance(st, nodes.If):
            self.if_stmt(st, env)
        elif isinstance(st, nodes.For):
            self.for_stmt(st, env)
        elif isinstance(st, nodes.Macro):
            return
        elif isinstance(st, nodes.FilterBlock):
            alts = self.capture(st.body, self.copy(env))
            name = st.filter.name
            alts = _dedupe(
                [
                    self.apply(name, v, [self.ev(a, env)[0] for a in st.filter.args], {})
                    for v in alts
                ]
            )
            self.emit([_text(a) for a in alts], st.lineno)
        elif isinstance(st, nodes.CallBlock):
            self.callers.append((st.body, env))
            try:
                self.emit([_text(v) for v in self.ev(st.call, env)], st.lineno)
            finally:
                self.callers.pop()
        elif isinstance(st, nodes.With):
            for target, value in zip(st.targets, st.values, strict=False):
                self.assign(target, self.ev(value, env), env, st.lineno)
            self.run(st.body, env)
        else:
            for child in st.iter_child_nodes():
                if isinstance(child, nodes.Stmt):
                    self.stmt(child, env)
                elif isinstance(child, list):
                    self.run(child, env)

    def assign(self, target: nodes.Node, alts: list, env: Env, lineno: int) -> None:
        if isinstance(target, nodes.Name):
            env[target.name] = alts
            for a in alts:
                if isinstance(a, str) and len(a) >= MIN_PIECE:
                    self.pieces.append((a, lineno))
        elif isinstance(target, nodes.NSRef):
            for ns in env.get(target.name, []):
                if isinstance(ns, Namespace):
                    ns.attrs[target.attr] = alts
            for a in alts:
                if isinstance(a, str) and len(a) >= MIN_PIECE:
                    self.pieces.append((a, lineno))
        elif isinstance(target, nodes.Tuple):
            width = len(target.items)
            for i, item in enumerate(target.items):
                column = []
                for a in alts:
                    if isinstance(a, list | tuple) and len(a) == width:
                        column.append(a[i])
                    else:
                        column.append(HOLE)
                self.assign(item, _dedupe(column), env, lineno)

    def if_stmt(self, st: nodes.If, env: Env) -> None:
        self.ev(st.test, env)
        branches = [st.body, *(b.body for b in st.elif_), st.else_]
        results: list[Env] = []
        for body in branches:
            scratch = self.copy(env)
            self.run(body, scratch)
            results.append(scratch)
        self.merge(env, results)

    def for_stmt(self, st: nodes.For, env: Env) -> None:
        iterable = self.ev(st.iter, env)[0]
        if isinstance(iterable, list | tuple) and len(iterable) <= MAX_UNROLL:
            rounds = [[item] for item in iterable]
        else:
            rounds = [[HOLE], [HOLE]]
        for item in rounds:
            self.assign(st.target, item, env, st.lineno)
            self.run(st.body, env)
        scratch = self.copy(env)
        self.run(st.else_, scratch)
        self.merge(env, [env, scratch])

    @staticmethod
    def merge(env: Env, results: list[Env]) -> None:
        names = {n for r in results for n in r}
        merged: Env = {}
        for name in names:
            alts: list = []
            spaces: list[Namespace] = []
            for r in results:
                for v in r.get(name, []):
                    if isinstance(v, Namespace):
                        spaces.append(v)
                    else:
                        alts.append(v)
            if spaces:
                joined = Namespace()
                for ns in spaces:
                    for attr, vals in ns.attrs.items():
                        joined.attrs[attr] = _dedupe([*joined.attrs.get(attr, []), *vals])
                alts.append(joined)
            merged[name] = _dedupe(alts)
        env.clear()
        env.update(merged)

    def fold_tree(self, tree: nodes.Template) -> None:
        env: Env = {}
        self.run(tree.body, env)
        for name, macro in self.macros.items():
            if name not in self.called:
                inner: Env = {a.name: [HOLE] for a in macro.args}
                inner["varargs"], inner["kwargs"] = [HOLE], [HOLE]
                for a in self.capture(macro.body, inner):
                    if isinstance(a, str) and len(a) >= MIN_PIECE:
                        self.pieces.append((a, macro.lineno))


@dataclass(frozen=True)
class Output:
    segments: list[Segment]
    pieces: list[tuple[str, int]]
    exhausted: bool
    steps: int


def fold_template(tree: nodes.Template, max_steps: int = MAX_STEPS) -> Output:
    """Symbolically evaluate a whole template and return the text it can write."""
    folder = Folder(tree, max_steps)
    exhausted = False
    try:
        folder.fold_tree(tree)
    except OutOfSteps:
        exhausted = True
    except RecursionError:
        exhausted = True
    return Output(folder.out, folder.pieces, exhausted, folder.steps)


def fold(node: nodes.Node) -> str | None:
    """Fold an expression to one constant string, or None when anything in it is unknown."""
    try:
        alts = Folder(max_steps=2000).ev(node, {})
    except (OutOfSteps, RecursionError):
        return None
    if len(alts) == 1 and isinstance(alts[0], str) and HOLE not in alts[0]:
        return alts[0]
    return None

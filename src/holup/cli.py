import argparse
import sys
from collections import Counter
from collections.abc import Iterator, Sequence
from pathlib import Path

from holup import __version__
from holup.docs import rules_markdown
from holup.engine import ScanResult, scan_path
from holup.findings import Finding, Severity
from holup.ggml_types import GGML_TYPES
from holup.gguf import Limits
from holup.ignore import IgnoreRules, load_ignore
from holup.report import FORMATS, render
from holup.rules import ALL_RULES, rule_by_id
from holup.rules.template import extract_templates
from holup.textutil import printable

EXIT_OK = 0
EXIT_FINDINGS = 1
EXIT_USAGE = 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="holup",
        description="Weigh a GGUF model file before you load it.",
    )
    parser.add_argument("--version", action="version", version=f"holup {__version__}")
    sub = parser.add_subparsers(dest="command")

    scan = sub.add_parser("scan", help="scan files and directories, for people or for CI")
    scan.add_argument("paths", nargs="+", help="GGUF files, or directories searched for *.gguf")
    scan.add_argument("--format", choices=FORMATS, default="text")
    scan.add_argument(
        "--fail-on",
        default="medium",
        metavar="SEVERITY",
        help="exit 1 when a finding is at or above this severity: info, low, medium (default), "
        "high, critical or none",
    )
    scan.add_argument("--output", help="write the report to this file instead of stdout")
    scan.add_argument("--ignore-file", help="ignore rules (default: .holupignore if present)")
    scan.add_argument("--max-string-bytes", type=int, help="skip strings larger than this")
    scan.add_argument("--max-array-length", type=int, help="treat longer arrays as implausible")
    scan.add_argument("--max-array-depth", type=int, help="treat deeper nesting as hostile")

    inspect = sub.add_parser("inspect", help="show the structure of one file and its findings")
    inspect.add_argument("file")

    template = sub.add_parser("template", help="analyze the chat templates in a file")
    template.add_argument("file")
    template.add_argument("--show", action="store_true", help="print the template text, escaped")

    rules = sub.add_parser("rules", help="list the rule catalog")
    rules.add_argument("--markdown", action="store_true", help="print the catalog as Markdown")
    rules.add_argument("ids", nargs="*", metavar="ID", help="show the full rationale for these")
    return parser


def _finding_line(f: Finding) -> str:
    where = f" [{f.location}]" if f.location else ""
    return f"  {f.rule_id} {f.severity.label:<8} {f.message}{where}"


def _print_inspect(result: ScanResult) -> None:
    g = result.gguf
    print(f"file:     {result.path}")
    print(f"size:     {g.size} bytes")
    if g.version is not None:
        print(f"version:  {g.version}")
    print(f"metadata: {len(g.metadata)} keys (header says {g.kv_count})")
    print(f"tensors:  {len(g.tensors)} (header says {g.tensor_count})")
    if g.complete:
        print(f"align:    {g.alignment}, tensor data starts at {g.data_start}")
    for key in ("general.architecture", "general.name", "general.file_type"):
        value = g.get(key)
        if value is not None:
            print(f"{key}: {value}")
    types = Counter(
        GGML_TYPES[t.ggml_type].name if t.ggml_type in GGML_TYPES else "?" for t in g.tensors
    )
    if types:
        print("tensor types: " + ", ".join(f"{n} x {name}" for name, n in types.most_common()))
    print(f"findings: {len(result.findings)}")
    for finding in sorted(result.findings, key=lambda f: -f.severity):
        print(_finding_line(finding))


def _gguf_files(paths: list[str]) -> Iterator[Path]:
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            yield from sorted(p for p in path.rglob("*.gguf") if p.is_file() and not p.is_symlink())
        else:
            yield path


def _limits(args: argparse.Namespace) -> Limits:
    given = {
        "max_string_bytes": args.max_string_bytes,
        "max_array_length": args.max_array_length,
        "max_array_depth": args.max_array_depth,
    }
    return Limits(**{k: v for k, v in given.items() if v is not None})


def _load_ignore(args: argparse.Namespace) -> IgnoreRules | None:
    if args.ignore_file:
        return load_ignore(args.ignore_file)
    default = Path(".holupignore")
    return load_ignore(default) if default.is_file() else None


def _cmd_scan(args: argparse.Namespace) -> int:
    threshold: Severity | None = None
    try:
        if args.fail_on.lower() != "none":
            threshold = Severity.parse(args.fail_on)
        ignore = _load_ignore(args)
    except (ValueError, OSError) as exc:
        print(f"holup: {exc}", file=sys.stderr)
        return EXIT_USAGE
    limits = _limits(args)
    missing = [p for p in args.paths if not Path(p).exists()]
    for p in missing:
        print(f"holup: no such file or directory: {p}", file=sys.stderr)
    results: list[ScanResult] = []
    failed = bool(missing)
    for path in _gguf_files([p for p in args.paths if p not in missing]):
        try:
            results.append(scan_path(path, limits, ignore))
        except OSError as exc:
            print(f"holup: cannot read {path}: {exc.strerror or exc}", file=sys.stderr)
            failed = True
    report = render(results, args.format)
    if args.output:
        try:
            Path(args.output).write_text(report, encoding="utf-8")
        except OSError as exc:
            print(f"holup: cannot write {args.output}: {exc.strerror or exc}", file=sys.stderr)
            return EXIT_USAGE
    else:
        sys.stdout.write(report)
    if failed:
        return EXIT_USAGE
    hit = threshold is not None and any(
        f.severity >= threshold for r in results for f in r.findings
    )
    return EXIT_FINDINGS if hit else EXIT_OK


def _cmd_inspect(args: argparse.Namespace) -> int:
    try:
        result = scan_path(args.file)
    except OSError as exc:
        print(f"holup: cannot read {args.file}: {exc.strerror or exc}", file=sys.stderr)
        return EXIT_USAGE
    _print_inspect(result)
    return EXIT_OK


def _cmd_template(args: argparse.Namespace) -> int:
    try:
        result = scan_path(args.file)
    except OSError as exc:
        print(f"holup: cannot read {args.file}: {exc.strerror or exc}", file=sys.stderr)
        return EXIT_USAGE
    templates = extract_templates(result.gguf)
    if not templates:
        print("no chat template found")
        return EXIT_OK
    for key, source, _ in templates:
        print(f"{key}: {len(source)} characters")
        found = [f for f in result.findings if f.category == "chat-template" and f.location == key]
        for finding in sorted(found, key=lambda f: -f.severity):
            print(_finding_line(finding))
        if not found:
            print("  no findings")
        if args.show:
            print("  ---")
            print("  " + printable(source, limit=20000))
    return EXIT_OK


def _cmd_rules(args: argparse.Namespace) -> int:
    if args.markdown:
        sys.stdout.write(rules_markdown())
        return EXIT_OK
    if args.ids:
        for rule_id in args.ids:
            rule = rule_by_id(rule_id.upper())
            if rule is None:
                print(f"holup: unknown rule {rule_id}", file=sys.stderr)
                return EXIT_USAGE
            print(
                f"{rule.id}  {rule.title}\n  severity: {rule.severity.label}, category: "
                f"{rule.category}\n  {rule.rationale}\n"
            )
        return EXIT_OK
    for rule in ALL_RULES:
        print(f"{rule.id}  {rule.severity.label:<8} {rule.category:<10} {rule.title}")
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return EXIT_OK if exc.code in (0, None) else EXIT_USAGE
    handlers = {
        "scan": _cmd_scan,
        "inspect": _cmd_inspect,
        "template": _cmd_template,
        "rules": _cmd_rules,
    }
    handler = handlers.get(args.command)
    if handler is None:
        parser.print_help()
        return EXIT_OK
    return handler(args)

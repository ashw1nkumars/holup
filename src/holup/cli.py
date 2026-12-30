import argparse
import json
import sys
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

from holup import __version__
from holup.docs import rules_markdown
from holup.engine import ScanResult, scan_path, scan_remote
from holup.findings import Finding, Severity
from holup.ggml_types import GGML_TYPES
from holup.gguf import ByteCapReached, GGUFFile, Limits
from holup.ignore import IgnoreRules, load_ignore
from holup.ollama import sha256_file
from holup.policy import (
    STARTER,
    Policy,
    PolicyError,
    apply_policy,
    discover,
    effective_dict,
    effective_toml,
    load_policy,
)
from holup.progress import Meter
from holup.provenance import ProvenanceReport
from holup.remote import (
    HfTarget,
    HubListing,
    RemoteFile,
    RemoteOptions,
    display_url,
    hf_blobs,
    hf_files,
    human_size,
    is_remote,
    parse_hf,
    url_file,
)
from holup.report import FORMATS, render
from holup.rules import ALL_RULES, rule_by_id
from holup.rules.template import extract_templates
from holup.stores import (
    STORES,
    StoreItem,
    expand_store,
    has_gguf_magic,
    is_store,
    store_findings,
    store_rows,
)
from holup.textutil import printable

EXIT_OK = 0
EXIT_FINDINGS = 1
EXIT_USAGE = 2


_SUFFIXES = {"k": 1 << 10, "m": 1 << 20, "g": 1 << 30}


def _byte_size(text: str) -> int:
    """A positive byte count, with an optional K, M or G suffix (powers of 1024)."""
    raw = text.strip().lower().removesuffix("b")
    scale = _SUFFIXES.get(raw[-1:], 1)
    try:
        value = int(raw[:-1] if raw[-1:] in _SUFFIXES else raw) * scale
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a byte count: {text!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _seconds(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None
    if not value > 0:
        raise argparse.ArgumentTypeError("must be greater than 0")
    return value


def _add_remote_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--max-remote-bytes",
        type=_byte_size,
        metavar="BYTES",
        help="most bytes to fetch from one remote file (default 128M; K, M, G suffixes)",
    )
    parser.add_argument(
        "--timeout",
        type=_seconds,
        metavar="SECONDS",
        help="timeout for each remote request (default 30)",
    )


def _upstream_target(text: str) -> HfTarget:
    """hf://ORG/REPO[@REV] for --upstream."""
    if not text.lower().startswith("hf://"):
        raise argparse.ArgumentTypeError("expected hf://ORG/REPO[@REVISION]")
    try:
        target = parse_hf(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None
    if target.pattern is not None:
        raise argparse.ArgumentTypeError("expected a repository, without a file path")
    return target


def _against_target(text: str) -> HfTarget:
    """hf://ORG/REPO[@REV][/PATH] for --against."""
    if not text.lower().startswith("hf://"):
        raise argparse.ArgumentTypeError("expected hf://ORG/REPO[@REVISION][/PATH]")
    try:
        target = parse_hf(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None
    if target.pattern and (set("*?[") & set(target.pattern)):
        raise argparse.ArgumentTypeError("expected one file path, not a glob")
    return target


def _sha256_arg(text: str) -> str:
    from holup.verify import parse_sha256

    try:
        return parse_sha256(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def _add_upstream_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--upstream",
        type=_upstream_target,
        metavar="hf://ORG/REPO[@REV]",
        help="compare chat templates with this repository instead of the one the file names",
    )


def _add_by_magic_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--by-magic",
        action="store_true",
        help="in directories and stores, also take files without the .gguf extension that "
        "start with GGUF",
    )


def _add_policy_flags(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--policy",
        metavar="FILE",
        help="policy file (default: holup.toml, else [tool.holup] in pyproject.toml)",
    )
    group.add_argument("--no-policy", action="store_true", help="ignore any policy file")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="holup",
        description="Weigh a GGUF model file before you load it.",
    )
    parser.add_argument("--version", action="version", version=f"holup {__version__}")
    sub = parser.add_subparsers(dest="command")

    scan = sub.add_parser("scan", help="scan files and directories, for people or for CI")
    scan.add_argument(
        "paths",
        nargs="*",
        help="GGUF files, directories searched for *.gguf, https:// URLs, hf:// targets or "
        "store targets (ollama://, lmstudio://, hf-cache://, llamacpp://)",
    )
    for name in STORES:
        scan.add_argument(f"--{name}", action="store_true", help=f"scan the whole {name}:// store")
    scan.add_argument("--stores", action="store_true", help="scan all four local model stores")
    _add_by_magic_flag(scan)
    scan.add_argument(
        "--verify-blobs",
        action="store_true",
        help="hash Ollama GGUF blobs and compare them with their digests (slow for large models)",
    )
    scan.add_argument("--format", choices=FORMATS, default="text")
    scan.add_argument(
        "--fail-on",
        metavar="SEVERITY",
        help="exit 1 when a finding is at or above this severity: info, low, medium (default), "
        "high, critical or none; overrides the policy's fail-on",
    )
    scan.add_argument("--output", help="write the report to this file instead of stdout")
    scan.add_argument("--ignore-file", help="ignore rules (default: .holupignore if present)")
    _add_policy_flags(scan)
    scan.add_argument(
        "--online",
        action="store_true",
        help="compare chat templates with the upstream model's (needs network; see `provenance`)",
    )
    _add_upstream_flag(scan)
    scan.add_argument("--max-string-bytes", type=int, help="skip strings larger than this")
    scan.add_argument("--max-array-length", type=int, help="treat longer arrays as implausible")
    scan.add_argument("--max-array-depth", type=int, help="treat deeper nesting as hostile")
    _add_remote_flags(scan)

    inspect = sub.add_parser("inspect", help="show the structure of one file and its findings")
    inspect.add_argument("files", nargs="+", metavar="file", help="a file, URL or hf:// target")
    _add_policy_flags(inspect)
    _add_remote_flags(inspect)

    template = sub.add_parser("template", help="analyze the chat templates in a file")
    template.add_argument("files", nargs="+", metavar="file", help="a file, URL or hf:// target")
    template.add_argument("--show", action="store_true", help="print the template text, escaped")
    _add_remote_flags(template)

    prov = sub.add_parser(
        "provenance", help="compare a file's chat templates with the model it comes from"
    )
    prov.add_argument(
        "targets", nargs="+", metavar="TARGET", help="a GGUF file, URL or hf:// target"
    )
    _add_upstream_flag(prov)
    prov.add_argument("--format", choices=("text", "json"), default="text")
    prov.add_argument(
        "--diff", action="store_true", help="show the unified diff of changed templates"
    )
    _add_remote_flags(prov)

    diff = sub.add_parser("diff", help="compare two GGUF files from their headers alone")
    diff.add_argument("a", metavar="A", help="a file, URL or hf:// target naming one file")
    diff.add_argument("b", metavar="B", help="a file, URL or hf:// target naming one file")
    diff.add_argument("--format", choices=("text", "json"), default="text")
    diff.add_argument(
        "--ignore-quantization",
        action="store_true",
        help="ignore what differs between quants of one model (see the README)",
    )
    diff.add_argument(
        "--diff", action="store_true", help="show the unified diff of changed chat templates"
    )
    _add_remote_flags(diff)

    bom = sub.add_parser("bom", help="write a CycloneDX ML-BOM for GGUF files")
    bom.add_argument("targets", nargs="+", metavar="TARGET", help="a file, directory, URL or store")
    bom.add_argument("--output", help="write the BOM to this file instead of stdout")
    bom.add_argument(
        "--hash",
        action="store_true",
        help="hash local and store files in full (hf:// hashes come from the Hub, no download)",
    )
    _add_remote_flags(bom)

    verify = sub.add_parser("verify", help="check local files against a published SHA-256")
    verify.add_argument("targets", nargs="+", metavar="TARGET", help="a file, directory or store")
    expected = verify.add_mutually_exclusive_group()
    expected.add_argument(
        "--against",
        type=_against_target,
        metavar="hf://ORG/REPO[@REV][/PATH]",
        help="take the expected SHA-256 and size from the Hugging Face Hub",
    )
    expected.add_argument(
        "--sha256", type=_sha256_arg, metavar="HEX", help="the expected SHA-256 (one file)"
    )
    verify.add_argument("--format", choices=("text", "json"), default="text")
    _add_remote_flags(verify)

    stores = sub.add_parser("stores", help="list the local model stores and what they hold")
    stores.add_argument("--format", choices=("text", "json"), default="text")
    _add_by_magic_flag(stores)

    policy = sub.add_parser("policy", help="validate a policy file or write a starter one")
    policy_sub = policy.add_subparsers(dest="policy_command")
    check = policy_sub.add_parser("check", help="validate a policy and print it with defaults")
    check.add_argument("--policy", metavar="FILE", help="policy file (default: discovered)")
    check.add_argument("--format", choices=("text", "json"), default="text")
    init = policy_sub.add_parser("init", help="print a commented starter policy")
    init.add_argument("--output", help="write to this file; refuses to overwrite it")

    rules = sub.add_parser("rules", help="list the rule catalog")
    rules.add_argument("--markdown", action="store_true", help="print the catalog as Markdown")
    rules.add_argument("ids", nargs="*", metavar="ID", help="show the full rationale for these")
    return parser


def _finding_line(f: Finding) -> str:
    where = f" [{f.location}]" if f.location else ""
    return f"  {f.rule_id} {f.severity.label:<8} {f.message}{where}"


def _print_inspect(result: ScanResult, policy: Policy | None = None) -> None:
    g = result.gguf
    print(f"file:     {result.path}")
    if policy is not None:
        extra = ""
        if policy.require.provenance:
            extra = " (the provenance requirement needs `scan`, not checked here)"
        print(f"policy:   {printable(policy.origin, 200)}{extra}")
    print(f"size:     {g.size} bytes")
    if result.fetched is not None:
        print(f"fetched:  {human_size(result.fetched)} of {human_size(g.size)}")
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


Item = Path | RemoteFile | StoreItem


def _local_files(raw: str, expand_dirs: bool, by_magic: bool = False) -> Iterator[Path]:
    path = Path(raw)
    if expand_dirs and path.is_dir():
        found = (p for p in path.rglob("*") if p.is_file() and not p.is_symlink())
        yield from sorted(
            p for p in found if p.suffix.lower() == ".gguf" or (by_magic and has_gguf_magic(p))
        )
    else:
        yield path


def _display(item: Item) -> str:
    if isinstance(item, Path):
        return str(item)
    return item.display


def _expand(
    targets: list[str],
    options: RemoteOptions,
    scanning: bool,
    fail: Callable[[str], None],
    by_magic: bool = False,
    note: Callable[[str], None] | None = None,
) -> list[Item]:
    """Turn targets into files. Anything that cannot be resolved is reported through `fail`."""
    items: list[Item] = []
    for raw in targets:
        if is_store(raw):
            items.extend(expand_store(raw, by_magic, fail, note or _report_note))
        elif raw.lower().startswith("hf://"):
            try:
                items.extend(hf_files(parse_hf(raw), options))
            except (ValueError, OSError) as exc:
                fail(f"{printable(raw, 200)}: {exc}")
        elif is_remote(raw):
            items.append(url_file(raw))
        elif scanning and not Path(raw).exists():
            fail(f"no such file or directory: {raw}")
        else:
            items.extend(_local_files(raw, expand_dirs=scanning, by_magic=by_magic))
    return items


def _remote_options(args: argparse.Namespace) -> RemoteOptions | None:
    try:
        return RemoteOptions.from_env(args.max_remote_bytes, args.timeout)
    except ValueError as exc:
        print(f"holup: {exc}", file=sys.stderr)
        return None


def _scan_item(
    item: Item,
    limits: Limits,
    ignore: IgnoreRules | None,
    options: RemoteOptions,
    verify: bool = False,
    on_hash: Callable[[StoreItem], None] | None = None,
    header_hash: bool = False,
) -> ScanResult:
    if isinstance(item, RemoteFile):
        return scan_remote(item, options, limits, ignore, header_hash)
    if isinstance(item, StoreItem):
        if item.path is None:
            result = ScanResult(item.display, GGUFFile(size=0, path=item.display))
        else:
            result = scan_path(item.path, limits, header_hash=header_hash)
        result.path = item.display
        result.findings.extend(store_findings(item, verify, on_hash))
        if ignore is not None:
            kept = [f for f in result.findings if not ignore.suppresses(f, item.display)]
            result.suppressed = len(result.findings) - len(kept)
            result.findings = kept
        return result
    return scan_path(item, limits, ignore, header_hash)


def _policy_source(item: Item) -> str | None:
    """The hf://ORG/REPO a file is known to come from: hf:// targets and Hub cache files."""
    if isinstance(item, RemoteFile) and item.repo is not None:
        return f"hf://{item.repo.org}/{item.repo.repo}"
    if isinstance(item, StoreItem) and item.hub is not None:
        return f"hf://{item.hub.org}/{item.hub.repo}"
    return None


def _load_policy(args: argparse.Namespace) -> Policy | None:
    """The policy in force: --policy, else discovered, unless --no-policy. Raises PolicyError."""
    if args.no_policy:
        return None
    if args.policy:
        return load_policy(args.policy)
    return discover()


def _scan_error(item: Item, exc: OSError) -> str:
    if isinstance(item, StoreItem):
        return f"{printable(item.display, 300)}: {exc.strerror or exc}"
    if isinstance(item, RemoteFile):
        hint = "; raise --max-remote-bytes to allow more" if isinstance(exc, ByteCapReached) else ""
        return f"{printable(item.display, 300)}: {exc}{hint}"
    return f"cannot read {item}: {exc.strerror or exc}"


def _report_failure(message: str) -> None:
    print(f"holup: {message}", file=sys.stderr)


def _report_note(message: str) -> None:
    print(f"holup: note: {message}", file=sys.stderr)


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


def _add_provenance(
    result: ScanResult,
    item: Item,
    args: argparse.Namespace,
    options: RemoteOptions,
    ignore: IgnoreRules | None,
) -> tuple[ProvenanceReport | None, str | None]:
    """Add HU113 and HU114 to a scan result. An unavailable upstream is a note, not a finding.

    Returns the comparison, or None and the reason when it failed.
    """
    from holup.provenance import OK, check_provenance, provenance_findings

    repo = item.repo if isinstance(item, RemoteFile) else None
    shown = printable(result.path, 200)
    try:
        report = check_provenance(
            result.gguf, options, path=result.path, explicit=args.upstream, repo=repo
        )
    except OSError as exc:
        reason = printable(str(exc), 200)
        _report_failure(f"{shown}: provenance check failed: {reason}")
        return None, reason
    for comp in report.comparisons:
        if comp.fetched.status != OK and comp.fetched.detail != "upstream has no chat template":
            ref = printable(comp.upstream.ref, 200)
            _report_failure(f"{shown}: upstream {ref} unavailable: {comp.fetched.detail}")
    if report.ours and not report.comparisons:
        _report_failure(f"{shown}: no upstream model found to compare the chat template with")
    findings = provenance_findings(report)
    if ignore is not None:
        kept = [f for f in findings if not ignore.suppresses(f, result.path)]
        result.suppressed += len(findings) - len(kept)
        findings = kept
    result.findings.extend(findings)
    return report, None


def _cmd_scan(args: argparse.Namespace) -> int:
    try:
        if args.fail_on is not None and args.fail_on.lower() != "none":
            Severity.parse(args.fail_on)
        ignore = _load_ignore(args)
        policy = _load_policy(args)
    except (ValueError, OSError) as exc:
        print(f"holup: {exc}", file=sys.stderr)
        return EXIT_USAGE
    if policy is not None:
        _report_note(f"using policy {printable(policy.origin, 200)}")
    options = _remote_options(args)
    if options is None:
        return EXIT_USAGE
    limits = _limits(args)
    failures: list[str] = []

    def fail(message: str) -> None:
        failures.append(message)
        _report_failure(message)

    targets = list(args.paths)
    if args.stores:
        targets += [f"{name}://" for name in STORES]
    else:
        targets += [f"{name}://" for name in STORES if getattr(args, name.replace("-", "_"))]
    if not targets:
        print(
            "holup: nothing to scan: give a path or a store flag such as --stores", file=sys.stderr
        )
        return EXIT_USAGE

    def on_hash(item: StoreItem) -> None:
        if args.format == "text":
            size = human_size(item.size)
            print(f"holup: hashing {printable(item.display, 200)} ({size})", file=sys.stderr)

    online = (
        args.online or args.upstream is not None or (policy is not None and policy.runs_provenance)
    )
    results: list[ScanResult] = []
    for item in _expand(targets, options, True, fail, args.by_magic):
        try:
            result = _scan_item(item, limits, ignore, options, args.verify_blobs, on_hash)
        except OSError as exc:
            fail(_scan_error(item, exc))
            continue
        report, failed_reason = None, None
        if online:
            report, failed_reason = _add_provenance(result, item, args, options, ignore)
        if policy is not None:
            apply_policy(policy, result, _policy_source(item), report, failed_reason, ignore)
        results.append(result)
    failed = bool(failures)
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
    hit = any(_fails(r, args.fail_on, policy) for r in results)
    return EXIT_FINDINGS if hit else EXIT_OK


def _fails(result: ScanResult, cli: str | None, policy: Policy | None) -> bool:
    """Whether a file has a finding at or above its threshold: --fail-on, else the policy's
    (base, then overrides for the path), else medium."""
    word = cli
    if word is None and policy is not None:
        word = policy.fail_on_for(result.path)
    word = (word or "medium").lower()
    if word == "none":
        return False
    threshold = Severity.parse(word)
    return any(f.severity >= threshold for f in result.findings)


def _scan_all(
    args: argparse.Namespace, policy: Policy | None = None
) -> tuple[list[ScanResult], bool] | None:
    """Scan the targets of inspect or template. None means the options were unusable."""
    options = _remote_options(args)
    if options is None:
        return None
    failed = False

    def fail(message: str) -> None:
        nonlocal failed
        failed = True
        _report_failure(message)

    results: list[ScanResult] = []
    for item in _expand(args.files, options, False, fail):
        try:
            result = _scan_item(item, Limits(), None, options)
        except OSError as exc:
            fail(_scan_error(item, exc))
            continue
        if policy is not None:
            apply_policy(policy, result, _policy_source(item))
        results.append(result)
    return results, failed


def _cmd_inspect(args: argparse.Namespace) -> int:
    try:
        policy = _load_policy(args)
    except PolicyError as exc:
        print(f"holup: {exc}", file=sys.stderr)
        return EXIT_USAGE
    scanned = _scan_all(args, policy)
    if scanned is None:
        return EXIT_USAGE
    results, failed = scanned
    for number, result in enumerate(results):
        if number:
            print()
        _print_inspect(result, policy)
    return EXIT_USAGE if failed else EXIT_OK


def _cmd_template(args: argparse.Namespace) -> int:
    scanned = _scan_all(args)
    if scanned is None:
        return EXIT_USAGE
    results, failed = scanned
    for number, result in enumerate(results):
        if len(results) > 1:
            print(("\n" if number else "") + f"file: {printable(result.path, 300)}")
        _print_templates(result, args.show)
    return EXIT_USAGE if failed else EXIT_OK


def _print_templates(result: ScanResult, show: bool) -> None:
    templates = extract_templates(result.gguf)
    if not templates:
        print("no chat template found")
        return
    for key, source, _ in templates:
        print(f"{key}: {len(source)} characters")
        found = [f for f in result.findings if f.category == "chat-template" and f.location == key]
        for finding in sorted(found, key=lambda f: -f.severity):
            print(_finding_line(finding))
        if not found:
            print("  no findings")
        if show:
            print("  ---")
            print("  " + printable(source, limit=20000))


def _cmd_provenance(args: argparse.Namespace) -> int:
    from holup.provenance import ProvenanceReport, check_provenance, render_json, render_text

    options = _remote_options(args)
    if options is None:
        return EXIT_USAGE
    failed = False

    def fail(message: str) -> None:
        nonlocal failed
        failed = True
        _report_failure(message)

    reports: list[ProvenanceReport] = []
    for item in _expand(args.targets, options, True, fail):
        try:
            result = _scan_item(item, Limits(), None, options)
            repo = item.repo if isinstance(item, RemoteFile) else None
            report = check_provenance(
                result.gguf, options, path=result.path, explicit=args.upstream, repo=repo
            )
        except OSError as exc:
            fail(_scan_error(item, exc))
            continue
        reports.append(report)
    if reports:
        render = render_json if args.format == "json" else render_text
        sys.stdout.write(render(reports, args.diff))
    if failed or not reports:
        return EXIT_USAGE
    codes = [r.exit_code for r in reports]
    return EXIT_USAGE if EXIT_USAGE in codes else max(codes)


def _single_target(raw: str, options: RemoteOptions) -> Item | None:
    """The one file a diff operand names. Prints the problem and returns None otherwise."""
    problems: list[str] = []
    items = _expand([raw], options, False, problems.append)
    if problems:
        _report_failure(problems[0])
        return None
    if len(items) != 1:
        shown = ", ".join(printable(_display(i), 200) for i in items[:20])
        _report_failure(
            f"{printable(raw, 200)} names {len(items)} files, diff needs exactly one: {shown}"
        )
        return None
    return items[0]


def _cmd_diff(args: argparse.Namespace) -> int:
    from holup.diff import build_diff, render_json, render_text

    options = _remote_options(args)
    if options is None:
        return EXIT_USAGE
    items = [_single_target(raw, options) for raw in (args.a, args.b)]
    if None in items:
        return EXIT_USAGE
    results: list[ScanResult] = []
    for item in items:
        assert item is not None
        try:
            result = _scan_item(item, Limits(), None, options)
        except OSError as exc:
            _report_failure(_scan_error(item, exc))
            return EXIT_USAGE
        if result.gguf.version is None:
            first = result.gguf.problems[0].message if result.gguf.problems else "unreadable"
            _report_failure(f"{printable(result.path, 200)}: not a GGUF file ({first})")
            return EXIT_USAGE
        results.append(result)
    report = build_diff(
        results[0], results[1], ignore_quantization=args.ignore_quantization, show_diff=args.diff
    )
    sys.stdout.write(
        render_json(report) if args.format == "json" else render_text(report, args.diff)
    )
    return EXIT_FINDINGS if report.differs else EXIT_OK


Listings = dict[tuple[str, str, str], HubListing | None]


def _hub_listing(
    target: HfTarget, options: RemoteOptions, listings: Listings, shown: str
) -> HubListing | None:
    """The Hub's file listing for a repository revision, fetched once. None if it failed."""
    key = (target.org, target.repo, target.revision)
    if key not in listings:
        try:
            listings[key] = hf_blobs(target, options)
        except OSError as exc:
            listings[key] = None
            _report_note(f"{printable(shown, 200)}: no Hub hashes: {printable(str(exc), 200)}")
    return listings[key]


def _hash_with_progress(path: Path, display: str) -> str:
    meter = Meter(True)
    meter.begin(display, path.stat().st_size)
    try:
        return sha256_file(path, meter.update)
    finally:
        meter.end()


def _bom_source(
    item: Item, result: ScanResult, args: argparse.Namespace, options: RemoteOptions, listings
):
    from holup.bom import Source

    display = _display(item)
    sha: str | None = None
    origin: str | None = None
    verified: bool | None = None
    props: list[tuple[str, str]] = []
    if isinstance(item, RemoteFile):
        distribution = display_url(item.url)
        if item.repo is not None and item.path is not None:
            repo = item.repo
            props += [("hub-repo", f"{repo.org}/{repo.repo}"), ("hub-revision", repo.revision)]
            listing = _hub_listing(repo, options, listings, display)
            info = listing.files.get(item.path) if listing else None
            if listing and listing.commit:
                props.append(("hub-commit", listing.commit))
            if info is not None and info.sha256:
                if info.size is not None and info.size != result.gguf.size:
                    _report_note(f"{printable(display, 200)}: the Hub size differs, hash left out")
                else:
                    sha, origin = info.sha256, "hub-lfs"
        elif args.hash:
            _report_note(f"{printable(display, 200)}: --hash applies to local files only")
        return Source(
            display, display.rsplit("/", 1)[-1], distribution, sha, origin, None, tuple(props)
        )
    if isinstance(item, StoreItem):
        name = display.partition("://")[2] or display
        props.append(("store", item.store))
        if item.digest:
            sha, origin, verified = item.digest, "ollama-blob-name", False
        if args.hash and item.path is not None:
            actual = _hash_with_progress(item.path, display)
            if item.digest and actual != item.digest:
                props.append(("ollama-blob-digest", item.digest))
                _report_note(f"{printable(display, 200)}: the blob does not match its digest")
            sha, origin = (actual, "computed") if actual != item.digest else (sha, origin)
            verified = actual == item.digest if item.digest else None
            if item.digest is None:
                origin = "computed"
        return Source(display, name, None, sha, origin, verified, tuple(props))
    if args.hash:
        sha, origin = _hash_with_progress(item, display), "computed"
    return Source(display, item.name, None, sha, origin)


def _cmd_bom(args: argparse.Namespace) -> int:
    from holup import bom

    options = _remote_options(args)
    if options is None:
        return EXIT_USAGE
    failed = False

    def fail(message: str) -> None:
        nonlocal failed
        failed = True
        _report_failure(message)

    listings: Listings = {}
    taken: set[str] = set()
    components: list[dict[str, object]] = []
    for item in _expand(args.targets, options, True, fail):
        try:
            result = _scan_item(item, Limits(), None, options, header_hash=True)
            if result.gguf.version is None:
                first = result.gguf.problems[0].message if result.gguf.problems else "unreadable"
                fail(f"{printable(result.path, 200)}: not a GGUF file ({first})")
                continue
            source = _bom_source(item, result, args, options, listings)
        except OSError as exc:
            fail(_scan_error(item, exc))
            continue
        components.append(bom.component(result, source, taken))
    if not components:
        if not failed:
            _report_failure("nothing to describe: no GGUF files found")
        return EXIT_USAGE
    text = bom.render(bom.build_bom(components))
    if args.output:
        try:
            Path(args.output).write_text(text, encoding="utf-8")
        except OSError as exc:
            print(f"holup: cannot write {args.output}: {exc.strerror or exc}", file=sys.stderr)
            return EXIT_USAGE
    else:
        sys.stdout.write(text)
    return EXIT_USAGE if failed else EXIT_OK


def _cmd_verify(args: argparse.Namespace) -> int:
    from holup import verify
    from holup.stores import HF_CACHE, OLLAMA

    options = _remote_options(args)
    if options is None:
        return EXIT_USAGE
    errors: list[str] = []

    def fail(message: str) -> None:
        errors.append(message)
        _report_failure(message)

    targets = []
    for raw in args.targets:
        if is_remote(raw):
            fail(f"{printable(raw, 200)}: verify checks local files, download the file first")
        else:
            targets.append(raw)
    items = _expand(targets, options, True, fail)
    against: HfTarget | None = args.against
    if (args.sha256 or (against and against.pattern)) and len(items) > 1:
        fail(
            f"{'--sha256' if args.sha256 else '--against with a path'} names one file, "
            f"but {len(items)} files were given"
        )
        items = []
    meter = Meter(args.format == "text")
    listings: Listings = {}
    outcomes: list[verify.Outcome] = []
    for item in items:
        display = _display(item)
        path = item if isinstance(item, Path) else item.path
        try:
            expect = _expectation(
                item, display, args, options, listings, verify, (HF_CACHE, OLLAMA)
            )
        except verify.Ambiguous as exc:
            fail(f"{printable(display, 200)}: {exc}")
            continue
        if expect is None:
            fail(
                f"{printable(display, 200)}: nothing to check it against, "
                "give --against or --sha256"
            )
            continue
        if path is None:
            outcomes.append(
                verify.Outcome(display, verify.UNVERIFIABLE, expect.source, "no file in the store")
            )
            continue
        try:
            outcomes.append(verify.verify_file(path, display, expect, meter))
        except OSError as exc:
            fail(f"cannot read {printable(display, 200)}: {exc.strerror or exc}")
    if args.format == "json":
        sys.stdout.write(verify.render_json(outcomes, [printable(e, 400) for e in errors]))
    else:
        sys.stdout.write(verify.render_text(outcomes))
    return verify.exit_code(outcomes, len(errors))


def _expectation(item, display, args, options, listings, verify, hub_stores):
    """What this item should hash to, or None when nothing says so."""
    if args.sha256:
        return verify.Expectation("--sha256", args.sha256)
    base = Path(display).name if isinstance(item, Path) else display.rsplit("/", 1)[-1]
    if args.against is not None:
        target = args.against
        listing = _hub_listing(target, options, listings, target.display())
        return _hub_pick(listing, target, target.pattern, base, verify)
    if isinstance(item, StoreItem) and item.store == "ollama":
        if item.digest is None:
            return verify.Expectation("Ollama blob digest", None, reason="the package has no blob")
        return verify.Expectation("the digest in the Ollama blob name", item.digest)
    if isinstance(item, StoreItem) and item.hub is not None:
        hub = item.hub
        target = HfTarget(hub.org, hub.repo, hub.commit, True)
        listing = _hub_listing(target, options, listings, display)
        return _hub_pick(listing, target, hub.path, base, verify)
    return None


def _hub_pick(listing, target, path, base, verify):
    shown = f"hf://{target.org}/{target.repo}"
    if listing is None:
        return verify.Expectation(shown, None, reason="the Hub listing could not be fetched")
    rev = listing.commit or target.revision
    return verify.hub_expectation(listing, f"{shown}@{rev[:12]}", path, base)


def _cmd_stores(args: argparse.Namespace) -> int:
    rows = store_rows(args.by_magic, _report_note)
    if args.format == "json":
        document = {
            "tool": "holup",
            "version": __version__,
            "stores": [
                {
                    "store": r.store,
                    "root": str(r.root),
                    "exists": r.exists,
                    "models": r.models,
                    "files": r.files,
                    "bytes": r.size,
                }
                for r in rows
            ],
        }
        sys.stdout.write(json.dumps(document, indent=2, ensure_ascii=True) + "\n")
        return EXIT_OK
    for r in rows:
        root = printable(str(r.root), 200)
        if not r.exists:
            print(f"{r.store:<9} {root}  not found")
            continue
        noun = "model" if r.models == 1 else "models"
        files = "file" if r.files == 1 else "files"
        print(f"{r.store:<9} {root}  {r.models} {noun}, {r.files} {files}, {human_size(r.size)}")
    return EXIT_OK


def _cmd_policy(args: argparse.Namespace) -> int:
    if args.policy_command == "init":
        return _policy_init(args)
    if args.policy_command == "check":
        return _policy_check(args)
    print("holup: policy needs a subcommand: check or init", file=sys.stderr)
    return EXIT_USAGE


def _policy_check(args: argparse.Namespace) -> int:
    try:
        policy = load_policy(args.policy) if args.policy else discover()
    except PolicyError as exc:
        print(f"holup: {exc}", file=sys.stderr)
        return EXIT_USAGE
    if policy is None:
        print(
            "holup: no policy found: add holup.toml or a [tool.holup] table to pyproject.toml, "
            "or pass --policy FILE (`holup policy init` writes a starter)",
            file=sys.stderr,
        )
        return EXIT_USAGE
    if args.format == "json":
        sys.stdout.write(json.dumps(effective_dict(policy), indent=2, ensure_ascii=True) + "\n")
    else:
        sys.stdout.write(effective_toml(policy))
    return EXIT_OK


def _policy_init(args: argparse.Namespace) -> int:
    if not args.output:
        sys.stdout.write(STARTER)
        return EXIT_OK
    try:
        with open(args.output, "x", encoding="utf-8") as handle:
            handle.write(STARTER)
    except FileExistsError:
        print(f"holup: {args.output} exists, not overwriting it", file=sys.stderr)
        return EXIT_USAGE
    except OSError as exc:
        print(f"holup: cannot write {args.output}: {exc.strerror or exc}", file=sys.stderr)
        return EXIT_USAGE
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
        "provenance": _cmd_provenance,
        "diff": _cmd_diff,
        "bom": _cmd_bom,
        "verify": _cmd_verify,
        "stores": _cmd_stores,
        "policy": _cmd_policy,
        "rules": _cmd_rules,
    }
    handler = handlers.get(args.command)
    if handler is None:
        parser.print_help()
        return EXIT_OK
    return handler(args)

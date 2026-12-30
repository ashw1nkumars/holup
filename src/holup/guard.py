"""holup guard: find the models a command will load, scan them, then run it or refuse.

The discovery is a read of the command line (and, for llama.cpp programs, its environment
variables). Nothing here runs the command except `execute_command`, which tests replace.
"""

import os
import re
import shlex
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

from holup.api import Report
from holup.findings import Finding, Severity
from holup.pairing import BASE, LORA, MMPROJ
from holup.pipeline import Outcome, Scanned, ScanSettings, finish, quiet, scan_targets
from holup.remote import hf_files, is_remote, parse_hf
from holup.report import render_text
from holup.runtimes import Run, Runtime, check_command, run_version, runtime_findings
from holup.stores import expand_store, is_store
from holup.textutil import printable

EXIT_REFUSED = 2  # nothing to scan, a scan that could not run, or a command that would not start
EXIT_BLOCKED = 3  # a model failed the scan

# Flags that name one model file. Each maps to the environment variable llama.cpp reads for it.
PATH_FLAGS = {
    "-m": "LLAMA_ARG_MODEL",
    "--model": "LLAMA_ARG_MODEL",
    "-md": None,
    "--model-draft": None,
    "--spec-draft-model": None,
    "-mm": "LLAMA_ARG_MMPROJ",
    "--mmproj": "LLAMA_ARG_MMPROJ",
}
# Flags that take comma-separated files, each possibly as FILE:SCALE.
LIST_FLAGS = {
    "--lora": None,
    "--lora-scaled": None,
    "--control-vector": None,
    "--control-vector-scaled": None,
    "--shard": None,
    "--ple": None,
}
URL_FLAGS = {
    "-mu": "LLAMA_ARG_MODEL_URL",
    "--model-url": "LLAMA_ARG_MODEL_URL",
    "-mmu": "LLAMA_ARG_MMPROJ_URL",
    "--mmproj-url": "LLAMA_ARG_MMPROJ_URL",
}
HF_FLAGS = {
    "-hf": "LLAMA_ARG_HF_REPO",
    "-hfr": "LLAMA_ARG_HF_REPO",
    "--hf-repo": "LLAMA_ARG_HF_REPO",
    "-hfd": None,
    "-hfrd": None,
    "--hf-repo-draft": None,
    "--spec-draft-hf": None,
}
HF_FILE_FLAGS = {"-hff": "LLAMA_ARG_HF_FILE", "--hf-file": "LLAMA_ARG_HF_FILE"}
VALUE_FLAGS = PATH_FLAGS | LIST_FLAGS | URL_FLAGS | HF_FLAGS | HF_FILE_FLAGS

OLLAMA_VERBS = ("run", "pull", "create")
OLLAMA_VALUE_FLAGS = {"-f", "--file", "-q", "--quantize", "--keepalive", "--format"}
_HF_ARG = re.compile(r"([A-Za-z0-9._-]+)/([A-Za-z0-9._-]+)(?::([A-Za-z0-9._-]+))?")
_DEFAULT_QUANT = "Q4_K_M"
_URL_VARS = ("LLAMA_ARG_MODEL_URL", "LLAMA_ARG_MMPROJ_URL")


@dataclass(frozen=True)
class Found:
    """A target holup will scan, and where on the command line it came from."""

    spec: str
    source: str
    fallback: str | None = None  # an hf:// repository: scan its first .gguf if `spec` matches none
    role: str | None = None  # base, adapter or projector, for the checks that need two files


@dataclass
class Discovery:
    targets: list[Found] = field(default_factory=list)
    unscannable: list[str] = field(default_factory=list)  # models that exist only after a download
    notes: list[str] = field(default_factory=list)


def _quant_glob(quant: str) -> str:
    """`*Q4_K_M[-.]*gguf` written to match in any letter case: the tag must end at a dash (a
    shard suffix) or the extension, so Q6_K does not also take Q6_K_XL."""
    folded = "".join(f"[{c.lower()}{c.upper()}]" if c.isalpha() else c for c in quant)
    return f"*{folded}[-.]*gguf"


def _role(flag: str) -> str | None:
    """What a model flag's file is for the pair checks."""
    if flag in ("-m", "--model", "-mu", "--model-url"):
        return BASE
    if flag in ("-mm", "--mmproj", "-mmu", "--mmproj-url"):
        return MMPROJ
    if flag in ("--lora", "--lora-scaled"):
        return LORA
    return None


_VAR_ROLES = {
    "LLAMA_ARG_MODEL": BASE,
    "LLAMA_ARG_MODEL_URL": BASE,
    "LLAMA_ARG_MMPROJ": MMPROJ,
    "LLAMA_ARG_MMPROJ_URL": MMPROJ,
}


def _hf_target(repo: str, file: str | None) -> Found | None:
    match = _HF_ARG.fullmatch(repo)
    if match is None:
        return None
    org, name, quant = match.groups()
    base = f"hf://{org}/{name}"
    if file:
        return Found(f"{base}/{file}", "-hf with -hff")
    if quant:
        return Found(f"{base}/{_quant_glob(quant)}", f"-hf :{quant}")
    return Found(f"{base}/{_quant_glob(_DEFAULT_QUANT)}", "-hf", fallback=base)


def _split_option(arg: str) -> tuple[str, str | None]:
    if arg.startswith("-") and "=" in arg:
        name, _, value = arg.partition("=")
        return name, value
    return arg, None


def _looks_remote(value: str) -> bool:
    return is_remote(value) or value.lower().startswith("hf://") or is_store(value)


def _local_or_remote(
    value: str, source: str, out: Discovery, certain: bool, role: str | None = None
) -> None:
    """Add a path or URL. A local path that is not there is skipped: nothing can load it."""
    if not value:
        return
    if _looks_remote(value) or Path(value).exists():
        out.targets.append(Found(value, source, role=role))
    elif certain or value.lower().endswith(".gguf"):
        out.notes.append(f"{printable(value, 200)} ({source}) does not exist, so nothing to scan")


def _ollama(argv: Sequence[str], out: Discovery) -> bool:
    if Path(argv[0]).name.lower().removesuffix(".exe") != "ollama" or len(argv) < 2:
        return False
    if argv[1] not in OLLAMA_VERBS:
        return True
    verb, name, skip = argv[1], None, False
    for arg in argv[2:]:
        if skip:
            skip = False
        elif arg in OLLAMA_VALUE_FLAGS:
            skip = True
        elif not arg.startswith("-"):
            name = arg
            break
    if name is None:
        return True
    spec = f"ollama://{name if _has_tag(name) else name + ':latest'}"
    if _in_store(spec):
        out.targets.append(Found(spec, f"ollama {verb}"))
    elif verb == "create":
        out.notes.append(
            f"ollama create builds {printable(name, 100)} from its Modelfile, which holup "
            "cannot read ahead of time; pass the GGUF it names with --target"
        )
    else:
        out.unscannable.append(
            f"ollama {verb} {printable(name, 100)}: not in the Ollama store, and Ollama "
            "downloads it as it runs, so it cannot be scanned first"
        )
    return True


def _has_tag(name: str) -> bool:
    return ":" in name.rsplit("/", 1)[-1]


def _in_store(spec: str) -> bool:
    try:
        return bool(expand_store(spec, False, quiet, quiet))
    except OSError:
        return False


def discover(argv: Sequence[str], env: Mapping[str, str] | None = None) -> Discovery:
    """The models a command line names. `argv[0]` is the program."""
    env = os.environ if env is None else env
    out = Discovery()
    if not argv:
        return out
    if _ollama(argv, out):
        return out
    hf_repos: list[str] = []
    hf_file: str | None = None
    seen_env: set[str] = set()
    index = 1
    while index < len(argv):
        name, inline = _split_option(argv[index])
        index += 1
        if name not in VALUE_FLAGS:
            if name.lower().endswith(".gguf"):
                _local_or_remote(name, "argument", out, certain=True)
            elif inline and inline.lower().endswith(".gguf"):
                _local_or_remote(inline, name, out, certain=True)
            continue
        if inline is None:
            if index >= len(argv):
                break
            value = argv[index]
            index += 1
        else:
            value = inline
        if (var := VALUE_FLAGS[name]) is not None:
            seen_env.add(var)
        _flag_value(name, value, out, hf_repos)
        if name in HF_FILE_FLAGS:
            hf_file = value
    program = Path(argv[0]).name.lower()
    if program.startswith("llama"):
        _from_environment(env, seen_env, out, hf_repos)
        hf_file = hf_file or env.get("LLAMA_ARG_HF_FILE") or None
    for repo in hf_repos:
        found = _hf_target(repo, hf_file)
        if found is None:
            out.unscannable.append(f"-hf {printable(repo, 100)}: not ORG/REPO[:QUANT]")
        else:
            out.targets.append(replace(found, role=BASE))
    return out


def _flag_value(name: str, value: str, out: Discovery, hf_repos: list[str]) -> None:
    if name in PATH_FLAGS or name in URL_FLAGS:
        _local_or_remote(value, name, out, certain=False, role=_role(name))
    elif name in LIST_FLAGS:
        for item in value.split(","):
            _local_or_remote(_without_scale(item, name), name, out, False, _role(name))
    elif name in HF_FLAGS:
        if HF_FLAGS[name] is None:
            found = _hf_target(value, None)
            if found is None:
                out.unscannable.append(f"{name} {printable(value, 100)}: not ORG/REPO[:QUANT]")
            else:
                out.targets.append(Found(found.spec, name, found.fallback))  # a draft: no role
        else:
            hf_repos.append(value)


def _without_scale(item: str, flag: str) -> str:
    if flag.endswith("-scaled") and ":" in item:
        return item.rsplit(":", 1)[0]
    return item


def _from_environment(
    env: Mapping[str, str], seen: set[str], out: Discovery, hf_repos: list[str]
) -> None:
    """llama.cpp reads these when the flag is absent from the command line."""
    for var in (
        "LLAMA_ARG_MODEL",
        "LLAMA_ARG_MMPROJ",
        "LLAMA_ARG_MODEL_URL",
        "LLAMA_ARG_MMPROJ_URL",
    ):
        if var not in seen and env.get(var):
            _local_or_remote(env[var], var, out, certain=False, role=_VAR_ROLES[var])
    if "LLAMA_ARG_HF_REPO" not in seen and env.get("LLAMA_ARG_HF_REPO"):
        hf_repos.append(env["LLAMA_ARG_HF_REPO"])


# ---------------------------------------------------------------------------------------------
# Deciding and running.

Execute = Callable[[list[str]], int]


def execute_command(argv: list[str]) -> int:
    """Replace this process with the command (POSIX), or run it and return its exit code."""
    sys.stdout.flush()
    sys.stderr.flush()
    if os.name == "nt":
        return subprocess.run(argv, check=False).returncode
    os.execvp(argv[0], argv)
    return 0  # not reached


def _scan(found: list[Found], settings: ScanSettings, say: Callable[[str], None]) -> Outcome:
    scanned: list[Scanned] = []
    errors = []
    for item in found:
        roles = {item.spec: item.role} if item.role else None
        got, failed = scan_targets([item.spec], settings, roles=roles)
        if item.fallback and failed and any("no files match" in e.message for e in failed):
            try:
                files = hf_files(parse_hf(item.fallback), settings.options)
            except (ValueError, OSError):
                files = []
            if files:
                shown = files[0].display
                got, failed = scan_targets(
                    [shown], settings, roles={shown: item.role} if item.role else None
                )
        scanned += got
        errors += failed
        for error in failed:
            say(error.message)
    return Outcome(finish(scanned, settings), errors)


def run_guard(
    command: Sequence[str],
    settings: ScanSettings,
    explicit: Sequence[str] = (),
    discovering: bool = True,
    allow_no_model: bool = False,
    allow_unscanned: bool = False,
    dry_run: bool = False,
    execute: Execute = execute_command,
    env: Mapping[str, str] | None = None,
    runtime_run: Run = run_version,
) -> int:
    """Scan what `command` will load, then run it or refuse. Returns the exit code."""

    def say(message: str) -> None:
        print(f"holup guard: {message}", file=sys.stderr)

    found = discover(command, env) if discovering else Discovery()
    for spec in explicit:
        found.targets.append(Found(spec, "--target"))
    targets = list({t.spec: t for t in found.targets}.values())
    for note in found.notes:
        say(f"note: {note}")

    runtime, runtime_found = _runtime(command, settings, env, runtime_run)
    for finding in runtime_found:
        label = "note" if finding.severity < Severity.LOW else "WARNING"
        say(f"{label}: {finding.rule_id} {finding.message}")
    runtime_blocked = _runtime_fails(runtime_found, runtime, settings)

    outcome = _scan(targets, settings, say) if targets else Outcome()
    report = Report(outcome, settings.fail_on, settings.policy)
    problems = report.errors + found.unscannable
    nothing = not report.files and not found.unscannable

    if nothing and not allow_no_model:
        decision, code, why = "refused", EXIT_REFUSED, "no model found in the command"
        say(f"{why}; use --target to name one, or --allow-no-model to run anyway")
    elif report.blocked:
        decision, code, why = "blocked", EXIT_BLOCKED, "a model failed the scan"
        sys.stderr.write(render_text(outcome.results))
        say(f"blocked: {why}; the command was not run")
    elif runtime_blocked:
        decision, code, why = "blocked", EXIT_BLOCKED, "the runtime has a known advisory"
        say(f"blocked: {why}; the command was not run (update it, or relax fail-on)")
    elif problems and not allow_unscanned:
        decision, code, why = "refused", EXIT_REFUSED, "a model could not be scanned"
        for problem in found.unscannable:
            say(problem)
        say(f"refused: {why}; use --allow-unscanned to run anyway")
    else:
        decision, code, why = "run", 0, "clean"
        if problems:
            for problem in found.unscannable:
                say(problem)
            say(
                f"WARNING: running with {len(problems)} model(s) NOT scanned "
                "(--allow-unscanned); nothing vouches for them"
            )
        elif report.files:
            say(f"{len(report.files)} file(s) scanned, clean")

    if dry_run:
        _print_plan(targets, found, decision, code, command, runtime, runtime_found)
        return code
    if code:
        return code
    try:
        return execute(list(command))
    except OSError as exc:
        say(f"cannot run {printable(command[0], 100)}: {exc.strerror or exc}")
        return 127


def _runtime(
    command: Sequence[str],
    settings: ScanSettings,
    env: Mapping[str, str] | None,
    run: Run,
) -> tuple[Runtime | None, list[Finding]]:
    """The llama.cpp or Ollama program the command starts, and its HU901 to HU903 findings."""
    runtime = check_command(command, env, run)
    if runtime is None:
        return None, []
    levels = settings.policy.severities_for(runtime.path) if settings.policy else {}
    return runtime, runtime_findings(runtime, levels)


def _runtime_fails(found: list[Finding], runtime: Runtime | None, settings: ScanSettings) -> bool:
    """A runtime advisory blocks only when the user set a threshold: --fail-on, or the policy's
    fail-on. Without one the advisory is a warning."""
    word = settings.fail_on
    if word is None and settings.policy is not None and runtime is not None:
        word = settings.policy.fail_on_for(runtime.path)
    if word is None or word.lower() == "none":
        return False
    threshold = Severity.parse(word)
    return any(f.severity >= threshold for f in found)


def _print_plan(
    targets: list[Found],
    found: Discovery,
    decision: str,
    code: int,
    command: Sequence[str],
    runtime: Runtime | None = None,
    runtime_found: Sequence[Finding] = (),
) -> None:
    print("holup guard: dry run, the command was not run")
    print("targets:")
    for target in targets:
        print(f"  {printable(target.spec, 300)}  ({target.source})")
    for problem in found.unscannable:
        print(f"  not scannable: {problem}")
    if not targets and not found.unscannable:
        print("  (none)")
    if runtime is not None:
        count = len(runtime_found)
        print(f"runtime: {runtime.name} {runtime.shown_version} ({count} finding(s))")
    suffix = f" (exit {code})" if code else ""
    print(f"decision: {decision}{suffix}")
    print(f"command: {shlex.join(command)}")

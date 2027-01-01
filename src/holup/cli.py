import argparse
import contextlib
import json
import os
import signal
import sys
import threading
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import date
from pathlib import Path

from holup import __version__
from holup import server as server_mod
from holup.adapters import describe
from holup.baseline import (
    DEFAULT_FILE,
    Baseline,
    entries_from,
    load_baseline,
    updated_entries,
    without_fixed,
    write_baseline,
)
from holup.cardcheck import base_card
from holup.cardcheck import text_lines as card_text_lines
from holup.cards import Card, CardCache
from holup.carve import carve_file
from holup.docs import rules_markdown
from holup.engine import ScanResult
from holup.findings import Finding, Severity
from holup.ggml_types import GGML_TYPES
from holup.gguf import Limits
from holup.guard import Execute, execute_command, run_guard
from holup.ignore import IgnoreRules, load_ignore
from holup.knownbad import KnownBad
from holup.lineage import DEFAULT_DEPTH, DEFAULT_FETCHES, Lineage
from holup.lineage import text_lines as lineage_text
from holup.ollama import sha256_file
from holup.pairing import plan
from holup.pipeline import (
    Item,
    ScanSettings,
    add_card_check,
    check_signing_ready,
    expand,
    fails,
    identify_templates,
    parse_upstream,
    policy_source,
    report_failure,
    report_note,
    resolve_ignore,
    resolve_known_bad,
    resolve_policy,
    run_scan,
    scan_error,
    scan_item,
    source_repo,
    threshold_for,
    wants_card_check,
)
from holup.pipeline import display as item_display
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
from holup.provenance import ProvenanceReport, identity_text
from holup.remote import (
    HfTarget,
    HubListing,
    RemoteFile,
    RemoteOptions,
    display_url,
    hf_blobs,
    human_size,
    is_remote,
    parse_hf,
)
from holup.report import FORMATS, render
from holup.report import _finding_dict as finding_dict
from holup.rules import ALL_RULES, rule_by_id
from holup.rules.template import extract_templates
from holup.runtimes import (
    find_runtimes,
    load_advisories,
    render_text,
    runtime_findings,
    to_dict,
)
from holup.stores import (
    STORES,
    StoreItem,
    is_store,
    store_rows,
)
from holup.textutil import printable
from holup.watch import add_parser as add_watch_parser
from holup.watch import cmd_watch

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


def _tail_bytes(text: str) -> int:
    """A byte count for --max-tail-bytes, where 0 is allowed and turns the tail check off."""
    if text.strip() == "0":
        return 0
    return _byte_size(text)


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None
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
        "--max-tail-bytes",
        type=_tail_bytes,
        metavar="BYTES",
        help="most bytes to fetch per remote file to inspect what no tensor claims, for "
        "hidden payloads (default 2M, the start and end of a large region; 0 turns it off)",
    )
    parser.add_argument(
        "--timeout",
        type=_seconds,
        metavar="SECONDS",
        help="timeout for each remote request (default 30)",
    )


def _upstream_target(text: str) -> HfTarget:
    """hf://ORG/REPO[@REV] for --upstream."""
    try:
        return parse_upstream(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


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
        help="compare chat templates and model cards with this repository instead of the one "
        "the file names",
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


def _add_check_flags(parser: argparse.ArgumentParser, judging: bool = True) -> None:
    """The options `scan` and `guard` share: how a target is scanned and judged. `judging` is
    False for the baseline commands, which record findings and do not pass or fail them."""
    _add_by_magic_flag(parser)
    parser.add_argument(
        "--verify-blobs",
        action="store_true",
        help="hash Ollama GGUF blobs and compare them with their digests (slow for large models)",
    )
    if judging:
        parser.add_argument(
            "--fail-on",
            metavar="SEVERITY",
            help="exit 1 when a finding is at or above this severity: info, low, medium "
            "(default), high, critical or none; overrides the policy's fail-on",
        )
        parser.add_argument(
            "--baseline",
            metavar="FILE",
            help="a baseline from `holup baseline create`: findings in it are counted, not "
            "reported, and --fail-on applies to new findings only",
        )
    parser.add_argument("--ignore-file", help="ignore rules (default: .holupignore if present)")
    _add_policy_flags(parser)
    parser.add_argument(
        "--online",
        action="store_true",
        help="compare chat templates with the upstream model's (needs network; see `provenance`)",
    )
    _add_upstream_flag(parser)
    parser.add_argument(
        "--no-fingerprints",
        action="store_true",
        help="skip the offline comparison of chat templates with the official ones",
    )
    parser.add_argument(
        "--known-bad",
        metavar="FILE",
        help="a list of known-bad SHA-256 values of files, chat templates and unclaimed byte "
        "regions (rules HU801 to HU803; see docs/supply-chain.md); overrides the policy's "
        "known-bad",
    )
    parser.add_argument(
        "--hash-files",
        action="store_true",
        help="with --known-bad, also hash local files in full to check whole-file entries "
        "(slow for large models; Hugging Face files use the Hub's hash instead)",
    )
    parser.add_argument(
        "--weights",
        action="store_true",
        help="also read tensor data of local files and check it (rules HU331 to HU337): NaN or "
        "infinite values and scales, zeroed tensors. Reads the whole file; slow on large models",
    )
    parser.add_argument(
        "--weights-sample",
        type=_percent,
        metavar="PERCENT",
        help="with --weights, read only this percentage (1 to 100) of each large tensor; "
        "implies --weights",
    )
    parser.add_argument("--max-string-bytes", type=int, help="skip strings larger than this")
    parser.add_argument("--max-array-length", type=int, help="treat longer arrays as implausible")
    parser.add_argument("--max-array-depth", type=int, help="treat deeper nesting as hostile")
    _add_remote_flags(parser)


def _percent(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        value = 0
    if not 1 <= value <= 100:
        raise argparse.ArgumentTypeError("expected a whole number from 1 to 100")
    return value


def _add_target_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "paths",
        nargs="*",
        help="GGUF files, directories searched for *.gguf, https:// URLs, hf:// targets or "
        "store targets (ollama://, lmstudio://, hf-cache://, llamacpp://)",
    )
    for name in STORES:
        parser.add_argument(
            f"--{name}", action="store_true", help=f"scan the whole {name}:// store"
        )
    parser.add_argument("--stores", action="store_true", help="scan all four local model stores")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="holup",
        description="Weigh a GGUF model file before you load it.",
    )
    parser.add_argument("--version", action="version", version=f"holup {__version__}")
    sub = parser.add_subparsers(dest="command")

    scan = sub.add_parser("scan", help="scan files and directories, for people or for CI")
    _add_target_args(scan)
    scan.add_argument("--format", choices=FORMATS, default="text")
    scan.add_argument("--output", help="write the report to this file instead of stdout")
    scan.add_argument(
        "--lora",
        action="append",
        default=[],
        metavar="FILE",
        help="a LoRA adapter to check against the one base model named as the target (repeat "
        "for several); each file may be local, a URL or hf://",
    )
    scan.add_argument(
        "--mmproj",
        action="append",
        default=[],
        metavar="FILE",
        help="a multimodal projector to check against the one base model named as the target",
    )
    scan.add_argument(
        "--update-baseline",
        action="store_true",
        help="with --baseline: after the scan, accept every current finding into the baseline "
        "file and exit 0 (see `holup baseline update`)",
    )
    _add_check_flags(scan)

    baseline = sub.add_parser(
        "baseline",
        help="record today's findings so a scan reports only new ones",
        description="Adopt holup in CI without fixing every finding first: `create` writes the "
        "findings now present, `scan --baseline FILE` reports and fails on new ones only.",
    )
    baseline_sub = baseline.add_subparsers(dest="baseline_command")
    create = baseline_sub.add_parser("create", help="scan targets and write a baseline file")
    _add_target_args(create)
    create.add_argument(
        "--output", default=DEFAULT_FILE, help=f"baseline file (default {DEFAULT_FILE})"
    )
    create.add_argument("--force", action="store_true", help="overwrite an existing file")
    _add_check_flags(create, judging=False)
    update = baseline_sub.add_parser(
        "update", help="rescan targets and rewrite an existing baseline file"
    )
    _add_target_args(update)
    update.add_argument(
        "--baseline", default=DEFAULT_FILE, metavar="FILE", help=f"default {DEFAULT_FILE}"
    )
    update.add_argument(
        "--prune",
        action="store_true",
        help="only drop entries that are fixed; do not accept new findings",
    )
    _add_check_flags(update, judging=False)

    guard = sub.add_parser(
        "guard",
        help="scan the models a command will load, then run it or refuse",
        usage="holup guard [options] -- COMMAND [ARGS...]",
        description="Find the models COMMAND will load, scan them, and run COMMAND only if they "
        "pass. Exit codes: COMMAND's own when it runs, 3 when a model is blocked, 2 when there is "
        "nothing to scan or a scan could not run.",
    )
    guard.add_argument(
        "--target", action="append", default=[], metavar="TARGET", help="also scan this target"
    )
    guard.add_argument("--no-discover", action="store_true", help="scan only the --target values")
    guard.add_argument(
        "--allow-no-model", action="store_true", help="run a command that names no model"
    )
    guard.add_argument(
        "--allow-unscanned",
        action="store_true",
        help="run even when a model could not be scanned (a loud warning is printed)",
    )
    guard.add_argument(
        "--dry-run", action="store_true", help="print the targets, the decision and the command"
    )
    _add_check_flags(guard)

    inspect = sub.add_parser("inspect", help="show the structure of one file and its findings")
    inspect.add_argument("files", nargs="+", metavar="file", help="a file, URL or hf:// target")
    _add_policy_flags(inspect)
    inspect.add_argument(
        "--online",
        action="store_true",
        help="compare the license and base model with the model cards (needs network)",
    )
    _add_upstream_flag(inspect)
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
    prov.add_argument(
        "--online",
        action="store_true",
        help="fetch the upstream model's templates (model card and metadata) instead of using "
        "the offline fingerprint database",
    )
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
        help="ignore what differs between quants of one model (see docs/tools.md)",
    )
    diff.add_argument(
        "--diff", action="store_true", help="show the unified diff of changed chat templates"
    )
    _add_remote_flags(diff)

    bom = sub.add_parser("bom", help="write a CycloneDX or SPDX ML-BOM for GGUF files")
    bom.add_argument("targets", nargs="+", metavar="TARGET", help="a file, directory, URL or store")
    bom.add_argument("--output", help="write the BOM to this file instead of stdout")
    bom.add_argument(
        "--format",
        choices=("cyclonedx", "spdx"),
        default="cyclonedx",
        help="CycloneDX 1.6 (default) or SPDX 3.0 with the AI profile",
    )
    bom.add_argument(
        "--hash",
        action="store_true",
        help="hash local and store files in full (hf:// hashes come from the Hub, no download)",
    )
    bom.add_argument(
        "--online",
        action="store_true",
        help="add the base models' licenses from their model cards (needs network)",
    )
    _add_upstream_flag(bom)
    _add_remote_flags(bom)

    lineage = sub.add_parser(
        "lineage",
        help="walk a model's base-model chain, with the license at each step (needs network)",
    )
    lineage.add_argument(
        "targets", nargs="+", metavar="TARGET", help="a GGUF file, URL or hf:// target"
    )
    lineage.add_argument(
        "--online",
        action="store_true",
        help="for a local file or URL: follow the base models its metadata names (hf:// targets "
        "always do)",
    )
    _add_upstream_flag(lineage)
    lineage.add_argument("--format", choices=("text", "json"), default="text")
    lineage.add_argument(
        "--max-depth",
        type=_positive_int,
        default=DEFAULT_DEPTH,
        metavar="N",
        help=f"most steps to follow above the file (default {DEFAULT_DEPTH})",
    )
    lineage.add_argument(
        "--max-requests",
        type=_positive_int,
        default=DEFAULT_FETCHES,
        metavar="N",
        help=f"most model cards to fetch per run (default {DEFAULT_FETCHES})",
    )
    _add_remote_flags(lineage)

    san = sub.add_parser(
        "sanitize", help="write a cleaned copy of a local GGUF file (the input is never changed)"
    )
    san.add_argument("file", metavar="FILE", help="a local GGUF file")
    san.add_argument("--output", "-o", metavar="OUT", help="where to write the cleaned copy")
    san.add_argument(
        "--keep-tail",
        action="store_true",
        help="keep bytes after the last tensor (default: remove them, keeping the padding)",
    )
    san.add_argument(
        "--remove-gaps",
        action="store_true",
        help="close unclaimed gaps between tensors by rewriting tensor offsets, alignment kept",
    )
    san.add_argument(
        "--zero-unclaimed",
        action="store_true",
        help="overwrite bytes no tensor claims (padding and gaps) with zeros, offsets unchanged",
    )
    san.add_argument(
        "--keep-invisible",
        action="store_true",
        help="do not strip invisible and bidirectional control characters from metadata strings",
    )
    san.add_argument(
        "--template-file",
        action="append",
        default=[],
        metavar="[NAME=]FILE",
        help="replace a chat template with the text of FILE (NAME= picks a named template)",
    )
    san.add_argument(
        "--template-from-upstream",
        action="store_true",
        help="replace chat templates with the upstream model's (needs network; see `provenance`)",
    )
    _add_upstream_flag(san)
    san.add_argument(
        "--dry-run", action="store_true", help="report what would change, write nothing"
    )
    san.add_argument("--force", action="store_true", help="replace OUT if it exists")
    san.add_argument(
        "--no-verify",
        action="store_true",
        help="skip re-reading the finished file to check every byte against the plan",
    )
    san.add_argument("--format", choices=("text", "json"), default="text")
    _add_remote_flags(san)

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

    vsig = sub.add_parser(
        "verify-signature",
        help="verify an OpenSSF model signing signature for a file or model directory",
        description="Check a model-signing signature (a Sigstore bundle, by convention "
        "model.sig) against a public key, trusted certificates or a Sigstore identity, and "
        "show who signed it and what it covers. Needs the signing extra: pip install "
        "'holup[signing]'. Exit codes: 0 verified, 1 does not verify or does not match, 2 "
        "usage error, unreadable signature or missing extra.",
    )
    vsig.add_argument("path", help="a local GGUF file or a model directory")
    vsig.add_argument(
        "--signature",
        metavar="FILE",
        help="the signature file (default: NAME.sig or model.sig beside a file or in a directory)",
    )
    vsig.add_argument("--public-key", metavar="FILE", help="verify against this PEM public key")
    vsig.add_argument(
        "--certificate-chain",
        action="append",
        metavar="FILE",
        help="verify against these trusted PEM certificates (repeat for several)",
    )
    vsig.add_argument(
        "--ca-roots",
        action="store_true",
        help="verify a certificate signature against the CA roots that ship with certifi",
    )
    vsig.add_argument("--identity", help="Sigstore: the expected signer, for example an e-mail")
    vsig.add_argument(
        "--issuer",
        help="Sigstore: the expected OIDC issuer, for example https://accounts.google.com",
    )
    vsig.add_argument(
        "--trust-config",
        metavar="FILE",
        help="Sigstore: a private instance's trust configuration (no public trust root fetch)",
    )
    vsig.add_argument("--staging", action="store_true", help="Sigstore: use the staging instance")
    vsig.add_argument("--format", choices=("text", "json"), default="text")

    carve = sub.add_parser(
        "carve",
        help="write the hidden regions of a local file out as inert files",
        description="Find the bytes no tensor claims and the binary metadata values that hold an "
        "executable, archive, script or pickle, and write each to DIR as a .bin file (owner "
        "read/write only, never executable) with a manifest.json. Nothing is run or unpacked. "
        "Exit codes: 1 when something was written, 0 when there was nothing to carve.",
    )
    carve.add_argument("file", help="a local GGUF file")
    carve.add_argument("--output", required=True, metavar="DIR", help="directory to write to")
    carve.add_argument(
        "--max-region-bytes",
        type=_byte_size,
        metavar="BYTES",
        help="most bytes written per region (default 256M; longer regions are cut and marked)",
    )
    carve.add_argument("--format", choices=("text", "json"), default="text")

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

    runtimes = sub.add_parser(
        "runtimes",
        help="list the llama.cpp and Ollama programs on this machine and their known advisories",
        description="Find llama.cpp programs (llama, llama-server, llama-cli, ...) and Ollama on "
        "PATH, read each version by running `PROGRAM --version` (nothing else is run, with a "
        "short timeout) and print the GGUF parser advisories that apply (rules HU901 to HU903). "
        "Exit 1 when one is at or above --fail-on.",
    )
    runtimes.add_argument("--format", choices=("text", "json"), default="text")
    runtimes.add_argument(
        "--search",
        action="append",
        default=[],
        metavar="DIR",
        help="also look in this directory, for example a llama.cpp build/bin (repeatable)",
    )
    runtimes.add_argument(
        "--fail-on",
        metavar="SEVERITY",
        help="exit 1 when an advisory is at or above this severity: info, low, medium, high, "
        "critical or none (default: the policy's fail-on, else medium)",
    )
    _add_policy_flags(runtimes)

    add_watch_parser(sub)

    serve = sub.add_parser(
        "serve",
        help="scan over HTTP: uploads, local files under --root, optionally remote targets",
        description="Serve scans over HTTP for registries and upload pipelines. It listens on "
        "127.0.0.1 and reads local files only under --root. See docs/serve.md for the threat "
        "model.",
    )
    serve.add_argument("--host", default="127.0.0.1", help="address to bind (default 127.0.0.1)")
    serve.add_argument("--port", type=int, default=8080, help="port to listen on (default 8080)")
    serve.add_argument(
        "--root",
        action="append",
        default=[],
        metavar="DIR",
        help="a directory whose files may be scanned by path (repeat for several); without one, "
        "only uploads are accepted",
    )
    serve.add_argument(
        "--allow-remote",
        action="store_true",
        help="also scan hf:// and https:// targets (the server then makes outbound requests)",
    )
    serve.add_argument(
        "--token-file",
        metavar="FILE",
        help="file holding the bearer token; else the HOLUP_SERVE_TOKEN environment variable",
    )
    serve.add_argument(
        "--max-upload",
        type=_byte_size,
        default=server_mod.DEFAULT_MAX_UPLOAD,
        metavar="BYTES",
        help="largest upload accepted (default 1G; K, M, G suffixes)",
    )
    serve.add_argument(
        "--max-concurrent",
        type=int,
        default=server_mod.DEFAULT_MAX_CONCURRENT,
        metavar="N",
        help="scans running at once; more get 503 (default 2)",
    )
    serve.add_argument(
        "--read-timeout",
        type=_seconds,
        default=server_mod.DEFAULT_TIMEOUT,
        metavar="SECONDS",
        help="drop a client that sends nothing for this long (default 30)",
    )
    serve.add_argument(
        "--upload-timeout",
        type=_seconds,
        default=server_mod.DEFAULT_BODY_DEADLINE,
        metavar="SECONDS",
        help="longest an upload may take in all (default 600)",
    )
    serve.add_argument(
        "--temp-dir", metavar="DIR", help="where uploads are stored while scanned (default: system)"
    )
    serve.add_argument(
        "--fail-on",
        metavar="SEVERITY",
        help="severity that makes the X-Holup-Verdict header say findings (default medium)",
    )
    serve.add_argument("--policy", metavar="FILE", help="a policy file (never discovered)")
    serve.add_argument("--ignore-file", metavar="FILE", help="ignore rules (never discovered)")
    serve.add_argument("--known-bad", metavar="FILE", help="a known-bad list (HU801 to HU803)")
    serve.add_argument("--max-string-bytes", type=int, help="skip strings larger than this")
    serve.add_argument("--max-array-length", type=int, help="treat longer arrays as implausible")
    serve.add_argument("--max-array-depth", type=int, help="treat deeper nesting as hostile")
    _add_remote_flags(serve)

    rules = sub.add_parser("rules", help="list the rule catalog")
    rules.add_argument("--markdown", action="store_true", help="print the catalog as Markdown")
    rules.add_argument("ids", nargs="*", metavar="ID", help="show the full rationale for these")
    return parser


def _finding_line(f: Finding) -> str:
    where = f" [{f.location}]" if f.location else ""
    return f"  {f.rule_id} {f.severity.label:<8} {f.message}{where}"


def _unreadable(result: ScanResult) -> str:
    if result.gguf.format != "gguf":
        return f"a {result.gguf.format} file, which this command does not read"
    return result.gguf.problems[0].message if result.gguf.problems else "unreadable"


def _print_inspect(result: ScanResult, policy: Policy | None = None) -> None:
    g = result.gguf
    print(f"file:     {result.path}")
    if policy is not None:
        extra = ""
        if policy.require.provenance:
            extra = " (the provenance requirement needs `scan`, not checked here)"
        print(f"policy:   {printable(policy.origin, 200)}{extra}")
    print(f"size:     {g.size} bytes")
    if g.format != "gguf":
        print(f"format:   {g.format}")
    if result.fetched is not None:
        print(f"fetched:  {human_size(result.fetched)} of {human_size(g.size)}")
    if g.version is not None:
        print(f"version:  {g.version}")
    print(f"metadata: {len(g.metadata)} keys (header says {g.kv_count})")
    print(f"tensors:  {len(g.tensors)} (header says {g.tensor_count})")
    if g.complete and g.format == "gguf":
        print(f"align:    {g.alignment}, tensor data starts at {g.data_start}")
    elif g.complete:
        print(f"header:   {g.data_start - 8} bytes of JSON, tensor data starts at {g.data_start}")
    for key in ("general.architecture", "general.name", "general.file_type"):
        value = g.get(key)
        if value is not None:
            print(f"{key}: {value}")
    for line in describe(g):
        print(line)
    types = Counter(
        (t.dtype or "?")
        if g.format != "gguf"
        else (GGML_TYPES[t.ggml_type].name if t.ggml_type in GGML_TYPES else "?")
        for t in g.tensors
    )
    if types:
        print("tensor types: " + ", ".join(f"{n} x {name}" for name, n in types.most_common()))
    for identity in result.identities:
        print(f"template: {identity_text(identity)}")
    if result.card_check is not None:
        print("model card cross-check:")
        for line in card_text_lines(result.card_check):
            print(line)
    if result.lineage is not None and result.lineage.resolved:
        print("base-model lineage:")
        for line in lineage_text(result.lineage):
            print(f"  {line}")
    print(f"findings: {len(result.findings)}")
    for finding in sorted(result.findings, key=lambda f: -f.severity):
        print(_finding_line(finding))


def _remote_options(args: argparse.Namespace) -> RemoteOptions | None:
    try:
        return RemoteOptions.from_env(
            args.max_remote_bytes, args.timeout, max_tail_bytes=args.max_tail_bytes
        )
    except ValueError as exc:
        print(f"holup: {exc}", file=sys.stderr)
        return None


def _load_policy(args: argparse.Namespace) -> Policy | None:
    """The policy in force: --policy, else discovered, unless --no-policy. Raises PolicyError."""
    return resolve_policy(False if args.no_policy else args.policy)


def _limits(args: argparse.Namespace) -> Limits:
    given = {
        "max_string_bytes": args.max_string_bytes,
        "max_array_length": args.max_array_length,
        "max_array_depth": args.max_array_depth,
    }
    return Limits(**{k: v for k, v in given.items() if v is not None})


def _scan_settings(
    args: argparse.Namespace,
    policy: Policy | None,
    ignore: IgnoreRules | None,
    options: RemoteOptions,
    on_hash: Callable[[StoreItem], None] | None = None,
    baseline: Baseline | None = None,
    known_bad: KnownBad | None = None,
) -> ScanSettings:
    return ScanSettings(
        options=options,
        limits=_limits(args),
        ignore=ignore,
        policy=policy,
        baseline=baseline,
        fail_on=getattr(args, "fail_on", None),
        online=args.online,
        upstream=args.upstream,
        fingerprints=not args.no_fingerprints,
        known_bad=known_bad,
        hash_files=args.hash_files,
        by_magic=args.by_magic,
        verify_blobs=args.verify_blobs,
        weights=args.weights,
        weights_sample=args.weights_sample,
        meter=Meter(getattr(args, "format", "text") == "text"),
        on_hash=on_hash,
        warn=report_failure,
        note=report_note,
    )


def _targets(args: argparse.Namespace) -> list[str]:
    targets = list(args.paths)
    if args.stores:
        targets += [f"{name}://" for name in STORES]
    else:
        targets += [f"{name}://" for name in STORES if getattr(args, name.replace("-", "_"))]
    return targets


def _prepare(
    args: argparse.Namespace, baseline_path: str | None
) -> (
    tuple[IgnoreRules | None, Policy | None, Baseline | None, RemoteOptions, KnownBad | None] | None
):
    """Load what a scan needs. None means something was unusable and has been reported."""
    try:
        fail_on = getattr(args, "fail_on", None)
        if fail_on is not None and fail_on.lower() != "none":
            Severity.parse(fail_on)
        ignore = resolve_ignore(args.ignore_file)
        policy = _load_policy(args)
        check_signing_ready(policy)
        baseline = load_baseline(baseline_path) if baseline_path else None
        known = resolve_known_bad(getattr(args, "known_bad", None), policy)
    except (ValueError, OSError) as exc:
        print(f"holup: {exc}", file=sys.stderr)
        return None
    if policy is not None:
        report_note(f"using policy {printable(policy.origin, 200)}")
        for entry in policy.suppressions:
            if entry.expired(date.today()):
                report_note(
                    f"{entry.describe()} expired on {entry.expires}; it no longer suppresses"
                )
    options = _remote_options(args)
    if options is None:
        return None
    return ignore, policy, baseline, options, known


def _cmd_scan(args: argparse.Namespace) -> int:
    if args.update_baseline and not args.baseline:
        print("holup: --update-baseline needs --baseline FILE", file=sys.stderr)
        return EXIT_USAGE
    prepared = _prepare(args, args.baseline)
    if prepared is None:
        return EXIT_USAGE
    ignore, policy, baseline, options, known = prepared
    targets = _targets(args)
    if not targets:
        print(
            "holup: nothing to scan: give a path or a store flag such as --stores", file=sys.stderr
        )
        return EXIT_USAGE

    def on_hash(item: StoreItem) -> None:
        if args.format == "text":
            size = human_size(item.size)
            print(f"holup: hashing {printable(item.display, 200)} ({size})", file=sys.stderr)

    try:
        targets, roles = plan(targets, args.lora, args.mmproj)
    except ValueError as exc:
        print(f"holup: {exc}", file=sys.stderr)
        return EXIT_USAGE
    settings = _scan_settings(args, policy, ignore, options, on_hash, baseline, known)
    outcome = run_scan(targets, settings, report_failure, roles)
    report = render(
        outcome.results,
        args.format,
        outcome.errors,
        lambda r: threshold_for(r.path, args.fail_on, policy),
    )
    if args.output:
        try:
            Path(args.output).write_text(report, encoding="utf-8")
        except OSError as exc:
            print(f"holup: cannot write {args.output}: {exc.strerror or exc}", file=sys.stderr)
            return EXIT_USAGE
    else:
        sys.stdout.write(report)
    if outcome.errors:
        return EXIT_USAGE
    if args.update_baseline and baseline is not None:
        return _save_baseline(
            baseline.path, updated_entries(baseline, outcome.results), len(outcome.results)
        )
    hit = any(fails(r, args.fail_on, policy) for r in outcome.results)
    return EXIT_FINDINGS if hit else EXIT_OK


def _save_baseline(path: str, entries: list, files: int, overwrite: bool = True) -> int:
    try:
        write_baseline(path, entries, overwrite)
    except FileExistsError:
        print(f"holup: {path} exists, use --force to overwrite it", file=sys.stderr)
        return EXIT_USAGE
    except OSError as exc:
        print(f"holup: cannot write {path}: {exc.strerror or exc}", file=sys.stderr)
        return EXIT_USAGE
    noun = "finding" if len(entries) == 1 else "findings"
    print(f"holup: wrote {path}: {len(entries)} {noun}", file=sys.stderr)
    return EXIT_OK


def _cmd_baseline(args: argparse.Namespace) -> int:
    if args.baseline_command not in ("create", "update"):
        print("holup: baseline needs a subcommand: create or update", file=sys.stderr)
        return EXIT_USAGE
    updating = args.baseline_command == "update"
    prepared = _prepare(args, args.baseline if updating else None)
    if prepared is None:
        return EXIT_USAGE
    ignore, policy, baseline, options, known = prepared
    targets = _targets(args)
    if not targets:
        print(
            "holup: nothing to scan: give a path or a store flag such as --stores", file=sys.stderr
        )
        return EXIT_USAGE
    settings = _scan_settings(args, policy, ignore, options, None, baseline, known)
    outcome = run_scan(targets, settings, report_failure)
    if outcome.errors:
        print("holup: not writing a baseline while a target could not be scanned", file=sys.stderr)
        return EXIT_USAGE
    if baseline is None:
        root = Path(args.output).resolve().parent
        entries = entries_from(outcome.results, root)
        return _save_baseline(args.output, entries, len(outcome.results), overwrite=args.force)
    if args.prune:
        entries = without_fixed(baseline, outcome.results)
    else:
        entries = updated_entries(baseline, outcome.results)
    return _save_baseline(baseline.path, entries, len(outcome.results))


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
        report_failure(message)

    results: list[ScanResult] = []
    cards = CardCache()
    for item in expand(args.files, options, False, fail):
        try:
            result = scan_item(item, Limits(), None, options)
        except OSError as exc:
            fail(scan_error(item, exc))
            continue
        identify_templates(result, source_repo(item))
        asked = bool(getattr(args, "online", False) or getattr(args, "upstream", None))
        if wants_card_check(item, asked):
            add_card_check(
                result,
                item,
                getattr(args, "upstream", None),
                options,
                None,
                cards,
                report_failure,
                asked,
            )
        if policy is not None:
            apply_policy(policy, result, policy_source(item))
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
        found = [
            f
            for f in result.findings
            if f.category in ("chat-template", "runtime") and f.location == key
        ]
        for finding in sorted(found, key=lambda f: -f.severity):
            print(_finding_line(finding))
        if not found:
            print("  no findings")
        if show:
            print("  ---")
            print("  " + printable(source, limit=20000))


def _cmd_provenance(args: argparse.Namespace) -> int:
    from holup.provenance import check_offline, check_provenance, render_json, render_text

    options = _remote_options(args)
    if options is None:
        return EXIT_USAGE
    failed = False

    def fail(message: str) -> None:
        nonlocal failed
        failed = True
        report_failure(message)

    reports: list[ProvenanceReport] = []
    for item in expand(args.targets, options, True, fail):
        try:
            result = scan_item(item, Limits(), None, options)
            repo = item.repo if isinstance(item, RemoteFile) else None
            if args.online or args.upstream is not None:
                report = check_provenance(
                    result.gguf, options, path=result.path, explicit=args.upstream, repo=repo
                )
            else:
                source = f"{repo.org}/{repo.repo}" if repo is not None else None
                report = check_offline(result.gguf, path=result.path, source_repo=source)
        except OSError as exc:
            fail(scan_error(item, exc))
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
    items = expand([raw], options, False, problems.append)
    if problems:
        report_failure(problems[0])
        return None
    if len(items) != 1:
        shown = ", ".join(printable(item_display(i), 200) for i in items[:20])
        report_failure(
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
            result = scan_item(item, Limits(), None, options)
        except OSError as exc:
            report_failure(scan_error(item, exc))
            return EXIT_USAGE
        if result.gguf.version is None:
            first = _unreadable(result)
            report_failure(f"{printable(result.path, 200)}: not a GGUF file ({first})")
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
            report_note(f"{printable(shown, 200)}: no Hub hashes: {printable(str(exc), 200)}")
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

    display = item_display(item)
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
                    report_note(f"{printable(display, 200)}: the Hub size differs, hash left out")
                else:
                    sha, origin = info.sha256, "hub-lfs"
        elif args.hash:
            report_note(f"{printable(display, 200)}: --hash applies to local files only")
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
                report_note(f"{printable(display, 200)}: the blob does not match its digest")
            sha, origin = (actual, "computed") if actual != item.digest else (sha, origin)
            verified = actual == item.digest if item.digest else None
            if item.digest is None:
                origin = "computed"
        return Source(display, name, None, sha, origin, verified, tuple(props))
    if args.hash:
        sha, origin = _hash_with_progress(item, display), "computed"
    return Source(display, item.name, None, sha, origin)


def _cmd_bom(args: argparse.Namespace) -> int:
    from holup import bom, spdx

    options = _remote_options(args)
    if options is None:
        return EXIT_USAGE
    failed = False

    def fail(message: str) -> None:
        nonlocal failed
        failed = True
        report_failure(message)

    listings: Listings = {}
    cards = CardCache()
    taken: set[str] = set()
    components: list[dict[str, object]] = []
    described: list[tuple[ScanResult, bom.Source]] = []
    for item in expand(args.targets, options, True, fail):
        try:
            result = scan_item(item, Limits(), None, options, header_hash=True)
            if result.gguf.version is None:
                first = _unreadable(result)
                fail(f"{printable(result.path, 200)}: not a GGUF file ({first})")
                continue
            source = _bom_source(item, result, args, options, listings)
        except OSError as exc:
            fail(scan_error(item, exc))
            continue
        base_cards: dict[int, Card] = {}
        asked = bool(args.online or args.upstream)
        if wants_card_check(item, asked):
            check = add_card_check(
                result, item, args.upstream, options, None, cards, report_failure, asked
            )
            base_cards = {n: card for n in range(8) if (card := base_card(check, n)) is not None}
        components.append(bom.component(result, source, taken, base_cards))
        described.append((result, source))
    if not components:
        if not failed:
            report_failure("nothing to describe: no GGUF files found")
        return EXIT_USAGE
    if args.format == "spdx":
        text = spdx.render(spdx.build_spdx(described))
    else:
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


def _cmd_lineage(args: argparse.Namespace) -> int:
    from holup.lineage import lineage_dict, lineage_findings, trace

    options = _remote_options(args)
    if options is None:
        return EXIT_USAGE
    failed = False

    def fail(message: str) -> None:
        nonlocal failed
        failed = True
        report_failure(message)

    cards = CardCache()
    header_only = replace(options, max_tail_bytes=0)
    seen: set[str] = set()
    shown: list[tuple[Lineage, list[Finding]]] = []
    for item in expand(args.targets, options, True, fail):
        repo = item.repo if isinstance(item, RemoteFile) else None
        if repo is None and not (args.online or args.upstream):
            fail(f"{printable(item_display(item), 200)}: a local file needs --online or --upstream")
            continue
        if repo is not None:
            if repo.display() in seen:
                continue  # the files of one repository share their lineage
            seen.add(repo.display())
        try:
            result = scan_item(item, Limits(), None, header_only)
        except OSError as exc:
            fail(scan_error(item, exc))
            continue
        lineage = trace(
            result.gguf,
            options,
            cards,
            path=result.path,
            explicit=args.upstream,
            repo=repo,
            depth=args.max_depth,
            fetches=args.max_requests,
        )
        shown.append((lineage, lineage_findings(lineage)))
    if args.format == "json":
        documents = [
            {**lineage_dict(lin), "findings": [finding_dict(f) for f in found]}
            for lin, found in shown
        ]
        print(json.dumps({"lineages": documents}, indent=2))
    else:
        for number, (lin, found) in enumerate(shown):
            if number:
                print()
            print(f"file: {printable(lin.path, 200)}")
            print("\n".join(lineage_text(lin)))
            print(f"findings: {len(found)}")
            for finding in sorted(found, key=lambda f: -f.severity):
                print(_finding_line(finding))
    return EXIT_USAGE if failed or not shown else EXIT_OK


def _cmd_sanitize(args: argparse.Namespace) -> int:
    from holup import sanitize as san

    options = _remote_options(args)
    if options is None:
        return EXIT_USAGE
    if args.upstream is not None and not args.template_from_upstream:
        report_failure("--upstream needs --template-from-upstream")
        return EXIT_USAGE
    if args.template_from_upstream and args.template_file:
        report_failure("--template-file and --template-from-upstream cannot be combined")
        return EXIT_USAGE
    try:
        path = san.check_target(args.file)
        if args.template_from_upstream:
            edits = san.templates_from_upstream(path, options, args.upstream, report_note)
        else:
            edits = tuple(san.template_from_file(spec) for spec in args.template_file)
        settings = san.Options(
            remove_tail=not args.keep_tail,
            remove_gaps=args.remove_gaps,
            zero_unclaimed=args.zero_unclaimed,
            strip_invisible=not args.keep_invisible,
            templates=edits,
            verify=not args.no_verify,
        )
        plan = san.sanitize(path, args.output, settings, dry_run=args.dry_run, force=args.force)
    except (san.SanitizeError, OSError) as exc:
        report_failure(printable(str(exc), 400))
        return EXIT_USAGE
    render = san.render_json if args.format == "json" else san.render_text
    sys.stdout.write(render(plan, args.dry_run))
    return EXIT_FINDINGS if args.dry_run and plan.changed else EXIT_OK


def _cmd_verify_signature(args: argparse.Namespace) -> int:
    from holup import signing

    model = Path(args.path)
    if not model.exists():
        report_failure(f"no such file or directory: {printable(args.path, 200)}")
        return EXIT_USAGE
    chain = tuple(Path(p) for p in args.certificate_chain or ())
    trust = signing.Trust(
        public_key=Path(args.public_key) if args.public_key else None,
        certificate_chain=chain,
        ca_roots=args.ca_roots,
        identity=args.identity,
        issuer=args.issuer,
        trust_config=Path(args.trust_config) if args.trust_config else None,
        staging=args.staging,
    )
    try:
        trust.check()
    except ValueError as exc:
        report_failure(
            f"{exc} (--public-key, --certificate-chain or --ca-roots, or --identity with --issuer)"
        )
        return EXIT_USAGE
    sigfile = Path(args.signature) if args.signature else signing.find_signature(model)
    if sigfile is None or not sigfile.is_file():
        shown = printable(args.signature or " or ".join(signing.signature_names(model)), 200)
        report_failure(f"no signature file found ({shown}); give one with --signature FILE")
        return EXIT_USAGE
    for needed in (trust.public_key, trust.trust_config, *trust.certificate_chain):
        if needed is not None and not needed.is_file():
            report_failure(f"no such file: {printable(needed.as_posix(), 200)}")
            return EXIT_USAGE
    if not signing.available():
        report_failure(str(signing.SigningUnavailable()))
        return EXIT_USAGE
    if trust.needs_network:
        report_note("Sigstore verification fetches the Sigstore trust root over the network")
    try:
        result = signing.verify_model(model, sigfile, trust)
    except (signing.SigningUnavailable, signing.SignatureFormatError, signing.TrustError) as exc:
        report_failure(f"{printable(str(sigfile), 200)}: {exc}")
        return EXIT_USAGE
    except OSError as exc:
        report_failure(f"cannot verify: {printable(exc.strerror or str(exc), 300)}")
        return EXIT_USAGE
    render = signing.render_json if args.format == "json" else signing.render_text
    sys.stdout.write(render(result))
    return signing.exit_code(result)


def _cmd_verify(args: argparse.Namespace) -> int:
    from holup import verify
    from holup.stores import HF_CACHE, OLLAMA

    options = _remote_options(args)
    if options is None:
        return EXIT_USAGE
    errors: list[str] = []

    def fail(message: str) -> None:
        errors.append(message)
        report_failure(message)

    targets = []
    for raw in args.targets:
        if is_remote(raw):
            fail(f"{printable(raw, 200)}: verify checks local files, download the file first")
        else:
            targets.append(raw)
    items = expand(targets, options, True, fail)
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
        display = item_display(item)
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
        if hub.sha256 is not None:
            return verify.Expectation(
                "the blob name in the cache (the Hub's LFS SHA-256)", hub.sha256
            )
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


def _cmd_carve(args: argparse.Namespace) -> int:
    if is_remote(args.file) or is_store(args.file):
        print("holup: carve works on local files only", file=sys.stderr)
        return EXIT_USAGE
    kwargs = {} if args.max_region_bytes is None else {"max_region_bytes": args.max_region_bytes}
    try:
        result = carve_file(args.file, args.output, **kwargs)
    except OSError as exc:
        print(f"holup: carve failed: {exc.strerror or exc}", file=sys.stderr)
        return EXIT_USAGE
    items = [item.as_dict() for item in result.items]
    if args.format == "json":
        print(json.dumps({"source": result.source, "size": result.size, "items": items}, indent=2))
    elif not items:
        print(f"{printable(args.file, 200)}: nothing to carve")
    else:
        print(f"{printable(args.file, 200)}: wrote {len(items)} piece(s) to {args.output}")
        for item in result.items:
            names = (
                ", ".join(sorted({h.name for h in item.hits})) or "unidentified high-entropy data"
            )
            print(f"  {item.file}  {item.end - item.start} bytes at {item.start}: {names}")
        print(f"  manifest: {result.manifest}")
    return EXIT_FINDINGS if items else EXIT_OK


def _cmd_stores(args: argparse.Namespace) -> int:
    rows = store_rows(args.by_magic, report_note)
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
                    "note": r.note,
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
        else:
            noun = "model" if r.models == 1 else "models"
            files = "file" if r.files == 1 else "files"
            print(
                f"{r.store:<9} {root}  {r.models} {noun}, {r.files} {files}, {human_size(r.size)}"
            )
        if r.note:
            print(f"          {r.note}")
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


def _read_token(args: argparse.Namespace) -> str | None:
    """The bearer token from --token-file or HOLUP_SERVE_TOKEN. Raises ValueError."""
    if args.token_file:
        path = Path(args.token_file)
        try:
            token = path.read_text(encoding="utf-8").strip()
            mode = path.stat().st_mode
        except OSError as exc:
            raise ValueError(f"cannot read the token file: {exc.strerror or 'error'}") from None
        except UnicodeDecodeError:
            raise ValueError("the token file is not UTF-8 text") from None
        if os.name != "nt" and mode & 0o077:
            report_note("the token file is readable by other users; run chmod 600 on it")
    else:
        token = os.environ.get("HOLUP_SERVE_TOKEN", "").strip()
        if not token:
            return None
    if not token:
        raise ValueError("the token is empty")
    return token


def _serve_config(args: argparse.Namespace, token: str | None) -> server_mod.ServerConfig:
    """Raises ValueError, OSError or PolicyError for anything unusable."""
    if args.fail_on is not None and args.fail_on.lower() != "none":
        Severity.parse(args.fail_on)
    policy = resolve_policy(args.policy if args.policy else False)
    check_signing_ready(policy)
    options = RemoteOptions.from_env(
        args.max_remote_bytes, args.timeout, max_tail_bytes=args.max_tail_bytes
    )
    options = replace(options, token=None, implicit_token_disabled=True)  # never the host's token
    settings = ScanSettings(
        options=options,
        limits=_limits(args),
        ignore=load_ignore(args.ignore_file) if args.ignore_file else None,
        policy=policy,
        fail_on=args.fail_on,
        known_bad=resolve_known_bad(args.known_bad, policy),
    )
    return server_mod.ServerConfig(
        settings,
        roots=tuple(Path(r) for r in args.root),
        allow_remote=args.allow_remote,
        token=token,
        max_upload=args.max_upload,
        max_concurrent=args.max_concurrent,
        timeout=args.read_timeout,
        body_deadline=args.upload_timeout,
        temp_dir=Path(args.temp_dir) if args.temp_dir else None,
        log=lambda line: print(f"holup: {line}", file=sys.stderr),
    )


def _cmd_serve(args: argparse.Namespace) -> int:
    try:
        token = _read_token(args)
        config = _serve_config(args, token)
        if not 0 <= args.port <= 65535:
            raise ValueError("the port must be between 0 and 65535")
        httpd = server_mod.make_server(args.host, args.port, config)
    except (ValueError, OSError, PolicyError) as exc:
        print(f"holup: {exc}", file=sys.stderr)
        return EXIT_USAGE
    host, port = httpd.server_address[:2]
    if not server_mod.is_loopback(args.host):
        if token is None:
            report_failure(
                f"listening on {args.host} with no token: anyone who can reach port {port} "
                "can use this scanner; set --token-file"
            )
        else:
            report_note("plain HTTP: put a TLS proxy in front so the token is not sent in clear")
    roots = ", ".join(r.as_posix() for r in config.roots) or "none (uploads only)"
    remote = "on" if config.allow_remote else "off"
    report_note(f"serving on http://{host}:{port}  roots: {roots}  remote: {remote}")
    if threading.current_thread() is threading.main_thread():
        with contextlib.suppress(ValueError, OSError):
            signal.signal(
                signal.SIGTERM,
                lambda *_: threading.Thread(target=httpd.shutdown, daemon=True).start(),
            )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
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


def _cmd_runtimes(args: argparse.Namespace) -> int:
    try:
        if args.fail_on is not None and args.fail_on.lower() != "none":
            Severity.parse(args.fail_on)
        policy = _load_policy(args)
    except (ValueError, OSError) as exc:
        print(f"holup: {exc}", file=sys.stderr)
        return EXIT_USAGE
    table = load_advisories()
    found = find_runtimes(args.search)
    if args.format == "json":
        sys.stdout.write(json.dumps(to_dict(found, table), indent=2, ensure_ascii=True) + "\n")
    else:
        sys.stdout.write(render_text(found, table))
    word = args.fail_on
    if word is None and policy is not None:
        word = policy.fail_on
    word = (word or "medium").lower()
    if word == "none":
        return EXIT_OK
    threshold = Severity.parse(word)
    levels = policy.severity if policy is not None else {}
    failed = any(f.severity >= threshold for r in found for f in runtime_findings(r, levels))
    return EXIT_FINDINGS if failed else EXIT_OK


def _cmd_guard(args: argparse.Namespace, execute: Execute) -> int:
    command: list[str] | None = args.guard_command
    if not command:
        print("holup: guard needs a command: holup guard [options] -- COMMAND", file=sys.stderr)
        return EXIT_USAGE
    prepared = _prepare(args, args.baseline)
    if prepared is None:
        return EXIT_USAGE
    ignore, policy, baseline, options, known = prepared
    return run_guard(
        command,
        _scan_settings(args, policy, ignore, options, None, baseline, known),
        explicit=args.target,
        discovering=not args.no_discover,
        allow_no_model=args.allow_no_model,
        allow_unscanned=args.allow_unscanned,
        dry_run=args.dry_run,
        execute=execute,
    )


def _safe_streams() -> None:
    """A legacy console (cp1252) cannot encode every character in a report: never crash on one."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            with contextlib.suppress(OSError, ValueError):
                reconfigure(errors="backslashreplace")


def main(argv: Sequence[str] | None = None, *, execute: Execute | None = None) -> int:
    _safe_streams()
    parser = build_parser()
    words = list(sys.argv[1:] if argv is None else argv)
    command = None
    if words[:1] == ["guard"] and "--" in words:
        cut = words.index("--")
        words, command = words[:cut], words[cut + 1 :]
    try:
        args = parser.parse_args(words)
    except SystemExit as exc:
        return EXIT_OK if exc.code in (0, None) else EXIT_USAGE
    args.guard_command = command
    handlers = {
        "scan": _cmd_scan,
        "baseline": _cmd_baseline,
        "guard": lambda a: _cmd_guard(a, execute or execute_command),
        "inspect": _cmd_inspect,
        "template": _cmd_template,
        "provenance": _cmd_provenance,
        "diff": _cmd_diff,
        "bom": _cmd_bom,
        "lineage": _cmd_lineage,
        "verify": _cmd_verify,
        "verify-signature": _cmd_verify_signature,
        "carve": _cmd_carve,
        "sanitize": _cmd_sanitize,
        "stores": _cmd_stores,
        "policy": _cmd_policy,
        "rules": _cmd_rules,
        "runtimes": _cmd_runtimes,
        "watch": cmd_watch,
        "serve": _cmd_serve,
    }
    handler = handlers.get(args.command)
    if handler is None:
        parser.print_help()
        return EXIT_OK
    return handler(args)

"""`holup serve`: scanning over HTTP, using only the standard library.

The service parses files an attacker chose, so it is closed by default: it binds to loopback,
reads local files only under the roots it was started with, fetches nothing remote unless asked,
and answers errors with fixed messages that never repeat what was in a file.
"""

import hmac
import ipaddress
import json
import re
import shutil
import socket
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from holup import __version__
from holup.pipeline import Outcome, ScanSettings, fails, run_scan
from holup.remote import is_remote
from holup.report import render_json, render_sarif
from holup.rules import ALL_RULES
from holup.stores import is_store
from holup.textutil import printable

LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost"}
DEFAULT_MAX_UPLOAD = 1 << 30
DEFAULT_MAX_CONCURRENT = 2
DEFAULT_TIMEOUT = 30.0
DEFAULT_BODY_DEADLINE = 600.0
MAX_JSON_BODY = 16 * 1024
MAX_TARGET_CHARS = 4096
CHUNK = 1 << 20
DRAIN_LIMIT = 1 << 20
FORMATS = {"json": "application/json", "sarif": "application/sarif+json"}
_NAME_OK = re.compile(r"[A-Za-z0-9._-]{1,100}")
_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")

Say = Callable[[str], None]


def _quiet(_: str) -> None:
    return None


@dataclass
class ServerConfig:
    settings: ScanSettings
    roots: tuple[Path, ...] = ()
    allow_remote: bool = False
    token: str | None = field(default=None, repr=False)
    max_upload: int = DEFAULT_MAX_UPLOAD
    max_concurrent: int = DEFAULT_MAX_CONCURRENT
    timeout: float = DEFAULT_TIMEOUT  # per socket read
    body_deadline: float = DEFAULT_BODY_DEADLINE  # for a whole upload
    temp_dir: Path | None = None
    log: Say = _quiet

    def __post_init__(self) -> None:
        self.roots = tuple(Path(r).resolve(strict=True) for r in self.roots)
        if self.max_upload < 1 or self.max_concurrent < 1:
            raise ValueError("the upload limit and the concurrency cap must be at least 1")
        if self.token is not None and not self.token:
            raise ValueError("the token is empty")


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, retry_after: int | None = None):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.retry_after = retry_after


def is_loopback(host: str) -> bool:
    return host.lower() in LOOPBACK_HOSTS or host.startswith("127.")


def safe_name(raw: str | None) -> str:
    """The name shown in a report for an upload: the client's, if it is plain, else a default."""
    if raw and _NAME_OK.fullmatch(raw) and raw not in {".", ".."}:
        return raw
    return "upload.gguf"


def resolve_local(raw: str, roots: tuple[Path, ...]) -> tuple[Path, str] | None:
    """A regular file under one of the roots, as (real path, name shown to the client).

    The path is resolved first (symlinks and `..` included) and the result must still be inside
    a root. Every refusal looks the same, so a client cannot probe for files outside the roots.
    """
    if not raw or "\0" in raw or len(raw) > MAX_TARGET_CHARS:
        return None
    path = Path(raw)
    candidates = [path] if path.is_absolute() else [root / path for root in roots]
    for candidate in candidates:
        try:
            real = candidate.resolve(strict=True)
            is_file = real.is_file()
        except (OSError, RuntimeError, ValueError):
            continue
        if not is_file:
            continue
        for root in roots:
            if real.is_relative_to(root):
                return real, real.relative_to(root).as_posix()
    return None


def _public_host(host: str) -> bool:
    try:
        addresses = [ipaddress.ip_address(host)]
    except ValueError:
        try:
            infos = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
        except OSError:
            return False
        try:
            addresses = [ipaddress.ip_address(i[4][0].split("%")[0]) for i in infos]
        except ValueError:
            return False
    return bool(addresses) and all(a.is_global for a in addresses)


def check_remote(target: str) -> None:
    """Raise ApiError unless a remote target is hf:// or an https:// URL on a public address."""
    low = target.lower()
    if low.startswith("hf://"):
        return
    if not low.startswith("https://"):
        raise ApiError(400, "unsupported_target", "remote targets must be hf:// or https://")
    host = urlsplit(target).hostname
    if not host or not _public_host(host):
        raise ApiError(403, "remote_refused", "the host is not a public address")


class Service:
    """What the handlers share: the configuration and the cap on concurrent scans."""

    def __init__(self, config: ServerConfig) -> None:
        self.config = config
        self.slots = threading.BoundedSemaphore(config.max_concurrent)

    def scan(self, target: str, display: str | None) -> Outcome:
        """Scan one target. `display` replaces the path shown for a single local file."""
        outcome = run_scan([target], self.config.settings)
        if display is not None and len(outcome.results) == 1:
            outcome.results[0].path = display
        return outcome

    def render(self, outcome: Outcome, fmt: str) -> bytes:
        render = render_sarif if fmt == "sarif" else render_json
        return render(outcome.results).encode("utf-8")

    def verdict(self, outcome: Outcome) -> str:
        settings = self.config.settings
        hit = any(fails(r, settings.fail_on, settings.policy) for r in outcome.results)
        return "findings" if hit else "clean"


class Handler(BaseHTTPRequestHandler):
    server_version = "holup"
    sys_version = ""
    protocol_version = "HTTP/1.1"
    service: Service
    _consumed = False  # the request body has been read (or must not be drained)

    # Sending

    def _send(
        self,
        status: int,
        body: bytes,
        content_type: str = "application/json",
        headers: dict[str, str] | None = None,
    ) -> None:
        self.close_connection = True
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Connection", "close")
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _send_error(self, error: ApiError) -> None:
        headers = {}
        if error.retry_after is not None:
            headers["Retry-After"] = str(error.retry_after)
        if error.status == 401:
            headers["WWW-Authenticate"] = "Bearer"
        document = {"error": {"code": error.code, "message": error.message}}
        self._send(error.status, json.dumps(document).encode("utf-8"), headers=headers)

    def send_error(self, code: int, message: str | None = None, explain: str | None = None) -> None:
        """Protocol-level errors (bad request line, unknown method) as JSON, never HTML."""
        try:
            phrase = HTTPStatus(code).phrase.lower().replace(" ", "_")
        except ValueError:
            phrase = "error"
        self._send_error(ApiError(code, phrase, "the request could not be processed"))

    def log_message(self, format: str, *args: Any) -> None:
        self.service.config.log(f"{self.address_string()} {printable(format % args, 300)}")

    # Checks that run before any body is read

    def _authorize(self) -> None:
        token = self.service.config.token
        if token is None:
            return
        header = self.headers.get("Authorization", "")
        scheme, _, given = header.partition(" ")
        ok = scheme.lower() == "bearer" and hmac.compare_digest(
            given.strip().encode("utf-8"), token.encode("utf-8")
        )
        if not ok:
            raise ApiError(401, "unauthorized", "a valid bearer token is required")

    def _content_length(self, maximum: int) -> int:
        if self.headers.get("Transfer-Encoding") is not None:
            raise ApiError(411, "length_required", "send a Content-Length, not chunked encoding")
        raw = self.headers.get("Content-Length")
        if raw is None:
            raise ApiError(411, "length_required", "a Content-Length header is required")
        if not raw.isascii() or not raw.isdigit():
            raise ApiError(400, "bad_request", "Content-Length is not a number")
        length = int(raw)
        if length < 1:
            raise ApiError(400, "empty_body", "the request has no body")
        if length > maximum:
            raise ApiError(413, "too_large", f"the body is larger than the {maximum} byte limit")
        return length

    def _preflight(self) -> None:
        """Authentication, size and route checks, shared with `Expect: 100-continue`."""
        self._authorize()
        path = urlsplit(self.path).path
        if self.command == "POST" and path == "/scan":
            self._content_length(MAX_JSON_BODY)
        elif self.command == "POST" and path == "/scan/upload":
            self._content_length(self.service.config.max_upload)
        else:
            raise ApiError(404, "not_found", "no such endpoint")

    def handle_expect_100(self) -> bool:
        try:
            self._preflight()
        except ApiError as error:
            self._reply_error(error)
            return False
        return super().handle_expect_100()

    def _reply_error(self, error: ApiError) -> None:
        self._drain()
        self._send_error(error)

    def _drain(self) -> None:
        """Read a little of an unwanted body so the client sees the reply, not a reset."""
        if self._consumed:
            return
        try:
            left = min(int(self.headers.get("Content-Length") or 0), DRAIN_LIMIT)
            while left > 0:
                data = self.rfile.read(min(left, CHUNK))
                if not data:
                    break
                left -= len(data)
        except (OSError, ValueError):
            pass

    # Routes

    def do_GET(self) -> None:
        self._dispatch(self._get)

    def do_POST(self) -> None:
        self._dispatch(self._post)

    def do_HEAD(self) -> None:
        self._dispatch(self._get)

    def _dispatch(self, route: Callable[[], None]) -> None:
        try:
            route()
        except ApiError as error:
            self._reply_error(error)
        except (TimeoutError, ConnectionError):
            self.close_connection = True
        except Exception:
            self._reply_error(ApiError(500, "internal_error", "the scan failed unexpectedly"))

    def _get(self) -> None:
        path = urlsplit(self.path).path
        if path == "/healthz":
            self._json(200, {"status": "ok", "version": __version__})
            return
        self._authorize()
        if path == "/rules":
            rules = [
                {
                    "id": r.id,
                    "title": r.title,
                    "severity": r.severity.label,
                    "category": r.category,
                    "rationale": r.rationale,
                }
                for r in ALL_RULES
            ]
            self._json(200, {"rules": rules})
            return
        raise ApiError(404, "not_found", "no such endpoint")

    def _json(self, status: int, document: object) -> None:
        self._send(status, json.dumps(document).encode("utf-8"))

    def _post(self) -> None:
        self._preflight()
        path = urlsplit(self.path).path
        query = parse_qs(urlsplit(self.path).query)
        fmt = (query.get("format") or ["json"])[0]
        if path == "/scan" and not query.get("format"):
            fmt = None  # taken from the body below
        elif fmt not in FORMATS:
            raise ApiError(400, "bad_format", "format must be json or sarif")
        if not self.service.slots.acquire(blocking=False):
            raise ApiError(503, "busy", "too many scans are running; retry shortly", retry_after=5)
        try:
            if path == "/scan":
                outcome, fmt = self._scan_target(fmt)
            else:
                name = safe_name((query.get("name") or [None])[0])
                fmt = fmt or "json"
                outcome = self._scan_upload(name)
        finally:
            self.service.slots.release()  # before replying, so a client can retry at once
        self._answer(outcome, fmt)

    def _answer(self, outcome: Outcome, fmt: str) -> None:
        if outcome.errors or not outcome.results:
            raise ApiError(422, "scan_failed", "the target could not be scanned")
        body = self.service.render(outcome, fmt)
        verdict = self.service.verdict(outcome)
        self._send(200, body, FORMATS[fmt], {"X-Holup-Verdict": verdict})

    def _scan_target(self, fmt: str | None) -> tuple[Outcome, str]:
        length = self._content_length(MAX_JSON_BODY)
        self._consumed = True
        try:
            document = json.loads(self.rfile.read(length))
        except (ValueError, TimeoutError) as exc:
            if isinstance(exc, TimeoutError):
                raise
            raise ApiError(400, "bad_json", "the body is not valid JSON") from None
        if not isinstance(document, dict) or set(document) - {"target", "format"}:
            raise ApiError(400, "bad_request", 'send {"target": "..."} and optionally "format"')
        target = document.get("target")
        if not isinstance(target, str) or not target.strip():
            raise ApiError(400, "bad_request", "target must be a non-empty string")
        if fmt is None:
            fmt = document.get("format", "json")
        if fmt not in FORMATS:
            raise ApiError(400, "bad_format", "format must be json or sarif")
        config = self.service.config
        target = target.strip()
        if is_store(target) or (_SCHEME.match(target) and not is_remote(target)):
            raise ApiError(400, "unsupported_target", "that kind of target is not supported")
        if is_remote(target):
            if not config.allow_remote:
                raise ApiError(403, "remote_disabled", "remote targets are not enabled")
            check_remote(target)
            return self.service.scan(target, None), fmt
        found = resolve_local(target, config.roots)
        if found is None:
            raise ApiError(404, "not_found", "no such file under the allowed roots")
        real, shown = found
        return self.service.scan(str(real), shown), fmt

    def _scan_upload(self, name: str) -> Outcome:
        config = self.service.config
        length = self._content_length(config.max_upload)
        work = Path(tempfile.mkdtemp(prefix="holup-serve-", dir=config.temp_dir))
        try:
            stored = work / "upload.gguf"
            self._receive(stored, length)
            return self.service.scan(str(stored), name)
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def _receive(self, destination: Path, length: int) -> None:
        self._consumed = True
        deadline = time.monotonic() + self.service.config.body_deadline
        left = length
        with destination.open("wb") as out:
            while left > 0:
                if time.monotonic() > deadline:
                    raise ApiError(408, "timeout", "the upload took too long")
                try:
                    data = self.rfile.read(min(left, CHUNK))
                except TimeoutError:
                    raise ApiError(408, "timeout", "the upload stalled") from None
                if not data:
                    raise ApiError(400, "truncated", "the body ended before Content-Length")
                out.write(data)
                left -= len(data)


class HolupServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 16

    def __init__(self, address: tuple[str, int], config: ServerConfig) -> None:
        self.config = config
        service = Service(config)
        handler = type("BoundHandler", (Handler,), {"service": service, "timeout": config.timeout})
        self.address_family = socket.AF_INET6 if ":" in address[0] else socket.AF_INET
        super().__init__(address, handler)

    def handle_error(self, request: object, client_address: object) -> None:
        return None  # never print a traceback that could carry request data


def make_server(host: str, port: int, config: ServerConfig) -> HolupServer:
    return HolupServer((host, port), config)

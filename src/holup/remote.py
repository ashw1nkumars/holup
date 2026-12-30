"""Remote GGUF files: HTTP range requests and hf:// targets, on the standard library only.

The parser reads strictly forward and stops at the end of the tensor table, so a scan fetches a
prefix of the file that grows on demand and never the tensor data. Everything that comes back
over the network is untrusted: sizes, headers, redirects and JSON are all checked.
"""

import fnmatch
import json
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import TracebackType
from typing import TYPE_CHECKING, Self
from urllib.parse import SplitResult, quote, unquote, urljoin, urlsplit, urlunsplit

from holup import __version__
from holup.gguf import FIRST_CHUNK, ByteCapReached, next_chunk

if TYPE_CHECKING:
    import http.client

# http.client costs about 60 ms to import, so it is loaded on the first request, not at startup.

DEFAULT_MAX_BYTES = 128 << 20
DEFAULT_TIMEOUT = 30.0
DEFAULT_TAIL_BYTES = 2 << 20
DEFAULT_ENDPOINT = "https://huggingface.co"
MAX_REDIRECTS = 5
MAX_JSON_BYTES = 8 << 20
MAX_SIBLINGS = 100_000
LOOPBACK = frozenset({"localhost", "127.0.0.1", "::1"})
_REDIRECTS = frozenset({301, 302, 303, 307, 308})
_CONTENT_RANGE = re.compile(r"bytes (\d+)-(\d+)/(\d+|\*)")
_UNSATISFIED = re.compile(r"bytes \*/(\d+)")
_HF_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}")
REMOTE_PREFIXES = ("https://", "http://", "hf://")


class RemoteError(OSError):
    """A remote scan could not be completed. The message is safe to print."""

    def __init__(
        self, message: str, status: int | None = None, retry_after: float | None = None
    ) -> None:
        super().__init__(message)
        self.status = status  # the HTTP status, when the server answered with one
        self.retry_after = retry_after  # seconds from a Retry-After header, when it had one


def is_remote(target: str) -> bool:
    return target.lower().startswith(REMOTE_PREFIXES)


def human_size(count: int) -> str:
    if count < 1000:
        return f"{count} B"
    if count < 1_000_000:
        return f"{count / 1e3:.1f} kB"
    if count < 1_000_000_000:
        return f"{count / 1e6:.1f} MB"
    return f"{count / 1e9:.2f} GB"


def _hostport(parts: SplitResult) -> str:
    host = parts.hostname or ""
    if ":" in host:
        host = f"[{host}]"
    try:
        port = parts.port
    except ValueError:
        port = None
    return f"{host}:{port}" if port else host


def display_url(url: str) -> str:
    """The URL without userinfo, query string or fragment, so signed links never get printed."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return "<invalid url>"
    return urlunsplit((parts.scheme, _hostport(parts), parts.path, "", ""))


def _origin(parts: SplitResult) -> tuple[str, str, int | None]:
    scheme = parts.scheme.lower()
    try:
        port = parts.port
    except ValueError:
        port = None
    return scheme, (parts.hostname or "").lower(), port or {"https": 443, "http": 80}.get(scheme)


@dataclass(frozen=True)
class RemoteOptions:
    max_bytes: int = DEFAULT_MAX_BYTES
    timeout: float = DEFAULT_TIMEOUT
    token: str | None = field(default=None, repr=False)
    endpoint: str = DEFAULT_ENDPOINT
    implicit_token_disabled: bool = False
    max_tail_bytes: int = DEFAULT_TAIL_BYTES  # for unclaimed regions; 0 turns the tail check off

    @classmethod
    def from_env(
        cls,
        max_bytes: int | None = None,
        timeout: float | None = None,
        env: Mapping[str, str] | None = None,
        max_tail_bytes: int | None = None,
    ) -> Self:
        """Read HF_ENDPOINT and the token. Raises ValueError for an unusable endpoint.

        The token follows huggingface_hub: HF_TOKEN, HUGGING_FACE_HUB_TOKEN, then the file at
        HF_TOKEN_PATH (default $HF_HOME/token, HF_HOME defaulting to ~/.cache/huggingface).
        HF_HUB_DISABLE_IMPLICIT_TOKEN turns all of that off.
        """
        env = os.environ if env is None else env
        endpoint = (env.get("HF_ENDPOINT") or DEFAULT_ENDPOINT).rstrip("/")
        parts = urlsplit(endpoint)
        if not _allowed(parts):
            raise ValueError("HF_ENDPOINT must be an https URL (http only for localhost)")
        disabled = env.get("HF_HUB_DISABLE_IMPLICIT_TOKEN", "").upper() in _TRUE_VALUES
        token = None if disabled else _find_token(env)
        return cls(
            max_bytes if max_bytes is not None else DEFAULT_MAX_BYTES,
            timeout if timeout is not None else DEFAULT_TIMEOUT,
            token,
            endpoint,
            disabled,
            max_tail_bytes if max_tail_bytes is not None else DEFAULT_TAIL_BYTES,
        )

    def sends_token_to(self, parts: SplitResult) -> bool:
        return self.token is not None and _origin(parts) == _origin(urlsplit(self.endpoint))


_TRUE_VALUES = frozenset({"1", "ON", "YES", "TRUE"})


def _clean_token(text: str | None) -> str | None:
    return (text or "").replace("\r", "").replace("\n", "").strip() or None


def _find_token(env: Mapping[str, str]) -> str | None:
    token = _clean_token(env.get("HF_TOKEN") or env.get("HUGGING_FACE_HUB_TOKEN"))
    if token:
        return token
    home = env.get("HF_HOME") or os.path.join(
        env.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"),
        "huggingface",
    )
    path = os.path.expanduser(env.get("HF_TOKEN_PATH") or os.path.join(home, "token"))
    try:
        with open(path, "rb") as handle:
            return _clean_token(handle.read(4096).decode("utf-8", "ignore"))
    except OSError:
        return None


def _allowed(parts: SplitResult) -> bool:
    if not parts.hostname:
        return False
    if parts.scheme.lower() == "https":
        return True
    return parts.scheme.lower() == "http" and parts.hostname.lower() in LOOPBACK


def _why(exc: BaseException) -> str:
    if isinstance(exc, TimeoutError):
        return "timed out"
    if isinstance(exc, OSError) and exc.strerror:
        return exc.strerror
    return str(exc) or type(exc).__name__


class _Response:
    def __init__(
        self, conn: "http.client.HTTPConnection", resp: "http.client.HTTPResponse", url: str
    ):
        self._conn = conn
        self._resp = resp
        self.url = url
        self.status = resp.status

    def header(self, name: str) -> str | None:
        return self._resp.getheader(name)

    def read(self, count: int) -> bytes:
        import http.client

        try:
            return self._resp.read(count)
        except (OSError, http.client.HTTPException) as exc:
            raise RemoteError(f"connection failed while reading: {_why(exc)}") from None

    def close(self) -> None:
        self._conn.close()


def _open(url: str, headers: Mapping[str, str], options: RemoteOptions) -> _Response:
    """GET a URL, following at most five redirects by hand.

    The token is attached per hop, only to the endpoint's own origin, so a redirect to a CDN
    host never carries it.
    """
    import http.client

    current = url
    for hop in range(MAX_REDIRECTS + 1):
        try:
            parts = urlsplit(current)
        except ValueError:
            raise RemoteError("invalid URL") from None
        if not _allowed(parts):
            raise RemoteError(f"refusing {display_url(current)}: https is required")
        sent = {"User-Agent": f"holup/{__version__}", "Accept-Encoding": "identity", **headers}
        if options.sends_token_to(parts):
            sent["Authorization"] = f"Bearer {options.token}"
        conn_class = (
            http.client.HTTPSConnection
            if parts.scheme.lower() == "https"
            else http.client.HTTPConnection
        )
        conn = conn_class(parts.hostname, parts.port, timeout=options.timeout)
        target = urlunsplit(("", "", parts.path or "/", parts.query, ""))
        try:
            conn.request("GET", target, headers=sent)
            resp = conn.getresponse()
        except (OSError, http.client.HTTPException, ValueError) as exc:
            conn.close()
            raise RemoteError(f"request to {display_url(current)} failed: {_why(exc)}") from None
        if resp.status in _REDIRECTS:
            location = resp.getheader("Location")
            conn.close()
            if not location:
                raise RemoteError("redirect without a Location header")
            if hop == MAX_REDIRECTS:
                raise RemoteError(f"more than {MAX_REDIRECTS} redirects")
            current = urljoin(current, location)
            continue
        return _Response(conn, resp, current)
    raise AssertionError("unreachable")


def _remote_reason(resp: _Response) -> str:
    """The Hub's X-Error-Code and X-Error-Message, as one short printable line."""
    parts = []
    for name in ("X-Error-Code", "X-Error-Message"):
        value = (resp.header(name) or "")[:400]
        value = "".join(ch if ch.isprintable() else " " for ch in value)
        value = " ".join(value.split())
        if value:
            parts.append(value)
    text = ": ".join(parts)
    return text if len(text) <= 240 else text[:237] + "..."


def _http_error(resp: _Response, options: RemoteOptions) -> RemoteError:
    import http.client

    reason = http.client.responses.get(resp.status, "error")
    hint = ""
    if resp.status in (401, 403):
        why = _remote_reason(resp)
        if options.token is None:
            if options.implicit_token_disabled:
                how = "no token sent, HF_HUB_DISABLE_IMPLICIT_TOKEN is set"
            else:
                how = (
                    "no token sent; holup reads HF_TOKEN, then the file at HF_TOKEN_PATH "
                    "or $HF_HOME/token (run `hf auth login` or set HF_TOKEN)"
                )
        else:
            how = "a token was sent; a fine-grained token needs read access to gated repos"
        hint = f" ({why + '; ' if why else ''}{how})"
    elif resp.status == 429:
        hint = " (rate limited, try again later)"
    wait = (resp.header("Retry-After") or "").strip()
    retry_after = float(wait) if wait.isdigit() and len(wait) <= 6 else None
    return RemoteError(f"HTTP {resp.status} {reason}{hint}", resp.status, retry_after)


def fetch_bytes(url: str, options: RemoteOptions, max_bytes: int, accept: str = "*/*") -> bytes:
    """GET a small document. Raises RemoteError (with `status` for HTTP errors)."""
    resp = _open(url, {"Accept": accept}, options)
    try:
        if resp.status != 200:
            raise _http_error(resp, options)
        body = resp.read(max_bytes + 1)
    finally:
        resp.close()
    if len(body) > max_bytes:
        raise RemoteError(f"response is larger than {max_bytes} bytes")
    return body


def fetch_range(url: str, options: RemoteOptions, start: int, length: int) -> bytes:
    """Exactly `length` bytes at `start`, by one Range request. Raises RemoteError."""
    if length <= 0 or length > options.max_bytes:
        raise RemoteError(f"a range of {length} bytes is outside the byte limit")
    end = start + length - 1
    resp = _open(url, {"Range": f"bytes={start}-{end}"}, options)
    try:
        if resp.status != 206:
            raise (
                _http_error(resp, options)
                if resp.status != 200
                else (RemoteError("server ignores Range requests"))
            )
        found = _CONTENT_RANGE.fullmatch((resp.header("Content-Range") or "").strip())
        if not found or (int(found[1]), int(found[2])) != (start, end):
            raise RemoteError("server answered a different range than requested")
        body = resp.read(length + 1)
    finally:
        resp.close()
    if len(body) != length:
        raise RemoteError("server sent a different number of bytes than requested")
    return body


def fetch_json(url: str, options: RemoteOptions, max_bytes: int = MAX_JSON_BYTES) -> object:
    body = fetch_bytes(url, options, max_bytes, "application/json")
    try:
        return json.loads(body)
    except (ValueError, RecursionError):
        raise RemoteError("response is not valid JSON") from None


class HttpSource:
    """A remote file read through a prefix that grows on demand (a ByteSource).

    It learns the true size from the first response, then fetches `[0, chunk)`, `[.., ..)` and so
    on with Range requests, doubling the chunk from 1 MiB to 16 MiB and never holding more than
    `options.max_bytes`. If the server ignores Range, it streams the same prefix from one plain
    response instead.
    """

    def __init__(self, url: str, options: RemoteOptions) -> None:
        self.url = url
        self.options = options
        self.size = 0
        self.fetched = 0
        self.extra_fetched = 0  # bytes of `fetched` that came from read_range, not the prefix
        self._prefix = b""
        self._chunk = FIRST_CHUNK
        self._validator: str | None = None
        self._etag: str | None = None
        self._resolved: str | None = None
        self._stream: _Response | None = None
        try:
            self._first()
        except BaseException:
            self.close()
            raise

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        if self._stream is not None:
            self._stream.close()
            self._stream = None

    @property
    def supports_ranges(self) -> bool:
        return self._stream is None

    def _get(self, headers: dict[str, str]) -> _Response:
        if self._resolved is not None:
            resp = _open(self._resolved, headers, self.options)
            if resp.status not in (400, 401, 403, 404, 410):
                return resp
            resp.close()  # a signed link may have expired: go back through the original URL
            self._resolved = None
        resp = _open(self.url, headers, self.options)
        self._resolved = resp.url
        return resp

    def _remember(self, resp: _Response) -> None:
        etag = resp.header("ETag")
        stamp = resp.header("Last-Modified")
        self._etag = etag
        if etag and not etag.startswith("W/"):
            self._validator = etag
        elif stamp:
            self._validator = stamp

    def _changed(self) -> RemoteError:
        return RemoteError("the file changed while it was being scanned; run the scan again")

    def _first(self) -> None:
        want = min(FIRST_CHUNK, self.options.max_bytes)
        resp = self._get({"Range": f"bytes=0-{want - 1}"})
        keep_open = False
        try:
            if resp.status == 206:
                start, end, total = self._content_range(resp)
                if start != 0 or end >= want:
                    raise RemoteError("server answered a different range than requested")
                self.size = total
                self._remember(resp)
                self._append(resp, end + 1 - start)
            elif resp.status == 200:
                length = resp.header("Content-Length") or ""
                if not length.isdigit():
                    raise RemoteError("server ignores Range and does not say how large the file is")
                self.size = int(length)
                self._remember(resp)
                self._stream = resp
                keep_open = True
                self._grow(min(want, self.size))
            elif resp.status == 416:
                match = _UNSATISFIED.fullmatch(resp.header("Content-Range") or "")
                if not match or int(match.group(1)) != 0:
                    raise _http_error(resp, self.options)
                self.size = 0
            else:
                raise _http_error(resp, self.options)
        finally:
            if not keep_open:
                resp.close()

    def _content_range(self, resp: _Response) -> tuple[int, int, int]:
        match = _CONTENT_RANGE.fullmatch(resp.header("Content-Range") or "")
        if not match:
            raise RemoteError("server sent no usable Content-Range")
        if match.group(3) == "*":
            raise RemoteError("server did not report the file size")
        start, end, total = (int(g) for g in match.groups())
        if end < start or end >= total:
            raise RemoteError("server sent an inconsistent Content-Range")
        return start, end, total

    def _append(self, resp: _Response, count: int) -> None:
        body = resp.read(count)
        if len(body) != count:
            raise RemoteError("connection ended before the whole range arrived")
        self.fetched += count
        self._prefix += body

    def _pull(self, target: int) -> None:
        """Fetch more bytes after the prefix, at most up to `target` (exclusive)."""
        start = len(self._prefix)
        if self._stream is not None:
            self._append(self._stream, target - start)
            return
        headers = {"Range": f"bytes={start}-{target - 1}"}
        if self._validator:
            headers["If-Range"] = self._validator
        resp = self._get(headers)
        try:
            if resp.status == 200:
                raise (
                    self._changed()
                    if self._validator
                    else RemoteError("server stopped honouring Range requests")
                )
            if resp.status != 206:
                raise _http_error(resp, self.options)
            first, end, total = self._content_range(resp)
            if total != self.size:
                raise self._changed()
            etag = resp.header("ETag")
            if etag and self._etag and etag != self._etag:
                raise self._changed()
            if first != start or end >= target:
                raise RemoteError("server answered a different range than requested")
            self._append(resp, end + 1 - first)
        finally:
            resp.close()

    def read_range(self, start: int, end: int) -> bytes:
        """Fetch exactly bytes [start, end), apart from the prefix. Counted in `fetched`."""
        if not 0 <= start < end <= self.size:
            raise RemoteError("asked for a byte range outside the file")
        have = len(self._prefix)
        if end <= have:
            return self._prefix[start:end]
        if start < have:
            return self._prefix[start:] + self.read_range(have, end)
        if self._stream is not None:
            raise RemoteError("server ignores Range requests")
        headers = {"Range": f"bytes={start}-{end - 1}"}
        if self._validator:
            headers["If-Range"] = self._validator
        resp = self._get(headers)
        try:
            if resp.status == 200:
                raise (
                    self._changed()
                    if self._validator
                    else RemoteError("server stopped honouring Range requests")
                )
            if resp.status != 206:
                raise _http_error(resp, self.options.token is not None)
            first, last, total = self._content_range(resp)
            if total != self.size:
                raise self._changed()
            etag = resp.header("ETag")
            if etag and self._etag and etag != self._etag:
                raise self._changed()
            if first != start or last != end - 1:
                raise RemoteError("server answered a different range than requested")
            body = resp.read(end - start)
            if len(body) != end - start:
                raise RemoteError("connection ended before the whole range arrived")
        finally:
            resp.close()
        self.fetched += len(body)
        self.extra_fetched += len(body)
        return body

    def _grow(self, target: int) -> None:
        while len(self._prefix) < target:
            self._pull(target)

    def read(self, offset: int, n: int) -> memoryview:
        end = offset + n
        if end > len(self._prefix):
            cap = self.options.max_bytes
            if end > cap:
                raise ByteCapReached(end, cap, self.size)
            self._chunk = next_chunk(self._chunk)
            self._grow(min(self.size, cap, max(end, len(self._prefix) + self._chunk)))
        return memoryview(self._prefix)[offset:]


@dataclass(frozen=True)
class RemoteFile:
    display: str
    url: str
    repo: "HfTarget | None" = None  # the Hugging Face repository, for hf:// targets
    path: str | None = None  # the file's path in that repository


def url_file(url: str) -> RemoteFile:
    return RemoteFile(display_url(url), url)


@dataclass(frozen=True)
class HfTarget:
    org: str
    repo: str
    revision: str = "main"
    explicit_revision: bool = False
    pattern: str | None = (
        None  # a file path or an fnmatch glob; None means every .gguf and .safetensors
    )

    def display(self, path: str | None = None) -> str:
        rev = f"@{self.revision}" if self.explicit_revision else ""
        return f"hf://{self.org}/{self.repo}{rev}" + (f"/{path}" if path else "")


def parse_hf(spec: str) -> HfTarget:
    """Parse hf://ORG/REPO[@REVISION][/PATH_OR_GLOB]. Raises ValueError."""
    rest = spec[len("hf://") :]
    org, _, rest = rest.partition("/")
    repo_part, _, path = rest.partition("/")
    repo, at, revision = repo_part.partition("@")
    if not _HF_NAME.fullmatch(org) or not _HF_NAME.fullmatch(repo):
        raise ValueError("expected hf://ORG/REPO[@REVISION][/PATH_OR_GLOB]")
    revision = unquote(revision)
    if at and (not revision or len(revision) > 256 or not revision.isprintable()):
        raise ValueError("the revision after @ is empty or invalid")
    return HfTarget(org, repo, revision or "main", bool(at), path or None)


def _safe_path(name: object) -> str | None:
    if not isinstance(name, str) or not name or len(name) > 1024:
        return None
    segments = name.split("/")
    if any(s in ("", ".", "..") for s in segments) or not name.isprintable():
        return None
    return name


def list_hf_files(target: HfTarget, options: RemoteOptions) -> list[str]:
    url = (
        f"{options.endpoint}/api/models/{target.org}/{target.repo}"
        f"/revision/{quote(target.revision, safe='')}"
    )
    document = fetch_json(url, options)
    siblings = document.get("siblings") if isinstance(document, dict) else None
    if not isinstance(siblings, list):
        raise RemoteError("the repository listing has an unexpected shape")
    names: list[str] = []
    for item in siblings[:MAX_SIBLINGS]:
        name = _safe_path(item.get("rfilename")) if isinstance(item, dict) else None
        if name is not None:
            names.append(name)
    return names


@dataclass(frozen=True)
class HubFile:
    """What the Hub publishes about one file. `sha256` is set only for Git LFS files."""

    size: int | None
    sha256: str | None


@dataclass(frozen=True)
class HubListing:
    commit: str | None
    files: dict[str, HubFile]


_SHA256 = re.compile(r"[0-9a-f]{64}")


def _count(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _hub_file(item: dict) -> HubFile:
    lfs = item.get("lfs")
    if isinstance(lfs, dict):
        digest = lfs.get("sha256")
        digest = digest.lower() if isinstance(digest, str) else None
        size = _count(lfs.get("size"))
        return HubFile(
            size if size is not None else _count(item.get("size")),
            digest if digest and _SHA256.fullmatch(digest) else None,
        )
    return HubFile(_count(item.get("size")), None)


def hf_blobs(target: HfTarget, options: RemoteOptions) -> HubListing:
    """The repository's files with the sizes and LFS SHA-256 hashes the Hub publishes."""
    url = (
        f"{options.endpoint}/api/models/{target.org}/{target.repo}"
        f"/revision/{quote(target.revision, safe='')}?blobs=true"
    )
    document = fetch_json(url, options)
    siblings = document.get("siblings") if isinstance(document, dict) else None
    if not isinstance(siblings, list):
        raise RemoteError("the repository listing has an unexpected shape")
    commit = document.get("sha") if isinstance(document, dict) else None
    files: dict[str, HubFile] = {}
    for item in siblings[:MAX_SIBLINGS]:
        name = _safe_path(item.get("rfilename")) if isinstance(item, dict) else None
        if name is not None:
            files[name] = _hub_file(item)
    return HubListing(commit if isinstance(commit, str) and commit.isalnum() else None, files)


def hf_resolve_url(target: HfTarget, path: str, options: RemoteOptions) -> str:
    quoted = "/".join(quote(segment, safe="") for segment in path.split("/"))
    revision = quote(target.revision, safe="")
    return f"{options.endpoint}/{target.org}/{target.repo}/resolve/{revision}/{quoted}"


MODEL_SUFFIXES = (".gguf", ".safetensors")
_GLOB_CHARS = frozenset("*?[")


def hf_files(target: HfTarget, options: RemoteOptions) -> list[RemoteFile]:
    """The files an hf:// target names. Raises RemoteError when the listing fails or is empty."""
    names = list_hf_files(target, options)
    pattern = target.pattern
    if pattern is None:
        matched = sorted(n for n in names if n.lower().endswith(MODEL_SUFFIXES))
        what = "no .gguf or .safetensors files in the repository"
    elif _GLOB_CHARS & set(pattern):
        matched = sorted(n for n in names if fnmatch.fnmatchcase(n, pattern))
        what = f"no files match {pattern!r}"
    else:
        matched = [pattern] if pattern in names else []
        what = f"{pattern!r} is not in the repository"
    if not matched:
        raise RemoteError(what)
    return [
        RemoteFile(target.display(n), hf_resolve_url(target, n, options), target, n)
        for n in matched
    ]

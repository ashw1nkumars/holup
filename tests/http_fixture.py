"""A local HTTP server for the remote-scan tests: Range support plus deliberately odd behaviour."""

import hashlib
import json
import re
import threading
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, quote, unquote, urlsplit

TOKEN_HEADER = "Authorization"


@dataclass
class Hit:
    path: str
    query: str
    host: str
    range: str | None
    if_range: str | None
    authorization: str | None


@dataclass
class Server:
    port: int = 0
    files: dict[str, bytes] = field(default_factory=dict)  # plain files by name
    repos: dict[tuple[str, str, str], dict[str, bytes]] = field(default_factory=dict)
    raw_api: dict[str, bytes] = field(default_factory=dict)  # "org/repo" -> raw JSON body
    cards: dict[str, bytes] = field(default_factory=dict)  # "org/repo" -> /api/models body
    card_status: dict[str, int] = field(default_factory=dict)  # "org/repo" -> /api/models status
    gated: dict[str, str] = field(default_factory=dict)  # "org/repo" -> token that unlocks it
    commits: dict[str, str] = field(default_factory=dict)  # "org/repo" -> commit in ?blobs=true
    not_lfs: set[str] = field(
        default_factory=set
    )  # "org/repo/name" files the Hub lists without lfs
    blobs_status: int | None = None  # fail ?blobs=true listings with this status
    blob_patch: dict[str, dict] = field(default_factory=dict)  # "org/repo/name" -> entry overrides
    listing: list[list[dict]] = field(default_factory=list)  # pages of /api/models
    error_headers: dict[str, str] = field(default_factory=dict)  # sent with /error/N and gated 401s
    flaky: dict[str, int] = field(default_factory=dict)  # path prefix -> 429s left to send
    hits: list[Hit] = field(default_factory=list)
    etag_counter: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def url(self, path: str) -> str:
        return f"{self.base}{path}"

    def add_repo(self, org: str, repo: str, files: dict[str, bytes], rev: str = "main") -> None:
        self.repos[(org, repo, rev)] = files
        for name, data in files.items():
            self.files[f"hf/{org}/{repo}/{rev}/{name}"] = data

    def hits_for(self, prefix: str) -> list[Hit]:
        return [h for h in self.hits if h.path.startswith(prefix)]


def _etag(data: bytes) -> str:
    return f'"{len(data):x}-{sum(data[:64]):x}"'


def make_handler(state: Server) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args: object) -> None:
            pass

        def send(self, status: int, body: bytes = b"", headers: dict[str, str] | None = None):
            self.send_response(status)
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def serve(self, data: bytes, etag: str | None = None, mode: str = "ok") -> None:
            etag = etag or _etag(data)
            rng = self.headers.get("Range")
            if_range = self.headers.get("If-Range")
            if rng is None or mode == "ignore" or (if_range and if_range != etag):
                self.send(200, data, {"ETag": etag})
                return
            match = re.fullmatch(r"bytes=(\d+)-(\d+)", rng)
            assert match, rng
            start, end = int(match.group(1)), min(int(match.group(2)), len(data) - 1)
            if len(data) == 0 or start >= len(data):
                self.send(416, b"", {"Content-Range": f"bytes */{len(data)}"})
                return
            if mode == "wrong-range":
                start += 1
            total = len(data) + (7 if mode == "shrink" and start > 0 else 0)
            body = data[start : end + 1]
            headers = {"Content-Range": f"bytes {start}-{end}/{total}", "ETag": etag}
            self.send(206, body, headers)

        def do_GET(self) -> None:  # noqa: N802
            parts = urlsplit(self.path)
            path = unquote(parts.path)
            state.hits.append(
                Hit(
                    path,
                    parts.query,
                    self.headers.get("Host", ""),
                    self.headers.get("Range"),
                    self.headers.get("If-Range"),
                    self.headers.get(TOKEN_HEADER),
                )
            )
            self.query = parts.query
            with state.lock:
                limited = next(
                    (k for k, n in state.flaky.items() if n > 0 and path.startswith(k)), None
                )
                if limited:
                    state.flaky[limited] -= 1
            if limited:
                self.send(429, b"slow down", {"Retry-After": "0"})
                return
            self.route(path)

        def route(self, path: str) -> None:
            kind, _, rest = path.lstrip("/").partition("/")
            if kind == "files" and rest in state.files:
                self.serve(state.files[rest])
            elif kind == "ignore-range" and rest in state.files:
                self.serve(state.files[rest], mode="ignore")
            elif kind == "wrong-range" and rest in state.files:
                self.serve(state.files[rest], mode="wrong-range")
            elif kind == "shrink" and rest in state.files:
                self.serve(state.files[rest], mode="shrink")
            elif kind == "changing" and rest in state.files:
                with state.lock:
                    state.etag_counter += 1
                    etag = f'"v{state.etag_counter}"'
                self.serve(state.files[rest], etag=etag)
            elif kind == "redirect" and rest in state.files:
                self.send(302, b"", {"Location": f"/files/{rest}?sig=SECRETSIG"})
            elif kind == "xhost" and rest in state.files:
                target = f"http://localhost:{state.port}/files/{rest}?sig=SECRETSIG"
                self.send(302, b"", {"Location": target})
            elif kind == "loop":
                self.send(302, b"", {"Location": "/loop/again"})
            elif kind == "insecure":
                self.send(302, b"", {"Location": "http://example.com/x.gguf?sig=SECRETSIG"})
            elif kind == "error":
                self.send(int(rest), b"nope", dict(state.error_headers))
            elif kind == "api":
                self.api(rest)
            elif path.count("/") >= 5 and "/resolve/" in path:
                self.resolve(path)
            else:
                self.send(404, b"missing")

        def models(self) -> None:
            query = parse_qs(self.query)
            index = int(query.get("cursor", ["0"])[0])
            headers = {"Content-Type": "application/json"}
            if index + 1 < len(state.listing):
                more = f"{state.base}/api/models?filter=gguf&cursor={index + 1}"
                headers["Link"] = f'<{more}>; rel="next"'
            page = state.listing[index] if index < len(state.listing) else []
            self.send(200, json.dumps(page).encode(), headers)

        def api(self, rest: str) -> None:
            if rest == "models":
                self.models()
                return
            card = re.fullmatch(r"models/([^/]+)/([^/]+)", rest)
            if card:
                name = "/".join(card.groups())
                if name in state.card_status:
                    self.send(state.card_status[name], b"{}", dict(state.error_headers))
                    return
                body = state.cards.get(name)
                self.send(*((200, body, {}) if body is not None else (404, b"{}", {})))
                return
            match = re.fullmatch(r"models/([^/]+)/([^/]+)/revision/(.+)", rest)
            if not match:
                self.send(404)
                return
            org, repo, rev = match.groups()
            if f"{org}/{repo}" in state.raw_api:
                self.send(200, state.raw_api[f"{org}/{repo}"], {"Content-Type": "application/json"})
                return
            files = state.repos.get((org, repo, rev))
            if files is None:
                self.send(404, b"{}")
                return
            if "blobs=true" in self.query and state.blobs_status:
                self.send(state.blobs_status, b"{}")
                return
            if "blobs=true" not in self.query:
                siblings = [{"rfilename": name} for name in files]
                self.send(200, json.dumps({"siblings": siblings}).encode(), {})
                return
            siblings = [self.blob_entry(org, repo, n, data) for n, data in files.items()]
            document = {"siblings": siblings}
            if f"{org}/{repo}" in state.commits:
                document["sha"] = state.commits[f"{org}/{repo}"]
            self.send(200, json.dumps(document).encode(), {})

        def blob_entry(self, org: str, repo: str, name: str, data: bytes) -> dict:
            key = f"{org}/{repo}/{name}"
            entry: dict = {"rfilename": name, "blobId": "0" * 40, "size": len(data)}
            if key not in state.not_lfs:
                digest = hashlib.sha256(data).hexdigest()
                entry["lfs"] = {"sha256": digest, "size": len(data), "pointerSize": 134}
            entry.update(state.blob_patch.get(key, {}))
            return entry

        def resolve(self, path: str) -> None:
            org, repo, _, rev, name = path.lstrip("/").split("/", 4)
            need = state.gated.get(f"{org}/{repo}")
            if need is not None and self.headers.get(TOKEN_HEADER) != f"Bearer {need}":
                self.send(401, b"gated", dict(state.error_headers))
                return
            files = state.repos.get((org, repo, rev), {})
            if name in files:
                target = quote(f"/files/hf/{org}/{repo}/{rev}/{name}")
                self.send(302, b"", {"Location": f"{target}?sig=SECRETSIG"})
            else:
                self.send(404, b"missing")

    return Handler


class QuietServer(ThreadingHTTPServer):
    def handle_error(self, request: object, client_address: object) -> None:
        pass  # clients that hang up early are part of the tests


def start() -> tuple[Server, ThreadingHTTPServer]:
    state = Server()
    httpd = QuietServer(("127.0.0.1", 0), make_handler(state))
    httpd.daemon_threads = True
    state.port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, args=(0.01,), daemon=True).start()
    return state, httpd

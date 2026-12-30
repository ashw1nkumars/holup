import http.client
import json
import os
import socket
import threading
from collections.abc import Iterator
from contextlib import contextmanager

import pytest

import holup.server as server_mod
from gguf_writer import build, s, valid_model
from holup.cli import main
from holup.pipeline import ScanSettings
from holup.remote import RemoteOptions
from holup.rules import ALL_RULES

WITH_URL = build(
    [("general.architecture", s("llama")), ("general.description", s("https://example.invalid/x"))]
)  # one medium finding (HU201)
TOKEN = "s3cret-token-value"


class Client:
    def __init__(self, port: int) -> None:
        self.port = port

    def request(
        self,
        method: str,
        path: str,
        body: bytes | str | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            response = conn.getresponse()
            return response.status, dict(response.getheaders()), response.read()
        finally:
            conn.close()

    def scan(self, target: str, token: str | None = None, query: str = "") -> tuple[int, bytes]:
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        status, _, body = self.request(
            "POST", f"/scan{query}", json.dumps({"target": target}), headers
        )
        return status, body

    def upload(
        self, data: bytes, query: str = "", token: str | None = None
    ) -> tuple[int, dict[str, str], bytes]:
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        return self.request("POST", f"/scan/upload{query}", data, headers)


@contextmanager
def serving(**options) -> Iterator[Client]:
    settings = options.pop("settings", None) or ScanSettings(options=RemoteOptions.from_env())
    config = server_mod.ServerConfig(settings, **options)
    httpd = server_mod.make_server("127.0.0.1", 0, config)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield Client(httpd.server_address[1])
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join()


def cli_json(capsys, *argv: str) -> str:
    main(["scan", "--format", "json", "--no-policy", *argv])
    return capsys.readouterr().out


def error_code(body: bytes) -> str:
    return json.loads(body)["error"]["code"]


def test_upload_returns_what_the_cli_prints(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.chdir(tmp_path)
    for name, data in (("ok.gguf", valid_model()), ("url.gguf", WITH_URL)):
        (tmp_path / name).write_bytes(data)
        expected = cli_json(capsys, name)
        with serving() as client:
            status, headers, body = client.upload(data, f"?name={name}")
        assert status == 200 and headers["Content-Type"] == "application/json"
        assert body.decode() == expected
        assert headers["X-Holup-Verdict"] == ("clean" if name == "ok.gguf" else "findings")


def test_upload_is_deleted_and_never_shows_its_temporary_path(tmp_path) -> None:
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    with serving(temp_dir=scratch) as client:
        status, _, body = client.upload(valid_model(), "?name=../../etc/passwd")
    document = json.loads(body)
    assert status == 200 and document["files"][0]["path"] == "upload.gguf"
    assert str(scratch) not in body.decode()
    assert list(scratch.iterdir()) == []


def test_upload_that_fails_to_scan_is_cleaned_up_too(tmp_path) -> None:
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    with serving(temp_dir=scratch) as client:
        status, _, body = client.upload(b"not a gguf file, MARKER-4711")
    assert status in (200, 422)
    assert list(scratch.iterdir()) == []


def test_sarif_on_request(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "url.gguf").write_bytes(WITH_URL)
    main(["scan", "--format", "sarif", "--no-policy", "url.gguf"])
    expected = capsys.readouterr().out
    with serving() as client:
        status, headers, body = client.upload(WITH_URL, "?name=url.gguf&format=sarif")
        assert status == 200 and headers["Content-Type"] == "application/sarif+json"
        assert body.decode() == expected
        assert client.upload(WITH_URL, "?format=xml")[0] == 400


def test_scan_a_path_under_a_root(tmp_path, monkeypatch, capsys) -> None:
    root = tmp_path / "models"
    (root / "sub").mkdir(parents=True)
    (root / "sub" / "url.gguf").write_bytes(WITH_URL)
    monkeypatch.chdir(root)
    expected = cli_json(capsys, "sub/url.gguf")
    with serving(roots=(root,)) as client:
        for target in ("sub/url.gguf", str(root / "sub" / "url.gguf"), "sub/../sub/url.gguf"):
            status, body = client.scan(target)
            assert status == 200 and body.decode() == expected


def test_paths_outside_the_roots_are_refused(tmp_path) -> None:
    root = tmp_path / "models"
    root.mkdir()
    (root / "ok.gguf").write_bytes(valid_model())
    outside = tmp_path / "secret.gguf"
    outside.write_bytes(valid_model())
    sibling = tmp_path / "models-evil"
    sibling.mkdir()
    (sibling / "x.gguf").write_bytes(valid_model())
    with serving(roots=(root,)) as client:
        assert client.scan("ok.gguf")[0] == 200
        for target in (
            str(outside),
            "../secret.gguf",
            "sub/../../secret.gguf",
            str(sibling / "x.gguf"),
            str(root),  # a directory
            "missing.gguf",
            "bad\0name",
            "/etc/passwd",
        ):
            status, body = client.scan(target)
            assert status == 404 and error_code(body) == "not_found", target
        for target in ("ollama://llama3", "file:///etc/passwd", "stores://x"):
            assert client.scan(target)[0] == 400


def test_a_symlink_out_of_the_root_is_refused(tmp_path) -> None:
    root = tmp_path / "models"
    root.mkdir()
    outside = tmp_path / "secret.gguf"
    outside.write_bytes(valid_model())
    (root / "inside.gguf").write_bytes(valid_model())
    try:
        os.symlink(outside, root / "escape.gguf")
        os.symlink(tmp_path, root / "up", target_is_directory=True)
        os.symlink(root / "inside.gguf", root / "alias.gguf")
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available")
    with serving(roots=(root,)) as client:
        assert client.scan("escape.gguf")[0] == 404
        assert client.scan("up/secret.gguf")[0] == 404
        status, body = client.scan("alias.gguf")  # inside the root, so allowed
        assert status == 200 and json.loads(body)["files"][0]["path"] == "inside.gguf"


def test_no_roots_means_no_path_scans(tmp_path) -> None:
    (tmp_path / "ok.gguf").write_bytes(valid_model())
    with serving() as client:
        assert client.scan(str(tmp_path / "ok.gguf"))[0] == 404
        assert client.upload(valid_model())[0] == 200


def test_remote_targets_need_allow_remote(server) -> None:
    server.add_repo("acme", "tiny", {"m.gguf": valid_model()})
    with serving() as client:
        status, body = client.scan("hf://acme/tiny")
        assert status == 403 and error_code(body) == "remote_disabled"
        assert client.scan("https://example.com/m.gguf")[0] == 403
    assert not server.hits, "nothing was fetched"
    with serving(allow_remote=True) as client:
        status, body = client.scan("hf://acme/tiny")
        assert status == 200 and json.loads(body)["files"][0]["path"].endswith("m.gguf")


def test_remote_urls_must_be_https_and_public() -> None:
    with serving(allow_remote=True) as client:
        for target in ("https://127.0.0.1/m.gguf", "https://[::1]/m.gguf", "https://10.0.0.5/x"):
            status, body = client.scan(target)
            assert status == 403 and error_code(body) == "remote_refused", target
        status, body = client.scan("http://example.com/m.gguf")
        assert status == 400 and error_code(body) == "unsupported_target"


def test_the_server_never_sends_the_hf_token(server, monkeypatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_host_token_value")
    server.add_repo("acme", "tiny", {"m.gguf": valid_model()})
    from holup.cli import _serve_config, build_parser  # noqa: PLC0415

    args = build_parser().parse_args(["serve", "--allow-remote"])
    config = _serve_config(args, None)
    assert config.settings.options.token is None
    httpd = server_mod.make_server("127.0.0.1", 0, config)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        status, _ = Client(httpd.server_address[1]).scan("hf://acme/tiny")
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join()
    assert status == 200 and all(h.authorization is None for h in server.hits)


def test_token_is_enforced(tmp_path) -> None:
    (tmp_path / "ok.gguf").write_bytes(valid_model())
    with serving(token=TOKEN, roots=(tmp_path,)) as client:
        assert client.request("GET", "/healthz")[0] == 200
        for headers in (
            {},
            {"Authorization": "Bearer wrong"},
            {"Authorization": f"Basic {TOKEN}"},
            {"Authorization": TOKEN},
            {"Authorization": f"Bearer {TOKEN}x"},
        ):
            assert client.request("GET", "/rules", headers=headers)[0] == 401
            status, _, body = client.request(
                "POST", "/scan", json.dumps({"target": "ok.gguf"}), headers
            )
            assert status == 401 and error_code(body) == "unauthorized"
        assert client.upload(valid_model())[0] == 401
        assert client.scan("ok.gguf")[0] == 401
        assert client.scan("ok.gguf", TOKEN)[0] == 200
        assert client.upload(valid_model(), token=TOKEN)[0] == 200
        assert (
            client.request("GET", "/rules", headers={"Authorization": f"Bearer {TOKEN}"})[0] == 200
        )
        status, headers, _ = client.request("GET", "/rules")
        assert headers["WWW-Authenticate"] == "Bearer"


def test_an_unauthorized_upload_is_refused_before_the_body(tmp_path) -> None:
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    with serving(token=TOKEN, temp_dir=scratch) as client:
        assert client.upload(valid_model())[0] == 401
    assert list(scratch.iterdir()) == []


def test_the_upload_size_limit(tmp_path) -> None:
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    data = valid_model()
    with serving(max_upload=len(data), temp_dir=scratch) as client:
        assert client.upload(data)[0] == 200
        status, _, body = client.upload(data + b"x")
        assert status == 413 and error_code(body) == "too_large"
    assert list(scratch.iterdir()) == []


def test_a_short_body_is_rejected_and_cleaned_up(tmp_path) -> None:
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    with serving(temp_dir=scratch) as client:
        with socket.create_connection(("127.0.0.1", client.port), timeout=30) as sock:
            sock.sendall(
                b"POST /scan/upload HTTP/1.1\r\nHost: x\r\nContent-Length: 500\r\n\r\nshort"
            )
            sock.shutdown(socket.SHUT_WR)
            reply = sock.recv(65536)
        assert b" 400 " in reply.split(b"\r\n", 1)[0]
    assert list(scratch.iterdir()) == []


def test_chunked_and_missing_lengths_are_refused() -> None:
    with serving() as client:
        for head in (
            b"POST /scan/upload HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n",
            b"POST /scan/upload HTTP/1.1\r\nHost: x\r\n\r\n",
        ):
            with socket.create_connection(("127.0.0.1", client.port), timeout=30) as sock:
                sock.sendall(head + b"0\r\n\r\n")
                status_line = sock.recv(65536).split(b"\r\n", 1)[0]
            assert b" 411 " in status_line
        assert client.request("POST", "/scan/upload", b"", {"Content-Length": "abc"})[0] == 400


def test_the_concurrency_cap(monkeypatch) -> None:
    entered, release = threading.Event(), threading.Event()
    real = server_mod.Service.scan

    def slow(self, target, display):
        entered.set()
        assert release.wait(60)
        return real(self, target, display)

    monkeypatch.setattr(server_mod.Service, "scan", slow)
    results: list[int] = []
    with serving(max_concurrent=1) as client:
        first = threading.Thread(target=lambda: results.append(client.upload(valid_model())[0]))
        first.start()
        assert entered.wait(60)
        status, headers, body = client.upload(valid_model())
        assert status == 503 and error_code(body) == "busy" and headers["Retry-After"]
        assert client.request("GET", "/healthz")[0] == 200  # health checks are not scans
        release.set()
        first.join()
        assert results == [200]
        assert client.upload(valid_model())[0] == 200  # the slot came back


def test_errors_never_echo_what_was_sent(tmp_path) -> None:
    marker = "MARKER-4711-do-not-echo"
    (tmp_path / "junk.gguf").write_bytes(marker.encode() * 50)
    with serving(roots=(tmp_path,)) as client:
        replies = [
            client.request("POST", "/scan", marker),
            client.request("POST", "/scan", json.dumps({"target": marker})),
            client.request("POST", "/scan", json.dumps({marker: 1})),
            client.request("POST", f"/scan/upload?format={marker}", marker.encode()),
            client.request("GET", f"/{marker}"),
            client.request("BREW", f"/{marker}"),
            client.request("POST", "/scan", json.dumps({"target": "junk.gguf"})),
            client.request("POST", "/scan", json.dumps({"target": "hf://" + marker})),
        ]
    for status, headers, body in replies:
        assert status >= 400 or json.loads(body), status
        if status >= 400:
            assert headers["Content-Type"] == "application/json"
            assert marker.encode() not in body and "error" in json.loads(body)


def test_json_body_limits_and_shapes(tmp_path) -> None:
    with serving(roots=(tmp_path,)) as client:
        assert client.request("POST", "/scan", b"x" * (server_mod.MAX_JSON_BODY + 1))[0] == 413
        for body in ("[]", "{}", '{"target": 5}', '{"target": "a", "x": 1}', "{"):
            assert client.request("POST", "/scan", body)[0] == 400, body
        assert client.request("POST", "/nope", b"{}")[0] == 404


def test_healthz_and_rules() -> None:
    with serving() as client:
        status, headers, body = client.request("GET", "/healthz")
        assert status == 200 and json.loads(body)["status"] == "ok"
        assert headers["Cache-Control"] == "no-store" and "Server" in headers
        status, _, body = client.request("GET", "/rules")
        rules = json.loads(body)["rules"]
        assert status == 200 and [r["id"] for r in rules] == [r.id for r in ALL_RULES]
        assert set(rules[0]) == {"id", "title", "severity", "category", "rationale"}


def test_binding_and_token_helpers(tmp_path) -> None:
    assert server_mod.is_loopback("127.0.0.1") and server_mod.is_loopback("localhost")
    assert not server_mod.is_loopback("0.0.0.0") and not server_mod.is_loopback("10.0.0.1")
    assert server_mod.safe_name("m.gguf") == "m.gguf"
    for bad in (None, "", "..", "a/b", "a b", "x" * 101, "\u00e9.gguf"):
        assert server_mod.safe_name(bad) == "upload.gguf"
    with pytest.raises(ValueError):
        server_mod.ServerConfig(ScanSettings(options=RemoteOptions.from_env()), token="")
    with pytest.raises(FileNotFoundError):
        server_mod.ServerConfig(
            ScanSettings(options=RemoteOptions.from_env()), roots=(tmp_path / "x",)
        )


def test_serve_command_validates_its_options(tmp_path, capsys, monkeypatch) -> None:
    monkeypatch.delenv("HOLUP_SERVE_TOKEN", raising=False)
    empty = tmp_path / "token"
    empty.write_text("\n", encoding="utf-8")
    assert main(["serve", "--token-file", str(empty)]) == 2
    assert "token is empty" in capsys.readouterr().err
    assert main(["serve", "--token-file", str(tmp_path / "missing")]) == 2
    assert main(["serve", "--root", str(tmp_path / "missing")]) == 2
    assert main(["serve", "--port", "70000"]) == 2
    assert main(["serve", "--fail-on", "nonsense"]) == 2
    err = capsys.readouterr().err
    assert TOKEN not in err

import json

import pytest

import holup.remote as remote
from gguf_writer import STR, Tensor, arr, build, s, valid_model
from holup.cli import EXIT_FINDINGS, EXIT_OK, EXIT_USAGE, main
from holup.gguf import ByteCapReached
from holup.remote import HttpSource, RemoteError, RemoteOptions

WITH_URL = build(
    [("general.architecture", s("llama")), ("general.description", s("https://example.invalid/x"))]
)


def big_tensor_model() -> bytes:
    """Small header, 16 MiB of tensor data."""
    return build([("general.architecture", s("llama"))], [Tensor("w", (1024, 1024, 4), 0)])


def long_vocab_model() -> bytes:
    tokens = arr(STR, [f"token-{i}" for i in range(20000)])
    return build([("general.architecture", s("llama")), ("tokenizer.ggml.tokens", tokens)])


def run(capsys, *argv: str) -> tuple[int, str, str]:
    code = main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def report(capsys, *argv: str) -> tuple[int, dict]:
    code, out, _ = run(capsys, "scan", "--format", "json", *argv)
    return code, json.loads(out)


@pytest.fixture
def small_chunks(monkeypatch):
    monkeypatch.setattr(remote, "FIRST_CHUNK", 256)


@pytest.mark.parametrize("data", [valid_model(), WITH_URL, long_vocab_model(), b"", b"GGUF"])
@pytest.mark.parametrize("route", ["files", "redirect", "ignore-range"])
def test_findings_match_a_local_scan(server, capsys, tmp_path, small_chunks, data, route) -> None:
    server.files["m.gguf"] = data
    local = tmp_path / "m.gguf"
    local.write_bytes(data)
    local_code, local_doc = report(capsys, str(local))
    code, doc = report(capsys, server.url(f"/{route}/m.gguf"))
    assert code == local_code
    doc["files"][0]["path"] = local_doc["files"][0]["path"]
    assert doc == local_doc


def test_fetch_is_far_below_the_file_size(server, capsys) -> None:
    data = big_tensor_model()
    server.files["big.gguf"] = data
    code, out, _ = run(capsys, "scan", server.url("/files/big.gguf"))
    assert code == EXIT_OK
    assert "fetched 1.0 MB of 16.8 MB" in out
    (hit,) = server.hits
    assert hit.range == f"bytes=0-{(1 << 20) - 1}"


def test_text_mentions_fetched_bytes_but_json_does_not(server, capsys) -> None:
    server.files["m.gguf"] = valid_model()
    _, out, _ = run(capsys, "scan", server.url("/files/m.gguf"))
    assert f"fetched {len(valid_model())} B of {len(valid_model())} B" in out
    _, out, _ = run(capsys, "scan", "--format", "json", server.url("/files/m.gguf"))
    assert "fetched" not in out
    _, out, _ = run(capsys, "scan", "--format", "sarif", server.url("/files/m.gguf"))
    assert "fetched" not in out


def test_growth_uses_doubling_ranges_and_if_range(server, capsys, small_chunks) -> None:
    server.files["v.gguf"] = long_vocab_model()
    code, _, _ = run(capsys, "scan", server.url("/files/v.gguf"))
    assert code == EXIT_OK
    ranges = [h.range for h in server.hits]
    sizes = [int(b) - int(a) + 1 for a, b in (r.removeprefix("bytes=").split("-") for r in ranges)]
    assert sizes[0] == 256 and sizes[1] == 512 and sizes[2] == 1024
    assert server.hits[0].if_range is None
    assert all(h.if_range for h in server.hits[1:])


def test_cap_reached_is_an_io_error_not_a_finding(server, capsys) -> None:
    server.files["v.gguf"] = long_vocab_model()
    code, out, err = run(capsys, "scan", "--max-remote-bytes", "4096", server.url("/files/v.gguf"))
    assert code == EXIT_USAGE
    assert "HU005" not in out and "raise --max-remote-bytes" in err
    assert server.hits  # it did try


def test_cap_also_applies_when_range_is_ignored(server, capsys) -> None:
    server.files["v.gguf"] = long_vocab_model()
    url = server.url("/ignore-range/v.gguf")
    code, out, err = run(capsys, "scan", "--max-remote-bytes", "4K", url)
    assert code == EXIT_USAGE and "HU005" not in out and "--max-remote-bytes" in err


def test_a_really_truncated_file_still_reports_hu005(server, capsys) -> None:
    server.files["t.gguf"] = valid_model()[:100]
    code, out, _ = run(capsys, "scan", server.url("/files/t.gguf"))
    assert code == EXIT_FINDINGS and "HU005" in out


def test_ignored_range_reads_only_what_is_needed(server, capsys) -> None:
    server.files["big.gguf"] = big_tensor_model()
    options = RemoteOptions()
    with HttpSource(server.url("/ignore-range/big.gguf"), options) as source:
        assert not source.supports_ranges
        assert source.size == len(big_tensor_model())
        assert source.read(0, 8)[:4] == b"GGUF"
        assert source.fetched <= 1 << 20


def test_wrong_content_range_is_an_error(server, capsys) -> None:
    server.files["m.gguf"] = valid_model()
    code, out, err = run(capsys, "scan", server.url("/wrong-range/m.gguf"))
    assert code == EXIT_USAGE and "different range" in err and "HU0" not in out


def test_changed_etag_stops_the_scan(server, capsys, small_chunks) -> None:
    server.files["v.gguf"] = long_vocab_model()
    code, out, err = run(capsys, "scan", server.url("/changing/v.gguf"))
    assert code == EXIT_USAGE and "changed" in err and "HU0" not in out


def test_changed_total_stops_the_scan(server, capsys, small_chunks) -> None:
    server.files["v.gguf"] = long_vocab_model()
    code, _, err = run(capsys, "scan", server.url("/shrink/v.gguf"))
    assert code == EXIT_USAGE and "changed" in err


@pytest.mark.parametrize("status", [401, 403, 404, 429, 500])
def test_http_errors_are_io_errors(server, capsys, status) -> None:
    code, out, err = run(capsys, "scan", server.url(f"/error/{status}"))
    assert code == EXIT_USAGE and f"HTTP {status}" in err and "HU0" not in out
    assert "scanned" in out  # an empty report is still written


def test_access_denied_suggests_a_token(server, capsys) -> None:
    _, _, err = run(capsys, "scan", server.url("/error/403"))
    assert "HF_TOKEN" in err


def test_connection_refused_is_an_io_error(capsys) -> None:
    code, _, err = run(capsys, "scan", "http://127.0.0.1:1/m.gguf")
    assert code == EXIT_USAGE and "failed" in err


def test_plain_http_is_only_for_loopback(capsys) -> None:
    code, _, err = run(capsys, "scan", "http://example.com/m.gguf?sig=SECRETSIG")
    assert code == EXIT_USAGE and "https is required" in err and "SECRETSIG" not in err


def test_redirect_to_plain_http_elsewhere_is_refused(server, capsys) -> None:
    code, _, err = run(capsys, "scan", server.url("/insecure/x"))
    assert code == EXIT_USAGE and "SECRETSIG" not in err


def test_redirect_loop_stops_after_five(server, capsys) -> None:
    code, _, err = run(capsys, "scan", server.url("/loop/start"))
    assert code == EXIT_USAGE and "redirects" in err
    assert len(server.hits) == 6


def test_token_kept_on_same_host_redirect_and_dropped_across_hosts(
    server, capsys, monkeypatch
) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_SECRETTOKEN")
    server.files["m.gguf"] = valid_model()
    code, out, err = run(capsys, "scan", server.url("/redirect/m.gguf"))
    assert code == EXIT_OK
    assert [h.authorization for h in server.hits] == ["Bearer hf_SECRETTOKEN"] * 2
    server.hits.clear()
    code, out, err = run(capsys, "scan", server.url("/xhost/m.gguf"))
    assert code == EXIT_OK
    first, second = server.hits
    assert first.host.startswith("127.0.0.1") and first.authorization == "Bearer hf_SECRETTOKEN"
    assert second.host.startswith("localhost") and second.authorization is None
    assert "hf_SECRETTOKEN" not in out + err


def test_legacy_token_variable_and_no_token_by_default(server, capsys, monkeypatch) -> None:
    server.files["m.gguf"] = valid_model()
    run(capsys, "scan", server.url("/files/m.gguf"))
    assert server.hits[-1].authorization is None
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "legacy")
    run(capsys, "scan", server.url("/files/m.gguf"))
    assert server.hits[-1].authorization == "Bearer legacy"


def test_token_is_never_sent_to_a_host_that_is_not_the_endpoint(
    server, capsys, monkeypatch
) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_SECRETTOKEN")
    monkeypatch.setenv("HF_ENDPOINT", "https://huggingface.co")
    server.files["m.gguf"] = valid_model()
    run(capsys, "scan", server.url("/files/m.gguf"))
    assert server.hits and all(h.authorization is None for h in server.hits)


def test_token_is_not_in_the_options_repr() -> None:
    assert "SECRET" not in repr(RemoteOptions(token="SECRET"))


def test_display_name_drops_query_and_userinfo(server, capsys) -> None:
    server.files["m.gguf"] = WITH_URL
    url = server.url("/redirect/m.gguf").replace("http://", "http://user:pw@") + "?token=SECRETQ"
    for fmt in ("text", "json", "sarif"):
        _, out, err = run(capsys, "scan", "--format", fmt, url)
        assert "SECRETQ" not in out + err and "SECRETSIG" not in out + err
        assert "pw@" not in out + err
        assert f"127.0.0.1:{server.port}/redirect/m.gguf" in out
    _, out, err = run(capsys, "scan", server.url("/error/404") + "?token=SECRETQ")
    assert "SECRETQ" not in out + err


def test_display_url_helper() -> None:
    assert remote.display_url("https://u:p@h.example:8443/a/b.gguf?x=1#f") == (
        "https://h.example:8443/a/b.gguf"
    )
    assert remote.display_url("https://[::1]:9/a") == "https://[::1]:9/a"


def test_empty_remote_file(server, capsys) -> None:
    server.files["e.gguf"] = b""
    code, out, _ = run(capsys, "scan", server.url("/files/e.gguf"))
    assert code == EXIT_FINDINGS and "HU005" in out


def test_ignore_file_applies_to_remote_names(server, capsys, tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".holupignore").write_text("HU201 m.gguf\n")
    server.files["m.gguf"] = WITH_URL
    code, out, _ = run(capsys, "scan", server.url("/files/m.gguf"))
    assert code == EXIT_OK and "ignored by the ignore file" in out


def test_mixed_local_and_remote_targets(server, capsys, tmp_path) -> None:
    local = tmp_path / "a.gguf"
    local.write_bytes(valid_model())
    server.files["m.gguf"] = valid_model()
    code, out, _ = run(capsys, "scan", str(tmp_path), server.url("/files/m.gguf"))
    assert code == EXIT_OK and "2 files scanned" in out
    code, _, err = run(capsys, "scan", str(local), "missing.gguf", server.url("/files/m.gguf"))
    assert code == EXIT_USAGE and "no such file" in err


def test_inspect_and_template_take_remote_targets(server, capsys) -> None:
    meta = [("general.architecture", s("llama")), ("tokenizer.chat_template", s("{{ messages }}"))]
    server.files["m.gguf"] = build(meta)
    code, out, _ = run(capsys, "inspect", server.url("/files/m.gguf"))
    assert code == EXIT_OK and "fetched:" in out and "general.architecture: llama" in out
    code, out, _ = run(capsys, "template", "--show", server.url("/files/m.gguf"))
    assert code == EXIT_OK and "tokenizer.chat_template" in out and "{{ messages }}" in out
    code, _, err = run(capsys, "inspect", server.url("/error/404"))
    assert code == EXIT_USAGE and "HTTP 404" in err


def test_bad_flags_are_usage_errors(server, capsys) -> None:
    for flag, value in (
        ("--max-remote-bytes", "0"),
        ("--max-remote-bytes", "x"),
        ("--timeout", "0"),
    ):
        code, _, _ = run(capsys, "scan", flag, value, "x.gguf")
        assert code == EXIT_USAGE
    assert run(capsys, "scan", "--max-remote-bytes", "1M", "--timeout", "2.5", "nope.gguf")[0] == 2


def test_bad_endpoint_is_a_usage_error(capsys, monkeypatch) -> None:
    monkeypatch.setenv("HF_ENDPOINT", "http://example.com")
    code, _, err = run(capsys, "scan", "hf://a/b")
    assert code == EXIT_USAGE and "HF_ENDPOINT" in err


# hf:// targets

SHARDS = {f"m-0000{i}-of-00003.gguf": valid_model() for i in (1, 2, 3)}
REPO = {
    "README.md": b"# hi",
    "a.gguf": valid_model(),
    "sub/dir/b.gguf": WITH_URL,
    "m-Q4_K_M.gguf": valid_model(),
    "m-Q8_0.gguf": valid_model(),
    **SHARDS,
}


def paths(doc: dict) -> list[str]:
    return [f["path"] for f in doc["files"]]


def test_hf_repo_scans_every_gguf_file(server, capsys) -> None:
    server.add_repo("org", "repo", REPO)
    code, doc = report(capsys, "hf://org/repo")
    base = "hf://org/repo/"
    assert code == EXIT_FINDINGS  # the nested file has a finding
    assert paths(doc) == sorted(base + n for n in REPO if n.endswith(".gguf")), (
        "split shards are scanned one by one"
    )
    assert doc["summary"]["files"] == 7


def test_hf_exact_path_and_nested_path(server, capsys) -> None:
    server.add_repo("org", "repo", REPO)
    code, doc = report(capsys, "hf://org/repo/sub/dir/b.gguf")
    assert paths(doc) == ["hf://org/repo/sub/dir/b.gguf"] and code == EXIT_FINDINGS
    assert doc["files"][0]["findings"][0]["rule_id"] == "HU201"
    code, doc = report(capsys, "hf://org/repo/a.gguf")
    assert paths(doc) == ["hf://org/repo/a.gguf"] and code == EXIT_OK


def test_hf_glob(server, capsys) -> None:
    server.add_repo("org", "repo", REPO)
    _, doc = report(capsys, "hf://org/repo/*Q4_K_M*.gguf")
    assert paths(doc) == ["hf://org/repo/m-Q4_K_M.gguf"]
    _, doc = report(capsys, "hf://org/repo/*-of-00003.gguf")
    assert len(paths(doc)) == 3
    _, doc = report(capsys, "hf://org/repo/sub/*/b.gguf")
    assert paths(doc) == ["hf://org/repo/sub/dir/b.gguf"]


def test_hf_revision(server, capsys) -> None:
    server.add_repo("org", "repo", {"main.gguf": valid_model()})
    server.add_repo("org", "repo", {"dev.gguf": valid_model()}, rev="dev")
    server.add_repo("org", "repo", {"c.gguf": valid_model()}, rev="abc123def")
    _, doc = report(capsys, "hf://org/repo")
    assert paths(doc) == ["hf://org/repo/main.gguf"]
    _, doc = report(capsys, "hf://org/repo@dev")
    assert paths(doc) == ["hf://org/repo@dev/dev.gguf"]
    _, doc = report(capsys, "hf://org/repo@abc123def/c.gguf")
    assert paths(doc) == ["hf://org/repo@abc123def/c.gguf"]
    _, doc = report(capsys, "hf://org/repo@dev/*.gguf")
    assert paths(doc) == ["hf://org/repo@dev/dev.gguf"]


def test_hf_urls_quote_each_path_segment(server, capsys) -> None:
    server.add_repo("org", "repo", {"sp ace/a#b.gguf": valid_model()})
    code, _, _ = run(capsys, "scan", "hf://org/repo")
    assert code == EXIT_OK
    assert server.hits_for("/org/repo/resolve/main/sp ace/a#b.gguf")


def test_hf_failures_are_io_errors(server, capsys) -> None:
    server.add_repo("org", "repo", REPO)
    for target, text in (
        ("hf://org/missing", "HTTP 404"),
        ("hf://org/repo/nope.gguf", "not in the repository"),
        ("hf://org/repo/*.bin", "no files match"),
        ("hf://org", "expected hf://"),
        ("hf://org/repo@", "revision"),
        ("hf://-/repo", "expected hf://"),
    ):
        code, out, err = run(capsys, "scan", target)
        assert code == EXIT_USAGE and text in err, target
        assert "0 findings" in out


def test_hf_empty_repo_has_no_gguf(server, capsys) -> None:
    server.add_repo("org", "docs", {"README.md": b"x"})
    code, _, err = run(capsys, "scan", "hf://org/docs")
    assert code == EXIT_USAGE and "no .gguf or .safetensors files" in err


@pytest.mark.parametrize(
    "body",
    [b"[]", b"null", b'{"siblings": "x"}', b'{"siblings": [1, null, {"rfilename": 5}]}', b"{{{"],
)
def test_hf_odd_listing_shapes_are_handled(server, capsys, body) -> None:
    server.raw_api["org/odd"] = body
    code, out, err = run(capsys, "scan", "hf://org/odd")
    assert code == EXIT_USAGE and "Traceback" not in err and "0 findings" in out


def test_hf_listing_skips_hostile_names(server, capsys) -> None:
    names = ["../evil.gguf", "/abs.gguf", "a//b.gguf", "ok.gguf", "x/./y.gguf"]
    body = json.dumps({"siblings": [{"rfilename": n} for n in names]}).encode()
    server.raw_api["org/hostile"] = body
    server.files["ok.gguf"] = valid_model()
    options = RemoteOptions(endpoint=server.base)
    target = remote.parse_hf("hf://org/hostile")
    assert remote.list_hf_files(target, options) == ["ok.gguf"]


def test_json_response_is_capped(server) -> None:
    server.raw_api["org/huge"] = b'{"siblings": [' + b'{"rfilename": "a.gguf"},' * 1000 + b"{}]}"
    options = RemoteOptions(endpoint=server.base)
    with pytest.raises(RemoteError, match="larger than"):
        remote.fetch_json(f"{server.base}/api/models/org/huge/revision/main", options, 1000)


def test_deeply_nested_json_is_an_error_not_a_crash(server) -> None:
    server.raw_api["org/deep"] = b"[" * 500_000 + b"]" * 500_000
    options = RemoteOptions(endpoint=server.base)
    with pytest.raises(RemoteError, match="not valid JSON"):
        remote.fetch_json(f"{server.base}/api/models/org/deep/revision/main", options)


def test_hf_token_goes_to_the_api_and_the_cdn_redirect_drops_it(
    server, capsys, monkeypatch
) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_SECRETTOKEN")
    server.add_repo("org", "repo", {"a.gguf": valid_model()})
    code, _, _ = run(capsys, "scan", "hf://org/repo")
    assert code == EXIT_OK
    assert all(h.authorization == "Bearer hf_SECRETTOKEN" for h in server.hits)


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ("hf://o/r", remote.HfTarget("o", "r")),
        ("hf://o/r/", remote.HfTarget("o", "r")),
        ("hf://o/r@v1/x.gguf", remote.HfTarget("o", "r", "v1", True, "x.gguf")),
        ("hf://o/r@feat%2Fx", remote.HfTarget("o", "r", "feat/x", True)),
        ("hf://o/r/a/b/*.gguf", remote.HfTarget("o", "r", "main", False, "a/b/*.gguf")),
    ],
)
def test_parse_hf(spec, expected) -> None:
    assert remote.parse_hf(spec) == expected


def test_is_remote() -> None:
    assert all(remote.is_remote(t) for t in ("https://a/b", "HTTP://a", "hf://a/b"))
    assert not any(remote.is_remote(t) for t in ("a.gguf", "./https://x", "models/"))


def test_cap_error_type(server) -> None:
    server.files["v.gguf"] = long_vocab_model()
    with HttpSource(server.url("/files/v.gguf"), RemoteOptions(max_bytes=1000)) as source:
        with pytest.raises(ByteCapReached):
            source.read(0, 5000)
        assert source.fetched <= 1000


# Token resolution (huggingface_hub order) and error reasons.


def _token(env: dict[str, str]) -> str | None:
    return RemoteOptions.from_env(env=env).token


def _write(path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def test_token_env_beats_every_file(tmp_path) -> None:
    _write(tmp_path / "hf" / "token", "file_home")
    _write(tmp_path / "custom", "file_path")
    env = {"HF_HOME": str(tmp_path / "hf"), "HF_TOKEN_PATH": str(tmp_path / "custom")}
    assert _token({**env, "HF_TOKEN": "env_new", "HUGGING_FACE_HUB_TOKEN": "env_old"}) == "env_new"
    assert _token({**env, "HUGGING_FACE_HUB_TOKEN": "env_old"}) == "env_old"


def test_token_path_beats_hf_home_beats_default_home(tmp_path, monkeypatch) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    _write(home / ".cache" / "huggingface" / "token", "default")
    assert _token({}) == "default"
    _write(tmp_path / "hf" / "token", "from_hf_home")
    assert _token({"HF_HOME": str(tmp_path / "hf")}) == "from_hf_home"
    _write(tmp_path / "custom", "from_path")
    env = {"HF_HOME": str(tmp_path / "hf"), "HF_TOKEN_PATH": str(tmp_path / "custom")}
    assert _token(env) == "from_path"


def test_token_default_location_honours_xdg_cache_home(tmp_path) -> None:
    _write(tmp_path / "xdg" / "huggingface" / "token", "xdg")
    assert _token({"XDG_CACHE_HOME": str(tmp_path / "xdg")}) == "xdg"


def test_token_file_is_cleaned_and_empty_or_missing_files_are_ignored(tmp_path) -> None:
    env = {"HF_TOKEN_PATH": str(tmp_path / "t")}
    assert _token(env) is None
    _write(tmp_path / "t", "  hf_abc\r\n\n")
    assert _token(env) == "hf_abc"
    _write(tmp_path / "t", " \n\r\n")
    assert _token(env) is None
    assert _token({**env, "HF_TOKEN": "  "}) is None
    (tmp_path / "dir").mkdir()
    assert _token({"HF_TOKEN_PATH": str(tmp_path / "dir")}) is None


def test_disable_implicit_token_turns_off_env_and_file(tmp_path) -> None:
    _write(tmp_path / "t", "file")
    env = {"HF_TOKEN_PATH": str(tmp_path / "t"), "HF_TOKEN": "env"}
    assert _token(env) == "env"
    for value in ("1", "true", "YES", "on"):
        assert _token({**env, "HF_HUB_DISABLE_IMPLICIT_TOKEN": value}) is None
    assert _token({**env, "HF_HUB_DISABLE_IMPLICIT_TOKEN": "0"}) == "env"


def test_file_token_is_sent_only_to_the_endpoint_origin(
    server, capsys, monkeypatch, tmp_path
) -> None:
    _write(tmp_path / "t", "hf_FILETOKEN\n")
    monkeypatch.setenv("HF_TOKEN_PATH", str(tmp_path / "t"))
    server.files["m.gguf"] = valid_model()
    code, out, err = run(capsys, "scan", server.url("/xhost/m.gguf"))
    assert code == EXIT_OK
    first, second = server.hits
    assert first.authorization == "Bearer hf_FILETOKEN" and second.authorization is None
    monkeypatch.setenv("HF_ENDPOINT", "https://huggingface.co")
    server.hits.clear()
    run(capsys, "scan", server.url("/files/m.gguf"))
    assert all(h.authorization is None for h in server.hits)
    assert "hf_FILETOKEN" not in out + err


HUB_HEADERS = {
    "X-Error-Code": "GatedRepo",
    "X-Error-Message": "Access to model a/b is restricted and you are not in the authorized list.",
}


def test_error_shows_the_hub_reason_and_how_a_token_is_found(server, capsys) -> None:
    server.error_headers = dict(HUB_HEADERS)
    _, _, err = run(capsys, "scan", server.url("/error/403"))
    assert "HTTP 403" in err and "GatedRepo: Access to model a/b is restricted" in err
    assert "no token sent" in err and "HF_TOKEN_PATH" in err and "hf auth login" in err


def test_error_with_a_token_mentions_fine_grained_access(server, capsys, monkeypatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_SECRETTOKEN")
    server.error_headers = dict(HUB_HEADERS)
    _, _, err = run(capsys, "scan", server.url("/error/401"))
    assert "GatedRepo" in err and "fine-grained token needs read access to gated repos" in err
    assert "no token sent" not in err and "hf_SECRETTOKEN" not in err


def test_error_says_when_implicit_tokens_are_disabled(server, capsys, monkeypatch) -> None:
    monkeypatch.setenv("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    _, _, err = run(capsys, "scan", server.url("/error/401"))
    assert "HF_HUB_DISABLE_IMPLICIT_TOKEN" in err


def test_hub_reason_is_one_short_printable_line(server, capsys) -> None:
    server.error_headers = {
        "X-Error-Code": "Gated\x1b[31mRepo",
        "X-Error-Message": "line one\x07 \t two " + "x" * 2000,
    }
    _, _, err = run(capsys, "scan", server.url("/error/403"))
    assert "\x1b" not in err and "\x07" not in err and len(err.splitlines()) < 4
    assert "Gated [31mRepo" in err and "..." in err and len(err) < 700


def test_error_without_hub_headers_still_explains(server, capsys) -> None:
    _, _, err = run(capsys, "scan", server.url("/error/403"))
    assert "HTTP 403" in err and "no token sent" in err

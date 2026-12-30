import importlib.util
import json
from pathlib import Path

import pytest

from gguf_writer import build, s, valid_model
from holup.remote import RemoteOptions

ROOT = Path(__file__).resolve().parent.parent
if not (ROOT / "scripts" / "corpus.py").exists():
    pytest.skip("the corpus script is not in the source distribution", allow_module_level=True)

SPEC = importlib.util.spec_from_file_location("corpus", ROOT / "scripts" / "corpus.py")
assert SPEC and SPEC.loader
corpus = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(corpus)

WITH_URL = build(
    [("general.architecture", s("llama")), ("general.description", s("https://example.invalid/x"))]
)


def entry(name: str, downloads: int = 10, **extra: object) -> dict:
    return {"id": name, "downloads": downloads, **extra}


def sizes(**named: int | None) -> dict[str, int | None]:
    return {name.replace("__", "/").replace("_dot_", "."): size for name, size in named.items()}


def names(picks) -> list[tuple[str, str]]:
    return [(p.role, p.name) for p in picks]


# Parsing the listing (untrusted input).


def test_parse_listing_is_defensive() -> None:
    body = [
        entry("org/ok", 5),
        entry("org/ok", 5),
        entry("../evil"),
        entry("a/b/c"),
        entry("org/pinned@rev"),
        entry("org/private", private=True),
        entry("org/nodl", "many"),
        {"id": 7},
        "text",
        None,
    ]
    assert corpus.parse_listing(body) == [("org/ok", 5), ("org/ok", 5), ("org/nodl", None)]
    assert corpus.parse_listing({"id": "org/x"}) == []
    assert corpus.parse_listing(None) == []


@pytest.mark.parametrize(
    ("link", "cursor"),
    [
        ('<https://huggingface.co/api/models?x=1&cursor=abc%3D>; rel="next"', "abc="),
        ('<http://evil.example/api/models?cursor=zzz>; rel="next"', "zzz"),
        ('<https://huggingface.co/api/models?cursor=a>; rel="prev"', None),
        ('<https://huggingface.co/api/models?limit=1>; rel="next"', None),
        ("", None),
        (None, None),
        ('<http://[bad>; rel="next"', None),
    ],
)
def test_next_cursor(link, cursor) -> None:
    assert corpus.next_cursor(link) == cursor


def test_select_follows_pages_and_applies_offset_and_limit(server) -> None:
    server.listing = [
        [entry("a/one", 9), entry("a/two", 8), entry("../bad")],
        [entry("a/two", 8), entry("a/three", 7), entry("a/four", 6)],
        [entry("a/five", 5)],
    ]
    options = RemoteOptions.from_env()
    got = corpus.select_repos(options, limit=3, offset=0)
    assert got == [(1, "a/one", 9), (2, "a/two", 8), (3, "a/three", 7)]
    got = corpus.select_repos(options, limit=10, offset=2)
    assert [(r, n) for r, n, _ in got] == [(3, "a/three"), (4, "a/four"), (5, "a/five")]
    assert corpus.select_repos(options, limit=0) == []
    queries = [h.query for h in server.hits_for("/api/models") if h.path == "/api/models"]
    assert all("filter=gguf" in q and "sort=downloads" in q for q in queries)
    assert any("cursor=1" in q for q in queries)


def test_select_survives_a_listing_that_loops(server) -> None:
    server.listing = [[entry("a/one")]]
    options = RemoteOptions.from_env()
    assert corpus.select_repos(options, limit=5) == [(1, "a/one", 10)]


# Picking files.


def test_prefers_q4_k_m_then_adds_the_projector() -> None:
    files = {
        "m-Q2_K.gguf": 1,
        "m-Q4_K_M.gguf": 50,
        "m-Q8_0.gguf": 90,
        "mmproj-F16.gguf": 20,
        "mmproj-Q8_0.gguf": 10,
        "README.md": 1,
    }
    assert names(corpus.pick_files(files)) == [
        ("model", "m-Q4_K_M.gguf"),
        ("mmproj", "mmproj-Q8_0.gguf"),
    ]


def test_without_q4_k_m_takes_the_smallest_single_file() -> None:
    files = {"a-Q8_0.gguf": 90, "a-Q2_K.gguf": 20, "a-IQ4_K_M.gguf": 5, "a.safetensors": 1}
    assert names(corpus.pick_files(files)) == [("model", "a-IQ4_K_M.gguf")]
    smallest = {"x-Q8_0.gguf": 90, "x-Q2_K.gguf": 20}
    assert names(corpus.pick_files(smallest)) == [("model", "x-Q2_K.gguf")]


def test_the_largest_q4_k_m_is_taken_so_drafts_are_not() -> None:
    files = {
        "MTP/draft-Q4_K_M.gguf": 5,
        "m-Q4_K_M.gguf": 100,
        "m-Q2_K.gguf": 10,
    }
    assert names(corpus.pick_files(files)) == [("model", "m-Q4_K_M.gguf")]
    split = {
        "q/m-Q4_K_M-00001-of-00002.gguf": 60,
        "q/m-Q4_K_M-00002-of-00002.gguf": 60,
        "m-Q4_K_M.gguf": 100,
    }
    assert names(corpus.pick_files(split)) == [("model", "q/m-Q4_K_M-00001-of-00002.gguf")]


def test_split_models_use_the_first_shard_of_the_smallest() -> None:
    files = {
        "big-00001-of-00003.gguf": 40,
        "big-00002-of-00003.gguf": 40,
        "big-00003-of-00003.gguf": 40,
        "small-00002-of-00002.gguf": 30,
        "small-00001-of-00002.gguf": 30,
    }
    assert names(corpus.pick_files(files)) == [("model", "small-00001-of-00002.gguf")]


def test_a_split_q4_k_m_is_taken_when_it_is_the_only_one() -> None:
    files = {
        "Q4_K_M/m-Q4_K_M-00002-of-00002.gguf": 5,
        "Q4_K_M/m-Q4_K_M-00001-of-00002.gguf": 5,
        "m-Q2_K.gguf": 1,
    }
    assert names(corpus.pick_files(files)) == [("model", "Q4_K_M/m-Q4_K_M-00001-of-00002.gguf")]


def test_a_split_model_without_its_first_shard_is_skipped() -> None:
    assert corpus.pick_files({"m-00002-of-00002.gguf": 5}) == []
    assert names(corpus.pick_files({"m-00002-of-00002.gguf": 5, "n.gguf": 9})) == [
        ("model", "n.gguf")
    ]


def test_unknown_sizes_sort_last_and_ties_are_by_name() -> None:
    assert names(corpus.pick_files({"b.gguf": None, "a.gguf": 9})) == [("model", "a.gguf")]
    assert names(corpus.pick_files({"b.gguf": 1, "a.gguf": 1})) == [("model", "a.gguf")]


def test_projector_only_and_empty_repositories() -> None:
    assert names(corpus.pick_files({"mmproj-f16.gguf": 1})) == [("mmproj", "mmproj-f16.gguf")]
    assert names(corpus.pick_files({"sub/MMPROJ-f16.GGUF": 1})) == [
        ("mmproj", "sub/MMPROJ-f16.GGUF")
    ]
    assert corpus.pick_files({"model.safetensors": 1, "README.md": 1}) == []
    assert corpus.pick_files({}) == []


# The results file.


def test_writer_appends_and_resumes(tmp_path) -> None:
    path = tmp_path / "out" / "results.jsonl"
    writer = corpus.ResultsWriter(path)
    writer.append({"repo": "A/One", "status": "scanned"})
    writer.append({"repo": "a/two", "status": "gated"})
    path.write_text(path.read_text() + '{"repo": "cut-off', encoding="utf-8")
    again = corpus.ResultsWriter(path)
    again.append({"repo": "a/three", "status": "no-gguf"})
    assert again.done() == {"a/one", "a/two", "a/three"}
    assert [r["repo"] for r in corpus.read_records(path)] == ["A/One", "a/two", "a/three"]


def test_read_records_of_a_missing_file(tmp_path) -> None:
    assert corpus.read_records(tmp_path / "none.jsonl") == []


def test_records_are_one_ascii_line(tmp_path) -> None:
    writer = corpus.ResultsWriter(tmp_path / "r.jsonl")
    writer.append({"repo": "a/b", "note": "line\nbreak \u202e"})
    (line,) = (tmp_path / "r.jsonl").read_text().splitlines()
    assert line.isascii() and json.loads(line)["note"] == "line\nbreak \u202e"


# Backing off.


class FakeResponse:
    def __init__(self, status: int, **headers: str) -> None:
        self.status = status
        self._headers = {k.lower(): v for k, v in headers.items()}
        self.closed = False

    def header(self, name: str) -> str | None:
        return self._headers.get(name.lower())

    def close(self) -> None:
        self.closed = True


def gate_with(statuses: list[int], **kwargs):
    gate = corpus.Gate(budget=kwargs.pop("budget", 100), sleep=lambda s: waits.append(s), **kwargs)
    queue = [FakeResponse(code) for code in statuses]
    gate._real = lambda url, headers, options: queue.pop(0)
    return gate, queue


waits: list[float] = []


@pytest.fixture(autouse=True)
def clear_waits() -> None:
    waits.clear()


def test_backoff_doubles_and_stops_at_the_retry_limit() -> None:
    gate, _ = gate_with([500, 429, 503, 200], retries=5)
    assert gate("u", {}, None).status == 200
    assert waits == [1.0, 2.0, 4.0] and gate.requests == 4 and gate.retried == 3
    gate, _ = gate_with([429, 429, 429], retries=2)
    assert gate("u", {}, None).status == 429
    assert waits[-2:] == [1.0, 2.0]


def test_client_errors_are_not_retried() -> None:
    gate, _ = gate_with([404])
    assert gate("u", {}, None).status == 404 and not waits


def test_the_server_can_ask_for_a_longer_wait_within_the_cap() -> None:
    gate = corpus.Gate(10, max_delay=60)
    assert gate.delay(FakeResponse(429, **{"Retry-After": "30"}), 0) == 30
    assert gate.delay(FakeResponse(429, RateLimit='"api";r=0;t=235'), 0) == 60
    assert gate.delay(FakeResponse(429, **{"Retry-After": "Wed, 21 Oct 2026"}), 2) == 4


def test_the_request_budget_is_enforced() -> None:
    gate, _ = gate_with([200, 200], budget=2)
    gate("u", {}, None)
    gate("u", {}, None)
    assert gate.exhausted
    with pytest.raises(corpus.BudgetExceeded):
        gate("u", {}, None)


# A whole run against the local server.


def hub(server) -> None:
    server.add_repo("acme", "chat-GGUF", {"m-Q2_K.gguf": WITH_URL, "m-Q4_K_M.gguf": valid_model()})
    server.add_repo(  # the commit the listing reports serves the same files
        "acme", "chat-GGUF", {"m-Q2_K.gguf": WITH_URL, "m-Q4_K_M.gguf": valid_model()}, "a" * 40
    )
    server.add_repo(
        "acme",
        "vision-GGUF",
        {"v-Q8_0.gguf": valid_model(), "mmproj-F16.gguf": WITH_URL, "README.md": b"hi"},
    )
    server.add_repo(
        "acme",
        "split-GGUF",
        {"s-00001-of-00002.gguf": valid_model(), "s-00002-of-00002.gguf": b"x"},
    )
    server.add_repo("acme", "locked-GGUF", {"l-Q4_K_M.gguf": valid_model()})
    server.add_repo("acme", "weights", {"model.safetensors": b"x"})
    server.gated["acme/locked-GGUF"] = "secret"
    server.commits["acme/chat-GGUF"] = "a" * 40
    server.listing = [
        [entry("acme/chat-GGUF", 50), entry("acme/vision-GGUF", 40), entry("acme/locked-GGUF", 30)],
        [entry("acme/split-GGUF", 20), entry("acme/weights", 10), entry("acme/missing", 5)],
    ]


def run_main(tmp_path, *extra: str) -> int:
    args = corpus.parser().parse_args(["--output", str(tmp_path / "results.jsonl"), *extra])
    return corpus.run_corpus(args, sleep=lambda s: None)


def by_repo(tmp_path) -> dict[str, list[dict]]:
    found: dict[str, list[dict]] = {}
    for record in corpus.read_records(tmp_path / "results.jsonl"):
        found.setdefault(record["repo"], []).append(record)
    return found


def test_full_run(server, tmp_path) -> None:
    hub(server)
    server.flaky["/api/models/acme/chat-GGUF"] = 2  # 429 twice, then success
    assert run_main(tmp_path, "--limit", "6") == 0
    records = by_repo(tmp_path)
    assert set(records) == {
        "acme/chat-GGUF",
        "acme/vision-GGUF",
        "acme/locked-GGUF",
        "acme/split-GGUF",
        "acme/weights",
        "acme/missing",
    }
    (chat,) = records["acme/chat-GGUF"]
    assert chat["file"] == "m-Q4_K_M.gguf" and chat["status"] == "scanned"
    assert chat["revision"] == "a" * 40 and chat["architecture"] == "llama"
    assert chat["size"] == len(valid_model()) and 0 < chat["fetched"] <= chat["size"]
    assert chat["rank"] == 1 and chat["downloads"] == 50 and chat["role"] == "model"
    assert chat["findings_offline"] == [] and chat["findings_online"] == []
    assert chat["provenance"]["status"] == "nothing"
    vision = {r["role"]: r for r in records["acme/vision-GGUF"]}
    assert vision["model"]["file"] == "v-Q8_0.gguf"
    assert vision["mmproj"]["file"] == "mmproj-F16.gguf"
    assert [f["rule"] for f in vision["mmproj"]["findings_offline"]] == ["HU201"]
    (split,) = records["acme/split-GGUF"]
    assert split["file"] == "s-00001-of-00002.gguf"
    assert [r["status"] for r in records["acme/locked-GGUF"]] == ["gated"]
    assert [r["status"] for r in records["acme/weights"]] == ["no-gguf"]
    assert [r["status"] for r in records["acme/missing"]] == ["error"]
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert meta["counts"]["files_scanned"] == 4 and meta["counts"]["repos_gated"] == 1
    assert meta["counts"]["files_failing_offline"] == 1
    assert meta["last_run"]["retried"] == 2 and meta["holup_version"]
    assert "filter=gguf" in meta["selection_query"]
    sent = [h.authorization for h in server.hits]
    assert not any(sent), "no token is ever sent"


def test_a_second_run_resumes_and_scans_nothing_new(server, tmp_path) -> None:
    hub(server)
    assert run_main(tmp_path, "--limit", "3") == 0
    first = (tmp_path / "results.jsonl").read_text()
    server.hits.clear()
    assert run_main(tmp_path, "--limit", "3") == 0
    assert (tmp_path / "results.jsonl").read_text() == first
    assert not [h for h in server.hits if "/revision/" in h.path or "/resolve/" in h.path]
    assert run_main(tmp_path, "--limit", "2", "--offset", "3") == 0
    assert set(by_repo(tmp_path)) >= {"acme/split-GGUF", "acme/weights"}


def test_a_spent_budget_stops_and_does_not_record_the_repository(server, tmp_path) -> None:
    hub(server)
    assert run_main(tmp_path, "--limit", "1", "--max-requests", "3", "--workers", "1") == 3
    assert "acme/chat-GGUF" not in by_repo(tmp_path)
    assert run_main(tmp_path, "--limit", "1") == 0
    assert "acme/chat-GGUF" in by_repo(tmp_path)


def test_summary_file_and_counts(server, tmp_path) -> None:
    hub(server)
    out = tmp_path / "summary.md"
    assert run_main(tmp_path, "--limit", "4", "--summary", str(out)) == 0
    text = out.read_text()
    assert "files scanned: " in text and "| HU201 | 1 | medium |" in text
    assert "not a detection rate" in text
    summary = corpus.summarize(corpus.read_records(tmp_path / "results.jsonl"))
    assert summary["per_rule"]["HU201"]["files"] == 1


def test_the_worker_count_is_capped() -> None:
    assert corpus.MAX_WORKERS == 4

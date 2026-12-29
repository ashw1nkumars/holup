from collections.abc import Iterator

import pytest

import http_fixture


@pytest.fixture(autouse=True)
def no_hf_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_ENDPOINT"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Iterator[http_fixture.Server]:
    state, httpd = http_fixture.start()
    monkeypatch.setenv("HF_ENDPOINT", state.base)
    yield state
    httpd.shutdown()
    httpd.server_close()

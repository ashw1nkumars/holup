from collections.abc import Iterator

import pytest

import http_fixture


@pytest.fixture(autouse=True)
def no_hf_environment(monkeypatch: pytest.MonkeyPatch, tmp_path_factory) -> None:
    for name in (
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "HF_ENDPOINT",
        "HF_TOKEN_PATH",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN",
        "XDG_CACHE_HOME",
    ):
        monkeypatch.delenv(name, raising=False)
    home = tmp_path_factory.mktemp("home")  # never the real home, so no real token file
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("HF_HOME", str(home / "hf"))


@pytest.fixture(autouse=True)
def no_card_pause(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("holup.cards.DEFAULT_PAUSE", 0.0)


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Iterator[http_fixture.Server]:
    state, httpd = http_fixture.start()
    monkeypatch.setenv("HF_ENDPOINT", state.base)
    yield state
    httpd.shutdown()
    httpd.server_close()

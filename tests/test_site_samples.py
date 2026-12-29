import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if not (ROOT / "scripts" / "make_site_samples.py").exists():
    pytest.skip("the site generator is not in the source distribution", allow_module_level=True)

SPEC = importlib.util.spec_from_file_location(
    "make_site_samples", ROOT / "scripts" / "make_site_samples.py"
)
assert SPEC and SPEC.loader
make = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(make)


def test_site_samples_are_current() -> None:
    expected = make.dump(make.build_samples())
    assert make.SAMPLES_PATH.read_text(encoding="utf-8") == expected, (
        "site/src/data/samples.json is stale; run: uv run python scripts/make_site_samples.py"
    )


def test_site_rules_are_current() -> None:
    expected = make.dump(make.build_rules())
    assert make.RULES_PATH.read_text(encoding="utf-8") == expected, (
        "site/src/data/rules.json is stale; run: uv run python scripts/make_site_samples.py"
    )


def test_samples_cover_the_verdicts() -> None:
    samples = make.build_samples()["samples"]
    worst = {s["id"]: [f["severity"] for f in s["report"]["files"][0]["findings"]] for s in samples}
    assert worst["clean"] == []
    assert "high" in worst["injected"] and "critical" in worst["gadget"]
    assert worst["malformed"] and worst["overlap"]

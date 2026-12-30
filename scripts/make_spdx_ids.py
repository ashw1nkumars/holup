"""Write src/holup/spdx_ids.txt from the SPDX enum in the vendored CycloneDX schema.

    uv run python scripts/make_spdx_ids.py

`tests/test_bom.py` fails when the two disagree, so the list cannot drift from the schema.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = ROOT / "tests" / "data" / "cyclonedx" / "spdx.schema.json"
OUT = ROOT / "src" / "holup" / "spdx_ids.txt"


def render() -> str:
    ids = json.loads(SCHEMA.read_text(encoding="utf-8"))["enum"]
    return "".join(f"{i}\n" for i in sorted(ids))


if __name__ == "__main__":
    OUT.write_text(render(), encoding="utf-8")

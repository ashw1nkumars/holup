"""Build the holup wheel that the project site installs into Pyodide.

The site runs this repository's own package in the browser, not a port. This script builds the
wheel, names it by content hash, and records the version and hash for the site build. Run from
the repository root before building the site:

    uv run python scripts/build_site_wheel.py

Outputs, both ignored by git: `site/public/wheel/holup-<hash>.whl` and
`site/src/generated/wheel.json`.
"""

import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WHEEL_DIR = ROOT / "site" / "public" / "wheel"
MANIFEST = ROOT / "site" / "src" / "generated" / "wheel.json"


def source_version() -> str:
    text = (ROOT / "src" / "holup" / "__init__.py").read_text(encoding="utf-8")
    found = re.search(r'^__version__ = "([^"]+)"', text, re.MULTILINE)
    if not found:
        raise SystemExit("cannot read __version__ from src/holup/__init__.py")
    return found.group(1)


def wheel_version(wheel: Path) -> str:
    with zipfile.ZipFile(wheel) as archive:
        name = next(n for n in archive.namelist() if n.endswith(".dist-info/METADATA"))
        metadata = archive.read(name).decode("utf-8")
    found = re.search(r"^Version: (.+)$", metadata, re.MULTILINE)
    if not found:
        raise SystemExit(f"{wheel.name} has no Version in its metadata")
    return found.group(1).strip()


def build_wheel(out_dir: Path) -> Path:
    """Run `uv build --wheel` for this repository into `out_dir` and return the wheel."""
    subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", str(out_dir), str(ROOT)],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    wheels = sorted(out_dir.glob("holup-*.whl"))
    if len(wheels) != 1:
        raise SystemExit(f"expected one wheel in {out_dir}, found {len(wheels)}")
    return wheels[0]


def manifest_for(wheel: Path) -> dict[str, object]:
    data = wheel.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    return {
        "version": wheel_version(wheel),
        "file": f"holup-{digest[:12]}.whl",
        "sha256": digest,
        "size": len(data),
    }


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        wheel = build_wheel(Path(tmp))
        manifest = manifest_for(wheel)
        if manifest["version"] != source_version():
            raise SystemExit(f"wheel is {manifest['version']}, source is {source_version()}")
        shutil.rmtree(WHEEL_DIR, ignore_errors=True)
        WHEEL_DIR.mkdir(parents=True)
        shutil.copyfile(wheel, WHEEL_DIR / str(manifest["file"]))
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"site wheel: holup {manifest['version']} ({manifest['file']}, {manifest['size']} bytes)")


if __name__ == "__main__":
    sys.exit(main())

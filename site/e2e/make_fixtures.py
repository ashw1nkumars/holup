"""Write the small GGUF files the browser check scans: one clean, one with an injected template."""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))
spec = importlib.util.spec_from_file_location(
    "make_site_samples", ROOT / "scripts" / "make_site_samples.py"
)
assert spec and spec.loader
make = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make)

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
for sample_id, _label, _name, _blurb, data in make.SAMPLES:
    if sample_id in {"clean", "injected"}:
        (out / f"{sample_id}.gguf").write_bytes(data)
(out / "notes.txt").write_text("not a model\n", encoding="utf-8")

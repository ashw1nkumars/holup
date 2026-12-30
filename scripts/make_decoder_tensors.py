"""Build the table of tensor names each architecture has, for the adapter rules.

    uv run python scripts/make_decoder_tensors.py CONSTANTS_PY --commit SHA

CONSTANTS_PY is a downloaded copy of `gguf-py/gguf/constants.py` from llama.cpp at the commit
SHA. The file is parsed with `ast` and never imported or executed. The output is
`src/holup/data/decoder_tensors.json`: a name list, and for each architecture the indices of the
names its models can have (block numbers written as N).
"""

import argparse
import ast
import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = ROOT / "src" / "holup" / "data" / "decoder_tensors.json"
FORMAT = 1


def _attr(node: ast.AST) -> str:
    assert isinstance(node, ast.Attribute)
    return node.attr


def _expand(node: ast.AST, tensors: dict[str, list[str]]) -> list[str]:
    if isinstance(node, ast.List):
        out: list[str] = []
        for item in node.elts:
            if isinstance(item, ast.Starred):
                out += _expand(item.value, tensors)
            else:
                out.append(_attr(item))
        return out
    if isinstance(node, ast.Subscript):
        return list(tensors[_attr(node.slice)])
    if isinstance(node, ast.BinOp):
        return _expand(node.left, tensors) + _expand(node.right, tensors)
    raise ValueError(ast.dump(node)[:80])


def parse(source: str) -> dict[str, list[str]]:
    """Architecture name to the tensor names (block numbers as N) its models can have."""
    tree = ast.parse(source)
    names: dict[str, str] = {}
    arch_names: dict[str, str] = {}
    tensors: dict[str, list[str]] = {}
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target, value = node.target.id, node.value
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            target, value = node.targets[0].id, node.value
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Subscript):
            sub = node.targets[0]
            if getattr(sub.value, "id", "") == "MODEL_TENSORS":
                tensors[_attr(sub.slice)] = _expand(node.value, tensors)
            continue
        else:
            continue
        if not isinstance(value, ast.Dict):
            continue
        if target == "TENSOR_NAMES":
            for k, v in zip(value.keys, value.values, strict=True):
                names[_attr(k)] = ast.literal_eval(v)
        elif target == "MODEL_ARCH_NAMES":
            for k, v in zip(value.keys, value.values, strict=True):
                arch_names[_attr(k)] = ast.literal_eval(v)
        elif target == "MODEL_TENSORS":
            for k, v in zip(value.keys, value.values, strict=True):
                tensors[_attr(k)] = _expand(v, tensors)
    out: dict[str, list[str]] = {}
    for arch, members in tensors.items():
        if arch not in arch_names or arch == "MMPROJ":
            continue
        found = {re.sub(r"\{(bid|xid)\}", "N", names[m]) for m in members if m in names}
        out[arch_names[arch]] = sorted(found)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("constants", type=Path)
    parser.add_argument("--commit", required=True, help="the llama.cpp commit the file is from")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    table = parse(args.constants.read_text(encoding="utf-8"))
    if "llama" not in table:
        print("no llama architecture found: is this constants.py?", file=sys.stderr)
        return 1
    vocabulary = sorted({n for names in table.values() for n in names})
    index = {n: i for i, n in enumerate(vocabulary)}
    document = {
        "format": FORMAT,
        "generated": datetime.now(UTC).date().isoformat(),
        "source": f"ggml-org/llama.cpp gguf-py/gguf/constants.py at {args.commit}",
        "names": vocabulary,
        "archs": {a: [index[n] for n in sorted(names)] for a, names in sorted(table.items())},
    }
    text = json.dumps(document, separators=(",", ":")) + "\n"
    args.output.write_text(text, encoding="utf-8")
    print(f"wrote {args.output}: {len(table)} architectures, {len(vocabulary)} names")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Build the llama.cpp compatibility table: what its template engine and loader accept.

    uv run python scripts/make_llamacpp_compat.py --commit <sha>

Reads `common/jinja/parser.cpp`, `common/jinja/value.cpp`, `common/jinja/runtime.cpp` and
`src/llama-arch.cpp` at one pinned commit of ggml-org/llama.cpp from raw.githubusercontent.com and
writes `src/holup/data/llamacpp_compat.json`. The sources are untrusted text: they are matched
with regular expressions and never compiled or run. A source that no longer has the expected
shape stops the script instead of producing a short list.
"""

import argparse
import json
import re
import sys
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "src" / "holup" / "data" / "llamacpp_compat.json"
RAW = "https://raw.githubusercontent.com/ggml-org/llama.cpp/{commit}/{path}"
FILES = (
    "common/jinja/parser.cpp",
    "common/jinja/value.cpp",
    "common/jinja/runtime.cpp",
    "src/llama-arch.cpp",
    "common/chat-tts-norm.cpp",
)
# Names the engine lacks but that never run: common/chat.cpp (func_args_not_string) parses string
# tool-call arguments before rendering when the template takes objects, so the `is string`
# branches that call these are not reached.
TOLERATED = {"from_json": "string tool arguments are parsed before rendering (chat.cpp)"}
EXPECTED_MIN = {"statements": 8, "filters": 40, "tests": 25, "globals": 5, "architectures": 100}


def fetch(commit: str, path: str) -> str:
    url = RAW.format(commit=commit, path=path)
    with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310 - fixed https host
        return response.read().decode("utf-8")


def statements(parser: str) -> list[str]:
    start = parser.index("statement_ptr parse_jinja_statement()")
    end = parser.index("statement_ptr parse_set_statement", start)
    found = re.findall(r'name == "(\w+)"', parser[start:end])
    return sorted(set(found))


def builtin_blocks(value: str) -> dict[str, set[str]]:
    """Builtin names per value type, plus the global table."""
    blocks: dict[str, set[str]] = {}
    pattern = re.compile(
        r"const func_builtins & (?:(\w+)::get_builtins\(\) const|(global_builtins)\(\))"
    )
    matches = list(pattern.finditer(value))
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(value)
        body = value[match.end() : end]
        body = body[: body.find("return builtins")]
        names = re.findall(r'^\s{8}\{"(\w+)"', body, re.MULTILINE)
        blocks[match.group(1) or match.group(2)] = set(names)
    return blocks


def aliases(value: str) -> dict[str, str]:
    start = value.index("value apply_filter_by_name(")
    body = value[start : start + 800]
    return dict(re.findall(r'filter_id == "(\w+)"\) \{\s*filter_id = "(\w+)";', body))


def task_globals(tts: str) -> list[str]:
    """Functions added to the context of task (tts) templates."""
    return sorted(set(re.findall(r'ctx\.set_val\("(\w+)",\s*mk_val<value_func>', tts)))


def loop_attributes(runtime: str) -> list[str]:
    return sorted(set(re.findall(r'loop_obj->insert\("(\w+)"', runtime)))


def architectures(arch: str) -> list[str]:
    start = arch.index("LLM_ARCH_NAMES = {")
    end = arch.index("};", start)
    names = re.findall(r'\{\s*LLM_ARCH_\w+\s*,\s*"([^"]+)"\s*\}', arch[start:end])
    return sorted(n for n in set(names) if not n.startswith("("))


def build(commit: str, tag: str) -> dict[str, object]:
    sources = {path: fetch(commit, path) for path in FILES}
    blocks = builtin_blocks(sources["common/jinja/value.cpp"])
    global_names = blocks.pop("global_builtins")
    filters = set().union(*blocks.values())
    table: dict[str, object] = {
        "format": 1,
        "generated": datetime.now(UTC).date().isoformat(),
        "repository": "https://github.com/ggml-org/llama.cpp",
        "commit": commit,
        "tag": tag,
        "note": "Read from the llama.cpp sources at this commit by "
        "scripts/make_llamacpp_compat.py. A filter or method name is listed when any value type "
        "provides it; the engine picks by the type of the value at render time.",
        "statements": statements(sources["common/jinja/parser.cpp"]),
        "filters": sorted(filters),
        "filter_aliases": aliases(sources["common/jinja/value.cpp"]),
        "tests": sorted(
            n.removeprefix("test_is_") for n in global_names if n.startswith("test_is_")
        ),
        "globals": sorted(
            {n for n in global_names if not n.startswith("test_is_")}
            | set(task_globals(sources["common/chat-tts-norm.cpp"]))
        ),
        "tolerated": TOLERATED,
        "loop_attributes": loop_attributes(sources["common/jinja/runtime.cpp"]),
        "architectures": architectures(sources["src/llama-arch.cpp"]),
    }
    for key, least in EXPECTED_MIN.items():
        if len(table[key]) < least:  # type: ignore[arg-type]
            raise SystemExit(f"only {len(table[key])} {key} found: the sources changed shape")  # type: ignore[arg-type]
    return table


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--commit", required=True, help="full commit sha of ggml-org/llama.cpp")
    parser.add_argument("--tag", required=True, help="release tag at that commit, for the record")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.commit):
        raise SystemExit("--commit must be a full 40-character sha")
    table = build(args.commit, args.tag)
    args.output.write_text(json.dumps(table, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"wrote {args.output}: {len(table['filters'])} filters, "  # type: ignore[arg-type]
        f"{len(table['architectures'])} architectures at {args.commit[:9]}"  # type: ignore[arg-type]
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

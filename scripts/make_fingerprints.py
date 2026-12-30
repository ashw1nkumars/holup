"""Build the offline chat-template fingerprint database.

    uv run python scripts/make_fingerprints.py

Fetches the chat templates of official, ungated upstream repositories on Hugging Face (the
listed repositories only, at their current commit) and writes
`src/holup/data/template_fingerprints.json`. Gated, private, missing and template-less
repositories are skipped and listed. Everything fetched is untrusted text: it is hashed and
stored as data, never rendered or executed.

Set HF_TOKEN to raise the rate limit; the token is only sent to the Hub endpoint.
"""

import argparse
import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote

from holup.fingerprints import FORMAT, fingerprint, sha256_text
from holup.provenance import OK, Upstream, fetch_upstream_templates
from holup.remote import HfTarget, RemoteError, RemoteOptions, fetch_json, list_hf_files

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = ROOT / "src" / "holup" / "data" / "template_fingerprints.json"
EXTRA_DIR = "additional_chat_templates/"
MAX_WORKERS = 4

QWEN25 = ("0.5B", "1.5B", "3B", "7B", "14B", "32B", "72B")
REPOS: tuple[str, ...] = (
    *(f"Qwen/Qwen2.5-{s}-Instruct" for s in QWEN25),
    *(f"Qwen/Qwen2.5-Coder-{s}-Instruct" for s in ("0.5B", "1.5B", "3B", "7B", "14B", "32B")),
    *(f"Qwen/Qwen2.5-VL-{s}-Instruct" for s in ("3B", "7B", "32B", "72B")),
    "Qwen/QwQ-32B",
    *(f"Qwen/Qwen3-{s}" for s in ("0.6B", "1.7B", "4B", "8B", "14B", "32B", "30B-A3B")),
    "Qwen/Qwen3-235B-A22B",
    *(f"Qwen/Qwen3-{s}-2507" for s in ("4B-Instruct", "4B-Thinking", "30B-A3B-Instruct")),
    "Qwen/Qwen3-30B-A3B-Thinking-2507",
    "Qwen/Qwen3-235B-A22B-Instruct-2507",
    "Qwen/Qwen3-Coder-30B-A3B-Instruct",
    "Qwen/Qwen3-Next-80B-A3B-Instruct",
    "Qwen/Qwen3-Next-80B-A3B-Thinking",
    *(f"Qwen/Qwen3-VL-{s}-{k}" for s in ("2B", "4B", "8B") for k in ("Instruct", "Thinking")),
    *(f"Qwen/Qwen3.5-{s}" for s in ("0.8B", "2B", "4B", "9B", "27B", "35B-A3B", "122B-A10B")),
    "Qwen/Qwen3.6-35B-A3B",
    "Qwen/Qwen3.8-27B",
    "Qwen/Qwen3.8-Flash-Next",
    "Qwen/Qwen4-35B-A3B",
    "deepseek-ai/DeepSeek-R1",
    "deepseek-ai/DeepSeek-R1-0528",
    "deepseek-ai/DeepSeek-V3",
    "deepseek-ai/DeepSeek-V3-0324",
    "deepseek-ai/DeepSeek-V3.1",
    "deepseek-ai/DeepSeek-V3.2",
    "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    *(
        f"deepseek-ai/DeepSeek-R1-Distill-{s}"
        for s in ("Qwen-1.5B", "Qwen-7B", "Qwen-14B", "Qwen-32B", "Llama-8B", "Llama-70B")
    ),
    "deepseek-ai/deepseek-coder-6.7b-instruct",
    "deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct",
    "microsoft/Phi-3-mini-4k-instruct",
    "microsoft/Phi-3-mini-128k-instruct",
    "microsoft/Phi-3-medium-4k-instruct",
    "microsoft/Phi-3.5-mini-instruct",
    "microsoft/Phi-3.5-MoE-instruct",
    "microsoft/phi-4",
    "microsoft/Phi-4-mini-instruct",
    "microsoft/Phi-4-reasoning",
    "microsoft/Phi-4-mini-reasoning",
    "HuggingFaceTB/SmolLM-135M-Instruct",
    "HuggingFaceTB/SmolLM-360M-Instruct",
    "HuggingFaceTB/SmolLM-1.7B-Instruct",
    "HuggingFaceTB/SmolLM2-135M-Instruct",
    "HuggingFaceTB/SmolLM2-360M-Instruct",
    "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    "HuggingFaceTB/SmolLM3-3B",
    *(f"ibm-granite/granite-3.0-{s}-instruct" for s in ("2b", "8b")),
    *(f"ibm-granite/granite-3.1-{s}-instruct" for s in ("2b", "8b", "3b-a800m", "1b-a400m")),
    *(f"ibm-granite/granite-3.2-{s}-instruct" for s in ("2b", "8b")),
    *(f"ibm-granite/granite-3.3-{s}-instruct" for s in ("2b", "8b")),
    *(
        f"ibm-granite/granite-4.0-{s}"
        for s in ("micro", "h-micro", "h-tiny", "h-small", "tiny-preview")
    ),
    "allenai/OLMo-2-1124-7B-Instruct",
    "allenai/OLMo-2-1124-13B-Instruct",
    "allenai/OLMo-2-0325-32B-Instruct",
    "allenai/OLMo-2-0425-1B-Instruct",
    "allenai/Olmo-3-7B-Instruct",
    "allenai/Olmo-3-7B-Think",
    "allenai/Olmo-3-32B-Think",
    "allenai/OLMoE-1B-7B-0924-Instruct",
    "mistralai/Mistral-7B-Instruct-v0.1",
    "mistralai/Mistral-7B-Instruct-v0.2",
    "mistralai/Mistral-7B-Instruct-v0.3",
    "mistralai/Mixtral-8x7B-Instruct-v0.1",
    "mistralai/Mistral-Nemo-Instruct-2407",
    "mistralai/Mistral-Small-24B-Instruct-2501",
    "mistralai/Mistral-Small-3.1-24B-Instruct-2503",
    "mistralai/Mistral-Small-3.2-24B-Instruct-2506",
    "mistralai/Ministral-8B-Instruct-2410",
    "mistralai/Devstral-Small-2505",
    "mistralai/Magistral-Small-2506",
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
    "NousResearch/Hermes-3-Llama-3.1-8B",
    "NousResearch/Hermes-3-Llama-3.2-3B",
    "NousResearch/Hermes-4-14B",
    "NousResearch/Nous-Hermes-2-Mistral-7B-DPO",
    "LiquidAI/LFM2-350M",
    "LiquidAI/LFM2-1.2B",
    "LiquidAI/LFM2-2.6B",
    "LiquidAI/LFM2-8B-A1B",
    "LiquidAI/LFM2.5-1.2B-Instruct",
    "LiquidAI/LFM2.5-24B-A2B",
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "HuggingFaceH4/zephyr-7b-beta",
    "stabilityai/stablelm-2-zephyr-1_6b",
    "01-ai/Yi-1.5-9B-Chat",
    "01-ai/Yi-1.5-34B-Chat",
    "THUDM/glm-4-9b-chat",
    "THUDM/GLM-4-9B-0414",
    "THUDM/GLM-4-32B-0414",
    "zai-org/GLM-4.5",
    "zai-org/GLM-4.5-Air",
    "zai-org/GLM-4.6",
    "zai-org/GLM-4.7-Flash",
    "zai-org/GLM-5.3-Flash",
    "internlm/internlm2_5-7b-chat",
    "internlm/internlm3-8b-instruct",
    "openbmb/MiniCPM3-4B",
    "openbmb/MiniCPM4-8B",
    "tencent/Hunyuan-7B-Instruct",
    "tencent/Hy-MT2-7B",
    "moonshotai/Kimi-K2-Instruct",
    "moonshotai/Kimi-K2-Thinking",
    "MiniMaxAI/MiniMax-M2",
    "ByteDance-Seed/Seed-OSS-36B-Instruct",
    "nvidia/NVIDIA-Nemotron-Nano-9B-v2",
    "nvidia/Llama-3.1-Nemotron-Nano-8B-v1",
    "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B",
    "XiaomiMiMo/MiMo-7B-RL",
    "XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B",
    "naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-1.5B",
    "ornith-ai/Ornith-1.5-9B",
    "ornith-ai/Ornith-1.5-35B-A3B",
    "ornith-ai/Ornith-1.5-122B",
    "thinkingmachines/Inkling-2-Mini",
    "arcee-ai/Arcee-Blitz",
    "upstage/solar-pro-preview-instruct",
    "databricks/dbrx-instruct",
    "Salesforce/xLAM-2-8b-fc-r",
    "CohereLabs/c4ai-command-r-v01",
    "baichuan-inc/Baichuan2-7B-Chat",
    "EleutherAI/pythia-1.4b",
    "bigcode/starcoder2-15b-instruct-v0.1",
)

# First match wins. The family is what identical templates are grouped under in reports.
FAMILIES: tuple[tuple[str, str], ...] = (
    (r"^Qwen/Qwen4", "qwen4"),
    (r"^Qwen/Qwen3\.[5-9]", "qwen3.5"),
    (r"^Qwen/Qwen3-(VL|Next|Coder)", "qwen3"),
    (r"^Qwen/Qwen3", "qwen3"),
    (r"^Qwen/(Qwen2|QwQ)", "qwen2.5"),
    (r"^deepseek-ai/", "deepseek"),
    (r"^microsoft/[Pp]hi", "phi"),
    (r"^HuggingFaceTB/", "smollm"),
    (r"^ibm-granite/", "granite"),
    (r"^allenai/", "olmo"),
    (r"^mistralai/", "mistral"),
    (r"^openai/gpt-oss", "gpt-oss"),
    (r"^NousResearch/", "hermes"),
    (r"^LiquidAI/", "lfm"),
    (r"^(THUDM|zai-org)/", "glm"),
    (r"^nvidia/", "nemotron"),
    (r"^moonshotai/", "kimi"),
    (r"^openbmb/", "minicpm"),
    (r"^tencent/", "hunyuan"),
    (r"^internlm/", "internlm"),
    (r"^01-ai/", "yi"),
)


def family_of(repo: str) -> str:
    for pattern, family in FAMILIES:
        if re.search(pattern, repo):
            return family
    return repo.split("/", 1)[1].lower().split("-")[0]


GATED_STATES = ("auto", "manual", True)


def _target(repo: str, revision: str = "main") -> HfTarget:
    org, name = repo.split("/", 1)
    return HfTarget(org, name, revision, False, None)


def fetch_repo(repo: str, options: RemoteOptions) -> tuple[str, list[dict[str, str]] | str]:
    """(repo, entries) or (repo, reason it was skipped)."""
    info_url = f"{options.endpoint}/api/models/{quote(repo, safe='/')}"
    try:
        info = fetch_json(info_url, options)
    except RemoteError as exc:
        return repo, f"HTTP {exc.status}" if exc.status else str(exc)
    if not isinstance(info, dict) or not isinstance(info.get("sha"), str):
        return repo, "unexpected API response"
    if info.get("gated") in GATED_STATES or info.get("private"):
        return repo, "gated or private"
    sha = info["sha"]
    target = _target(repo, sha)
    try:
        names = [
            n[len(EXTRA_DIR) : -len(".jinja")]
            for n in list_hf_files(target, options)
            if n.startswith(EXTRA_DIR) and n.endswith(".jinja")
        ]
        fetched = fetch_upstream_templates(Upstream(target, "explicit"), options, names)
    except RemoteError as exc:
        return repo, f"HTTP {exc.status}" if exc.status else str(exc)
    if fetched.status != OK:
        return repo, fetched.detail or fetched.status
    return repo, [
        {"repo": repo, "revision": sha, "name": name, "text": text}
        for name, text in sorted(fetched.templates.items())
    ]


def build(repos: list[str], options: RemoteOptions) -> tuple[dict[str, object], list[str]]:
    entries: list[dict[str, str]] = []
    texts: dict[str, str] = {}
    skipped: list[str] = []
    with ThreadPoolExecutor(MAX_WORKERS) as pool:
        results = list(pool.map(lambda r: fetch_repo(r, options), repos))
    for repo, found in results:
        if isinstance(found, str):
            skipped.append(f"{repo}: {found}")
            continue
        for item in found:
            sha = sha256_text(item["text"])
            texts[sha] = item["text"]
            entries.append(
                {
                    "family": family_of(repo),
                    "repo": repo,
                    "revision": item["revision"],
                    "name": item["name"],
                    "sha256": sha,
                    "fingerprint": fingerprint(item["text"]),
                }
            )
    entries.sort(key=lambda e: (e["family"], e["repo"].lower(), e["name"]))
    document: dict[str, object] = {
        "format": FORMAT,
        "generated": datetime.now(UTC).strftime("%Y-%m-%d"),
        "note": "Chat templates of official ungated upstream repositories, at the listed "
        "revision. sha256 is of the exact text; fingerprint ignores layout (see "
        "holup.fingerprints). Rebuild with scripts/make_fingerprints.py.",
        "templates": dict(sorted(texts.items())),
        "entries": entries,
    }
    return document, skipped


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--only", action="append", metavar="REPO", help="fetch only these repos")
    args = parser.parse_args()
    options = RemoteOptions.from_env(timeout=60.0)
    repos = list(dict.fromkeys(args.only or REPOS))
    document, skipped = build(repos, options)
    entries = document["entries"]
    assert isinstance(entries, list) and isinstance(document["templates"], dict)
    text = json.dumps(document, indent=1, ensure_ascii=False, sort_keys=False) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8")
    families = Counter(e["family"] for e in entries)
    print(
        f"wrote {args.output}: {len(entries)} entries from "
        f"{len({e['repo'] for e in entries})} repos, {len(document['templates'])} unique "
        f"templates, {len(text) // 1024} KiB",
        file=sys.stderr,
    )
    print(
        "families: " + ", ".join(f"{k} {v}" for k, v in sorted(families.items())), file=sys.stderr
    )
    for line in skipped:
        print(f"skipped {line}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

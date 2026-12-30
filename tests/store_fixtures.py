"""Fake model stores built in temporary directories. Nothing here reads a real store."""

import hashlib
import json
import os
from pathlib import Path

from gguf_writer import build, s

MEDIA = "application/vnd.ollama.image."


def model_bytes(name: str = "tiny") -> bytes:
    """A small GGUF. Different names give different bytes, so different blobs."""
    return build([("general.architecture", s("llama")), ("general.name", s(name))])


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class OllamaStore:
    def __init__(self, root: Path, legacy_blobs: bool = False) -> None:
        self.root = root
        self.legacy = legacy_blobs
        (root / "blobs").mkdir(parents=True, exist_ok=True)

    def blob_path(self, data: bytes) -> Path:
        sep = ":" if self.legacy else "-"
        return self.root / "blobs" / f"sha256{sep}{sha(data)}"

    def add_blob(self, data: bytes) -> str:
        self.blob_path(data).write_bytes(data)
        return f"sha256:{sha(data)}"

    def add_model(
        self,
        name: str,
        tag: str,
        layers: list[tuple[str, bytes]],
        host: str = "registry.ollama.ai",
        namespace: str = "library",
    ) -> Path:
        entries = [
            {"mediaType": MEDIA + role, "digest": self.add_blob(data), "size": len(data)}
            for role, data in layers
        ]
        return self.write_manifest(
            host, namespace, name, tag, {"schemaVersion": 2, "layers": entries}
        )

    def write_manifest(
        self, host: str, namespace: str, name: str, tag: str, document: object | bytes
    ) -> Path:
        folder = self.root / "manifests" / host / namespace / name
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / tag
        if isinstance(document, bytes):
            path.write_bytes(document)
        else:
            path.write_text(json.dumps(document))
        return path


def hf_repo(cache: Path, org: str, repo: str, commit: str, files: dict[str, bytes]) -> Path:
    """models--ORG--REPO with one snapshot whose files are symlinks into blobs/."""
    base = cache / f"models--{org}--{repo}"
    (base / "blobs").mkdir(parents=True, exist_ok=True)
    snapshot = base / "snapshots" / commit
    for rel, data in files.items():
        blob = base / "blobs" / sha(data)
        blob.write_bytes(data)
        link = snapshot / rel
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(os.path.relpath(blob, link.parent))
    return base

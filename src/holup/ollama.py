"""Ollama's model store: manifests, layers and the checks on a package.

A manifest is untrusted input. It is size-capped, every digest is validated before it is used to
build a path, and every resolved path must stay inside the store root.
"""

import hashlib
import json
import os
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

from holup.findings import Finding
from holup.rules import store as rules
from holup.textutil import URL_RE, invisible_characters, printable

MEDIA_PREFIX = "application/vnd.ollama.image."
GGUF_ROLES = ("model", "projector", "adapter")
TEXT_ROLES = frozenset({"template", "system", "messages", "params", "license"})
MAX_MANIFEST_BYTES = 1 << 20
MAX_LAYERS = 512
MAX_TEXT_BYTES = 1 << 20
MAX_MANIFESTS = 100_000
MAX_JSON_DEPTH = 8
DIGEST_RE = re.compile(r"sha256:([0-9a-f]{64})")
HASH_CHUNK = 1 << 20
DEFAULT_HOST = "registry.ollama.ai"
DEFAULT_NAMESPACE = "library"

Parts = tuple[str, str, str, str]  # host, namespace, model, tag


class StoreError(Exception):
    """A manifest or path that is not safe to use. The message is safe to print."""


@dataclass(frozen=True)
class Layer:
    role: str  # the media type after "application/vnd.ollama.image."
    digest: str  # hex, validated
    path: Path | None  # the resolved blob, or None when it is not in the store


@dataclass(frozen=True)
class Package:
    key: Parts  # lower case
    display: str
    layers: tuple[Layer, ...]


def display_name(parts: Parts) -> str:
    """Ollama's own short form: the default host and the library namespace are left out."""
    host, namespace, model, tag = parts
    if host.lower() != DEFAULT_HOST:
        prefix = f"{host}/{namespace}/"
    elif namespace.lower() != DEFAULT_NAMESPACE:
        prefix = f"{namespace}/"
    else:
        prefix = ""
    return f"{prefix}{model}:{tag}"


def manifest_files(root: Path) -> Iterator[tuple[Path, Parts]]:
    """Manifest files under root/manifests with their host/namespace/model/tag parts."""
    base = root / "manifests"
    count = 0
    for folder, dirs, files in os.walk(base, followlinks=False):
        dirs.sort()
        for name in sorted(files):
            if name.startswith("."):
                continue
            path = Path(folder) / name
            found = path.relative_to(base).parts
            if len(found) != 4:
                continue
            parts: Parts = (found[0], found[1], found[2], found[3])
            count += 1
            if count > MAX_MANIFESTS:
                return
            yield path, parts


def _inside(real_root: Path, path: Path, what: str) -> Path:
    try:
        real = path.resolve(strict=True)
    except (OSError, RuntimeError):
        raise StoreError(f"{what} cannot be resolved") from None
    if not real.is_relative_to(real_root):
        raise StoreError(f"{what} points outside the store")
    if not real.is_file():
        raise StoreError(f"{what} is not a regular file")
    return real


def _blob(real_root: Path, hex_digest: str) -> Path | None:
    blobs = real_root / "blobs"
    for name in (f"sha256-{hex_digest}", f"sha256:{hex_digest}"):  # the old layout used a colon
        candidate = blobs / name
        if os.path.lexists(candidate):
            return _inside(real_root, candidate, f"blob {hex_digest[:12]}")
    return None


def read_package(root: Path, manifest: Path, parts: Parts) -> Package:
    """Parse one manifest. Raises StoreError for anything unsafe or malformed."""
    real_root = root.resolve()
    where = f"manifest {display_name(parts)}"
    real = _inside(real_root, manifest, where)
    try:
        with open(real, "rb") as handle:
            raw = handle.read(MAX_MANIFEST_BYTES + 1)
    except OSError as exc:
        raise StoreError(f"{where} cannot be read: {exc.strerror or exc}") from None
    if len(raw) > MAX_MANIFEST_BYTES:
        raise StoreError(f"{where} is larger than 1 MiB")
    try:
        document = json.loads(raw)
    except (ValueError, RecursionError):
        raise StoreError(f"{where} is not valid JSON") from None
    layers = document.get("layers") if isinstance(document, dict) else None
    if not isinstance(layers, list):
        raise StoreError(f"{where} has no layer list")
    if len(layers) > MAX_LAYERS:
        raise StoreError(f"{where} lists more than {MAX_LAYERS} layers")
    found: list[Layer] = []
    for number, layer in enumerate(layers):
        media = layer.get("mediaType") if isinstance(layer, dict) else None
        digest = layer.get("digest") if isinstance(layer, dict) else None
        match = DIGEST_RE.fullmatch(digest) if isinstance(digest, str) else None
        if not isinstance(media, str) or match is None:
            raise StoreError(f"{where}: layer {number} has an invalid digest or media type")
        lowered = media.lower()
        if not lowered.startswith(MEDIA_PREFIX):
            continue
        role = lowered[len(MEDIA_PREFIX) :]
        try:
            path = _blob(real_root, match.group(1))
        except StoreError as exc:
            raise StoreError(f"{where}: {exc}") from None
        found.append(Layer(role, match.group(1), path))
    key = tuple(p.lower() for p in parts)
    return Package(key, display_name(parts), tuple(found))


def sha256_file(path: Path, progress: Callable[[int], None] | None = None) -> str:
    """The SHA-256 of a file, read in chunks. `progress` gets the bytes hashed so far."""
    digest = hashlib.sha256()
    done = 0
    with open(path, "rb") as handle:
        while chunk := handle.read(HASH_CHUNK):
            digest.update(chunk)
            done += len(chunk)
            if progress is not None:
                progress(done)
    return digest.hexdigest()


def _read_text(path: Path) -> tuple[str, int]:
    with open(path, "rb") as handle:
        raw = handle.read(MAX_TEXT_BYTES)
        size = len(raw) + len(handle.read(1))
    return raw.decode("utf-8", errors="replace"), size


def _strings(value: object, depth: int = 0) -> Iterator[str]:
    """Every string in a decoded JSON document, keys included, to a bounded depth."""
    if isinstance(value, str):
        yield value
    elif depth < MAX_JSON_DEPTH and isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from _strings(item, depth + 1)
    elif depth < MAX_JSON_DEPTH and isinstance(value, list):
        for item in value:
            yield from _strings(item, depth + 1)


def _decoded(role: str, text: str) -> str:
    """The text a model sees. A messages layer is JSON, so escapes are decoded first."""
    if role != "messages":
        return text
    try:
        return "\n".join(_strings(json.loads(text)))
    except (ValueError, RecursionError):
        return text


def mismatch(role: str, digest: str, actual: str) -> Finding:
    message = (
        f"{role} layer does not match its digest: expected sha256:{digest[:12]}..., "
        f"content is sha256:{actual[:12]}..."
    )
    return rules.DIGEST_MISMATCH.finding(message, role)


def package_findings(package: Package) -> list[Finding]:
    """HU501 to HU504 for the text layers of a package."""
    findings: list[Finding] = []
    for layer in package.layers:
        if layer.role not in TEXT_ROLES or layer.path is None:
            continue
        where = layer.role
        try:
            text, size = _read_text(layer.path)
            if size <= MAX_TEXT_BYTES:
                actual = sha256_file(layer.path)
                if actual != layer.digest:
                    findings.append(mismatch(layer.role, layer.digest, actual))
        except OSError:
            continue
        content = _decoded(layer.role, text)
        if layer.role in ("template", "system", "messages"):
            hidden = invisible_characters(content)
            if hidden:
                names = ", ".join(f"{code} x{n}" for code, n in sorted(hidden.items())[:6])
                findings.append(
                    rules.HIDDEN_CHARS.finding(
                        f"{layer.role} layer has {sum(hidden.values())} invisible characters "
                        f"({names})",
                        where,
                    )
                )
        if layer.role in ("template", "system"):
            url = URL_RE.search(text)
            if url:
                findings.append(
                    rules.URL_IN_PROMPT.finding(
                        f"{layer.role} layer contains a URL: {printable(url.group(0), 100)}",
                        where,
                    )
                )
        if layer.role == "system" and text.strip():
            start = printable(text.strip(), 100)
            findings.append(
                rules.SYSTEM_PROMPT.finding(
                    f"sets a system prompt of {len(text)} characters, starting: {start}", where
                )
            )
    return findings

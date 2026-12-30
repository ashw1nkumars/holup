"""Local model stores: Ollama, LM Studio, the Hugging Face cache and llama.cpp's cache.

A store target (`ollama://llama3.2:1b`, `hf-cache://ORG/REPO`) expands to the GGUF files it
names, each with a display name in the store's own form. Nothing here writes to a store.
"""

import fnmatch
import json
import os
import re
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path

from holup.findings import Finding
from holup.ollama import (
    GGUF_ROLES,
    Package,
    StoreError,
    manifest_files,
    mismatch,
    package_findings,
    read_package,
    sha256_file,
)
from holup.remote import MODEL_SUFFIXES
from holup.safetensors import looks_like
from holup.textutil import printable

OLLAMA, LMSTUDIO, HF_CACHE, LLAMACPP = "ollama", "lmstudio", "hf-cache", "llamacpp"
STORES = (OLLAMA, LMSTUDIO, HF_CACHE, LLAMACPP)
_PREFIXES = tuple(f"{name}://" for name in STORES)
_HEX_REVISION = re.compile(r"[0-9a-fA-F]{7,64}")
_SHA256_NAME = re.compile(r"[0-9a-f]{64}")
_HOPS = 8
_SEGMENT = re.compile(r"[A-Za-z0-9._:@+-]+")
MAGIC = b"GGUF"

Report = Callable[[str], None]


def is_store(target: str) -> bool:
    return target.lower().startswith(_PREFIXES)


@dataclass(frozen=True)
class HubRef:
    """Where a Hugging Face cache file came from: the repository, full commit and path."""

    org: str
    repo: str
    commit: str
    path: str
    sha256: str | None = None  # the repo-level blob name when it is an LFS SHA-256


@dataclass(frozen=True)
class StoreItem:
    path: Path | None  # the real file, symlinks resolved; None for a package with no GGUF
    display: str
    store: str
    model: str  # what `holup stores` counts as one model
    size: int
    role: str = "model"
    digest: str | None = None  # expected SHA-256 (hex) of the content, Ollama only
    package: Package | None = None  # checked once per package, so only on its first item
    hub: HubRef | None = None  # Hugging Face cache only


def has_gguf_magic(path: Path) -> bool:
    try:
        with open(path, "rb") as handle:
            return handle.read(4) == MAGIC
    except OSError:
        return False


def has_model_magic(path: Path) -> bool:
    """A GGUF magic, or the length and opening brace of a safetensors header."""
    try:
        with open(path, "rb") as handle:
            head = handle.read(16)
        size = path.stat().st_size
    except OSError:
        return False
    return head[:4] == MAGIC or looks_like(head, size, None)


def _env(name: str) -> Path | None:
    value = os.environ.get(name)
    return Path(value).expanduser() if value else None


def _llamacpp_default(home: Path) -> Path:
    """llama.cpp's own default: LOCALAPPDATA on Windows, Library/Caches on macOS, XDG elsewhere."""
    if sys.platform == "win32":
        return (_env("LOCALAPPDATA") or home / "AppData" / "Local") / "llama.cpp"
    if sys.platform == "darwin":
        return home / "Library" / "Caches" / "llama.cpp"
    return (_env("XDG_CACHE_HOME") or home / ".cache") / "llama.cpp"


def _lmstudio_downloads(home: Path) -> Path | None:
    """The models folder from LM Studio's settings.json, if it names one."""
    try:
        with open(home / ".lmstudio" / "settings.json", "rb") as handle:
            raw = handle.read((1 << 20) + 1)
        value = json.loads(raw).get("downloadsFolder")
    except (OSError, ValueError, AttributeError):
        return None
    if not isinstance(value, str) or not value or "\x00" in value:
        return None
    path = Path(value).expanduser()
    return path if path.is_absolute() else None


def _is_bundled(root: Path) -> bool:
    return root.name == "bundled-models" and root.parent.name == ".internal"


def store_roots(store: str) -> list[Path]:
    """Where a store lives on this machine, most current first."""
    home = Path.home()
    if store == OLLAMA:
        return [_env("OLLAMA_MODELS") or home / ".ollama" / "models"]
    if store == LMSTUDIO:
        roots = [
            _lmstudio_downloads(home),
            home / ".lmstudio" / "models",
            home / ".cache" / "lm-studio" / "models",
            home / ".lmstudio" / ".internal" / "bundled-models",
        ]
        unique: list[Path] = []
        for root in roots:
            if root is not None and root not in unique:
                unique.append(root)
        return unique
    if store == HF_CACHE:
        hub, hf_home = _env("HF_HUB_CACHE"), _env("HF_HOME")
        return [hub or (hf_home / "hub" if hf_home else home / ".cache" / "huggingface" / "hub")]
    if store == LLAMACPP:
        return [_env("LLAMA_CACHE") or _llamacpp_default(home)]
    raise ValueError(f"unknown store {store!r}")


def _size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _walk_ggufs(root: Path, by_magic: bool, note: Report) -> Iterator[tuple[Path, Path]]:
    """(real path, path relative to root) for GGUF files under root. Symlinks must stay inside."""
    real_root = root.resolve()
    for folder, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for name in sorted(files):
            if name.startswith("."):
                continue
            path = Path(folder) / name
            by_name = name.lower().endswith(".gguf")
            if not by_name and not by_magic:
                continue
            try:
                real = path.resolve(strict=True)
            except (OSError, RuntimeError):
                note(f"skipped {printable(str(path), 200)}: cannot be resolved")
                continue
            if not real.is_relative_to(real_root):
                note(f"skipped {printable(str(path), 200)}: the symlink leads outside the store")
                continue
            if real.is_file() and (by_name or has_gguf_magic(real)):
                yield real, path.relative_to(root)


def _segments(selector: str) -> list[str]:
    return [s for s in selector.split("/") if s]


def _collect_flat(
    store: str, root: Path, selector: str, by_magic: bool, note: Report
) -> list[StoreItem]:
    """LM Studio (publisher/repo/file.gguf) and llama.cpp (files in one folder)."""
    wanted = [s.casefold() for s in _segments(selector)]
    bundled = store == LMSTUDIO and _is_bundled(root)
    items: list[StoreItem] = []
    for real, rel in _walk_ggufs(root, by_magic, note):
        if bundled:
            rel = Path("bundled") / rel
        parts = rel.parts
        if store == LMSTUDIO:
            if [p.casefold() for p in parts[: len(wanted)]] != wanted:
                continue
            width = 3 if bundled else 2
            model = "/".join(parts[:width]) if len(parts) > width else rel.as_posix()
        else:
            if selector and not fnmatch.fnmatchcase(rel.as_posix(), selector):
                continue
            if rel.parts[0].startswith("models--"):
                continue  # hub layout, read by _collect_hub
            model = rel.as_posix()
        display = f"{store}://{rel.as_posix()}"
        items.append(StoreItem(real, display, store, model, _size(real)))
    return items


def _ollama_selector(selector: str) -> tuple[str, str] | None:
    """(host/namespace/model prefix, tag) with lower case parts, or None for everything."""
    if not selector:
        return None
    if not all(_SEGMENT.fullmatch(s) for s in selector.split("/")):
        raise ValueError("not a model name")
    head, _, last = selector.rpartition("/")
    name, colon, tag = last.rpartition(":")
    if not colon:
        name, tag = last, ""
    segments = [*([s for s in head.split("/")] if head else []), name]
    if not all(segments) or len(segments) > 3:
        raise ValueError("expected NAME, NAME:TAG, NAMESPACE/NAME or HOST/NAMESPACE/NAME")
    if len(segments) == 1:
        segments = ["registry.ollama.ai", "library", *segments]
    elif len(segments) == 2:
        segments = ["registry.ollama.ai", *segments]
    host, namespace, model = (s.lower() for s in segments)
    return f"{host}/{namespace}/{model}", tag.lower()


def _collect_ollama(root: Path, selector: str, fail: Report, note: Report) -> list[StoreItem]:
    try:
        want = _ollama_selector(selector)
    except ValueError as exc:
        fail(f"ollama://{printable(selector, 100)}: {exc}")
        return []
    items: list[StoreItem] = []
    for manifest, parts in manifest_files(root):
        if want is not None:
            full = "/".join(parts[:3]).lower()
            if full != want[0] or (want[1] and parts[3].lower() != want[1]):
                continue
        try:
            package = read_package(root, manifest, parts)
        except StoreError as exc:
            fail(printable(str(exc), 300))
            continue
        built: list[StoreItem] = []
        seen: dict[str, int] = {}
        for layer in package.layers:
            if layer.role not in GGUF_ROLES:
                continue
            if layer.path is None:
                note(f"ollama://{package.display}: the {layer.role} blob is not in the store")
                continue
            seen[layer.role] = seen.get(layer.role, 0) + 1
            if layer.role == "model" and seen[layer.role] == 1:
                suffix = ""
            else:
                number = f".{seen[layer.role]}" if seen[layer.role] > 1 else ""
                suffix = f"#{layer.role}{number}"
            display = f"ollama://{package.display}{suffix}"
            size = _size(layer.path)
            built.append(
                StoreItem(
                    layer.path, display, OLLAMA, package.display, size, layer.role, layer.digest
                )
            )
        if not any(b.role == "model" for b in built):
            note(f"ollama://{package.display}: the package has no usable model layer")
        if not built:
            # Keep the package as a target so its text-layer findings are still reported.
            built.append(StoreItem(None, f"ollama://{package.display}", OLLAMA, package.display, 0))
        first = next((i for i, b in enumerate(built) if b.role == "model"), 0)
        built[first] = replace(built[first], package=package)
        items.extend(built)
    return sorted(items, key=lambda i: i.display)


def _main_revision(repo_dir: Path) -> str | None:
    try:
        with open(repo_dir / "refs" / "main", "rb") as handle:
            text = handle.read(129).decode("ascii", errors="replace").strip()
    except OSError:
        return None
    return text if _HEX_REVISION.fullmatch(text) else None


def _readlink(path: Path) -> str:
    """os.readlink, minus the extended-length prefix Windows puts on an absolute target."""
    target = os.readlink(path)
    if target.startswith("\\\\?\\UNC\\"):
        return "\\\\" + target[8:]
    if target.startswith("\\\\?\\"):
        return target[4:]
    return target


def _follow(path: Path, real_root: Path) -> tuple[Path, str | None]:
    """Resolve a snapshot file through its link chain, which must stay inside the cache root.

    Returns the real file and the name of the first hop (the repo-level blob). Raises ValueError
    for a link that leaves the root and OSError for a broken one.
    """
    current, first = path, None
    for _ in range(_HOPS):
        if not current.is_symlink():
            break
        target = Path(os.path.normpath(current.parent.resolve() / _readlink(current)))
        target = target.parent.resolve() / target.name  # 8.3 names and links in the folders above
        if not target.is_relative_to(real_root):
            raise ValueError("outside")
        if first is None:
            first = target.name
        current = target
    else:
        raise OSError("too many links")
    real = path.resolve(strict=True)
    if not real.is_relative_to(real_root):
        raise ValueError("outside")
    return real, first


def _collect_hub(
    store: str, root: Path, selector: str, by_magic: bool, fail: Report, note: Report
) -> list[StoreItem]:
    """The Hugging Face cache layout (models--ORG--REPO/snapshots/COMMIT/FILE), also used by
    recent llama.cpp inside LLAMA_CACHE. Snapshot files link to repo blobs, which may link on
    into a cache-wide shared blob folder, so every hop is only required to stay in the root."""
    wanted = [s.casefold() for s in _segments(selector)]
    if len(wanted) > 2:
        fail(f"{store}://{printable(selector, 100)}: expected ORG/REPO")
        return []
    items: list[StoreItem] = []
    try:
        entries = sorted(os.scandir(root), key=lambda e: e.name)
    except OSError:
        return []
    real_root = root.resolve()
    for entry in entries:
        pieces = entry.name.removeprefix("models--").split("--")
        if not entry.name.startswith("models--") or len(pieces) != 2 or not all(pieces):
            continue
        if not entry.is_dir(follow_symlinks=False):
            continue
        org, repo = pieces
        if [org.casefold(), repo.casefold()][: len(wanted)] != wanted:
            continue
        repo_dir = Path(entry.path)
        snapshots = repo_dir / "snapshots"
        with_files = 0
        try:
            commits = [c for c in os.scandir(snapshots) if c.is_dir(follow_symlinks=False)]
        except OSError:
            continue
        for commit in sorted(commits, key=lambda c: c.name):
            if not _HEX_REVISION.fullmatch(commit.name):
                note(f"{store}://{org}/{repo}: skipped snapshot {printable(commit.name, 80)}")
                continue
            found = 0
            for folder, dirs, files in os.walk(commit.path, followlinks=False):
                dirs.sort()
                for name in sorted(files):
                    by_name = name.lower().endswith(MODEL_SUFFIXES)
                    if not by_name and not by_magic:
                        continue
                    path = Path(folder) / name
                    rel = path.relative_to(commit.path).as_posix()
                    display = f"{store}://{org}/{repo}@{commit.name[:7]}/{rel}"
                    try:
                        real, first = _follow(path, real_root)
                    except ValueError:
                        fail(
                            f"{printable(display, 200)}: the link leads outside the "
                            f"{'Hugging Face' if store == HF_CACHE else 'llama.cpp'} cache, "
                            "not scanned"
                        )
                        continue
                    except (OSError, RuntimeError):
                        note(f"{printable(display, 200)}: broken link, skipped")
                        continue
                    if not real.is_file() or not (by_name or has_model_magic(real)):
                        continue
                    found += 1
                    digest = first if first and _SHA256_NAME.fullmatch(first) else None
                    hub = HubRef(org, repo, commit.name, rel, digest)
                    items.append(
                        StoreItem(real, display, store, f"{org}/{repo}", _size(real), hub=hub)
                    )
            with_files += bool(found)
        if with_files > 1:
            main = _main_revision(repo_dir)
            where = f"refs/main points to {main[:7]}" if main else "refs/main is not set"
            note(f"{store}://{org}/{repo}: {with_files} snapshots, {where}")
    return sorted(items, key=lambda i: i.display)


def _collect_llamacpp(
    root: Path, selector: str, by_magic: bool, fail: Report, note: Report
) -> list[StoreItem]:
    """Recent builds write the hub layout into LLAMA_CACHE, older ones flat files."""
    flat = _collect_flat(LLAMACPP, root, selector, by_magic, note)
    hub = _collect_hub(LLAMACPP, root, "", by_magic, fail, note)
    if selector:
        head = [s.casefold() for s in _segments(selector)]
        hub = [
            i
            for i in hub
            if fnmatch.fnmatchcase(i.display.removeprefix("llamacpp://"), selector)
            or i.model.casefold().split("/")[: len(head)] == head
        ]
    return sorted(flat + hub, key=lambda i: i.display)


def collect_root(
    store: str,
    root: Path,
    selector: str,
    by_magic: bool,
    fail: Report,
    note: Report,
) -> list[StoreItem]:
    if store == OLLAMA:
        return _collect_ollama(root, selector, fail, note)
    if store == HF_CACHE:
        return _collect_hub(HF_CACHE, root, selector, by_magic, fail, note)
    if store == LLAMACPP:
        return _collect_llamacpp(root, selector, by_magic, fail, note)
    return _collect_flat(store, root, selector, by_magic, note)


def expand_store(target: str, by_magic: bool, fail: Report, note: Report) -> list[StoreItem]:
    """The files a store target names. A missing store is a note; an empty selection fails."""
    store, _, selector = target.partition("://")
    store = store.lower()
    shown = printable(target, 200)
    failures = 0

    def counting_fail(message: str) -> None:
        nonlocal failures
        failures += 1
        fail(message)

    roots = store_roots(store)
    present = [(i, r) for i, r in enumerate(roots) if r.is_dir()]
    if not present:
        where = ", ".join(printable(str(r), 200) for r in roots)
        note(f"{store}: no store found at {where}")
    items: list[StoreItem] = []
    seen: set[str] = set()
    for index, root in present:
        found = collect_root(store, root, selector, by_magic, counting_fail, note)
        if index > 0:  # a legacy root: keep a file that shares a name with a current one
            found = [
                replace(i, display=i.display + "@legacy") if i.display in seen else i for i in found
            ]
        seen.update(i.display for i in found)
        items += found
    if selector and not items and not failures:
        counting_fail(f"{shown}: nothing in the {store} store matches")
    return items


@dataclass(frozen=True)
class StoreRow:
    store: str
    root: Path
    exists: bool
    models: int
    files: int
    size: int
    note: str | None = None


LLAMACPP_NOTE = (
    "llama.cpp b8498 and later download into the Hugging Face cache unless LLAMA_CACHE is set, "
    "so hf-cache:// covers those downloads; this root only holds older builds' files"
)


def store_rows(by_magic: bool, note: Report) -> list[StoreRow]:
    """One row per store root, counted without scanning anything."""
    rows: list[StoreRow] = []
    for store in STORES:
        hint = LLAMACPP_NOTE if store == LLAMACPP and not os.environ.get("LLAMA_CACHE") else None
        for root in store_roots(store):
            if not root.is_dir():
                rows.append(StoreRow(store, root, False, 0, 0, 0, hint))
                continue
            items = collect_root(store, root, "", by_magic, note, note)
            unique = {i.path: i.size for i in items if i.path is not None}
            models = len({i.model for i in items})
            rows.append(
                StoreRow(store, root, True, models, len(unique), sum(unique.values()), hint)
            )
    return rows


def store_findings(
    item: StoreItem,
    verify: bool,
    on_hash: Callable[[StoreItem], None] | None = None,
    digests: dict[str, str] | None = None,
) -> list[Finding]:
    """The package findings (HU501 to HU504) that belong to this item.

    When the blob is hashed, its SHA-256 is also stored in `digests` under `item.display`.
    """
    findings: list[Finding] = []
    if item.package is not None:
        findings += package_findings(item.package)
    if verify and item.digest is not None and item.path is not None:
        if on_hash is not None:
            on_hash(item)
        try:
            actual = sha256_file(item.path)
        except OSError:
            return findings
        if digests is not None:
            digests[item.display] = actual
        if actual != item.digest:
            findings.append(mismatch(item.role, item.digest, actual))
    return findings

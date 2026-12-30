"""Checks that need two files: an adapter or a projector, and the base model it is loaded with.

The files are scanned like any other and keep their own findings. A pair finding is attached to
the adapter or projector (or, for a wrongly named role, to the file that is out of place) and
names the base model. Only headers are read, so remote files pair the same way.
"""

from collections.abc import Callable, Sequence
from pathlib import PurePosixPath

from holup import adapters
from holup.adapters import ADAPTER, PROJECTOR, LoraWeight
from holup.findings import Finding
from holup.gguf import GGUFFile, TensorInfo
from holup.ignore import IgnoreRules
from holup.pipeline import Scanned
from holup.rules.adapters import (
    ADAPTER_ARCH,
    ADAPTER_MISSING,
    ADAPTER_SHAPE,
    MAX_LISTED,
    PAIR_ROLE,
    PROJECTOR_PAIR,
)
from holup.rules.consistency import is_split
from holup.textutil import printable

BASE, LORA, MMPROJ = "base", "adapter", "projector"
ROLES = (BASE, LORA, MMPROJ)
_DEFAULT_DIM = 1


def _name(path: str) -> str:
    return printable(PurePosixPath(path.replace("\\", "/")).name or path, 80)


def _dim(tensor: TensorInfo, axis: int) -> int:
    return tensor.dims[axis] if axis < len(tensor.dims) else _DEFAULT_DIM


def _int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _list(items: list[str]) -> str:
    text = "; ".join(printable(i, 160) for i in items[:MAX_LISTED])
    more = f" and {len(items) - MAX_LISTED} more" if len(items) > MAX_LISTED else ""
    return text + more


def _fits(base: TensorInfo, weight: LoraWeight) -> str | None:
    """Why the pair does not fit `base`, or None. Dimensions are listed fastest axis first."""
    a, b = weight.a, weight.b
    if a is None or b is None or len(a.dims) < 2 or len(b.dims) < 2 or len(base.dims) < 1:
        return None
    seen = f"base {tuple(base.dims)}, lora_a {tuple(a.dims)}, lora_b {tuple(b.dims)}"
    if weight.embedding:
        fits = base.dims[0] == b.dims[1] and _dim(base, 1) == a.dims[1]
        return None if fits else seen
    if base.dims[0] != a.dims[0] or _dim(base, 1) != b.dims[1]:
        return seen
    if not _dim(base, 2) == _dim(a, 2) == _dim(b, 2):
        return f"expert count {_dim(base, 2)} in the base, {_dim(a, 2)} and {_dim(b, 2)} here"
    return None


def adapter_findings(base: GGUFFile, adapter: GGUFFile, base_name: str) -> list[Finding]:
    findings: list[Finding] = []
    base_arch = base.get("general.architecture")
    arch = adapter.get("general.architecture")
    if isinstance(base_arch, str) and isinstance(arch, str) and base_arch != arch:
        msg = (
            f"adapter architecture is {printable(arch, 40)} but the base model "
            f"{base_name} is {printable(base_arch, 40)}"
        )
        return [ADAPTER_ARCH.finding(msg, "general.architecture")]
    if not (base.complete and adapter.complete) or not adapters.is_lora(adapter):
        return findings
    layout = adapters.lora_layout(adapter)
    split = is_split(base)
    tensors = {t.name: t for t in base.tensors}
    count = _int(base.get(f"{base_arch}.block_count")) if isinstance(base_arch, str) else None
    missing: list[str] = []
    beyond: list[str] = []
    wrong: list[tuple[str, str]] = []
    for target, weight in layout.weights.items():
        found = tensors.get(target)
        if found is None:
            digits = target.split(".")[1] if target.startswith("blk.") else ""
            if count is not None and digits.isdigit() and int(digits) >= count:
                beyond.append(target)
            elif not split:  # another shard may hold it
                missing.append(target)
            continue
        why = _fits(found, weight)
        if why is not None:
            wrong.append((target, why))
    if beyond:
        msg = f"base model {base_name} has {count} blocks but the adapter adapts {_list(beyond)}"
        findings.append(ADAPTER_MISSING.finding(msg, beyond[0]))
    if missing:
        msg = f"base model {base_name} has no tensor {_list(missing)}"
        findings.append(ADAPTER_MISSING.finding(msg, missing[0]))
    if wrong:
        shown = _list([f"{t} ({why})" for t, why in wrong])
        msg = f"{len(wrong)} tensor(s) do not fit {base_name}: {shown}"
        findings.append(ADAPTER_SHAPE.finding(msg, wrong[0][0]))
    return findings


def _base_width(base: GGUFFile) -> int | None:
    """The width the text model takes as input: token_embd.weight, else embedding_length."""
    found = [t for t in base.tensors if t.name == "token_embd.weight"]
    if len(found) == 1 and len(found[0].dims) == 2:
        return found[0].dims[0]
    arch = base.get("general.architecture")
    return _int(base.get(f"{arch}.embedding_length")) if isinstance(arch, str) else None


def projector_findings(base: GGUFFile, projector: GGUFFile, base_name: str) -> list[Finding]:
    want = _base_width(base)
    if want is None or not projector.complete:
        return []
    width = adapters.projector_width(projector)
    if width is not None and width != want:
        msg = f"projector output is {width} wide but the base model {base_name} takes {want}"
        return [PROJECTOR_PAIR.finding(msg, "clip.vision.projection_dim")]
    dims = adapters.projection_dims(projector)
    if width is None and dims and want not in dims:
        msg = f"no projection tensor is {want} wide, the width the base model {base_name} takes"
        return [PROJECTOR_PAIR.finding(msg, "clip.vision.projection_dim")]
    return []


def _role_findings(entry: Scanned, base_name: str) -> list[Finding]:
    which = adapters.kind(entry.result.gguf)
    if entry.role == BASE and which is not None:
        what = "an adapter" if which == ADAPTER else "a multimodal projector"
        return [PAIR_ROLE.finding(f"the file given as the base model is {what}")]
    if entry.role == LORA and which != ADAPTER:
        what = "a projector" if which == PROJECTOR else "an ordinary model"
        return [PAIR_ROLE.finding(f"given as an adapter for {base_name} but it is {what}")]
    if entry.role == MMPROJ and which != PROJECTOR:
        what = "an adapter" if which == ADAPTER else "an ordinary model"
        return [PAIR_ROLE.finding(f"given as a projector for {base_name} but it is {what}")]
    return []


def apply_pairs(
    scanned: list[Scanned],
    ignore: IgnoreRules | None,
    note: Callable[[str], None] = lambda message: None,
) -> None:
    """Add the pair findings to the adapters, projectors and base model in `scanned`, in place."""
    bases = [s for s in scanned if s.role == BASE]
    others = [s for s in scanned if s.role in (LORA, MMPROJ)]
    if not bases or not others:
        return
    first = sorted(bases, key=lambda s: s.result.path)[0]
    split = adapters_split(bases)
    if len(bases) > 1 and not split:
        note("more than one base model was named, so adapters and projectors were not paired")
        return
    base_name = _name(first.result.path)
    added: list[tuple[Scanned, list[Finding]]] = []
    for entry in bases + others:
        found = _role_findings(entry, base_name)
        if found:
            added.append((entry, found))
    for entry in others:
        if entry.role == LORA and adapters.kind(entry.result.gguf) == ADAPTER:
            found = adapter_findings(first.result.gguf, entry.result.gguf, base_name)
        elif entry.role == MMPROJ and adapters.kind(entry.result.gguf) == PROJECTOR:
            found = projector_findings(first.result.gguf, entry.result.gguf, base_name)
        else:
            continue
        added.append((entry, found))
    for entry, found in added:
        if ignore is not None:
            kept = [f for f in found if not ignore.suppresses(f, entry.result.path)]
            entry.result.suppressed += len(found) - len(kept)
            found = kept
        entry.result.findings.extend(found)


def adapters_split(bases: list[Scanned]) -> bool:
    """True when the base files are the shards of one split model."""
    return all(is_split(b.result.gguf) for b in bases)


def plan(
    targets: Sequence[str], loras: Sequence[str] = (), projectors: Sequence[str] = ()
) -> tuple[list[str], dict[str, str]]:
    """The targets to scan, base model first, and the role of each. Raises ValueError when the
    command line does not name exactly one base model."""
    if not (loras or projectors):
        return list(targets), {}
    if len(targets) != 1:
        raise ValueError(
            "to pair files, name one base model and then --lora and --mmproj files "
            f"(got {len(targets)} targets)"
        )
    roles: dict[str, str] = {targets[0]: BASE}
    for role, names in ((LORA, loras), (MMPROJ, projectors)):
        for name in names:
            if name in roles and roles[name] != role:
                raise ValueError(
                    f"{printable(name, 200)} is named as both {roles[name]} and {role}"
                )
            roles[name] = role
    return list(roles), roles

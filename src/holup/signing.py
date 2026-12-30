"""Verify OpenSSF model signing signatures (the `model-signing` project, format v1.0).

A signature is a Sigstore bundle (JSON, conventionally `model.sig`) whose DSSE payload lists
every signed file with its digest. Reading the bundle needs only the standard library, so holup
can always say what a signature claims. Checking it needs the optional `signing` extra
(`pip install holup[signing]`), which is imported only when a check runs, so holup's core keeps
jinja2 as its single dependency.

A claim from an unverified bundle is never presented as a fact: `Result.signer` and `.covers`
are filled in for display, and the status says whether anything vouches for them.
"""

import ast
import base64
import binascii
import contextlib
import io
import json
import re
import warnings
from dataclasses import dataclass
from pathlib import Path

from holup import __version__
from holup.findings import Finding
from holup.rules import signature as rules
from holup.textutil import printable

SIGNATURE_NAME = "model.sig"  # the name every example in the model-signing docs uses
INSTALL_HINT = "install the signing extra with: pip install 'holup[signing]'"
PREDICATE = "https://model_signing/signature/v1.0"
MAX_SIGNATURE_BYTES = 4 << 20
SINGLE_FILE = "."  # resource name when the signed model is one file

VALID, INVALID, MISMATCH, NOT_COVERED = "valid", "invalid", "mismatch", "not-covered"
KEY, CERTIFICATE, SIGSTORE, UNKNOWN = "public key", "certificate", "Sigstore", "unknown"


class SigningUnavailable(ValueError):
    """The `signing` extra is not installed. The message says how to install it."""

    def __init__(self) -> None:
        super().__init__(f"signature verification needs the optional signing extra: {INSTALL_HINT}")


class TrustError(ValueError):
    """The key, certificates or Sigstore settings given to trust could not be used."""


class SignatureFormatError(ValueError):
    """The file is not a model-signing signature holup can read."""


# ---------------------------------------------------------------------------------------------
# Reading a bundle (standard library only).


@dataclass(frozen=True)
class Resource:
    name: str
    algorithm: str
    digest: str


@dataclass(frozen=True)
class Bundle:
    path: str
    method: str  # how it was signed: KEY, CERTIFICATE (chain) or SIGSTORE (with a log entry)
    key_hint: str | None  # sha256 of the PEM public key, for KEY signatures
    certificate: bytes | None  # DER of the signing certificate
    subject: str  # the signed model's name
    serialization: dict[str, object]
    resources: tuple[Resource, ...]

    @property
    def single_file(self) -> bool:
        return bool(self.resources) and all(
            _file_of(r.name, self.serialization) == SINGLE_FILE for r in self.resources
        )

    @property
    def files(self) -> list[str]:
        """The signed file names (shards folded into their file), in signed order."""
        if self.single_file:
            return [self.subject]
        seen: dict[str, None] = {}
        for resource in self.resources:
            seen[_file_of(resource.name, self.serialization)] = None
        return list(seen)


def _file_of(name: str, serialization: dict[str, object]) -> str:
    if serialization.get("method") == "shards":
        return name.rsplit(":", 2)[0]
    return name


def _text(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise SignatureFormatError(f"{what} is missing or not text")
    return value


def read_bundle(path: Path) -> Bundle:
    """Parse a signature file without trusting it. Raises SignatureFormatError, OSError."""
    with open(path, "rb") as handle:
        raw = handle.read(MAX_SIGNATURE_BYTES + 1)
    if len(raw) > MAX_SIGNATURE_BYTES:
        raise SignatureFormatError("the file is too large to be a signature")
    try:
        document = json.loads(raw)
    except (UnicodeDecodeError, ValueError):
        raise SignatureFormatError("not JSON, so not a Sigstore bundle") from None
    if not isinstance(document, dict) or "dsseEnvelope" not in document:
        raise SignatureFormatError("not a Sigstore bundle with a DSSE envelope")
    envelope = document["dsseEnvelope"]
    material = document.get("verificationMaterial")
    if not isinstance(envelope, dict) or not isinstance(material, dict):
        raise SignatureFormatError("the bundle has no envelope or no verification material")
    try:
        payload = base64.b64decode(_text(envelope.get("payload"), "the payload"), validate=True)
        statement = json.loads(payload)
    except (binascii.Error, UnicodeDecodeError, ValueError):
        raise SignatureFormatError("the signed payload is not a JSON statement") from None
    if not isinstance(statement, dict):
        raise SignatureFormatError("the signed payload is not a JSON statement")
    if statement.get("predicateType") != PREDICATE:
        found = printable(str(statement.get("predicateType")), 120)
        raise SignatureFormatError(f"the predicate type is {found}, holup reads {PREDICATE}")
    predicate = statement.get("predicate")
    subjects = statement.get("subject")
    if not isinstance(predicate, dict) or not isinstance(subjects, list) or len(subjects) != 1:
        raise SignatureFormatError("the statement does not have one subject and a predicate")
    serialization = predicate.get("serialization")
    resources = predicate.get("resources")
    if not isinstance(serialization, dict) or not isinstance(resources, list):
        raise SignatureFormatError("the predicate lists no serialization or resources")
    listed = []
    for entry in resources:
        if not isinstance(entry, dict):
            raise SignatureFormatError("a resource entry is not an object")
        listed.append(
            Resource(
                _text(entry.get("name"), "a resource name"),
                _text(entry.get("algorithm"), "a resource algorithm"),
                _text(entry.get("digest"), "a resource digest"),
            )
        )
    key_hint, der = _material(material)
    tlog = material.get("tlogEntries")
    if key_hint is not None:
        method = KEY
    elif der is not None:
        method = SIGSTORE if isinstance(tlog, list) and tlog else CERTIFICATE
    else:
        method = UNKNOWN
    return Bundle(
        str(path),
        method,
        key_hint,
        der,
        _text(subjects[0].get("name") if isinstance(subjects[0], dict) else None, "the subject"),
        serialization,
        tuple(listed),
    )


def _material(material: dict[str, object]) -> tuple[str | None, bytes | None]:
    key = material.get("publicKey")
    if isinstance(key, dict) and isinstance(key.get("hint"), str):
        return key["hint"], None
    raw = None
    leaf = material.get("certificate")
    chain = material.get("x509CertificateChain")
    if isinstance(leaf, dict):
        raw = leaf.get("rawBytes")
    elif isinstance(chain, dict) and isinstance(chain.get("certificates"), list):
        first = chain["certificates"][:1]
        raw = first[0].get("rawBytes") if first and isinstance(first[0], dict) else None
    if isinstance(raw, str):
        try:
            return None, base64.b64decode(raw, validate=True)
        except binascii.Error:
            return None, None
    return None, None


_OIDC_ISSUER_V2 = "1.3.6.1.4.1.57264.1.8"
_OIDC_ISSUER_V1 = "1.3.6.1.4.1.57264.1.1"


def certificate_identity(der: bytes) -> tuple[str | None, str | None, str]:
    """(identity, issuer, description) from a signing certificate. Needs `cryptography`, which
    the signing extra installs; returns Nones and a plain description without it."""
    try:
        from cryptography import x509
    except ImportError:
        return None, None, "a certificate (its details need the signing extra)"
    try:
        cert = x509.load_der_x509_certificate(der)
    except ValueError:
        return None, None, "a certificate that cannot be parsed"
    identity = None
    with contextlib.suppress(x509.ExtensionNotFound):
        san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
        names = [
            *san.get_values_for_type(x509.RFC822Name),
            *san.get_values_for_type(x509.UniformResourceIdentifier),
        ]
        identity = names[0] if names else None
    if identity is None and cert.subject.rfc4514_string():
        identity = cert.subject.rfc4514_string()  # a code-signing certificate names a subject
    issuer = None
    for oid in (_OIDC_ISSUER_V2, _OIDC_ISSUER_V1):
        with contextlib.suppress(x509.ExtensionNotFound):
            value = cert.extensions.get_extension_for_oid(x509.ObjectIdentifier(oid)).value
            raw = getattr(value, "value", b"")
            if oid == _OIDC_ISSUER_V2 and raw[:1] == b"\x0c" and len(raw) >= 2:
                raw = raw[2:]  # a DER UTF8String
            issuer = raw.decode("utf-8", "replace")
            break
    start, end = cert.not_valid_before_utc, cert.not_valid_after_utc
    return identity, issuer, f"a certificate valid {start:%Y-%m-%d} to {end:%Y-%m-%d}"


# ---------------------------------------------------------------------------------------------
# Verifying (needs the extra).


@dataclass(frozen=True)
class Trust:
    """What to trust: exactly one of a public key, trusted certificates, or a Sigstore identity."""

    public_key: Path | None = None
    certificate_chain: tuple[Path, ...] = ()
    ca_roots: bool = False  # trust the CA roots that ship with certifi (Mozilla's list)
    identity: str | None = None
    issuer: str | None = None
    trust_config: Path | None = None
    staging: bool = False

    def check(self) -> None:
        """Raises ValueError when the combination makes no sense."""
        chosen = [
            bool(self.public_key),
            bool(self.certificate_chain) or self.ca_roots,
            bool(self.identity or self.issuer),
        ]
        if sum(chosen) != 1:
            raise ValueError(
                "give exactly one of a public key, trusted certificates (or the CA roots), or a "
                "Sigstore identity with its issuer"
            )
        if bool(self.identity) != bool(self.issuer):
            raise ValueError("a Sigstore identity needs its issuer too, and the other way round")

    @property
    def kind(self) -> str:
        if self.public_key:
            return KEY
        return CERTIFICATE if self.certificate_chain or self.ca_roots else SIGSTORE

    @property
    def needs_network(self) -> bool:
        return self.kind == SIGSTORE and self.trust_config is None


@dataclass(frozen=True)
class Result:
    status: str
    model: str
    signature: str
    method: str
    detail: str | None = None
    signer: str | None = None  # who the signature names; vouched for only when status is valid
    issuer: str | None = None
    covers: tuple[str, ...] = ()
    resources: tuple[Resource, ...] = ()
    differs: tuple[str, ...] = ()  # files whose content is not what was signed
    trust: str | None = None  # what it was checked against, for the report


def available() -> bool:
    try:
        import model_signing  # noqa: F401
    except ImportError:
        return False
    return True


def _library():
    try:
        import model_signing
    except ImportError:
        raise SigningUnavailable from None
    return model_signing


def _hashing_config(lib, bundle: Bundle, signature: Path, target: Path):
    """The hashing setup the signer used, read from the bundle, with the signature file itself
    left out when it lies inside the model directory (as the model-signing CLI does)."""
    ser = bundle.serialization
    algorithm = str(ser.get("hash_type", "sha256"))
    algorithm = "blake2" if algorithm == "blake2b" else algorithm
    allow = ser.get("allow_symlinks") is True
    config = lib.hashing.Config()
    if ser.get("method") == "shards":
        size = ser.get("shard_size")  # JSON numbers from protobuf structs are floats
        if isinstance(size, float) and size.is_integer():
            size = int(size)
        if not isinstance(size, int) or isinstance(size, bool) or size < 1:
            raise SignatureFormatError("the shard size is missing or invalid")
        config.use_shard_serialization(
            hashing_algorithm=algorithm, shard_size=size, allow_symlinks=allow
        )
    elif ser.get("method") == "files":
        config.use_file_serialization(hashing_algorithm=algorithm, allow_symlinks=allow)
    else:
        raise SignatureFormatError(
            f"unknown serialization method {printable(str(ser.get('method')), 40)}"
        )
    ignored = []
    if target.is_dir():
        with contextlib.suppress(ValueError):
            ignored.append(signature.resolve().relative_to(target.resolve()))
    return config.set_ignored_paths(paths=ignored, ignore_git_paths=False).set_allow_symlinks(allow)


def _verifier(lib, trust: Trust):
    config = lib.verifying.Config()
    if trust.public_key:
        return config.use_elliptic_key_verifier(public_key=trust.public_key)
    if trust.certificate_chain or trust.ca_roots:
        return config.use_certificate_verifier(certificate_chain=list(trust.certificate_chain))
    return config.use_sigstore_verifier(
        identity=trust.identity or "",
        oidc_issuer=trust.issuer or "",
        use_staging=trust.staging,
        trust_config=trust.trust_config,
    )


_BYTES = r"""b(?:'(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*")"""  # repr() picks either quote
_DIGEST = re.compile(rf"Digest\(algorithm='(\w+)', digest_value=({_BYTES})\)")


def _differences(message: str) -> list[str]:
    """The library's mismatch message as one tidy string per difference, with digests shown as
    algorithm:hex. Version 1.1 formats them as Python reprs inside a list repr."""
    _, sep, tail = message.partition(": ")
    items: list[str] = [message]
    if sep and tail.startswith("[") and tail.endswith("]"):
        try:
            parsed = ast.literal_eval(tail)
        except (ValueError, SyntaxError):
            parsed = None
        if isinstance(parsed, list) and all(isinstance(i, str) for i in parsed):
            items = parsed

    def digest(match: re.Match[str]) -> str:
        try:
            raw = ast.literal_eval(match.group(2))
        except (ValueError, SyntaxError):
            return match.group(0)
        return f"{match.group(1)}:{raw.hex()}" if isinstance(raw, bytes) else match.group(0)

    return [" ".join(_DIGEST.sub(digest, item).split()) for item in items]


_HASH_DIFF = re.compile(r"Hash mismatch for '(.*)': Expected ")


def _shown(resources: tuple[Resource, ...], bundle: Bundle) -> tuple[Resource, ...]:
    """Resources with the single-file placeholder name replaced by the signed file's name."""
    if not bundle.single_file:
        return resources
    return tuple(
        Resource(bundle.subject + r.name[len(SINGLE_FILE) :], r.algorithm, r.digest)
        for r in resources
    )


def _explain(exc: Exception) -> str:
    if type(exc).__name__ == "InvalidSignature":
        return "the signature value does not verify: it was altered, or made with another key"
    return " ".join(f"{type(exc).__name__}: {exc}".split()).rstrip(": ")


def _run(config, target: Path, signature: Path, bundle: Bundle, model: Path):
    """Run the library check. Returns (status, detail, names of files whose content differs)."""
    differs: list[str] = []
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            config.verify(target, signature)
    except OSError:
        raise
    except ValueError as exc:
        items = _differences(str(exc))
        if not str(exc).startswith("Signature mismatch"):
            return INVALID, "; ".join(items) or "the signature did not verify", ()
        items[0] = items[0].removeprefix("Signature mismatch:").strip()
        for number, item in enumerate(items):
            found = _HASH_DIFF.match(item)
            if found:
                name = model.name if found.group(1) == SINGLE_FILE else found.group(1)
                differs.append(name)
                items[number] = item.replace(f"for '{found.group(1)}'", f"for '{name}'", 1)
        detail = "; ".join(items)
        if bundle.single_file and bundle.subject != model.name:
            detail += f" (the signature was made for {printable(bundle.subject, 120)})"
        return MISMATCH, detail, tuple(differs)
    except Exception as exc:  # the verifiers raise their own error types
        return INVALID, _explain(exc), ()
    return VALID, None, ()


def verify_model(model: Path, signature: Path, trust: Trust, cache: dict | None = None) -> Result:
    """Verify `signature` for a model directory or a single file against `trust`.

    Raises SigningUnavailable (extra missing), SignatureFormatError (not a model-signing
    bundle) and OSError (a file or the Sigstore trust root could not be read). A `cache` dict
    makes a directory-wide signature be checked once for all the files in the directory.
    """
    lib = _library()
    trust.check()
    bundle = read_bundle(signature)
    base = {"model": str(model), "signature": str(signature), "method": bundle.method}
    target = model
    if model.is_file():
        if bundle.single_file:
            pass
        elif model.name not in bundle.files:
            listed = _listing(bundle.files)
            return Result(
                NOT_COVERED,
                detail=f"the signature covers {listed}, not {printable(model.name, 120)}",
                covers=tuple(bundle.files),
                **base,
            )
        else:
            target = model.parent
    key = (str(signature.resolve()), str(target.resolve()), trust)
    if cache is not None and key in cache:
        status, detail, differs = cache[key]
    else:
        try:
            with warnings.catch_warnings():
                # certifi's bundle holds a root with a non-positive serial number
                warnings.filterwarnings("ignore", message="Parsed a serial number")
                verifier = _verifier(lib, trust)
        except (ValueError, TypeError) as exc:
            raise TrustError(f"cannot use the {trust.kind} given: {_explain(exc)}") from None
        config = verifier.set_hashing_config(_hashing_config(lib, bundle, signature, target))
        status, detail, differs = _run(config, target, signature, bundle, model)
        if cache is not None:
            cache[key] = (status, detail, differs)
    identity, issuer, description = (None, None, "")
    signer = None
    if bundle.certificate is not None:
        identity, issuer, description = certificate_identity(bundle.certificate)
        signer = identity or description
    elif bundle.key_hint is not None:
        signer = f"public key sha256:{bundle.key_hint}"
    return Result(
        status,
        detail=detail,
        signer=signer,
        issuer=issuer,
        covers=tuple(bundle.files),
        resources=_shown(bundle.resources, bundle),
        differs=tuple(differs),
        trust=describe_trust(trust),
        **base,
    )


def describe_trust(trust: Trust) -> str:
    if trust.public_key:
        return f"public key {printable(trust.public_key.as_posix(), 200)}"
    if trust.ca_roots:
        return "the CA roots that ship with certifi"
    if trust.certificate_chain:
        names = ", ".join(printable(p.as_posix(), 120) for p in trust.certificate_chain)
        return f"certificates {names}"
    who, issuer = printable(trust.identity or "", 200), printable(trust.issuer or "", 200)
    return f"Sigstore identity {who} from {issuer}"


def _listing(names: list[str], limit: int = 4) -> str:
    shown = ", ".join(printable(n, 120) for n in names[:limit])
    more = f" and {len(names) - limit} more" if len(names) > limit else ""
    noun = "file" if len(names) == 1 else "files"
    return f"{len(names)} {noun} ({shown}{more})"


def signature_names(model: Path) -> list[str]:
    """Where a signature for `model` is looked for, best match first: `NAME.sig` (the file name
    without `.gguf`, how IBM Granite's GGUF repositories name them) and then the `model.sig` that
    the model-signing documentation uses. A directory has only `model.sig`."""
    if model.is_dir():
        return [SIGNATURE_NAME]
    stem = model.name[: -len(".gguf")] if model.name.lower().endswith(".gguf") else model.name
    names = [f"{stem}.sig", SIGNATURE_NAME]
    return list(dict.fromkeys(names))


def find_signature(model: Path) -> Path | None:
    """The signature file beside a model file, or inside a model directory."""
    folder = model if model.is_dir() else model.parent
    for name in signature_names(model):
        candidate = folder / name
        if candidate.is_file():
            return candidate
    return None


# ---------------------------------------------------------------------------------------------
# Reports.

_LABEL = {
    VALID: "valid",
    INVALID: "INVALID",
    MISMATCH: "MISMATCH",
    NOT_COVERED: "not covered",
}


def exit_code(result: Result) -> int:
    return 0 if result.status == VALID else 1


def covers_text(result: Result) -> str:
    return _listing(list(result.covers)) if result.covers else "nothing listed"


def render_text(result: Result) -> str:
    lines = [f"{_LABEL[result.status]:<11} {printable(result.model, 300)}"]
    lines.append(f"  signature {printable(result.signature, 300)} ({result.method})")
    if result.trust:
        lines.append(f"  checked against {result.trust}")
    if result.status == VALID:
        if result.signer:
            lines.append(f"  signed by {printable(result.signer, 300)}")
        if result.issuer:
            lines.append(f"  issuer    {printable(result.issuer, 300)}")
        lines.append(f"  covers    {covers_text(result)}")
        for resource in result.resources[:20]:
            name = resource.name
            lines.append(f"    {resource.algorithm}:{resource.digest}  {printable(name, 200)}")
        if len(result.resources) > 20:
            lines.append(f"    ... and {len(result.resources) - 20} more entries")
    else:
        if result.detail:
            lines.append(f"  {printable(result.detail, 600)}")
        if result.signer and result.status == MISMATCH:
            lines.append(f"  the signature verifies (signed by {printable(result.signer, 300)})")
        elif result.signer:
            lines.append(f"  it names {printable(result.signer, 300)} as the signer (not verified)")
    return "\n".join(lines) + "\n"


def render_json(result: Result) -> str:
    document = {
        "tool": "holup",
        "version": __version__,
        "model": result.model,
        "signature": result.signature,
        "method": result.method,
        "status": result.status,
        "detail": result.detail,
        "checked_against": result.trust,
        "signer": result.signer if result.status == VALID else None,
        "claimed_signer": result.signer,
        "issuer": result.issuer,
        "covers": list(result.covers),
        "resources": [
            {"name": r.name, "algorithm": r.algorithm, "digest": r.digest} for r in result.resources
        ],
    }
    return json.dumps(document, indent=2, ensure_ascii=True) + "\n"


# ---------------------------------------------------------------------------------------------
# The scan-time check.


def scan_findings(
    path: Path, trust: Trust | None, require: bool, cache: dict | None = None
) -> list[Finding]:
    """HU811 to HU817 for one local file, from the `model.sig` beside it.

    Without `trust` a signature is only read, never checked (HU815). Raises SigningUnavailable
    and OSError as `verify_model` does.
    """
    found = find_signature(path)
    if found is None:
        if not require:
            return []
        names = " or ".join(signature_names(path))
        return [rules.MISSING.finding(f"no {names} next to this file")]
    try:
        bundle = read_bundle(found)
    except SignatureFormatError as exc:
        return [rules.UNREADABLE.finding(f"{found.name}: {exc}")]
    if trust is None:
        claim = ""
        if bundle.certificate is not None:
            identity, _, description = certificate_identity(bundle.certificate)
            claim = f", names {printable(identity or description, 200)}"
        elif bundle.key_hint is not None:
            claim = f", key sha256:{bundle.key_hint[:16]}"
        message = (
            f"{found.name} is next to this file ({bundle.method}{claim}, "
            f"{_listing(bundle.files)}) but nothing was given to check it against; add "
            "[policy.signature] or run holup verify-signature"
        )
        return [rules.UNVERIFIED.finding(message)]
    result = verify_model(path, found, trust, cache)
    return _from_result(result, path)


def _from_result(result: Result, path: Path) -> list[Finding]:
    who = printable(result.signer or "an unknown signer", 200)
    if result.status == VALID:
        message = f"signed by {who}; covers {covers_text(result)}"
        return [rules.VERIFIED.finding(message)]
    detail = printable(result.detail or "", 400)
    if result.status == INVALID:
        message = f"{Path(result.signature).name} does not verify against {result.trust}: {detail}"
        return [rules.INVALID.finding(message)]
    if result.status == MISMATCH and path.name in result.differs:
        message = f"the file is not what {who} signed: {detail}"
        return [rules.CONTENT_DIFFERS.finding(message)]
    if result.status == MISMATCH:
        detail = f"other files differ from what was signed: {detail}"
    return [rules.NOT_COVERED.finding(detail)]

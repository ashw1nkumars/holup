"""Signature verification: OpenSSF model signing bundles, `verify-signature` and the scan check.

Tests that create real signatures need the `signing` extra and are skipped without it. Keys are
generated here and signing is key based, so nothing needs the network or an OIDC login. The tests
that read bundles, report them unverified or check the missing-extra behavior need no extra.
"""

import base64
import datetime
import json
import os
import sys
from pathlib import Path

import pytest

import holup
from holup import signing
from holup.cli import EXIT_FINDINGS, EXIT_OK, EXIT_USAGE, main
from holup.policy import PolicyError, effective_toml, load_policy
from holup.rules import ALL_RULES
from store_fixtures import model_bytes

SIGNATURE_RULES = {f"HU81{n}" for n in range(1, 8)}


def run(capsys, *argv: str) -> tuple[int, str, str]:
    code = main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def scan(capsys, *argv: str) -> tuple[int, list[dict]]:
    """Exit code and the signature findings of a JSON scan."""
    code, out, _ = run(capsys, "scan", "--format", "json", *argv)
    files = json.loads(out)["files"]
    return code, [f for file in files for f in file["findings"] if f["category"] == "signature"]


def write_policy(directory: Path, body: str) -> str:
    path = directory / "holup.toml"
    path.write_text("[policy.signature]\n" + body, encoding="utf-8")
    return str(path)


def fake_bundle(names: list[str] | None = None, hint: str | None = "ab" * 32) -> dict:
    """A well-formed bundle with a junk signature: readable, never verifiable."""
    names = names or ["."]
    statement = {
        "_type": "https://in-toto.io/Statement/v1",
        "subject": [{"name": "m.gguf", "digest": {"sha256": "00" * 32}}],
        "predicateType": signing.PREDICATE,
        "predicate": {
            "resources": [{"name": n, "algorithm": "sha256", "digest": "11" * 32} for n in names],
            "serialization": {
                "method": "files",
                "hash_type": "sha256",
                "allow_symlinks": False,
                "ignore_paths": [],
            },
        },
    }
    payload = base64.b64encode(json.dumps(statement).encode()).decode()
    return {
        "mediaType": "application/vnd.dev.sigstore.bundle.v0.3+json",
        "verificationMaterial": {"publicKey": {"hint": hint}, "tlogEntries": []},
        "dsseEnvelope": {
            "payload": payload,
            "payloadType": "application/vnd.in-toto+json",
            "signatures": [{"sig": "AAAA", "keyid": ""}],
        },
    }


# ---------------------------------------------------------------------------------------------
# No extra needed.


def test_the_signature_rules_are_a_category_of_their_own():
    found = {r.id: r for r in ALL_RULES if r.category == "signature"}
    assert set(found) == SIGNATURE_RULES
    assert found["HU811"].severity.label == "info"
    assert found["HU812"].severity.label == found["HU813"].severity.label == "critical"
    assert found["HU815"].severity.label == "low"


def test_a_bundle_is_read_without_trusting_it(tmp_path: Path):
    sig = tmp_path / "model.sig"
    sig.write_text(json.dumps(fake_bundle(["a.gguf", "sub/b.gguf"])), encoding="utf-8")
    bundle = signing.read_bundle(sig)
    assert bundle.method == signing.KEY and bundle.key_hint == "ab" * 32
    assert bundle.files == ["a.gguf", "sub/b.gguf"] and not bundle.single_file
    single = tmp_path / "one.sig"
    single.write_text(json.dumps(fake_bundle(["."])), encoding="utf-8")
    assert signing.read_bundle(single).single_file
    assert signing.read_bundle(single).files == ["m.gguf"]


@pytest.mark.parametrize(
    "content",
    [
        b"not json",
        b"[]",
        b'{"mediaType": "x"}',
        b"\xff\xfe",
        json.dumps({"dsseEnvelope": {"payload": "!!"}, "verificationMaterial": {}}).encode(),
    ],
)
def test_files_that_are_not_signatures_are_refused(tmp_path: Path, content: bytes):
    sig = tmp_path / "model.sig"
    sig.write_bytes(content)
    with pytest.raises(signing.SignatureFormatError):
        signing.read_bundle(sig)


def test_another_predicate_version_is_refused_by_name(tmp_path: Path):
    document = fake_bundle()
    statement = json.loads(base64.b64decode(document["dsseEnvelope"]["payload"]))
    statement["predicateType"] = "https://model_signing/Digests/v0.1"
    document["dsseEnvelope"]["payload"] = base64.b64encode(json.dumps(statement).encode()).decode()
    sig = tmp_path / "model.sig"
    sig.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(signing.SignatureFormatError, match=r"Digests/v0\.1"):
        signing.read_bundle(sig)


def test_a_signature_with_nothing_to_check_it_against_is_reported_unverified(
    tmp_path: Path, capsys
):
    model = tmp_path / "m.gguf"
    model.write_bytes(model_bytes())
    (tmp_path / "model.sig").write_text(json.dumps(fake_bundle()), encoding="utf-8")
    code, findings = scan(capsys, "--no-policy", str(model))
    assert [f["rule_id"] for f in findings] == ["HU815"]
    assert (
        findings[0]["severity"] == "low" and "nothing was given to check" in findings[0]["message"]
    )
    assert code == EXIT_OK  # low is under the default threshold


def test_a_model_with_no_signature_has_no_signature_findings(tmp_path: Path, capsys):
    model = tmp_path / "m.gguf"
    model.write_bytes(model_bytes())
    assert scan(capsys, "--no-policy", str(model)) == (EXIT_OK, [])


def test_an_unreadable_signature_is_reported(tmp_path: Path, capsys):
    model = tmp_path / "m.gguf"
    model.write_bytes(model_bytes())
    (tmp_path / "model.sig").write_text("garbage", encoding="utf-8")
    code, findings = scan(capsys, "--no-policy", str(model))
    assert [f["rule_id"] for f in findings] == ["HU817"]
    assert code == EXIT_FINDINGS  # medium meets the default threshold


def test_a_required_signature_that_is_missing_is_a_violation(tmp_path: Path, capsys):
    model = tmp_path / "m.gguf"
    model.write_bytes(model_bytes())
    need_signing()  # a policy that names a key needs the extra to run
    (tmp_path / "key.pub").write_text("unused: there is no signature to check", encoding="utf-8")
    policy = write_policy(tmp_path, 'require = true\npublic-key = "key.pub"\n')
    code, findings = scan(capsys, "--policy", policy, str(model))
    assert [f["rule_id"] for f in findings] == ["HU816"]
    assert findings[0]["severity"] == "high" and code == EXIT_FINDINGS


def test_without_the_extra_commands_say_how_to_install_it(
    tmp_path: Path, capsys, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setitem(sys.modules, "model_signing", None)  # makes the import fail
    model = tmp_path / "m.gguf"
    model.write_bytes(model_bytes())
    (tmp_path / "model.sig").write_text(json.dumps(fake_bundle()), encoding="utf-8")
    key = tmp_path / "key.pub"
    key.write_text("x", encoding="utf-8")
    code, out, err = run(capsys, "verify-signature", str(model), "--public-key", str(key))
    assert (code, out) == (EXIT_USAGE, "") and "pip install 'holup[signing]'" in err
    # A scan whose policy needs verification refuses to pass quietly.
    policy = write_policy(tmp_path, 'public-key = "key.pub"\n')
    code, out, err = run(capsys, "scan", "--policy", policy, str(model))
    assert (code, out) == (EXIT_USAGE, "") and "pip install 'holup[signing]'" in err
    with pytest.raises(signing.SigningUnavailable):
        holup.check(model, policy=policy)
    # With nothing to verify, a scan still works and reports the signature as unverified.
    code, findings = scan(capsys, "--no-policy", str(model))
    assert [f["rule_id"] for f in findings] == ["HU815"] and code == EXIT_OK


def test_verify_signature_needs_to_be_told_what_to_trust(tmp_path: Path, capsys):
    model = tmp_path / "m.gguf"
    model.write_bytes(model_bytes())
    sig = tmp_path / "model.sig"
    sig.write_text(json.dumps(fake_bundle()), encoding="utf-8")
    for extra in ([], ["--identity", "me@example.com"], ["--public-key", "a", "--identity", "x"]):
        code, _, err = run(capsys, "verify-signature", str(model), *extra)
        assert code == EXIT_USAGE and ("exactly one of" in err or "issuer" in err)
    code, _, err = run(capsys, "verify-signature", str(model), "--public-key", "none.pub")
    assert code == EXIT_USAGE and "no such file" in err
    code, _, err = run(capsys, "verify-signature", str(tmp_path / "gone"), "--public-key", "k")
    assert code == EXIT_USAGE and "no such file or directory" in err


# ---------------------------------------------------------------------------------------------
# The policy table.


def test_the_policy_signature_table_is_validated(tmp_path: Path):
    def load(body: str):
        return load_policy(write_policy(tmp_path, body))

    policy = load('public-key = "keys/p.pub"\nrequire = true\n')
    assert policy.signature.require and policy.signature.trust.kind == signing.KEY
    assert policy.signature.trust.public_key == tmp_path.resolve() / "keys" / "p.pub"
    sigstore = load('identity = "a@b.c"\nissuer = "https://accounts.google.com"\nstaging = true\n')
    assert sigstore.signature.trust.kind == signing.SIGSTORE and sigstore.signature.trust.staging
    assert load('certificate-chain = ["ca.pem"]\n').signature.trust.kind == signing.CERTIFICATE
    assert load("ca-roots = true\n").signature.trust.ca_roots
    for body, fragment in (
        ("require = true\n", "exactly one of"),
        ('public-key = "a"\nidentity = "x"\nissuer = "y"\n', "exactly one of"),
        ('identity = "x"\n', "issuer"),
        ('public-key = "a"\nstaging = true\n', "only apply to a Sigstore identity"),
        ('public-kee = "a"\n', "did you mean 'public-key'"),
        ("public-key = 3\n", "non-empty string"),
        ("certificate-chain = []\n", "at least one"),
        ('ca-roots = true\npublic-key = "a"\n', "exactly one of"),
        ('ca-roots = "yes"\n', "true or false"),
    ):
        with pytest.raises(PolicyError, match=fragment):
            load(body)


def test_the_effective_policy_keeps_the_signature_table(tmp_path: Path):
    policy = load_policy(write_policy(tmp_path, 'public-key = "p.pub"\nrequire = true\n'))
    text = effective_toml(policy)
    assert "[policy.signature]" in text and "p.pub" in text
    again = tmp_path / "again.toml"
    again.write_text(text, encoding="utf-8")
    assert load_policy(again).signature == policy.signature


# ---------------------------------------------------------------------------------------------
# Real signatures (the extra is required from here on).


def need_signing() -> None:
    """Skip without the extra, unless CI says it must be installed (HOLUP_REQUIRE_SIGNING)."""
    if os.environ.get("HOLUP_REQUIRE_SIGNING"):
        import cryptography  # noqa: F401
        import model_signing  # noqa: F401
    else:
        pytest.importorskip("model_signing")
        pytest.importorskip("cryptography")


@pytest.fixture
def lib():
    need_signing()
    import model_signing

    return model_signing


class Keys:
    """A key pair on disk, generated for the test."""

    def __init__(self, directory: Path, name: str) -> None:
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric import ec

        self.key = ec.generate_private_key(ec.SECP256R1())
        self.private = directory / f"{name}.priv"
        self.public = directory / f"{name}.pub"
        self.private.write_bytes(
            self.key.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.PKCS8,
                serialization.NoEncryption(),
            )
        )
        self.public.write_bytes(
            self.key.public_key().public_bytes(
                serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
            )
        )


@pytest.fixture
def keys(lib, tmp_path: Path) -> Keys:
    return Keys(tmp_path, "signer")


def sign(lib, keys: Keys, model: Path, signature: Path, **hashing) -> Path:
    config = lib.signing.Config().use_elliptic_key_signer(private_key=keys.private)
    if hashing:
        config.set_hashing_config(lib.hashing.Config().use_shard_serialization(**hashing))
    config.sign(model, signature)
    return signature


def flip_a_byte(path: Path, where: int = -5) -> None:
    data = bytearray(path.read_bytes())
    data[where] ^= 0x01
    path.write_bytes(bytes(data))


@pytest.fixture
def signed_file(lib, keys: Keys, tmp_path: Path) -> Path:
    """models/m.gguf, signed on its own, with models/model.sig beside it."""
    folder = tmp_path / "models"
    folder.mkdir()
    model = folder / "m.gguf"
    model.write_bytes(model_bytes("signed"))
    sign(lib, keys, model, folder / "model.sig")
    return model


@pytest.fixture
def signed_dir(lib, keys: Keys, tmp_path: Path) -> Path:
    """repo/ with two GGUF files and a README, signed as a directory, model.sig inside."""
    folder = tmp_path / "repo"
    folder.mkdir()
    (folder / "a.gguf").write_bytes(model_bytes("a"))
    (folder / "b.gguf").write_bytes(model_bytes("b"))
    (folder / "README.md").write_text("a model\n", encoding="utf-8")
    sign(lib, keys, folder, folder / "model.sig")
    return folder


def verify(capsys, path: Path, keys: Keys, *extra: str, fmt: str = "json"):
    code, out, err = run(
        capsys, "verify-signature", str(path), "--public-key", str(keys.public), "--format", fmt,
        *extra,
    )  # fmt: skip
    return code, (json.loads(out) if fmt == "json" and out else out), err


def test_a_signed_file_verifies_and_says_who_signed_and_what_it_covers(
    signed_file: Path, keys: Keys, capsys
):
    code, report, _ = verify(capsys, signed_file, keys)
    assert code == EXIT_OK and report["status"] == "valid" and report["method"] == "public key"
    assert report["signer"].startswith("public key sha256:") and report["covers"] == ["m.gguf"]
    import hashlib

    digest = hashlib.sha256(signed_file.read_bytes()).hexdigest()
    assert report["resources"] == [{"name": "m.gguf", "algorithm": "sha256", "digest": digest}]
    code, text, _ = verify(capsys, signed_file, keys, fmt="text")
    assert code == EXIT_OK and text.startswith("valid ")
    assert "signed by public key sha256:" in text and f"sha256:{digest}  m.gguf" in text


def test_the_signature_file_is_found_beside_the_model_by_its_conventional_name(
    signed_file: Path, keys: Keys, capsys
):
    assert signing.find_signature(signed_file) == signed_file.parent / "model.sig"
    other = signed_file.parent / "renamed.sig"
    (signed_file.parent / "model.sig").rename(other)
    assert signing.find_signature(signed_file) is None
    code, _, err = verify(capsys, signed_file, keys)
    assert code == EXIT_USAGE and "no signature file found" in err
    code, report, _ = verify(capsys, signed_file, keys, "--signature", str(other))
    assert code == EXIT_OK and report["status"] == "valid"


def test_a_signed_directory_verifies_as_a_whole_and_by_one_file(
    signed_dir: Path, keys: Keys, capsys
):
    code, report, _ = verify(capsys, signed_dir, keys)
    assert code == EXIT_OK and report["covers"] == ["README.md", "a.gguf", "b.gguf"]
    code, report, _ = verify(capsys, signed_dir / "a.gguf", keys)
    assert code == EXIT_OK and report["status"] == "valid"


def test_one_flipped_byte_in_the_model_fails_verification(signed_file: Path, keys: Keys, capsys):
    flip_a_byte(signed_file)
    code, report, _ = verify(capsys, signed_file, keys)
    assert code == EXIT_FINDINGS and report["status"] == "mismatch"
    assert "Hash mismatch for 'm.gguf'" in report["detail"] and "Digest(" not in report["detail"]
    assert report["signer"] is None and report["claimed_signer"].startswith("public key")
    code, text, _ = verify(capsys, signed_file, keys, fmt="text")
    assert "the signature verifies (signed by public key sha256:" in text


def test_one_flipped_byte_in_a_signed_directory_fails_verification(
    signed_dir: Path, keys: Keys, capsys
):
    flip_a_byte(signed_dir / "b.gguf")
    code, report, _ = verify(capsys, signed_dir, keys)
    assert code == EXIT_FINDINGS and report["status"] == "mismatch"
    assert "'b.gguf'" in report["detail"] and "'a.gguf'" not in report["detail"]


def test_a_file_added_to_a_signed_directory_fails_verification(
    signed_dir: Path, keys: Keys, capsys
):
    (signed_dir / "extra.gguf").write_bytes(model_bytes("extra"))
    code, report, _ = verify(capsys, signed_dir, keys)
    assert code == EXIT_FINDINGS and "extra.gguf" in report["detail"]
    code, report, _ = verify(capsys, signed_dir / "extra.gguf", keys)
    assert code == EXIT_FINDINGS and report["status"] == "not-covered"
    assert "not extra.gguf" in report["detail"]


def test_a_file_the_signature_does_not_name_is_not_covered(signed_file: Path, keys: Keys, capsys):
    stranger = signed_file.parent / "other.gguf"
    stranger.write_bytes(model_bytes("other"))
    code, report, _ = verify(capsys, stranger, keys)  # a single-file signature for m.gguf
    assert code == EXIT_FINDINGS and report["status"] == "mismatch"
    assert "the signature was made for m.gguf" in report["detail"]


def test_a_tampered_signature_does_not_verify(signed_file: Path, keys: Keys, capsys):
    sig = signed_file.parent / "model.sig"
    document = json.loads(sig.read_text(encoding="utf-8"))
    value = document["dsseEnvelope"]["signatures"][0]["sig"]
    document["dsseEnvelope"]["signatures"][0]["sig"] = ("A" if value[8] != "A" else "B").join(
        [value[:8], value[9:]]
    )
    sig.write_text(json.dumps(document), encoding="utf-8")
    code, report, _ = verify(capsys, signed_file, keys)
    assert code == EXIT_FINDINGS and report["status"] == "invalid"
    assert report["signer"] is None and "altered, or made with another key" in report["detail"]


def test_a_tampered_payload_does_not_verify(signed_file: Path, keys: Keys, capsys):
    """Editing the signed statement (here: the digest it lists) breaks the signature."""
    sig = signed_file.parent / "model.sig"
    document = json.loads(sig.read_text(encoding="utf-8"))
    payload = base64.b64decode(document["dsseEnvelope"]["payload"]).decode()
    digest = json.loads(payload)["predicate"]["resources"][0]["digest"]
    forged = payload.replace(digest, "0" * 64)
    document["dsseEnvelope"]["payload"] = base64.b64encode(forged.encode()).decode()
    sig.write_text(json.dumps(document), encoding="utf-8")
    code, report, _ = verify(capsys, signed_file, keys)
    assert code == EXIT_FINDINGS and report["status"] == "invalid"


def test_a_signature_made_with_another_key_does_not_verify(
    signed_file: Path, keys: Keys, tmp_path: Path, capsys
):
    other = Keys(tmp_path, "other")
    code, report, _ = verify(capsys, signed_file, other)
    assert code == EXIT_FINDINGS and report["status"] == "invalid"
    assert "Key mismatch" in report["detail"] and report["signer"] is None


def test_a_key_that_cannot_be_used_is_an_error_not_a_verdict(
    signed_file: Path, keys: Keys, tmp_path: Path, capsys
):
    junk = tmp_path / "junk.pub"
    junk.write_text("not a key", encoding="utf-8")
    code, _, err = run(capsys, "verify-signature", str(signed_file), "--public-key", str(junk))
    assert code == EXIT_USAGE and "cannot use the public key given" in err


@pytest.mark.parametrize(
    "hashing",
    [
        {"hashing_algorithm": "sha256", "shard_size": 40},
        {"hashing_algorithm": "blake2", "shard_size": 64},
        {"hashing_algorithm": "blake3"},
    ],
)
def test_other_hash_algorithms_and_shards_verify(
    lib, signed_file: Path, keys: Keys, capsys, hashing: dict
):
    sig = sign(lib, keys, signed_file, signed_file.parent / "model.sig", **hashing)
    code, report, _ = verify(capsys, signed_file, keys, "--signature", str(sig))
    assert code == EXIT_OK and report["covers"] == ["m.gguf"]
    flip_a_byte(signed_file)
    code, report, _ = verify(capsys, signed_file, keys, "--signature", str(sig))
    assert code == EXIT_FINDINGS and report["status"] == "mismatch"


def make_chain(directory: Path, label: str):
    """A CA and a code-signing leaf for release@example.com. Returns the paths."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    now = datetime.datetime.now(datetime.UTC)

    def name(common: str) -> x509.Name:
        return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, common)])

    def usage(**on: bool) -> x509.KeyUsage:
        flags = dict.fromkeys(
            (
                "digital_signature",
                "content_commitment",
                "key_encipherment",
                "data_encipherment",
                "key_agreement",
                "key_cert_sign",
                "crl_sign",
                "encipher_only",
                "decipher_only",
            ),
            False,
        )
        return x509.KeyUsage(**{**flags, **on})

    ca_key = ec.generate_private_key(ec.SECP256R1())
    ca = (
        x509.CertificateBuilder()
        .subject_name(name(f"{label} ca"))
        .issuer_name(name(f"{label} ca"))
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=30))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(usage(key_cert_sign=True, crl_sign=True), critical=True)
        .sign(ca_key, hashes.SHA256())
    )
    leaf_key = ec.generate_private_key(ec.SECP256R1())
    leaf = (
        x509.CertificateBuilder()
        .subject_name(name(f"{label} signer"))
        .issuer_name(ca.subject)
        .public_key(leaf_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=30))
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(usage(digital_signature=True), critical=True)
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.CODE_SIGNING]), critical=False)
        .add_extension(
            x509.SubjectAlternativeName([x509.RFC822Name("release@example.com")]), critical=False
        )
        .sign(ca_key, hashes.SHA256())
    )
    pem = serialization.Encoding.PEM
    paths = {n: directory / f"{label}-{n}.pem" for n in ("ca", "leaf", "leaf-key")}
    paths["ca"].write_bytes(ca.public_bytes(pem))
    paths["leaf"].write_bytes(leaf.public_bytes(pem))
    paths["leaf-key"].write_bytes(
        leaf_key.private_bytes(pem, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    )
    return paths


def test_a_certificate_signature_verifies_against_the_trusted_ca(
    lib, signed_file: Path, tmp_path: Path, capsys
):
    chain = make_chain(tmp_path, "good")
    sig = signed_file.parent / "cert.sig"
    lib.signing.Config().use_certificate_signer(
        private_key=chain["leaf-key"],
        signing_certificate=chain["leaf"],
        certificate_chain=[chain["ca"]],
    ).sign(signed_file, sig)
    args = ("verify-signature", str(signed_file), "--signature", str(sig), "--format", "json")
    code, out, _ = run(capsys, *args, "--certificate-chain", str(chain["ca"]))
    report = json.loads(out)
    assert code == EXIT_OK and report["status"] == "valid" and report["method"] == "certificate"
    assert report["signer"] == "release@example.com"
    stranger = make_chain(tmp_path, "other")
    code, out, _ = run(capsys, *args, "--certificate-chain", str(stranger["ca"]))
    report = json.loads(out)
    assert code == EXIT_FINDINGS and report["status"] == "invalid"
    assert report["signer"] is None and report["claimed_signer"] == "release@example.com"


def test_sigstore_verification_passes_the_expected_identity_to_the_library(
    lib, signed_file: Path, monkeypatch: pytest.MonkeyPatch, capsys
):
    """Sigstore needs the network for its trust root, so the library's verifier is replaced."""
    seen: dict = {}

    class Refuses:
        def verify(self, signature):
            raise ValueError("certificate identity does not match")

    def use_sigstore_verifier(self, **kwargs):
        seen.update(kwargs)
        self._uses_sigstore = False
        self._verifier = Refuses()
        return self

    monkeypatch.setattr(lib.verifying.Config, "use_sigstore_verifier", use_sigstore_verifier)
    code, out, err = run(
        capsys,
        *("verify-signature", str(signed_file), "--format", "json"),
        *("--identity", "me@example.com", "--issuer", "https://accounts.google.com"),
        "--staging",
    )
    report = json.loads(out)
    assert code == EXIT_FINDINGS and report["status"] == "invalid"
    assert "identity does not match" in report["detail"]
    assert seen == {
        "identity": "me@example.com",
        "oidc_issuer": "https://accounts.google.com",
        "use_staging": True,
        "trust_config": None,
    }
    assert "fetches the Sigstore trust root over the network" in err


# ---------------------------------------------------------------------------------------------
# The scan check.


def test_a_scan_reports_a_valid_signature_as_info(signed_file: Path, keys: Keys, capsys):
    policy = write_policy(signed_file.parent, f'public-key = "{keys.public.as_posix()}"\n')
    code, findings = scan(capsys, "--policy", policy, str(signed_file))
    assert code == EXIT_OK and [f["rule_id"] for f in findings] == ["HU811"]
    assert (
        findings[0]["severity"] == "info"
        and "signed by public key sha256:" in findings[0]["message"]
    )


def test_a_scan_fails_a_file_changed_after_signing(signed_file: Path, keys: Keys, capsys):
    policy = write_policy(signed_file.parent, f'public-key = "{keys.public.as_posix()}"\n')
    flip_a_byte(signed_file)
    code, findings = scan(capsys, "--policy", policy, str(signed_file))
    assert code == EXIT_FINDINGS and [f["rule_id"] for f in findings] == ["HU813"]
    assert findings[0]["severity"] == "critical"


def test_a_scan_fails_a_signature_from_the_wrong_key(
    signed_file: Path, keys: Keys, tmp_path: Path, capsys
):
    other = Keys(tmp_path, "other")
    policy = write_policy(signed_file.parent, f'public-key = "{other.public.as_posix()}"\n')
    code, findings = scan(capsys, "--policy", policy, str(signed_file))
    assert code == EXIT_FINDINGS and [f["rule_id"] for f in findings] == ["HU812"]
    assert findings[0]["severity"] == "critical"


def test_a_scan_fails_a_damaged_signature(signed_file: Path, keys: Keys, capsys):
    sig = signed_file.parent / "model.sig"
    document = json.loads(sig.read_text(encoding="utf-8"))
    value = document["dsseEnvelope"]["signatures"][0]["sig"]
    document["dsseEnvelope"]["signatures"][0]["sig"] = value[:-6] + "AAAAAA"
    sig.write_text(json.dumps(document), encoding="utf-8")
    policy = write_policy(signed_file.parent, f'public-key = "{keys.public.as_posix()}"\n')
    code, findings = scan(capsys, "--policy", policy, str(signed_file))
    assert code == EXIT_FINDINGS and [f["rule_id"] for f in findings] == ["HU812"]


def test_a_signed_directory_is_checked_once_and_each_file_gets_a_finding(
    signed_dir: Path, keys: Keys, capsys, monkeypatch: pytest.MonkeyPatch
):
    runs: list[Path] = []
    real = signing._run

    def counting(config, target, *rest):
        runs.append(target)
        return real(config, target, *rest)

    monkeypatch.setattr(signing, "_run", counting)
    policy = write_policy(signed_dir.parent, f'public-key = "{keys.public.as_posix()}"\n')
    code, findings = scan(capsys, "--policy", policy, str(signed_dir))
    assert code == EXIT_OK and [f["rule_id"] for f in findings] == ["HU811", "HU811"]
    assert len(runs) == 1


def test_a_changed_file_in_a_signed_directory_is_blamed_on_that_file(
    signed_dir: Path, keys: Keys, capsys
):
    flip_a_byte(signed_dir / "b.gguf")
    policy = write_policy(signed_dir.parent, f'public-key = "{keys.public.as_posix()}"\n')
    code, out, _ = run(capsys, "scan", "--format", "json", "--policy", policy, str(signed_dir))
    by_file = {
        Path(f["path"]).name: [x["rule_id"] for x in f["findings"] if x["category"] == "signature"]
        for f in json.loads(out)["files"]
    }
    assert code == EXIT_FINDINGS
    assert by_file == {"a.gguf": ["HU814"], "b.gguf": ["HU813"]}


def test_a_file_missing_from_the_signed_set_is_high(signed_dir: Path, keys: Keys, capsys):
    (signed_dir / "late.gguf").write_bytes(model_bytes("late"))
    policy = write_policy(signed_dir.parent, f'public-key = "{keys.public.as_posix()}"\n')
    code, findings = scan(capsys, "--policy", policy, str(signed_dir / "late.gguf"))
    assert code == EXIT_FINDINGS and [f["rule_id"] for f in findings] == ["HU814"]
    assert findings[0]["severity"] == "high"


def test_signature_findings_follow_policy_severities_and_ignore_rules(
    signed_file: Path, keys: Keys, capsys
):
    flip_a_byte(signed_file)
    folder = signed_file.parent
    (folder / "holup.toml").write_text(
        f'[policy.signature]\npublic-key = "{keys.public.as_posix()}"\n'
        '[policy.severity]\nHU813 = "low"\n',
        encoding="utf-8",
    )
    code, findings = scan(capsys, "--policy", str(folder / "holup.toml"), str(signed_file))
    assert code == EXIT_OK and findings[0]["severity"] == "low"


def test_the_python_api_reports_signature_findings(signed_file: Path, keys: Keys):
    policy = write_policy(signed_file.parent, f'public-key = "{keys.public.as_posix()}"\n')
    report = holup.check(signed_file, policy=policy)
    assert report.ok
    assert {f.rule_id for f in report.findings} == {"HU811"}
    flip_a_byte(signed_file)
    assert not holup.check(signed_file, policy=policy).ok


def test_a_required_signature_is_satisfied_by_a_valid_one(signed_file: Path, keys: Keys, capsys):
    policy = write_policy(
        signed_file.parent, f'public-key = "{keys.public.as_posix()}"\nrequire = true\n'
    )
    code, findings = scan(capsys, "--policy", policy, str(signed_file))
    assert code == EXIT_OK and [f["rule_id"] for f in findings] == ["HU811"]
    unsigned = signed_file.parent / "sub" / "u.gguf"
    unsigned.parent.mkdir()
    unsigned.write_bytes(model_bytes("unsigned"))
    code, findings = scan(capsys, "--policy", policy, str(unsigned))
    assert code == EXIT_FINDINGS and [f["rule_id"] for f in findings] == ["HU816"]


def test_a_signature_is_found_by_the_model_name_or_by_the_conventional_name(
    signed_file: Path, keys: Keys, tmp_path: Path, capsys
):
    """IBM's GGUF repositories ship NAME.sig beside each NAME.gguf; the docs use model.sig."""
    folder = signed_file.parent
    assert signing.signature_names(signed_file) == ["m.sig", "model.sig"]
    assert signing.signature_names(folder) == ["model.sig"]
    assert signing.find_signature(signed_file) == folder / "model.sig"
    (folder / "model.sig").rename(folder / "m.sig")
    assert signing.find_signature(signed_file) == folder / "m.sig"
    (folder / "model.sig").write_text("a directory signature that is not for this file")
    assert signing.find_signature(signed_file) == folder / "m.sig"  # the closer match wins
    policy = write_policy(folder, f'public-key = "{keys.public.as_posix()}"\n')
    code, findings = scan(capsys, "--policy", policy, str(signed_file))
    assert code == EXIT_OK and [f["rule_id"] for f in findings] == ["HU811"]


def test_the_ca_roots_do_not_vouch_for_a_private_ca(lib, signed_file: Path, tmp_path: Path, capsys):
    chain = make_chain(tmp_path, "private")
    sig = signed_file.parent / "cert.sig"
    lib.signing.Config().use_certificate_signer(
        private_key=chain["leaf-key"],
        signing_certificate=chain["leaf"],
        certificate_chain=[chain["ca"]],
    ).sign(signed_file, sig)
    code, out, _ = run(
        capsys,
        *("verify-signature", str(signed_file), "--signature", str(sig), "--ca-roots"),
        *("--format", "json"),
    )
    report = json.loads(out)
    assert code == EXIT_FINDINGS and report["status"] == "invalid"
    assert report["checked_against"] == "the CA roots that ship with certifi"


@pytest.mark.parametrize("raw", [bytes(range(32)), b"it's a \"quote\" \\ and ' more", bytes(32)])
def test_the_librarys_digest_reprs_become_algorithm_and_hex(raw: bytes):
    """Version 1.1 formats digests as Python reprs inside a list repr; bytes with quotes change
    which quote repr() uses."""

    def digest(value: bytes) -> str:
        return f"Digest(algorithm='sha256', digest_value={value!r})"

    other = raw[::-1] or b"x"
    item = f"Hash mismatch for 'a.gguf': Expected '{digest(raw)}', Actual '{digest(other)}'"
    found = signing._differences(f"Signature mismatch: {[item, 'Extra files found']!r}")
    assert found == [
        f"Hash mismatch for 'a.gguf': Expected 'sha256:{raw.hex()}', Actual 'sha256:{other.hex()}'",
        "Extra files found",
    ]

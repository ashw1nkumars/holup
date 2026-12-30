"""Rules for OpenSSF model signing signatures (see `holup.signing`).

They fire only for local files that have a signature file beside them, or when the policy says a
signature is required, so they are not part of `CHECKS`.
"""

from holup.findings import Rule, Severity

CAT = "signature"

VERIFIED = Rule(
    "HU811",
    "File matches a valid signature",
    Severity.INFO,
    CAT,
    "The signature file next to this model verified against the key, certificate or Sigstore "
    "identity the policy names, and its digest for this file matches the bytes on disk. The "
    "finding says who signed and what else the signature covers. It proves the file is what "
    "that signer signed; it does not say the signer is trustworthy or that the model is safe.",
)
INVALID = Rule(
    "HU812",
    "Signature does not verify",
    Severity.CRITICAL,
    CAT,
    "A signature sits next to the model, but it was not made by the key, certificate chain or "
    "Sigstore identity the policy trusts, or it has been altered. Either the file was signed by "
    "someone else, or it was changed after signing. Do not treat the model as signed.",
)
CONTENT_DIFFERS = Rule(
    "HU813",
    "File differs from what was signed",
    Severity.CRITICAL,
    CAT,
    "The signature is genuine, but the SHA-256 (or other digest it records) of this file is "
    "not the one that was signed. The file was modified after signing, replaced, or truncated "
    "in transfer. This is the case signing exists to catch.",
)
NOT_COVERED = Rule(
    "HU814",
    "Signature does not match the signed model as a whole",
    Severity.HIGH,
    CAT,
    "The signature does not list this file, or it covers a directory and other files in it "
    "were changed, removed or added. A signature over a directory vouches for the exact set of "
    "files it listed; a model assembled from a different set is not what was signed.",
)
UNVERIFIED = Rule(
    "HU815",
    "Signature present but not checked",
    Severity.LOW,
    CAT,
    "A model-signing signature is next to the file, but holup was given no key, certificate "
    "or Sigstore identity to check it against, so nothing vouches for what it claims. Name the "
    "signer in the policy (`[policy.signature]`) or run `holup verify-signature`.",
)
MISSING = Rule(
    "HU816",
    "Required signature is missing",
    Severity.HIGH,
    CAT,
    "The policy requires a signature (`signature.require`) and there is no `NAME.sig` or "
    "`model.sig` next to this file. A file without a signature cannot be tied to a publisher.",
)
UNREADABLE = Rule(
    "HU817",
    "Signature file cannot be read",
    Severity.MEDIUM,
    CAT,
    "A signature file (`NAME.sig` or `model.sig`) is next to the model but it is not a "
    "model-signing signature holup can read (not a Sigstore bundle, an unsupported predicate "
    "version, or damaged). It was "
    "ignored, so the model is effectively unsigned.",
)

RULES = (VERIFIED, INVALID, CONTENT_DIFFERS, NOT_COVERED, UNVERIFIED, MISSING, UNREADABLE)

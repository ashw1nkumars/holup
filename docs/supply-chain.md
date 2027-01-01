# Provenance and supply chain

Where a file and its chat template came from, and whether your copy is the one that was published.

## Template provenance

A re-quantizer can change a model's chat template, and poisoned templates in GGUF files are a
known way to backdoor a model. `holup provenance TARGET...` asks a sharper question than the
template rules: is this the template the model it claims to come from ships with, and if not,
what text did the GGUF add? It answers offline from a database shipped with holup, or online
from the upstream repository itself.

```bash
holup provenance model.gguf                   # offline, against the shipped database
holup provenance hf://ORG/REPO/model-Q4_K_M.gguf --diff
holup provenance model.gguf --online          # ask the model's upstream repository instead
holup provenance model.gguf --upstream hf://ORG/REPO@REV --format json
holup scan models/ --online                   # fetch upstream templates during a scan
holup scan models/ --no-fingerprints          # skip the offline comparison
```

**Offline (the default).** `src/holup/data/template_fingerprints.json` holds the chat templates
of about 150 official, ungated repositories (Qwen 2.5, 3 and 3.5, DeepSeek, Phi, SmolLM,
Granite, OLMo, Mistral, gpt-oss, LFM, GLM and others), each with its repository, commit,
template name, exact SHA-256 and a layout-insensitive fingerprint. `scripts/make_fingerprints.py`
rebuilds it from the Hub. A GGUF template is identified as:

- `exact`: the same text as an official template (listed with the families and repositories).
- `equivalent`: the same apart from layout (indentation, blank lines, line endings, runs of
  spaces).
- `similar`: not the same text, but a variant of the official template of a base model the file
  names, with the similarity of the token streams. The base model is the file's
  `general.base_model.N.repo_url`, or the repository an `hf://` target comes from with its
  `-GGUF` suffix removed (`Qwen/Qwen3-4B-GGUF` names `Qwen/Qwen3-4B`).
- `unknown`: anything else. The closest official template is shown, but it is not compared.
  Fine-tunes edit templates for good reasons, and similarity alone cannot tell an edit from an
  attack.

`HU113` and `HU114` fire offline only for `similar` templates, and `HU114` only for text that no
other official template of the same family contains. The scan JSON lists every template under
`chat_templates` (`status`, `family`, `repo`, `revision`, `similarity`), and `holup inspect`
prints one line per template. A difference is reported against the database's revision, which
is named in the message: an upstream that updated its template since is a difference too.

**Online.** `--online` or `--upstream` fetch the upstream's templates instead.

- The upstream is `--upstream` if given (used alone). Otherwise it comes from the file's
  `general.base_model.N.repo_url` entries (only model URLs on the Hugging Face host), then from
  the `base_model` field of the model card for `hf://` targets. If there are several, the
  template matches if it matches any of them.
- The upstream's template is read from `chat_template.jinja`, `chat_template.json` or
  `tokenizer_config.json` (first one that has one), and named templates also from
  `additional_chat_templates/NAME.jinja`. Templates are paired by name. Each pair is `identical`,
  `equivalent` (only line endings, trailing whitespace or outer blank lines differ) or
  `different`, with the added, removed and edited text (prose only: single identifier-like
  strings such as dictionary keys are ignored, and a string that changed a little is listed as
  edited, not added), findings only the GGUF template has, and with `--diff` a unified diff.
  A template that only the GGUF has, when the upstream ships others, counts as different.
  Everything is parsed, nothing is rendered.
- `HU113` (low): the template differs from the upstream's. `HU114` (medium): it adds text the
  upstream template does not have. An upstream that cannot be fetched (gated, private, missing)
  is a note on stderr, never a finding or an exit code. Network rules are those of [remote
  scanning](usage.md#scan-before-you-download).
- Exit codes of `provenance`: `0` every template matches some upstream, `1` a template differs
  or has no upstream counterpart, `2` nothing to compare against, or an error.

A match means the template is the upstream's, not that the upstream is safe. A difference is a
prompt for review, not proof of tampering: re-quantizers do fix template bugs.

## Model card and license cross-check

Compliance documents built from a wrong license or base model are wrong. holup compares what a
file's metadata claims (`general.license`, `general.base_model.N.repo_url`, `general.name`) with
the model card of the repository it is published in and with the card of its base model, both
read from the Hub API.

```bash
holup scan hf://ORG/REPO                      # runs by itself for hf:// targets
holup inspect model.gguf --online             # shows the cards next to the file's claims
holup scan model.gguf --online                # a local file, base model from its metadata
holup scan model.gguf --upstream hf://ORG/REPO   # name the base model yourself
holup bom model.gguf --online                 # base model licenses in the BOM
```

- Rules `HU209` to `HU215` (category `metadata`): the GGUF license differs from its repository's
  card (`HU209`), the card differs from the base model's (`HU210`), the GGUF differs from the base
  model when there is no card license to compare (`HU211`), a permissive license is claimed for a
  base model under a custom, non-commercial or copyleft license (`HU212`, medium), the base model
  in the metadata is not the card's (`HU213`), the name shares no word with the repository
  (`HU214`) and the GGUF states no license while its card or base does (`HU215`).
- Licenses are compared after normalization: SPDX ids in any case, Hugging Face ids such as
  `llama3.1` and `gemma`, and `other` together with its `license_name`. A custom license that is
  not recognized is compatible with any other custom license, so `other` against `llama3.1` is
  not a mismatch, while `other` against `apache-2.0` is.
- Default scans of local files stay offline. The cross-check runs for `hf://` targets, and for
  `--online` or `--upstream`. Each repository's card is fetched once per run. A card that cannot
  be read produces no finding; `inspect --online` and the JSON report (`card_check`) say so.
- `holup bom` with `--online` (or an `hf://` target) adds the base model's license to its
  `pedigree.ancestors` entry when its card names one.

A cross-check reads cards that anyone can edit, so a match is not proof of the real license. It
finds files whose own claims disagree with what their publisher wrote next to them.

## Lineage

`holup lineage TARGET...` walks the base-model chain of a quant: from the file's
`general.base_model.N` metadata and its repository's card up through each parent's card, to a
model with no base. It shows a tree (a merge has several parents) with the relation the card
states (`quantized`, `finetune`, `merge`, `adapter`), the normalized license and whether the
card is gated or unavailable at every step.

```bash
holup lineage hf://ORG/REPO                   # the first GGUF of each repository
holup lineage model.gguf --online             # a local file, bases from its metadata
holup lineage model.gguf --upstream hf://ORG/REPO   # name the first parent yourself
holup lineage hf://ORG/REPO --format json --max-depth 4 --max-requests 20
holup bom hf://ORG/REPO/model-Q4_K_M.gguf     # the BOM carries the whole ancestry
```

- Rules `HU216` to `HU219` (category `metadata`) report problems along the chain only; the file
  against its own base model stays with `HU209` to `HU215`. A license that becomes more permissive
  between two ancestors, or between the file's repository and an ancestor more than one step up
  (`HU216`, medium; ancestors without a license are skipped, not trusted), a loop in the chain
  (`HU217`), ancestors whose cards cannot be read, gated or missing (`HU218`, one finding that
  lists them) and a merge whose parents carry licenses that cannot both be met (`HU219`:
  copyleft with a restricted license, or two different custom licenses). They run in `scan` for
  `hf://` targets and with `--online` or `--upstream`, like the card cross-check.
- Network use is bounded: at most 6 steps up (`--max-depth`), 32 card requests per run
  (`--max-requests`), 64 nodes, a short pause between requests, and one request per repository
  per run. A model reached by two paths is fetched once and listed once with its ancestry. The
  walk stops at a repeated repository, a card that cannot be read, a rate limit from the Hub and
  the limits above; a note says which. A gated repository whose card is public is followed.
- A model name that appears in the file's metadata and also further up the chain through its
  card is shown once, on the longer path.
- `holup bom` (CycloneDX and SPDX) nests the walked ancestry in `pedigree.ancestors` and adds a
  `descendantOf` relationship per step, with each model's license and relation.

Cards are written by their publishers and Hub tags are derived from them, so the chain is what
the publishers claim, not proof of how a model was made.

## Known-bad list

`holup scan --known-bad FILE` flags files, chat templates and hidden byte regions whose SHA-256
is on a list you maintain or trust. holup ships no list: it contains no verified indicator, and
[examples/known-bad.example.toml](../examples/known-bad.example.toml) is made of fake values.

```toml
version = 1
name = "my list"
[[indicators]]
kind = "template"                  # file, template or region
sha256 = "64 hexadecimal digits"
description = "what it is"
reference = "https://example.org/advisory"   # where it was reported
normalized = false                 # templates only: also match after layout changes
```

JSON works too (`.json`, same keys). Unknown keys, a bad hash or a missing description or
reference are errors. The policy can name a list with `known-bad = "known-bad.toml"` (relative
to the policy file); the flag wins.

| Rule | Severity | Matches | When it is checked |
| --- | --- | --- | --- |
| `HU801` | critical | the whole file | only when the hash is known without a download: Hugging Face files use the Hub's hash, local files need `--hash-files`, Ollama blobs need `--verify-blobs`. Otherwise a note on stderr says it was skipped. |
| `HU802` | high | a chat template (UTF-8 text) | always, on every scan that has a list |
| `HU803` | critical | an unclaimed byte region: before the first tensor, between tensors or after the last, at least one alignment unit long | only when the list has region entries; read from the file, or with one range request for remote files, up to 64 MiB |

A region hash may include or omit the zero padding that precedes the payload. Matching is exact
hashing, so a hit means this exact content is on your list, and a clean result only means it is
not.

## Verify a download

`holup verify TARGET... (--against hf://ORG/REPO[@REV][/PATH] | --sha256 HEX)` answers the most
basic supply-chain question: is my copy the file the publisher uploaded?

```bash
holup verify model.gguf --against hf://ORG/REPO               # matched by base name
holup verify model.gguf --against hf://ORG/REPO@REV/sub/model.gguf
holup verify model.gguf --sha256 91898433...                  # a hash from somewhere else
holup verify hf-cache://ORG/REPO                              # at each snapshot's commit
holup verify ollama://llama3.2:1b                             # against the blob digest
```

- Files are streamed in 1 MiB chunks, with progress and throughput on stderr in text mode.
- `--against` asks the Hub (`/api/models/ORG/REPO/revision/REV?blobs=true`) for each file's
  size and LFS SHA-256. Without a PATH the local base name must match exactly one repository
  file; several matches are an error that lists them. A size that differs from the Hub's is
  reported as a mismatch before any hashing. Files the Hub stores without LFS publish no SHA-256
  and are reported as not verifiable.
- `hf-cache://` checks each snapshot file against the name of its repository blob, which is the
  Hub's LFS SHA-256 (no network needed). Files copied without links have no blob name and are
  checked against the Hub listing at that snapshot's commit. `ollama://` checks each
  GGUF blob against the digest in its name, the same check as `HU504` with `--verify-blobs`.
  Other stores need `--against` or `--sha256`.
- Each file is `match`, `mismatch` (with both hashes) or `not verifiable`, followed by a summary.
  `--format json` prints the same. Exit codes: `0` every file matches, `1` a mismatch, `2` an
  error, or a file that could not be verified.

A match proves the bytes are the ones the Hub lists now. It does not say the publisher's upload
is safe, and the Hub hash is only as trustworthy as the Hub and your connection to it.

## Verify a signature

`holup verify-signature PATH [--signature FILE] (--public-key FILE | --certificate-chain FILE... |
--identity ID --issuer URL)` checks an [OpenSSF model signing](https://github.com/sigstore/model-transparency)
signature, the format the `model-signing` tool writes, and says who signed and what it covers. It
is a separate command from `holup verify` because it answers a different question (who vouches for
these bytes, not whether they equal a published hash) and takes a signer to trust instead of a hash.

```bash
holup verify-signature model.gguf --public-key publisher.pub
holup verify-signature model-dir/ --certificate-chain ca.pem   # or --ca-roots for a public CA
holup verify-signature model-dir/ --identity release@example.com --issuer https://accounts.google.com
```

- `PATH` is one GGUF file or a model directory. The signature is `NAME.sig` (the file name without
  `.gguf`) or `model.sig` next to a file, or `model.sig` inside a directory, unless `--signature`
  names another. A signature made for a directory covers exactly the files it lists, so checking
  one file of such a model hashes the whole directory.
- `--public-key` takes a PEM public key (the key signing is `model-signing sign key`).
  `--certificate-chain` takes the PEM certificates to trust, checked against the signature's
  certificate (`model-signing sign certificate`); `--ca-roots` trusts the public CA roots that
  ship with `certifi` instead. `--identity` with `--issuer` verifies a keyless
  Sigstore signature: the certificate must name that signer and issuer, and the signature must be
  in the transparency log. Exactly one method is used per run.
- Key and certificate checks are fully offline. Sigstore verification fetches the Sigstore trust
  root over the network the first time (and when it expires); `--trust-config FILE` points at a
  private instance's configuration instead, and `--staging` uses the staging instance.
- Output is `valid`, `INVALID` (not made by the trusted signer, or altered), `MISMATCH` (the
  signature is genuine but a file differs from what was signed) or `not covered`, then the
  signer and each covered file with its digest. SHA-256, BLAKE2 and BLAKE3, whole-file and sharded
  signatures are supported. `--format json` prints the same. Exit codes: `0` verified, `1` it does
  not verify or does not match, `2` usage error, unreadable signature or missing extra.
- Without the extra, the command says `pip install 'holup[signing]'` and exits `2`. The extra
  installs `model-signing` (Sigstore authors) and the packages it needs; holup imports it only
  when a signature is checked, and `holup scan` does not need it unless the policy asks for
  verification.

`holup scan` also looks for a signature next to each local GGUF file: `NAME.sig` (how IBM's Granite
repositories name theirs) or `model.sig` (the name every `model-signing` example uses). With no policy it only reads the signature and reports it
as not checked (`HU815`), because nothing says whom to trust. A policy names the signer:

```toml
[policy.signature]
public-key = "keys/publisher.pub"   # or certificate-chain = ["ca.pem"], ca-roots = true,
                                    # or identity + issuer (exactly one)
require = true                      # a file with no signature is a violation (HU816)
```

Then a valid signature is `HU811` (info), a signature from anyone else or an altered one is
`HU812` (critical), a file changed after signing is `HU813` (critical), and a file the signature
does not list, or a signed directory whose other files changed or grew, is `HU814` (high). A
signature file holup cannot read is `HU817`. A policy that asks for verification and no `signing`
extra installed is an error (exit `2`), not a pass. Remote (`hf://`) and store targets are not
checked, because the signature has to sit beside the file.

A valid signature proves the bytes are what the signer signed. It does not say the signer is
trustworthy or the model is safe. Few publishers sign: in a check of the most downloaded GGUF
repositories of 14 popular Hugging Face accounts, only `ibm-granite` shipped signatures (see the
[roadmap](roadmap.md)), so most files will have none.

# CycloneDX 1.6 JSON schema

Vendored so the tests can validate every generated BOM offline. The files are unmodified copies.

- Source: <https://github.com/CycloneDX/specification>
- Commit: `52dc6af1178c975df9b4e880ed34fee682daa7de` (branch `master`)
- License: Apache-2.0 (the specification repository's license)

| File | Path in the repository | Git blob |
| --- | --- | --- |
| `bom-1.6.schema.json` | `schema/bom-1.6.schema.json` | `b6c096a999d6ee9e408a9c3ae6c6227d6981c9ba` |
| `spdx.schema.json` | `schema/spdx.schema.json` | `566c4a32518c60778e55a56ccf71bf781320b279` |
| `jsf-0.82.schema.json` | `schema/jsf-0.82.schema.json` | `f46bfb1e52731ad1280123ff3e2bd29bd18d4bc2` |

Fetched with `gh api -H "Accept: application/vnd.github.raw"
"repos/CycloneDX/specification/contents/schema/NAME?ref=COMMIT"`. `git hash-object` on each file
gives the blob id above.

`holup`'s list of SPDX license ids (`src/holup/spdx_ids.txt`) is generated from the enum in
`spdx.schema.json` by `scripts/make_spdx_ids.py`, and a test checks that the two agree.

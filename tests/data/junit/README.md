# JUnit XML schema

Vendored so the tests can validate every `scan --format junit` report offline. The file is an
unmodified copy.

- Source: <https://github.com/windyroad/JUnit-Schema>, `JUnit.xsd` (the Apache Ant JUnit and
  JUnitReport result schema), commit `cfa434d4b8e102a8f55b8727b552a0063ee9044e`
- License: Apache-2.0 (the repository's `LICENSE`, repeated in the file's header)

| File | Path in the repository | Git blob |
| --- | --- | --- |
| `JUnit.xsd` | `JUnit.xsd` | `7b81dffdb58244e44f82aea757f149c82cd9bb0e` |

The schema is strict: `testsuites` carries no attributes, every `testsuite` needs `id`,
`package`, `hostname`, `timestamp`, counts and `time`, and `properties`, `system-out` and
`system-err` are required.

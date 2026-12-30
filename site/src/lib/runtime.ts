/** The pinned Python runtime the scanner runs in. Change the version and the hash together. */
export const PYODIDE_VERSION = "0.29.5";
export const PYODIDE_BASE = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full`;
export const PYODIDE_MODULE = `${PYODIDE_BASE}/pyodide.mjs`;
// sha384 of pyodide.mjs at the pinned version; also matches the npm package's file.
export const PYODIDE_INTEGRITY = "sha384-Rz62KUV65z4NpF1FvF14JmZUtlMVytKj4v6lLxOOgGRZD8rtkKXR2VuR++5m0Bbt";
/** jinja2 and markupsafe come from the same release's package set, never from PyPI. */
export const PYODIDE_PACKAGES = ["jinja2", "markupsafe"];

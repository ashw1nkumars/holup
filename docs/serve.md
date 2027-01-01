# Serve over HTTP

A small HTTP service for registries and upload pipelines.

`holup serve` runs a small HTTP service for registries and upload pipelines. It uses only the
standard library and returns the same documents as `holup scan --format json` and `--format sarif`.

```bash
holup serve --root /srv/models --token-file /run/secrets/holup-token
curl -H "Authorization: Bearer $(cat /run/secrets/holup-token)" \
     --data-binary @model.gguf "http://127.0.0.1:8080/scan/upload?name=model.gguf"
curl -H "Authorization: Bearer ..." -d '{"target": "org/model-Q4_K_M.gguf"}' http://127.0.0.1:8080/scan
```

| Endpoint | What it does |
| --- | --- |
| `POST /scan/upload?name=NAME&format=json\|sarif` | The body is the file. It is streamed to a temporary file, scanned and deleted. `Content-Length` is required. `NAME` (letters, digits, `.`, `_`, `-`) is only the name shown in the report. |
| `POST /scan` with `{"target": "...", "format": "json"}` | Scans a file under a `--root`, or with `--allow-remote` an `hf://` or `https://` target. The path shown in the report is relative to the root. |
| `GET /rules` | The rule catalog as JSON. |
| `GET /healthz` | `{"status": "ok", "version": "..."}`. Needs no token. |

A scan answers `200` with the report whether or not it has findings. The `X-Holup-Verdict` header
says `findings` when a finding reaches `--fail-on` (default `medium`, or the policy's) and `clean`
otherwise. Errors are `{"error": {"code": ..., "message": ...}}` with fixed messages: `400` bad
request, `401` bad or missing token, `403` remote target refused, `404` not a file under a root,
`411` no `Content-Length`, `413` too large, `422` could not be scanned, `503` all scan slots busy
(with `Retry-After`).

Options:

- `--host` (default `127.0.0.1`) and `--port` (default `8080`). Any other host needs an explicit
  `--host`, and holup warns when no token is set.
- `--token-file FILE` or the `HOLUP_SERVE_TOKEN` environment variable. The token is never a
  command-line value. It is compared in constant time.
- `--root DIR`, repeatable. Without one, only uploads are accepted.
- `--allow-remote` for `hf://` and `https://` targets, within the usual remote limits
  (`--max-remote-bytes`, `--max-tail-bytes`, `--timeout`).
- `--max-upload` (default 1G), `--max-concurrent` (default 2; more get `503`), `--read-timeout`
  (default 30 seconds without a byte from the client), `--upload-timeout` (default 600 seconds for
  a whole upload), `--temp-dir`.
- `--policy`, `--ignore-file`, `--known-bad`, `--fail-on` and the limit flags, as for `scan`. A
  policy or ignore file is only used when named: nothing is discovered from the working directory.

Threat model. The service reads files chosen by whoever can reach it, so it is built to be closed
by default and to fail without leaking.

- It protects against: reading local files outside the roots (paths are resolved, `..` and
  symlinks included, and must still be inside a root; every refusal looks the same, and only
  regular files are scanned, never directories); use by anyone without the token; scanning
  remote targets nobody enabled; oversize, unfinished or stalled uploads (the size is checked
  before the body is read, and `Expect: 100-continue` is answered only after the token and size
  checks); too many scans at once; temporary files that outlive a request; and error messages
  that repeat what was uploaded. holup never runs what it reads, and the scan is the same code
  as `holup scan`, so its limits on strings, arrays and remote bytes apply.
- With `--allow-remote` the server fetches whatever `hf://` or `https://` target a caller names.
  It refuses plain `http://` and URLs whose host is, or resolves to, a loopback, private or
  link-local address, and it never sends the host's Hugging Face token. That check is made
  before the fetch, so it does not stop DNS rebinding or a redirect from a public host; if that
  matters, restrict the server's egress in the network.
- It does not protect against: anyone who can reach the port when no token is set (set one, or
  keep the default loopback address); eavesdropping, since it speaks plain HTTP (put a TLS proxy
  in front when the token crosses a network); a caller who can write inside a root changing a
  file between the check and the scan (keep roots read-only, as the container example does);
  a flood of connections (the concurrency cap limits scans, not sockets, so rate limit at the
  proxy); a caller with the token using the scanner's CPU and disk for as long as the limits
  allow; or a flaw in the Python parser itself. Run it as an unprivileged user, as the image does.
- A token gives full use of the API. There are no per-user permissions, and one token is accepted.

## Run it in a container

The repository has a [Dockerfile](../Dockerfile): a pinned `python:3.12-slim` base, a non-root user,
no writable paths except `/tmp`, and a `HEALTHCHECK` on `/healthz`. No image is published; build
your own.

```bash
docker build -t holup-serve .                       # from this checkout
docker build -t holup-serve --build-arg HOLUP_VERSION=0.3.0 .   # or from PyPI
docker run --rm --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges \
  -p 127.0.0.1:8080:8080 -v /srv/models:/models:ro \
  -v /run/secrets/holup-token:/run/token:ro \
  holup-serve --root /models --token-file /run/token
```

The image listens on `0.0.0.0` inside the container, so publish the port on a loopback address
(as above) or behind a TLS proxy, and always set a token when it is reachable by others. Mount
the token file readable by uid 10001. Without `--root` the container accepts uploads only.

# holup

Weigh a GGUF model file before you load it: structure checks and chat-template analysis.

Hol up, check that file before you load it. This tool reads a
model file without executing anything and without loading tensor data, then reports what looks
wrong.

Status: early development. The command line is a stub for now.

## Development

```
uv sync
uv run ruff check && uv run ruff format --check && uv run pytest
```

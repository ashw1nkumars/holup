import argparse
from collections.abc import Sequence

from holup import __version__

EXIT_OK = 0
EXIT_FINDINGS = 1
EXIT_USAGE = 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="holup",
        description="Weigh a GGUF model file before you load it.",
    )
    parser.add_argument("--version", action="version", version=f"holup {__version__}")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    try:
        parser.parse_args(argv)
    except SystemExit as exc:
        return EXIT_OK if exc.code in (0, None) else EXIT_USAGE
    parser.print_help()
    return EXIT_OK

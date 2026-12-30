"""holup: a static inspector for GGUF model files.

The public API is lazy, so `import holup` stays cheap:

    holup.check(*targets, ...) -> Report
    holup.require_clean(*targets, ...) -> Report, or raises UnsafeModelError
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

__version__ = "0.1.0"

if TYPE_CHECKING:
    from holup.api import (
        FileResult,
        Report,
        ReportFinding,
        UnsafeModelError,
        check,
        require_clean,
    )
    from holup.findings import Severity
    from holup.policy import Policy, PolicyError, load_policy

__all__ = [
    "FileResult",
    "Policy",
    "PolicyError",
    "Report",
    "ReportFinding",
    "Severity",
    "UnsafeModelError",
    "__version__",
    "check",
    "load_policy",
    "require_clean",
]

_HOME = {
    "FileResult": "holup.api",
    "Report": "holup.api",
    "ReportFinding": "holup.api",
    "UnsafeModelError": "holup.api",
    "check": "holup.api",
    "require_clean": "holup.api",
    "Severity": "holup.findings",
    "Policy": "holup.policy",
    "PolicyError": "holup.policy",
    "load_policy": "holup.policy",
}


def __getattr__(name: str) -> Any:
    module = _HOME.get(name)
    if module is None:
        raise AttributeError(f"module 'holup' has no attribute {name!r}")
    value = getattr(import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(__all__)

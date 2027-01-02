"""Billard Analytics — signal-first kinematics and statistical benchmarking for 8-ball pool."""

from __future__ import annotations

import importlib
from types import ModuleType

__version__ = "0.1.0"

_LAZY_SUBMODULES: frozenset[str] = frozenset(
    {"ingest", "kinematics", "segmentation", "clips", "stats", "calibration", "golden"}
)

__all__ = [
    "__version__",
    "ingest",
    "kinematics",
    "segmentation",
    "clips",
    "stats",
    "calibration",
    "golden",
]


def __getattr__(name: str) -> ModuleType:
    """Lazily import submodules so lightweight imports work without heavy media deps."""
    if name in _LAZY_SUBMODULES:
        module = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

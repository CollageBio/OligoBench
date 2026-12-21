"""OligoBench -- benchmarking foundation models on biological feature discovery
for oligonucleotide design.

Three stages, run through `scripts/run_experiment.sh`:

    binding_site   locate every oligonucleotide on its target transcript; this
                   defines the located row set that the site-aware arms need.
                   NOT required by the feature-discovery experiment, which hands
                   the model the whole transcript and makes locating it part of
                   the task being measured.
    experiment     ONE parameterised modelling experiment -- the OligoGym
                   reproduction and the OligoBench baselines are two settings of
                   it, not two code paths
    llm_design     the feature-discovery arm: a model receives an oligonucleotide
                   and its target transcript and returns a feature function,
                   scored against the oligonucleotide-only baseline

Configuration lives in `config`; every other module imports from it, so the
parts cannot drift apart on the settings that define a comparison.

Submodules load on first use rather than on `import oligobench`. Between them
they pull in scikit-learn, torch and hopper, and reading a setting out of
`config` should not pay for any of that.
"""
from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

__all__ = [
    "binding_site", "config", "evaluate", "experiment", "features",
    "llm_design", "llm_registry", "rows", "site_discovery", "splits",
]

__version__ = "0.1.0"

if TYPE_CHECKING:  # for type checkers and IDEs, which cannot see __getattr__
    from . import (binding_site, config, evaluate, experiment, features,
                   llm_design, llm_registry, rows, site_discovery, splits)


def __getattr__(name: str):
    """Import a submodule on first attribute access (PEP 562)."""
    if name in __all__:
        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module          # subsequent lookups skip this hook
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted([*__all__, "__version__"])

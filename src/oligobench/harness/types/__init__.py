"""Experiment type registry with auto-discovery.

Any module in this directory that decorates a class with ``@register_type``
is picked up automatically on import — no manual registration needed.

Adding a new experiment type
-----------------------------
1. Create ``experiments/types/my_type.py``.
2. Define a class that inherits ``ExperimentType`` and decorate it::

       @register_type
       class MyExperiment(ExperimentType):
           name = "my_experiment"
           description = "..."
           steps = [StepSpec(...), ...]

That's it. The type is immediately available in ``EXPERIMENT_TYPE_REGISTRY``.
"""

from __future__ import annotations

import importlib
import pkgutil
from pathlib import Path

from oligobench.harness.types.base import ExperimentType, StepSpec

__all__ = ["ExperimentType", "StepSpec", "EXPERIMENT_TYPE_REGISTRY", "register_type"]

EXPERIMENT_TYPE_REGISTRY: dict[str, ExperimentType] = {}


def register_type(cls: type) -> type:
    """Class decorator that instantiates and registers an ExperimentType subclass."""
    instance = cls()
    if not instance.name:
        raise ValueError(f"{cls.__name__} must set a non-empty `name` class attribute.")
    EXPERIMENT_TYPE_REGISTRY[instance.name] = instance
    return cls


def _autodiscover() -> None:
    types_dir = Path(__file__).parent
    for _, module_name, _ in pkgutil.iter_modules([str(types_dir)]):
        if module_name == "base":
            continue
        importlib.import_module(f"oligobench.harness.types.{module_name}")


_autodiscover()

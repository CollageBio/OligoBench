"""Base classes for experiment types."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class StepSpec:
    """Declares one step in an experiment pipeline."""

    name: str
    description: str
    params: dict[str, dict] = field(default_factory=dict)
    required: bool = True

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "params": self.params,
            "required": self.required,
        }


class ExperimentType:
    """Base class for experiment types.

    Subclasses declare class-level attributes and are registered via
    the ``@register_type`` decorator defined in ``types/__init__.py``.

    Example::

        @register_type
        class MyExperiment(ExperimentType):
            name = "my_experiment"
            description = "What this experiment does"
            steps = [
                StepSpec("some_step", "Does something", params={
                    "param_a": {"type": "str", "default": "value", "description": "..."},
                }),
            ]
    """

    name: str = ""
    description: str = ""
    steps: list[StepSpec] = []
    required_config: list[str] = []

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "steps": [s.to_dict() for s in self.steps],
            "required_config": self.required_config,
        }

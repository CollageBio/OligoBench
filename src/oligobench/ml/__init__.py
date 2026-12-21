"""oligobench.ml — the predictors the benchmark fits.

Classical ML (scikit-learn, required):
    LinearModel, NearestNeighborsModel, RandomForestModel, GaussianProcessModel

Gradient boosting:
    XGBoostModel (required), CatBoostModel (optional: uv sync --extra catboost)

Deep learning (torch + lightning):
    MLP, CNN, OligoGymCNN, OligoBenchCNN, CausalCNN, GRU, Transformer

Metrics:
    regression_metrics, classification_metrics, per_screen_spearman

`__all__` is load-bearing: `llm_design.known_model_families` validates `--models`
against membership of it, so a family missing from this list cannot be selected
on the command line even though its class exists.

Third-party backends are imported lazily inside each model's `__init__`, so
importing this package costs scikit-learn and nothing else -- torch is paid for
only by a run that actually fits a neural family.
"""

from .base import BaseModel
from .boosting import CatBoostModel, XGBoostModel
from .classical import (
    GaussianProcessModel,
    LinearModel,
    NearestNeighborsModel,
    RandomForestModel,
)
from .metrics import classification_metrics, per_screen_spearman, regression_metrics
from .neural import (CNN, GRU, MLP, CausalCNN, OligoBenchCNN,
                     OligoGymCNN, Transformer)

__all__ = [
    # Base
    "BaseModel",
    # Classical
    "LinearModel",
    "NearestNeighborsModel",
    "RandomForestModel",
    "GaussianProcessModel",
    # Boosting
    "XGBoostModel",
    "CatBoostModel",
    # Neural
    "MLP",
    "CNN",
    "OligoGymCNN",
    "OligoBenchCNN",
    "CausalCNN",
    "GRU",
    "Transformer",
    # Metrics
    "regression_metrics",
    "classification_metrics",
    "per_screen_spearman",
]

# Registry of available model types, for introspection.
MODEL_REGISTRY: dict[str, dict] = {
    "LinearModel": {
        "class": "oligobench.ml.LinearModel",
        "tasks": ["regression", "classification"],
        "params": {
            "type": {"default": "standard", "choices": ["standard", "lasso", "ridge", "elastic_net"]},
        },
        "requires": "scikit-learn",
    },
    "NearestNeighborsModel": {
        "class": "oligobench.ml.NearestNeighborsModel",
        "tasks": ["regression", "classification"],
        "params": {
            "n_neighbors": {"default": 5, "type": "int"},
        },
        "requires": "scikit-learn",
    },
    "RandomForestModel": {
        "class": "oligobench.ml.RandomForestModel",
        "tasks": ["regression", "classification"],
        "params": {
            "n_estimators": {"default": 100, "type": "int"},
        },
        "requires": "scikit-learn",
    },
    "GaussianProcessModel": {
        "class": "oligobench.ml.GaussianProcessModel",
        "tasks": ["regression", "classification"],
        "params": {},
        "requires": "scikit-learn",
    },
    "XGBoostModel": {
        "class": "oligobench.ml.XGBoostModel",
        "tasks": ["regression", "classification"],
        "params": {
            "n_estimators": {"default": 100, "type": "int"},
            "max_depth": {"default": 3, "type": "int"},
        },
        "requires": "xgboost",
    },
    "CatBoostModel": {
        "class": "oligobench.ml.CatBoostModel",
        "tasks": ["regression", "classification"],
        "params": {
            "iterations": {"default": 100, "type": "int"},
            "depth": {"default": 6, "type": "int"},
            "learning_rate": {"default": 0.1, "type": "float"},
        },
        "requires": "catboost (uv sync --extra catboost)",
    },
    "MLP": {
        "class": "oligobench.ml.MLP",
        "tasks": ["regression", "classification"],
        "params": {
            "input_dim": {"required": True, "type": "int"},
            "output_dim": {"default": 1, "type": "int"},
            "hidden_dims": {"default": [128], "type": "list[int]"},
            "dropout": {"default": 0.25, "type": "float"},
            "batch_norm": {"default": False, "type": "bool"},
            "activation": {"default": "relu", "choices": ["relu", "leaky_relu", "tanh", "gelu"]},
        },
        "requires": "torch, lightning",
    },
    "CNN": {
        "class": "oligobench.ml.CNN",
        "tasks": ["regression", "classification"],
        "params": {
            "input_dim": {"required": True, "type": "int"},
            "hidden_dim": {"default": 50, "type": "int"},
            "output_dim": {"default": 1, "type": "int"},
            "kernel_size": {"default": 6, "type": "int"},
            "depth": {"default": 1, "type": "int"},
            "pooling_operation": {"default": "max", "choices": ["max", "avg"]},
        },
        "requires": "torch, lightning",
    },
    "OligoGymCNN": {
        "class": "oligobench.ml.OligoGymCNN",
        "tasks": ["regression"],
        "description": (
            "OligoGym's own CNN architecture, reimplemented from their released "
            "code. The published best model on both siRNA datasets, which is "
            "why the siRNA reproduction and the Appendix B arms fit it."
        ),
        "params": {
            "input_dim": {"default": None, "type": "int | None",
                          "description": "Channels; inferred from the encoding when None."},
            "seq_len": {"default": None, "type": "int | None",
                        "description": "Sequence axis; recovered from the featuriser when None."},
            "hidden_dim": {"default": 50, "type": "int"},
            "output_dim": {"default": 1, "type": "int"},
            "kernel_size": {"default": 6, "type": "int"},
            "depth": {"default": 1, "type": "int"},
            "pooling_operation": {"default": "max", "choices": ["max", "avg"]},
            "activation": {"default": "relu", "choices": ["relu", "leaky_relu"]},
        },
        "requires": "torch, lightning",
    },
    "OligoBenchCNN": {
        "class": "oligobench.ml.OligoBenchCNN",
        "tasks": ["regression"],
        "description": (
            "Two-branch extension of OligoGymCNN: a convolutional branch over "
            "the one-hot sequence plus a dense branch for designed features, so "
            "LLM features can be scored against the published CNN baseline "
            "rather than only against a tree ensemble."
        ),
        "params": {
            "seq_len": {"required": True, "type": "int"},
            "n_seq_features": {"default": None, "type": "int | None",
                               "description": "Width of the dense branch; 0 or None "
                                              "leaves the model sequence-only."},
            "hidden_dim": {"default": 64, "type": "int"},
            "output_dim": {"default": 1, "type": "int"},
            "kernel_size": {"default": 3, "type": "int"},
            "depth": {"default": 1, "type": "int"},
            "pooling_operation": {"default": "max", "choices": ["max", "avg"]},
            "activation": {"default": "relu", "choices": ["relu", "leaky_relu"]},
        },
        "requires": "torch, lightning",
    },
    "CausalCNN": {
        "class": "oligobench.ml.CausalCNN",
        "tasks": ["regression", "classification"],
        "params": {
            "input_dim": {"required": True, "type": "int"},
            "hidden_dim": {"default": 50, "type": "int"},
            "output_dim": {"default": 1, "type": "int"},
            "kernel_size": {"default": 6, "type": "int"},
            "depth": {"default": 1, "type": "int"},
            "dilation_rates": {"default": 1, "type": "int | list[int]"},
            "pooling_operation": {"default": "max", "choices": ["max", "avg"]},
        },
        "requires": "torch, lightning",
    },
    "GRU": {
        "class": "oligobench.ml.GRU",
        "tasks": ["regression", "classification"],
        "params": {
            "input_dim": {"required": True, "type": "int"},
            "hidden_dim": {"required": True, "type": "int"},
            "output_dim": {"default": 1, "type": "int"},
            "num_layers": {"default": 1, "type": "int"},
        },
        "requires": "torch, lightning",
    },
    "Transformer": {
        "class": "oligobench.ml.Transformer",
        "tasks": ["regression", "classification"],
        "params": {
            "input_dim": {"required": True, "type": "int"},
            "seq_len": {"required": True, "type": "int"},
            "d_model": {"default": 128, "type": "int"},
            "nhead": {"default": 8, "type": "int"},
            "num_layers": {"default": 6, "type": "int"},
            "dim_feedforward": {"default": 512, "type": "int"},
            "output_dim": {"default": 1, "type": "int"},
            "dropout": {"default": 0.1, "type": "float"},
        },
        "requires": "torch, lightning",
    },
}

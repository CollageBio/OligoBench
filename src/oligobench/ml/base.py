"""Base class for all Bio Harness ML models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np


class BaseModel(ABC):
    """Abstract base for all ML models in oligobench.

    All models expose a unified interface:
        fit(X, y, **kwargs) -> self
        predict(X) -> np.ndarray
        save(path)
        load(path)

    The ``task`` attribute controls whether a model behaves as a
    regressor ("regression") or classifier ("classification").
    """

    task: str
    _model: Any = None

    def __init__(self, task: str = "regression") -> None:
        if task not in ("regression", "classification"):
            raise ValueError(f"task must be 'regression' or 'classification', got {task!r}")
        self.task = task

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs) -> "BaseModel":
        """Train the model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : array-like of shape (n_samples,)

        Returns
        -------
        self
        """
        ...

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Generate predictions.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        np.ndarray of shape (n_samples,)
        """
        ...

    def save(self, path: str | Path) -> None:
        """Persist the model to disk (joblib by default)."""
        import joblib

        if self._model is None:
            raise RuntimeError("Model has not been fitted yet.")
        joblib.dump(self._model, path)

    def load(self, path: str | Path) -> "BaseModel":
        """Restore a previously saved model from disk."""
        import joblib

        self._model = joblib.load(path)
        return self

    @property
    def is_fitted(self) -> bool:
        """True if the model has been trained."""
        return self._model is not None

    def __repr__(self) -> str:
        fitted = "fitted" if self.is_fitted else "unfitted"
        return f"{self.__class__.__name__}(task={self.task!r}, {fitted})"

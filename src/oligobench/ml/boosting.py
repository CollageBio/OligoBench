"""Gradient boosting models: XGBoost and CatBoost.

Both libraries are optional dependencies. Install with:
    uv sync --extra boost
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .base import BaseModel


class XGBoostModel(BaseModel):
    """XGBoost regressor and classifier.

    Requires the ``xgboost`` package (``uv sync --extra boost``).

    Parameters
    ----------
    task : "regression" | "classification"
    n_estimators : int, default 100
    max_depth : int, default 3
    **model_kwargs
        Forwarded to xgb.XGBRegressor / xgb.XGBClassifier.
    """

    def __init__(
        self,
        task: str = "regression",
        n_estimators: int = 100,
        max_depth: int = 3,
        **model_kwargs: Any,
    ) -> None:
        super().__init__(task)
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self._model_kwargs = model_kwargs
        self._model = self._build_model()

    def _build_model(self) -> Any:
        try:
            import xgboost as xgb
        except ImportError as exc:
            raise ImportError(
                "XGBoost is not installed. Install it with: uv sync --extra boost"
            ) from exc

        cls = xgb.XGBRegressor if self.task == "regression" else xgb.XGBClassifier
        return cls(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            **self._model_kwargs,
        )

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs) -> "XGBoostModel":
        self._model.fit(X, y, **kwargs)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self._model.predict(X))


class CatBoostModel(BaseModel):
    """CatBoost regressor and classifier.

    Requires the ``catboost`` package (``uv sync --extra boost``).

    Parameters
    ----------
    task : "regression" | "classification"
    iterations : int, default 100
    depth : int, default 6
    learning_rate : float, default 0.1
    **model_kwargs
        Forwarded to CatBoostRegressor / CatBoostClassifier.
    """

    def __init__(
        self,
        task: str = "regression",
        iterations: int = 100,
        depth: int = 6,
        learning_rate: float = 0.1,
        **model_kwargs: Any,
    ) -> None:
        super().__init__(task)
        self.iterations = iterations
        self.depth = depth
        self.learning_rate = learning_rate
        self._model_kwargs = model_kwargs
        self._model = self._build_model()

    def _build_model(self) -> Any:
        try:
            from catboost import CatBoostClassifier, CatBoostRegressor
        except ImportError as exc:
            raise ImportError(
                "CatBoost is not installed. Install it with: uv sync --extra boost"
            ) from exc

        cls = CatBoostRegressor if self.task == "regression" else CatBoostClassifier
        return cls(
            iterations=self.iterations,
            depth=self.depth,
            learning_rate=self.learning_rate,
            verbose=0,
            **self._model_kwargs,
        )

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs) -> "CatBoostModel":
        self._model.fit(X, y, **kwargs)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self._model.predict(X))

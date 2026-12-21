"""Classical ML models backed by scikit-learn."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

from .base import BaseModel


class LinearModel(BaseModel):
    """Linear models for regression and classification.

    Parameters
    ----------
    task : "regression" | "classification"
    type : "standard" | "lasso" | "ridge" | "elastic_net"
        Model variant. For classification, only "standard" (LogisticRegression)
        and "ridge" (RidgeClassifier) are valid.
    **model_kwargs
        Forwarded to the underlying scikit-learn estimator.
    """

    def __init__(
        self,
        task: str = "regression",
        type: Literal["standard", "lasso", "ridge", "elastic_net"] = "standard",
        **model_kwargs: Any,
    ) -> None:
        super().__init__(task)
        self.type = type
        self._model_kwargs = model_kwargs
        self._model = self._build_model()

    def _build_model(self) -> Any:
        from sklearn.linear_model import (
            ElasticNet,
            Lasso,
            LinearRegression,
            LogisticRegression,
            Ridge,
            RidgeClassifier,
        )

        if self.task == "regression":
            mapping = {
                "standard": LinearRegression,
                "lasso": Lasso,
                "ridge": Ridge,
                "elastic_net": ElasticNet,
            }
        else:
            mapping = {
                "standard": LogisticRegression,
                "ridge": RidgeClassifier,
            }

        if self.type not in mapping:
            valid = list(mapping.keys())
            raise ValueError(
                f"type={self.type!r} is not valid for task={self.task!r}. "
                f"Valid types: {valid}"
            )
        return mapping[self.type](**self._model_kwargs)

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs) -> "LinearModel":
        self._model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self._model.predict(X))


class NearestNeighborsModel(BaseModel):
    """k-Nearest Neighbors for regression and classification.

    Parameters
    ----------
    task : "regression" | "classification"
    n_neighbors : int, default 5
    **model_kwargs
        Forwarded to KNeighborsRegressor / KNeighborsClassifier.
    """

    def __init__(
        self,
        task: str = "regression",
        n_neighbors: int = 5,
        **model_kwargs: Any,
    ) -> None:
        super().__init__(task)
        self.n_neighbors = n_neighbors
        self._model = self._build_model(n_neighbors, **model_kwargs)

    def _build_model(self, n_neighbors: int, **kwargs: Any) -> Any:
        from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

        cls = KNeighborsRegressor if self.task == "regression" else KNeighborsClassifier
        return cls(n_neighbors=n_neighbors, **kwargs)

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs) -> "NearestNeighborsModel":
        self._model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self._model.predict(X))


class RandomForestModel(BaseModel):
    """Random Forest for regression and classification.

    Parameters
    ----------
    task : "regression" | "classification"
    n_estimators : int, default 100
    **model_kwargs
        Forwarded to RandomForestRegressor / RandomForestClassifier.
    """

    def __init__(
        self,
        task: str = "regression",
        n_estimators: int = 100,
        **model_kwargs: Any,
    ) -> None:
        super().__init__(task)
        self.n_estimators = n_estimators
        self._model = self._build_model(n_estimators, **model_kwargs)

    def _build_model(self, n_estimators: int, **kwargs: Any) -> Any:
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

        # sklearn defaults to n_jobs=None, i.e. a single core, which made this
        # the only expensive model in the benchmark suite: 97s to fit 500 trees
        # on hwang_2024_1 versus 20s across all cores.  Trees are independent,
        # so parallelism changes nothing about the result.  Still overridable.
        kwargs.setdefault("n_jobs", -1)
        cls = RandomForestRegressor if self.task == "regression" else RandomForestClassifier
        return cls(n_estimators=n_estimators, **kwargs)

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs) -> "RandomForestModel":
        self._model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self._model.predict(X))


class GaussianProcessModel(BaseModel):
    """Gaussian Process for regression and classification.

    Parameters
    ----------
    task : "regression" | "classification"
    **model_kwargs
        Forwarded to GaussianProcessRegressor / GaussianProcessClassifier.
    """

    def __init__(self, task: str = "regression", **model_kwargs: Any) -> None:
        super().__init__(task)
        self._model = self._build_model(**model_kwargs)

    def _build_model(self, **kwargs: Any) -> Any:
        from sklearn.gaussian_process import (
            GaussianProcessClassifier,
            GaussianProcessRegressor,
        )

        cls = (
            GaussianProcessRegressor if self.task == "regression" else GaussianProcessClassifier
        )
        return cls(**kwargs)

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs) -> "GaussianProcessModel":
        self._model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self._model.predict(X))

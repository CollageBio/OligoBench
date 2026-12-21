"""Generic ML pipeline utilities: cross-validation and feature concatenation.

These functions are provider- and biology-agnostic — they work with any
numpy arrays and any oligobench.ml model type.
"""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import GroupKFold, KFold

from oligobench.ml import MODEL_REGISTRY, classification_metrics, regression_metrics


def run_cv(
    X: np.ndarray,
    y: np.ndarray,
    model_type: str,
    task: str = "regression",
    n_folds: int = 5,
    model_params: dict | None = None,
    random_state: int = 42,
    groups: np.ndarray | list | None = None,
) -> dict:
    """Run k-fold cross-validation using any registered ML model.

    Without ``groups`` this is a shuffled :class:`~sklearn.model_selection.KFold`,
    which matches the random split protocol the OligoGym benchmarks use.  Note
    that several of those datasets contain the same compound many times over
    (different cell lines, doses or assays), so a random split places copies of
    one molecule on both sides of the fold boundary.  That inflates the score
    relative to what a model would achieve on a genuinely unseen compound.
    Passing ``groups`` (e.g. the HELM string or the plain sequence) switches to
    :class:`~sklearn.model_selection.GroupKFold` and measures the harder,
    more honest quantity.

    Args:
        X: Feature matrix, shape (n_samples, n_features).
        y: Target vector, shape (n_samples,).
        model_type: Name of a model in MODEL_REGISTRY (e.g. "LinearModel", "RandomForestModel").
        task: "regression" or "classification".
        n_folds: Number of CV folds.
        model_params: Optional kwargs passed to the model constructor.
        random_state: Random seed for reproducibility. Ignored when ``groups``
            is given, since ``GroupKFold`` is deterministic.
        groups: Optional group label per sample. Samples sharing a label are
            never split across a fold boundary.

    Returns:
        Dict with keys:
        - ``fold_metrics``: list of per-fold metric dicts (each has a ``fold`` key)
        - ``mean_metrics``: averaged metrics across all folds
        - ``std_metrics``: std of metrics across all folds
        - ``n_folds``: int
        - ``model_type``: str
        - ``task``: str
        - ``n_samples``: int
        - ``n_features``: int
    """
    import oligobench.ml as _ml_module

    if model_type not in MODEL_REGISTRY:
        available = sorted(MODEL_REGISTRY.keys())
        raise ValueError(f"Unknown model_type '{model_type}'. Available: {available}")

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y)

    if X.shape[0] != y.shape[0]:
        raise ValueError(
            f"X has {X.shape[0]} samples but y has {y.shape[0]} samples."
        )

    model_cls = getattr(_ml_module, model_type)
    params = model_params or {}

    if groups is None:
        splitter = KFold(n_splits=n_folds, shuffle=True, random_state=random_state)
        split_iter = splitter.split(X)
    else:
        groups = np.asarray(groups)
        if groups.shape[0] != X.shape[0]:
            raise ValueError(
                f"groups has {groups.shape[0]} entries but X has {X.shape[0]} samples."
            )
        n_groups = len(np.unique(groups))
        if n_groups < n_folds:
            raise ValueError(
                f"Cannot make {n_folds} group-disjoint folds from {n_groups} distinct groups."
            )
        splitter = GroupKFold(n_splits=n_folds)
        split_iter = splitter.split(X, y, groups)

    fold_metrics: list[dict] = []
    for fold_idx, (train_idx, val_idx) in enumerate(split_iter):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        model = model_cls(task=task, **params)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)

        if task == "regression":
            metrics = regression_metrics(y_val, y_pred)
        else:
            metrics = classification_metrics(y_val, y_pred)

        metrics["fold"] = fold_idx + 1
        fold_metrics.append(metrics)

    metric_keys = [k for k in fold_metrics[0] if k != "fold"]
    mean_metrics = {
        k: float(np.mean([m[k] for m in fold_metrics]))
        for k in metric_keys
    }
    std_metrics = {
        k: float(np.std([m[k] for m in fold_metrics]))
        for k in metric_keys
    }

    return {
        "fold_metrics": fold_metrics,
        "mean_metrics": mean_metrics,
        "std_metrics": std_metrics,
        "n_folds": n_folds,
        "model_type": model_type,
        "task": task,
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "grouped": groups is not None,
    }


def concatenate_features(*arrays: np.ndarray) -> np.ndarray:
    """Horizontally concatenate feature matrices.

    All arrays must have the same number of rows (n_samples).

    Args:
        *arrays: Two or more 2-D numpy arrays of shape (n_samples, n_features_i).

    Returns:
        Concatenated array of shape (n_samples, sum(n_features_i)).
    """
    if not arrays:
        raise ValueError("At least one feature array is required.")
    arrays = tuple(np.asarray(a, dtype=np.float32) for a in arrays)
    n_samples = arrays[0].shape[0]
    for i, arr in enumerate(arrays[1:], start=1):
        if arr.shape[0] != n_samples:
            raise ValueError(
                f"Array {i} has {arr.shape[0]} rows but array 0 has {n_samples} rows."
            )
    return np.concatenate(arrays, axis=1)

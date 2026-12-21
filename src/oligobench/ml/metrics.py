"""Evaluation metrics for regression and classification tasks."""

from __future__ import annotations

import numpy as np
import pandas as pd


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute standard regression metrics.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
    y_pred : array-like of shape (n_samples,)

    Returns
    -------
    dict with keys: r2, rmse, mae, pearson_r, spearman_r
    """
    from scipy.stats import pearsonr, spearmanr
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    try:
        pearson_r, _ = pearsonr(y_true, y_pred)
        pearson_r = float(pearson_r) if np.isfinite(pearson_r) else 0.0
    except Exception:
        pearson_r = 0.0

    try:
        spearman_r, _ = spearmanr(y_true, y_pred)
        spearman_r = float(spearman_r) if np.isfinite(spearman_r) else 0.0
    except Exception:
        spearman_r = 0.0

    return {
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "pearson_r": pearson_r,
        "spearman_r": spearman_r,
    }


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute standard classification metrics.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
    y_pred : array-like of shape (n_samples,)  — hard class predictions
    y_prob : array-like of shape (n_samples,) or (n_samples, n_classes), optional
             Probability scores used for AUC metrics.

    Returns
    -------
    dict with keys: accuracy, precision, recall, f1, mcc
                    + auc_roc, auc_prc if y_prob is provided
    """
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        f1_score,
        matthews_corrcoef,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    n_classes = len(np.unique(y_true))
    average = "binary" if n_classes == 2 else "macro"

    metrics: dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average=average, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average=average, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average=average, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
    }

    if y_prob is not None:
        y_prob = np.asarray(y_prob)
        try:
            multi_class = "ovr" if n_classes > 2 else "raise"
            auc_kwargs = {"multi_class": multi_class} if n_classes > 2 else {}
            metrics["auc_roc"] = float(roc_auc_score(y_true, y_prob, **auc_kwargs))
        except Exception:
            pass
        try:
            metrics["auc_prc"] = float(average_precision_score(y_true, y_prob))
        except Exception:
            pass

    return metrics


# ---------------------------------------------------------------------------
# Per-screen Spearman  (OligoAI paper evaluation protocol)
# ---------------------------------------------------------------------------

def per_screen_spearman(
    df: pd.DataFrame,
    y_pred: np.ndarray,
    screen_col: str = "custom_id",
    label_col: str = "inhibition_percent",
    min_screen_size: int = 2,
    top_fraction: float = 0.10,
) -> dict[str, float]:
    """Compute the per-screen Spearman ρ metric used in the OligoAI paper.

    Each unique value of ``screen_col`` (a "screen" = one experimental run)
    is evaluated independently; the results are then aggregated.  This matches
    the evaluation protocol in Hill et al. 2025.

    Parameters
    ----------
    df:               DataFrame containing ground-truth labels and the screen
                      identifier column.  Must be aligned with ``y_pred``.
    y_pred:           Predicted values, shape ``(n_samples,)``.
    screen_col:       Column identifying each experimental screen (default
                      ``"custom_id"``).
    label_col:        Column with ground-truth labels (default
                      ``"inhibition_percent"``).
    min_screen_size:  Screens with fewer rows than this are skipped (Spearman
                      requires ≥ 2 samples; default 2).
    top_fraction:     Fraction used for the enrichment factor calculation
                      (default 0.10 = top 10 %).

    Returns
    -------
    dict with keys:

    * ``median_spearman``   — median per-screen Spearman ρ (primary metric)
    * ``mean_spearman``     — mean per-screen Spearman ρ
    * ``iqr_25``            — 25th percentile of per-screen ρ values
    * ``iqr_75``            — 75th percentile of per-screen ρ values
    * ``enrichment_factor`` — ratio of hit rate in predicted top-K to baseline
    * ``n_screens``         — number of screens evaluated
    * ``n_skipped``         — screens skipped due to ``min_screen_size``
    * ``per_screen``        — list of ``{screen_id, spearman_r, n_samples}`` dicts
    """
    from scipy.stats import spearmanr

    y_pred = np.asarray(y_pred, dtype=float)
    if len(df) != len(y_pred):
        raise ValueError(
            f"df has {len(df)} rows but y_pred has {len(y_pred)} elements."
        )

    df = df.reset_index(drop=True).copy()
    df["_pred"] = y_pred

    per_screen_rho: list[float] = []
    per_screen_records: list[dict] = []
    n_skipped = 0

    for screen_id, group in df.groupby(screen_col, sort=False):
        if len(group) < min_screen_size:
            n_skipped += 1
            continue
        rho, _ = spearmanr(group["_pred"], group[label_col])
        rho = float(rho) if np.isfinite(rho) else 0.0
        per_screen_rho.append(rho)
        per_screen_records.append(
            {"screen_id": screen_id, "spearman_r": rho, "n_samples": len(group)}
        )

    rhos = np.array(per_screen_rho)

    # ── enrichment factor ─────────────────────────────────────────────────────
    # Fraction of true top-K items that appear in predicted top-K, divided by
    # the random baseline (= top_fraction itself).
    k = max(1, int(top_fraction * len(df)))
    top_pred_idx = set(df["_pred"].nlargest(k).index)
    top_true_idx = set(df[label_col].nlargest(k).index)
    if k > 0:
        hit_rate = len(top_pred_idx & top_true_idx) / k
        enrichment = hit_rate / top_fraction
    else:
        enrichment = 1.0

    return {
        "median_spearman": float(np.median(rhos)) if len(rhos) else 0.0,
        "mean_spearman": float(np.mean(rhos)) if len(rhos) else 0.0,
        "iqr_25": float(np.percentile(rhos, 25)) if len(rhos) else 0.0,
        "iqr_75": float(np.percentile(rhos, 75)) if len(rhos) else 0.0,
        "enrichment_factor": round(enrichment, 4),
        "n_screens": len(per_screen_rho),
        "n_skipped": n_skipped,
        "per_screen": per_screen_records,
    }

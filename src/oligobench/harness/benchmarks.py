"""
OligoGym paper benchmark configurations and reference results.

Centralises the featurizer definitions, per-dataset best model configurations
(Tables A5–A8 from the OligoGym paper), and published baseline Pearson ρ values
so that any notebook or script can import them instead of redeclaring them.

Usage
-----
    from oligobench.harness.benchmarks import (
        FEAT_CONFIGS,
        BEST_CONFIGS,
        PAPER_RESULTS,
        featurize,
    )
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from oligobench.featurizers import KMerCounts, OneHotEncoder

# ---------------------------------------------------------------------------
# Featurizer definitions
# ---------------------------------------------------------------------------

#: Named featurizer configurations used in OligoGym benchmark experiments.
#: Each value has ``"cls"`` (the featurizer class) and ``"kwargs"`` (constructor args).
#: These are exactly the eight configurations OligoGym ran for the tree-ensemble
#: models (their RNAFMEmbeddings and HELMGraph featurizers go only to the neural
#: and graph families). Do not add entries here without a matching upstream
#: configuration, or head-to-head comparison stops being head-to-head.
FEAT_CONFIGS: dict[str, dict[str, Any]] = {
    "ohe_base":       {"cls": OneHotEncoder, "kwargs": {"components": ["base"]}},
    "ohe_full":       {"cls": OneHotEncoder, "kwargs": {"components": ["base", "sugar", "phosphate"]}},
    "kmer_1_nomod":   {"cls": KMerCounts,    "kwargs": {"k": [1],       "modification_abundance": False}},
    "kmer_1_mod":     {"cls": KMerCounts,    "kwargs": {"k": [1],       "modification_abundance": True}},
    "kmer_12_nomod":  {"cls": KMerCounts,    "kwargs": {"k": [1, 2],    "modification_abundance": False}},
    "kmer_12_mod":    {"cls": KMerCounts,    "kwargs": {"k": [1, 2],    "modification_abundance": True}},
    "kmer_123_nomod": {"cls": KMerCounts,    "kwargs": {"k": [1, 2, 3], "modification_abundance": False}},
    "kmer_123_mod":   {"cls": KMerCounts,    "kwargs": {"k": [1, 2, 3], "modification_abundance": True}},
}

# ---------------------------------------------------------------------------
# Per-dataset best configurations  (OligoGym Tables A5–A8)
# ---------------------------------------------------------------------------

#: Maps ``(dataset_key, model_name)`` to ``(featurizer_key, model_params)``.
#: ``model_params`` is passed as ``model_params=`` to :func:`~oligobench.harness.runner.run_cv`.
#: ``task`` is always handled separately (not included here).
BEST_CONFIGS: dict[tuple[str, str], tuple[str, dict[str, Any]]] = {
    # Table A5: Linear regression
    ("mcquisten_2007_1", "LinearModel"):           ("kmer_12_nomod",  {"type": "standard"}),
    ("hwang_2024_1",     "LinearModel"):           ("ohe_full",       {"type": "ridge"}),

    # Table A6: KNN
    ("mcquisten_2007_1", "NearestNeighborsModel"): ("kmer_123_mod",   {"n_neighbors": 10}),
    ("hwang_2024_1",     "NearestNeighborsModel"): ("kmer_123_mod",   {"n_neighbors": 10}),

    # Table A7: Random Forest
    ("mcquisten_2007_1", "RandomForestModel"):     ("kmer_123_mod",   {"n_estimators": 500, "max_depth": 10}),
    ("hwang_2024_1",     "RandomForestModel"):     ("kmer_123_mod",   {"n_estimators": 500, "max_depth": 20}),

    # Table A8: XGBoost  (requires: uv sync --extra boost)
    ("mcquisten_2007_1", "XGBoostModel"):          ("kmer_12_nomod",  {"n_estimators": 1000, "max_depth": 10}),
    ("hwang_2024_1",     "XGBoostModel"):          ("kmer_123_mod",   {"n_estimators": 100,  "max_depth": 10}),
    # --- siRNA: OligoGym's own sweep winners, per dataset --------------------
    # OligoGym ran the SAME grid on the siRNA datasets as on the ASO ones (20
    # CNN configs, 9 each for RF and XGBoost, and so on), so these are inherited
    # exactly as the ASO entries above are, not chosen by us. Read off the
    # released results file under the random protocol: average the 5 folds
    # within each full configuration, then take the argmax.
    #
    # Note the featuriser is NOT constant across these -- each row carries the
    # one its own sweep selected, which is why they cannot be collapsed into a
    # single per-dataset choice.
    ("ichihara_2007_1", "LinearModel"):            ("kmer_123_nomod", {"type": "ridge"}),
    ("ichihara_2007_2", "LinearModel"):            ("ohe_full",       {"type": "ridge"}),

    ("ichihara_2007_1", "NearestNeighborsModel"):  ("ohe_base",       {"n_neighbors": 15}),
    ("ichihara_2007_2", "NearestNeighborsModel"):  ("kmer_12_nomod",  {"n_neighbors": 5}),

    ("ichihara_2007_1", "RandomForestModel"):      ("ohe_base",       {"n_estimators": 1000, "max_depth": 30}),
    ("ichihara_2007_2", "RandomForestModel"):      ("ohe_full",       {"n_estimators": 1000, "max_depth": 20}),

    ("ichihara_2007_1", "XGBoostModel"):           ("ohe_base",       {"n_estimators": 1000, "max_depth": 10}),
    ("ichihara_2007_2", "XGBoostModel"):           ("kmer_123_mod",   {"n_estimators": 1000, "max_depth": 30}),

    # --- siRNA: OligoGym's own best CNN configuration, per dataset -----------
    # Read off the released results file (random protocol, best mean test PCC
    # over the CNN sweep), not transcribed from the paper. Both datasets select
    # the same featuriser -- OneHotEncoder over base+sugar+phosphate, i.e.
    # `ohe_full` -- and differ only in kernel size.
    #
    # `seq_len` is not an OligoGym hyperparameter. It is the fitted encoder's
    # `max_len_`, which `OligoGymCNN` needs to recover the sequence axis from
    # our flattened one-hot; upstream never needs it because their featuriser
    # emits 3-D directly. Recorded here because it is a property of the dataset,
    # so it belongs with the dataset's configuration.
    ("ichihara_2007_1", "OligoGymCNN"): ("ohe_full", {"depth": 1, "hidden_dim": 64, "kernel_size": 3, "pooling_operation": "max", "seq_len": 42}),
    ("ichihara_2007_2", "OligoGymCNN"): ("ohe_full", {"depth": 1, "hidden_dim": 64, "kernel_size": 7, "pooling_operation": "max", "seq_len": 38}),

    # --- OligoBenchCNN: OUR two-branch extension ----------------------------
    # Same conv hyperparameters as the OligoGym CNN above, because that is where
    # they came from -- but this model is NOT a reproduction and its baseline
    # number is not comparable with the published one. It exists to fit the
    # oligonucleotide-only arm and the oligonucleotide-plus-designed-features
    # arm with ONE architecture, so a delta between them is about the features.
    #
    # `seq_len` is the fitted one-hot encoder's `max_len_`, needed to recover
    # the sequence axis; `n_seq_features` is supplied at runtime by the
    # llm-design stage, which is the only place that knows how wide the
    # baseline block came out.
    ("ichihara_2007_1", "OligoBenchCNN"): ("ohe_full", {"depth": 1, "hidden_dim": 64, "kernel_size": 3, "pooling_operation": "max", "seq_len": 42}),
    ("ichihara_2007_2", "OligoBenchCNN"): ("ohe_full", {"depth": 1, "hidden_dim": 64, "kernel_size": 7, "pooling_operation": "max", "seq_len": 38}),
}

# ---------------------------------------------------------------------------
# Published OligoGym baseline results
# ---------------------------------------------------------------------------

#: Published **test Pearson** ρ baselines from the OligoGym paper, keyed by
#: ``(dataset_key, model_name)`` and returning ``(mean, fold_std)``.
#:
#: Resolved on demand from ``benchmarks/oligogym_benchmarks.csv`` in the upstream
#: OligoGym repository — see :mod:`oligobench.harness.oligogym_reference`.
#: There is deliberately no transcribed copy of these numbers anywhere in this
#: package: the previous hand-entered table had already drifted (``hwang_2024_1``
#: / XGBoost was recorded as 0.58, against 0.64 in the paper's Table 2 and 0.638
#: in the results file, which understated the baseline and would have inflated
#: any reported gain over it).
#:
#: The mapping interface is unchanged, so ``PAPER_RESULTS.get((ds, model))`` works
#: exactly as before. The first lookup downloads and caches the upstream file.
#:
#: Do **not** compare these against a Spearman number — Spearman runs materially
#: lower on ``mcquisten_2007_1``, so mixing the two silently flatters whatever is
#: being compared. For Spearman use
#: ``oligogym_reference.best_result(..., metric="spearman")``.
from oligobench.harness.oligogym_reference import _PaperResults  # noqa: E402

PAPER_RESULTS: Mapping[tuple[str, str], tuple[float, float]] = _PaperResults(
    metric="pearson", cross_validation="random"
)

# ---------------------------------------------------------------------------
# featurize() helper
# ---------------------------------------------------------------------------

def featurize(x_helm: list[str], feat_key: str) -> np.ndarray:
    """Instantiate a named featurizer and return a fitted feature matrix.

    Parameters
    ----------
    x_helm:   List of HELM strings to featurize.
    feat_key: Key into :data:`FEAT_CONFIGS` (e.g. ``"kmer_123_nomod"``).

    Returns
    -------
    np.ndarray of shape ``(n_samples, n_features)``, dtype float32.

    Raises
    ------
    KeyError: If ``feat_key`` is not in :data:`FEAT_CONFIGS`.
    """
    if feat_key not in FEAT_CONFIGS:
        raise KeyError(
            f"Unknown featurizer key '{feat_key}'. "
            f"Available: {sorted(FEAT_CONFIGS)}"
        )
    cfg = FEAT_CONFIGS[feat_key]
    featurizer = cfg["cls"](**cfg["kwargs"])
    X = featurizer.fit_transform(x_helm)
    return np.asarray(X, dtype=np.float32)

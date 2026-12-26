"""The evaluation protocol, shared by every arm of the benchmark.

Pooled Pearson/Spearman over each test fold. Everything except the SPLITTING
RULE is held fixed across arms -- that is what makes a difference between arms
a statement about features. The splitting rule itself lives in `splits.py` and
is selected by name, so trying a new one costs a flag rather than an edit here.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr, spearmanr

from . import config as C
from .splits import GENE_DISJOINT, SPLITTERS

# Re-exported: callers and notebooks imported this from here before the
# splitters moved to their own module.
from .splits import oligogym_random as oligogym_random_fold_impl  # noqa: F401


def oligogym_random_fold(n: int, k: int, rng: np.random.Generator):
    """Back-compatible shim for the original two-argument fold helper.

    Kept because notebooks and one-off scripts call it directly; new code
    should go through `evaluate(..., splitter=...)`.
    """
    return SPLITTERS["oligogym-random"](n, k, 5, rng, None)


def evaluate(X, y, model_type: str, model_params: dict | None,
             n_folds: int = 5, seed: int = C.RANDOM_SEED,
             splitter: str | None = None, groups=None, *, fold_records=None) -> dict:
    """Fit and score one feature matrix under the configured splitting rule.

    Pooled means one correlation over the whole test fold, ignoring which gene
    each ASO targets -- the same definition the paper uses, and the right one
    for predicting the activity of an (ASO, target) pair.

    `splitter` names a rule in `splits.SPLITTERS`; `None` takes `config.SPLIT`,
    which defaults to the OligoGym protocol so existing runs are unchanged.
    `groups` is the per-row gene symbol, required by grouped rules and ignored
    by the rest.

    When supplied, fold_records collects the exact train/test row indices and
    predictions for replay without changing the model fit or the scores.

    The returned dict records which rule produced it, so a results row can
    never be read as if it came from a different protocol.
    """
    import oligobench.ml as ml

    name = splitter or C.SPLIT
    if name not in SPLITTERS:
        raise ValueError(f"unknown splitter {name!r}; choose from "
                         f"{sorted(SPLITTERS)}")
    split = SPLITTERS[name]
    if name in GENE_DISJOINT and groups is None:
        raise ValueError(
            f"splitter {name!r} is gene-disjoint and needs per-row gene labels; "
            f"pass groups=<gene per row>")

    cls = getattr(ml, model_type)
    rng = np.random.default_rng(seed)
    pooled_p, pooled_s = [], []
    fold_n, fold_genes = [], []

    for k in range(n_folds):
        tr, te = split(len(X), k, n_folds, rng, groups)
        fold_n.append(int(len(te)))
        # Recorded for every grouped run so a finished experiment can be audited
        # for leakage from its own log, without re-deriving the partition.
        fold_genes.append(sorted(set(np.asarray(groups)[te]))
                          if groups is not None else [])
        # Enforced here as well as inside the splitter: this is the property the
        # grouped protocols exist to provide, and a violation would read as a
        # good result rather than as a bug.
        if name in GENE_DISJOINT:
            g = np.asarray(groups)
            assert not (set(g[tr]) & set(g[te])), \
                f"{name}: gene(s) present in both train and test on fold {k}"
        m = cls(task="regression", **(model_params or {}))
        m.fit(X[tr], y[tr])
        pred = m.predict(X[te])
        if fold_records is not None:
            fold_records.append((tr, te, np.asarray(pred).copy()))
        pooled_p.append(pearsonr(y[te], pred)[0])
        pooled_s.append(spearmanr(y[te], pred)[0])

    return {
        "pooled_pearson": float(np.mean(pooled_p)),
        "pooled_pearson_std": float(np.std(pooled_p)),
        "pooled_spearman": float(np.mean(pooled_s)),
        "pooled_spearman_std": float(np.std(pooled_s)),
        "splitter": name,
        # Per-fold detail. A mean over folds hides a great deal when folds are
        # gene-disjoint, because each one holds out a different set of targets.
        "fold_pearson": [float(v) for v in pooled_p],
        "fold_spearman": [float(v) for v in pooled_s],
        "fold_test_n": fold_n,
        "fold_test_genes": fold_genes,
    }

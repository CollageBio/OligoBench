"""How rows are divided into train and test, as an interchangeable component.

The rest of the benchmark -- row selection, every encoder, the model families,
the metric -- is held fixed so that a difference between arms is a statement
about features. The splitting rule is the one part we DO vary deliberately, and
it is isolated here so that varying it costs one flag rather than an edit to
`evaluate`.

A splitter is a function

    split(n, k, n_folds, rng, groups) -> (train_idx, test_idx)

and every one is registered in `SPLITTERS` under a name. `config.SPLIT` picks
the default; `evaluate(..., splitter=...)` overrides it for one call. Adding a
rule means writing a function and adding one line to the registry -- no caller
changes.

`groups` is the per-row target gene symbol. Splitters that ignore grouping take
it and discard it, so the signature is uniform and a caller never has to know
which rule it is feeding.
"""
from __future__ import annotations

import numpy as np


def oligogym_random(n: int, k: int, n_folds: int, rng: np.random.Generator,
                    groups=None) -> tuple[np.ndarray, np.ndarray]:
    """OligoGym's `random` evaluation: fresh shuffle, take the k-th 20% slice.

    Their implementation reshuffles the index inside every iteration before
    slicing, so the five "folds" are *not* a partition -- they are five
    independent random 20% test sets, and a row can land in several or none.
    There is no grouping and no seed upstream; we seed only so our own runs are
    reproducible.

    UNCHANGED and the default. The published-benchmark reproduction depends on
    it, so it must keep reproducing the paper's numbers exactly.
    """
    idx = np.arange(n)
    rng.shuffle(idx)
    fold = n // n_folds
    test = idx[k * fold:(k + 1) * fold]
    train = np.concatenate([idx[:k * fold], idx[(k + 1) * fold:]])
    return train, test


def _balanced_gene_folds(groups: np.ndarray, n_folds: int) -> list[set]:
    """Assign whole genes to folds, keeping the folds similar in ROW count.

    Greedy bin-packing, largest gene first into the currently emptiest fold.
    Assigning genes at random instead leaves the folds wildly uneven wherever
    gene sizes are skewed -- on ASOptimizer, whose 16 genes range from 128 to
    2,986 rows, random assignment produces test folds between 7% and 43% of the
    data. Largest-first flattens that to about 19-21%.

    DETERMINISTIC, and deliberately takes no generator. The k folds of one run
    are separate calls, so an rng consumed here would advance between them and
    each fold would be cut from a DIFFERENT partition -- genes would repeat
    across test folds and others would never be tested. Ties in row count are
    broken by gene symbol so the result depends only on the data and n_folds.
    """
    genes, counts = np.unique(groups, return_counts=True)
    order = np.lexsort((genes, -counts))                 # largest first, name-tied
    folds: list[set] = [set() for _ in range(n_folds)]
    load = np.zeros(n_folds, dtype=np.int64)
    for i in order:
        j = int(np.argmin(load))
        folds[j].add(genes[i])
        load[j] += counts[i]
    return folds


def gene_disjoint(n: int, k: int, n_folds: int, rng: np.random.Generator,
                  groups=None) -> tuple[np.ndarray, np.ndarray]:
    """k-th fold of a GENE-DISJOINT partition: no target gene is ever in both
    sides of the split.

    This asks a different and harder question than `oligogym_random`: not "can
    you predict another ASO against a gene you have already seen" but "can you
    predict against a gene you have never seen". Per-gene mean activity carries
    a large share of the signal -- over half the total spread on ASOptimizer --
    and this rule removes all of it, so absolute scores drop and are NOT
    comparable to the random protocol or to any published number.

    Two consequences worth knowing before reading a result from it. Because
    every molecule maps to exactly one gene, gene-disjoint is automatically
    molecule-disjoint, so it also removes the duplicate-molecule leakage that
    the random protocol carries. And the effective sample size for "generalises
    to a new gene" is the NUMBER OF GENES, not of rows: 78 on OpenASO but only
    16 on ASOptimizer, where each fold holds out 2-4 genes and fold-to-fold
    variance is correspondingly large.

    The fold assignment is DETERMINISTIC given the genes and `n_folds` -- it
    ignores `rng` entirely. Each fold is a separate call, so a generator drawn
    on here would advance between them and every fold would come from a
    different partition. See `_balanced_gene_folds`.
    """
    if groups is None:
        raise ValueError(
            "gene_disjoint needs per-row gene labels; the caller must pass "
            "groups=<gene symbol per row>. Use splitter='oligogym-random' for "
            "an ungrouped split.")
    groups = np.asarray(groups)
    if len(groups) != n:
        raise ValueError(f"groups has {len(groups)} entries for {n} rows")

    if len(np.unique(groups)) < n_folds:
        raise ValueError(
            f"gene_disjoint needs at least n_folds genes; got "
            f"{len(np.unique(groups))} genes for {n_folds} folds")
    test_genes = _balanced_gene_folds(groups, n_folds)[k]
    mask = np.fromiter((g in test_genes for g in groups), bool, len(groups))
    train, test = np.where(~mask)[0], np.where(mask)[0]

    # The invariant this rule exists to enforce. Checked every fold rather than
    # trusted, because a silent violation would look like a good result.
    if set(groups[train]) & set(groups[test]):
        raise AssertionError("gene_disjoint produced overlapping genes")
    return train, test


#: Every splitting rule, by name. `config.SPLIT` names the default.
SPLITTERS = {
    "oligogym-random": oligogym_random,
    "gene-disjoint": gene_disjoint,
}

#: Which splitters guarantee no gene spans train and test.
GENE_DISJOINT = {"gene-disjoint"}

"""
KMerCounts — k-mer frequency vectors from HELM sequences.

Extracts sliding-window k-mer counts from the base-token sequence
(preserving modification identities, so ``[fA]`` ≠ ``A``).
Optionally appends sugar and phosphate modification abundance counts.
"""

from __future__ import annotations

from collections import Counter
from typing import Optional

import numpy as np

from .base import BaseFeaturizer
from ._helm_utils import parse_helm_triplets


class KMerCounts(BaseFeaturizer):
    """
    K-mer frequency counts from HELM sequences.

    The base sequence is represented as a list of base tokens (e.g.
    ``["A", "[fU]", "G", "C"]``), and k-mers are extracted as consecutive
    windows of length *k*.  Multi-token k-mers are joined with ``"."``
    (e.g. ``"A.[fU]"`` for a 2-mer).

    If ``modification_abundance=True``, additional features are appended
    counting how often each sugar type and phosphate linkage appears in
    the sequence.

    Parameters
    ----------
    k:
        K-mer size(s).  Accepts an ``int`` or list of ints
        (e.g. ``k=[1, 2, 3]`` for unigrams + bigrams + trigrams).
    modification_abundance:
        If ``True``, append sugar and phosphate abundance counts.
    strands:
        Strand IDs to include. ``None`` = all strands concatenated.

    Attributes (set after ``fit``)
    --------------------------------
    feature_names_ : list[str]
    n_features_ : int
    """

    def __init__(
        self,
        k: int | list[int] = 1,
        modification_abundance: bool = False,
        strands: Optional[list[str]] = None,
    ) -> None:
        self.k = [k] if isinstance(k, int) else list(k)
        self.modification_abundance = modification_abundance
        self.strands = strands
        # set by fit
        self.feature_names_: list[str] = []
        self._feat_idx: dict[str, int] = {}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _extract_tokens(
        self, helm: str
    ) -> tuple[list[str], list[str], list[str]]:
        """Return (bases, sugars, phosphates) lists across all selected strands."""
        strand_map = parse_helm_triplets(helm, self.strands)
        bases: list[str] = []
        sugars: list[str] = []
        phosphates: list[str] = []
        for sid in sorted(strand_map):
            for sugar, base, phosphate in strand_map[sid]:
                bases.append(base)
                sugars.append(sugar)
                phosphates.append(phosphate)
        return bases, sugars, phosphates

    def _compute_kmers(self, bases: list[str]) -> dict[str, int]:
        """Count k-mers from list of base tokens."""
        counts: dict[str, int] = {}
        for ksize in self.k:
            for i in range(len(bases) - ksize + 1):
                kmer = ".".join(bases[i : i + ksize])
                counts[kmer] = counts.get(kmer, 0) + 1
        return counts

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, sequences: list[str]) -> "KMerCounts":
        """
        Build feature vocabulary from training sequences.

        Parameters
        ----------
        sequences:
            List of HELM strings.
        """
        kmer_keys: set[str] = set()
        sugar_keys: set[str] = set()
        phos_keys: set[str] = set()

        for helm in sequences:
            bases, sugars, phosphates = self._extract_tokens(helm)
            kmer_keys.update(self._compute_kmers(bases))
            if self.modification_abundance:
                sugar_keys.update(sugars)
                phos_keys.update(phosphates)

        feat_names = sorted(kmer_keys)
        if self.modification_abundance:
            feat_names += ["sugar__" + s for s in sorted(sugar_keys)]
            feat_names += ["phos__" + p for p in sorted(phos_keys)]

        self.feature_names_ = feat_names
        self._feat_idx = self._build_index(feat_names)
        return self

    def transform(self, sequences: list[str]) -> np.ndarray:
        """
        Compute k-mer count vectors for *sequences*.

        Returns
        -------
        np.ndarray of shape ``(n_samples, n_features_)``
        """
        if not self.feature_names_:
            raise RuntimeError("Call fit() before transform().")

        n = len(sequences)
        d = len(self.feature_names_)
        X = np.zeros((n, d), dtype=np.float32)

        for i, helm in enumerate(sequences):
            bases, sugars, phosphates = self._extract_tokens(helm)
            for kmer, count in self._compute_kmers(bases).items():
                if kmer in self._feat_idx:
                    X[i, self._feat_idx[kmer]] = float(count)

            if self.modification_abundance:
                for sugar, count in Counter(sugars).items():
                    key = "sugar__" + sugar
                    if key in self._feat_idx:
                        X[i, self._feat_idx[key]] = float(count)
                for phos, count in Counter(phosphates).items():
                    key = "phos__" + phos
                    if key in self._feat_idx:
                        X[i, self._feat_idx[key]] = float(count)

        return X

    @property
    def n_features_(self) -> int:
        return len(self.feature_names_)

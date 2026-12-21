"""
OneHotEncoder — position-wise one-hot encoding from HELM sequences.

By default only the **base** identity is encoded at each position.
Sugar and phosphate components can be added via the ``components`` parameter.

The full sequence vector is the flattened concatenation over all positions,
zero-padded to the longest sequence seen during ``fit``.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .base import BaseFeaturizer
from ._helm_utils import parse_helm_triplets

# Triplet field indices: (sugar, base, phosphate)
_FIELD_INDEX = {"sugar": 0, "base": 1, "phosphate": 2}


class OneHotEncoder(BaseFeaturizer):
    """
    One-hot encode HELM sequences by nucleotide position.

    Parameters
    ----------
    strands:
        Strand IDs to include (e.g. ``["RNA1"]``). ``None`` = all strands,
        concatenated in alphabetical order.
    components:
        Which triplet components to encode. Any subset of
        ``["base", "sugar", "phosphate"]``.
        Defaults to ``["base"]`` — suitable for datasets that lack
        sugar/phosphate annotations (plain FASTA-like sequences).

    Attributes (set after ``fit``)
    --------------------------------
    base_vocab_ : list[str]
    sugar_vocab_ : list[str]       (empty when "sugar" not in components)
    phosphate_vocab_ : list[str]   (empty when "phosphate" not in components)
    max_len_ : int
    n_features_ : int
    """

    def __init__(
        self,
        strands: Optional[list[str]] = None,
        components: Optional[list[str]] = None,
    ) -> None:
        self.strands = strands
        self.components: list[str] = list(components) if components is not None else ["base"]
        self.base_vocab_: list[str] = []
        self.sugar_vocab_: list[str] = []
        self.phosphate_vocab_: list[str] = []
        self.max_len_: int = 0
        self._base_idx: dict[str, int] = {}
        self._sugar_idx: dict[str, int] = {}
        self._phos_idx: dict[str, int] = {}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _flatten_triplets(self, helm: str) -> list[tuple[str, str, str]]:
        """Return ordered list of (sugar, base, phosphate) across all strands."""
        strand_map = parse_helm_triplets(helm, self.strands)
        flat: list[tuple[str, str, str]] = []
        for sid in sorted(strand_map):
            flat.extend(strand_map[sid])
        return flat

    def _active(self) -> list[tuple[int, list[str], dict[str, int]]]:
        """Return (field_index, vocab, idx_dict) for each active component."""
        mapping = {
            "base":      (1, self.base_vocab_,      self._base_idx),
            "sugar":     (0, self.sugar_vocab_,     self._sugar_idx),
            "phosphate": (2, self.phosphate_vocab_,  self._phos_idx),
        }
        return [mapping[c] for c in self.components if c in mapping]

    def _build_vocab(self, all_triplet_lists: list[list[tuple]]) -> None:
        bases: set[str] = set()
        sugars: set[str] = set()
        phosphates: set[str] = set()
        max_len = 0
        for triplets in all_triplet_lists:
            max_len = max(max_len, len(triplets))
            for sugar, base, phosphate in triplets:
                if "base" in self.components:
                    bases.add(base)
                if "sugar" in self.components:
                    sugars.add(sugar)
                if "phosphate" in self.components:
                    phosphates.add(phosphate)
        self.base_vocab_ = sorted(bases)
        self.sugar_vocab_ = sorted(sugars)
        self.phosphate_vocab_ = sorted(phosphates)
        self.max_len_ = max_len
        self._base_idx = self._build_index(self.base_vocab_)
        self._sugar_idx = self._build_index(self.sugar_vocab_)
        self._phos_idx = self._build_index(self.phosphate_vocab_)

    @property
    def n_features_(self) -> int:
        dim = sum(len(vocab) for _, vocab, _ in self._active())
        return self.max_len_ * dim

    def _encode_one(self, triplets: list[tuple[str, str, str]]) -> np.ndarray:
        active = self._active()
        dim = sum(len(vocab) for _, vocab, _ in active)
        vec = np.zeros(self.max_len_ * dim, dtype=np.float32)

        for i, triplet in enumerate(triplets[: self.max_len_]):
            off = i * dim
            for field_idx, vocab, idx in active:
                val = triplet[field_idx]
                if val in idx:
                    vec[off + idx[val]] = 1.0
                off += len(vocab)

        return vec

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, sequences: list[str]) -> "OneHotEncoder":
        """
        Learn vocabularies and max sequence length from *sequences*.

        Parameters
        ----------
        sequences:
            List of HELM strings.
        """
        all_triplets = [self._flatten_triplets(h) for h in sequences]
        self._build_vocab(all_triplets)
        return self

    def transform(self, sequences: list[str]) -> np.ndarray:
        """
        One-hot encode *sequences*.

        Returns
        -------
        np.ndarray of shape ``(n_samples, n_features_)``
        """
        if not any([self.base_vocab_, self.sugar_vocab_, self.phosphate_vocab_]):
            raise RuntimeError("Call fit() before transform().")
        rows = [self._encode_one(self._flatten_triplets(h)) for h in sequences]
        return self._safe_stack(rows)

    def reverse_transform(self, X: np.ndarray) -> list[list[tuple]]:
        """
        Decode a feature matrix back to per-position component tuples.

        Positions that are entirely zero (padding) are omitted.
        Returns tuples with only the active components in the order they
        appear in ``self.components``.
        """
        active = self._active()
        dim = sum(len(vocab) for _, vocab, _ in active)
        results = []
        for row in X:
            positions = []
            for i in range(self.max_len_):
                off = i * dim
                chunk = row[off : off + dim]
                if not chunk.any():
                    break
                decoded = []
                sub_off = 0
                for _, vocab, _ in active:
                    n = len(vocab)
                    sub = chunk[sub_off : sub_off + n]
                    decoded.append(vocab[int(sub.argmax())] if sub.any() else "")
                    sub_off += n
                positions.append(tuple(decoded))
            results.append(positions)
        return results

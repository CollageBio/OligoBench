"""Base class for all sequence featurizers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class BaseFeaturizer(ABC):
    """
    Abstract base class for all sequence featurizers.

    All featurizers share the same sklearn-like interface:

    * :meth:`fit` — learn vocabulary / model from training sequences.
    * :meth:`transform` — convert sequences to feature representations.
    * :meth:`fit_transform` — convenience: fit then transform in one call.

    Input format
    ------------
    All featurizers accept **HELM strings** as input sequences, with the
    exception of :class:`~oligobench.featurizers.SMILESGraph` which takes
    SMILES strings.

    Output format
    -------------
    Most featurizers return ``numpy.ndarray`` of shape ``(n_samples, n_features)``.
    Graph featurizers (:class:`~oligobench.featurizers.HELMGraph`,
    :class:`~oligobench.featurizers.SMILESGraph`) return ``list[dict]`` where
    each dict contains ``node_features``, ``edge_index``, etc.
    """

    @abstractmethod
    def fit(self, sequences: list[str]) -> "BaseFeaturizer":
        """
        Fit the featurizer on a collection of sequences.

        Learns the feature vocabulary or loads a pre-trained model.
        Returns ``self`` to allow chaining.
        """
        ...

    @abstractmethod
    def transform(self, sequences: list[str]) -> Any:
        """
        Transform sequences into feature representations.

        Parameters
        ----------
        sequences:
            List of HELM (or SMILES) strings.

        Returns
        -------
        ``numpy.ndarray`` of shape ``(n_samples, n_features)`` for vector
        featurizers, or ``list[dict]`` for graph featurizers.
        """
        ...

    def fit_transform(self, sequences: list[str]) -> Any:
        """Fit on *sequences* and immediately transform them."""
        return self.fit(sequences).transform(sequences)

    # ------------------------------------------------------------------
    # Helpers common to vector featurizers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_index(vocab: list[str]) -> dict[str, int]:
        """Build a token→index lookup dict from a sorted vocabulary list."""
        return {tok: i for i, tok in enumerate(vocab)}

    @staticmethod
    def _safe_stack(rows: list[np.ndarray]) -> np.ndarray:
        """Stack rows into a 2-D array; return empty (0, 0) if no rows."""
        if not rows:
            return np.zeros((0, 0), dtype=np.float32)
        return np.stack(rows).astype(np.float32)

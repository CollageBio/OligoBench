"""oligobench.featurizers — sequence encodings for the oligonucleotide baselines.

All featurizers share a sklearn-like interface (fit / transform / fit_transform)
and accept HELM strings as input.

OneHotEncoder   position-wise one-hot (base · sugar · phosphate)
KMerCounts      k-mer frequency vectors (+ optional modified-monomer counts)

These two cover every baseline OligoBench reports: the OligoGym sweep selects
`kmer_123_mod` on both ASO datasets and `ohe_full` on both siRNA datasets, and
`harness.benchmarks` names the configurations built from them.
"""

from .base import BaseFeaturizer
from .kmer import KMerCounts
from .onehot import OneHotEncoder

__all__ = [
    "BaseFeaturizer",
    "OneHotEncoder",
    "KMerCounts",
]

# Registry used for introspection, and by the CLIs when they print what a
# featuriser is before a sweep runs.
FEATURIZER_REGISTRY: dict[str, dict] = {
    "OneHotEncoder": {
        "class": "oligobench.featurizers.OneHotEncoder",
        "output": "numpy array",
        "description": (
            "Position-wise one-hot encoding of HELM sequence components. "
            "Defaults to base identity only.  Input: HELM strings."
        ),
        "params": {
            "components": {
                "default": ["base"],
                "type": "list[str]",
                "description": (
                    'Components to encode: any subset of ["base", "sugar", "phosphate"]. '
                    'Defaults to ["base"] only — works for datasets without sugar/phosphate.'
                ),
            },
            "strands": {
                "default": None,
                "type": "list[str] | None",
                "description": "Strand IDs to include (None = all).",
            },
        },
        "requires": "numpy (core)",
    },
    "KMerCounts": {
        "class": "oligobench.featurizers.KMerCounts",
        "output": "numpy array",
        "description": (
            "K-mer frequency counts from base-token sequences. "
            "Preserves modification identity (e.g. [fA] ≠ A).  Input: HELM strings."
        ),
        "params": {
            "k": {
                "default": 1,
                "type": "int | list[int]",
                "description": "K-mer size(s).",
            },
            "modification_abundance": {
                "default": False,
                "type": "bool",
                "description": "Append sugar/phosphate modification counts.",
            },
            "strands": {
                "default": None,
                "type": "list[str] | None",
            },
        },
        "requires": "numpy (core)",
    },
}

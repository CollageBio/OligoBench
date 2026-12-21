"""
Curated oligonucleotide dataset catalog with local-cache downloader.

Datasets cover siRNA, ASO, and shRNA modalities sourced from peer-reviewed
publications.  Each dataset is downloaded once and stored permanently in a
local cache directory — no internet required after the first access.

Cache location (in order of precedence)
----------------------------------------
1. ``OLIGOBENCH_CACHE_DIR`` environment variable
2. ``~/.cache/oligobench/datasets/oligo/``

Download source
---------------
Files are fetched from the CollageBio HuggingFace dataset repository:
``https://huggingface.co/datasets/CollageBio/oligogym``

Upstream provenance
-------------------
Every dataset here is a faithful mirror of the corresponding file shipped in
the OligoGym package (``oligogym/resources/pkg_dataset/``).  Row counts,
column sets, and values are identical to the originals — see
:data:`OLIGOGYM_CITATION` and :data:`OLIGOGYM_REPO`.

Counts are measured, never declared
-----------------------------------
:data:`OLIGO_CATALOG` holds no row counts or target-gene counts.  Upstream
files can be refreshed, so a hardcoded figure would go stale silently.  Use
:meth:`OligoDataSource.stats` for measured numbers, or
:meth:`OligoDataSource.metadata`, which merges them in once the dataset is
cached.

Shared schema
-------------
Every dataset exposes the same columns, described by :data:`OLIGO_SCHEMA`:

* ``x``       — full chemistry in HELM notation (the modelling input)
* ``fasta``   — plain nucleotide sequence; strands joined by ``.`` for duplexes
* ``smiles``  — atom-level structure
* ``targets`` — target gene symbol, or the literal ``"undefined"`` when the
  source did not record one (see :data:`MISSING_TARGET`)
* ``y``       — the modelling label, as processed by OligoGym
* ``y_raw``   — the label before OligoGym's processing; differs from ``y`` for
  the four datasets that were clipped, rounded, or rescaled

``hwang_2024_1`` additionally carries ``cell_line`` and ``concentration``.

Catalog fields
--------------
Each entry in :data:`OLIGO_CATALOG` includes:

* ``canonical_name``  — Author_Year_N reference name as used in the original
  publication (e.g. ``"McQuisten_2007_1"``).  This is source-agnostic and
  stable across benchmarks.
* ``benchmark_ids``   — Dict mapping benchmark/collection name → that
  benchmark's identifier for this dataset
  (e.g. ``{"oligogym": "OpenASO"}``).  Extend this dict as the dataset
  is included in additional benchmarks — no schema change required.
* ``source_urls``     — Every upstream source for this dataset (DOIs, patent
  filings, code repos), mirroring OligoGym's ``source`` field verbatim.
  Some datasets are compiled from many documents: ``moe_neurotox_1`` is
  scraped from 13 separate WO (PCT) patent publications.  ``source_doi``
  is kept as the primary/first entry for backwards compatibility.
"""

from __future__ import annotations

import gzip
import os
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from ._measure import frame_stats, measured

# ---------------------------------------------------------------------------
# Shared schema
# ---------------------------------------------------------------------------

#: Sentinel the upstream files use in ``targets`` when no gene was recorded.
#: Two datasets (``martinelli_2023_1``, ``shmushkovich_2018_1``) use it on every
#: row, so they cannot support a target-gene feature at all.
MISSING_TARGET = "undefined"

#: Column roles shared by every dataset in the catalog.
OLIGO_SCHEMA: dict[str, str] = {
    "sequence_column": "x",              # HELM — chemistry-aware identity
    "plain_sequence_column": "fasta",    # nucleotide letters only
    "structure_column": "smiles",
    "gene_column": "targets",
    "label_column": "y",
    "raw_label_column": "y_raw",
}

# ---------------------------------------------------------------------------
# Dataset catalog
# ---------------------------------------------------------------------------

#: Base URL for raw file downloads (HuggingFace dataset repo).
_HF_BASE = (
    "https://huggingface.co/datasets/CollageBio/oligogym/resolve/main"
)

#: Upstream project these datasets are mirrored from.
OLIGOGYM_REPO = "https://github.com/Roche/OligoGym"

#: BibTeX for the OligoGym paper.  Cite this alongside each dataset's own
#: primary source when using this collection.
OLIGOGYM_CITATION = """\
@article{rotrattanadumrong2026oligogym,
  title={OligoGym: Curated Datasets and Benchmarks for Oligonucleotide Drug Discovery},
  author={Rotrattanadumrong, Rachapun and De Donno, Carlo},
  journal={Advances in Neural Information Processing Systems},
  volume={38},
  year={2026}
}"""

#: Full metadata catalog.
OLIGO_CATALOG: dict[str, dict[str, Any]] = {
    "ichihara_2007_1": {
        "name": "ichihara_2007_1",
        "canonical_name": "Ichihara_2007_1",
        "benchmark_ids": {"oligogym": "Huesken"},
        "modality": "sirna",
        "task": "regression",
        "collection": "activity",
        "model_system": "in_vitro",
        "description": (
            "Unmodified siRNA potency screen (GFP/eCFP-eYFP dual reporter assay). "
            "Label: percentage inhibition relative to control."
        ),
        "label_description": "Percentage inhibition relative to control (eCFP-eYFP dual reporter assay)",
        "rec_split": "random",
        "rec_metrics": ["spearmanr", "pearsonr"],
        "source_doi": "https://doi.org/10.1093/nar/gkm699",
    },
    "ichihara_2007_2": {
        "name": "ichihara_2007_2",
        "canonical_name": "Ichihara_2007_2",
        "benchmark_ids": {"oligogym": "Ichihara"},
        "modality": "sirna",
        "task": "regression",
        "collection": "activity",
        "model_system": "in_vitro",
        "description": (
            "Unmodified siRNA potency data from five heterogeneous assay studies. "
            "Lower data quality than ichihara_2007_1 due to mixed protocols."
        ),
        "label_description": "Percentage inhibition relative to control (various assays)",
        "rec_split": "random",
        "rec_metrics": ["spearmanr", "pearsonr"],
        "source_doi": "https://doi.org/10.1093/nar/gkm699",
    },
    "alharbi_2020_1": {
        "name": "alharbi_2020_1",
        "canonical_name": "Alharbi_2020_1",
        "benchmark_ids": {"oligogym": "TLR7"},
        "modality": "aso",
        "task": "regression",
        "collection": "immunomodulation",
        "model_system": "in_vitro",
        "description": (
            "2'-OMe gapmer ASO screen for TLR7 response. "
            "Measured by NF-κB-Luciferase reporter in HEK293-TLR7 cells."
        ),
        "label_description": "TLR7 level relative to Resiquimod (=1.0) at 100 nM ASO",
        "rec_split": "random",
        "rec_metrics": ["spearmanr", "pearsonr"],
        "source_doi": "https://doi.org/10.1093/nar/gkaa523",
    },
    "alharbi_2020_2": {
        "name": "alharbi_2020_2",
        "canonical_name": "Alharbi_2020_2",
        "benchmark_ids": {"oligogym": "TLR8"},
        "modality": "aso",
        "task": "regression",
        "collection": "immunomodulation",
        "model_system": "in_vitro",
        "description": (
            "2'-OMe gapmer ASO screen for TLR8 response. "
            "Measured by NF-κB-Luciferase reporter in HEK293-TLR8 cells."
        ),
        "label_description": "TLR8 level relative to Resiquimod (=100) at 100 nM ASO",
        "rec_split": "random",
        "rec_metrics": ["spearmanr", "pearsonr"],
        "source_doi": "https://doi.org/10.1093/nar/gkaa523",
    },
    "hagedorn_2022_1": {
        "name": "hagedorn_2022_1",
        "canonical_name": "Hagedorn_2022_1",
        "benchmark_ids": {"oligogym": "Neurotox LNA"},
        "modality": "aso",
        "task": "regression",
        "collection": "toxicity",
        "model_system": "in_vitro",
        "description": (
            "Acute neurotoxicity of LNA gapmer ASOs measured by calcium "
            "oscillation score in primary neurons."
        ),
        "label_description": "Calcium oscillation score",
        "rec_split": "random",
        "rec_metrics": ["spearmanr", "pearsonr"],
        "source_doi": "https://doi.org/10.1089/nat.2021.0071",
    },
    "hwang_2024_1": {
        "name": "hwang_2024_1",
        "canonical_name": "Hwang_2024_1",
        "benchmark_ids": {"oligogym": "ASOptimizer"},
        "modality": "aso",
        "task": "regression",
        "collection": "activity",
        "model_system": "in_vitro",
        "description": (
            "Large-scale gapmer ASO inhibitory activity dataset collected "
            "from patents and publications across 18 mRNA targets."
        ),
        "label_description": "Percentage inhibition of target mRNA relative to untreated controls",
        "rec_split": "random",
        "rec_metrics": ["spearmanr", "pearsonr"],
        "source_doi": "https://doi.org/10.1016/j.omtn.2024.102186",
    },
    "knott_2014_1": {
        "name": "knott_2014_1",
        "canonical_name": "Knott_2014_1",
        "benchmark_ids": {"oligogym": "Sherwood"},
        "modality": "shrna",
        "task": "regression",
        "collection": "activity",
        "model_system": "in_vitro",
        "description": (
            "Large-scale shRNA (miR-30 scaffold) screen using DSIR algorithm "
            "for sequence selection. MinMax-scaled sort-seq fluorescence scores."
        ),
        "label_description": "MinMax-scaled sort-seq score (fluorescence reporter in 3'-UTR)",
        "rec_split": "random",
        "rec_metrics": ["spearmanr", "pearsonr"],
        "source_doi": "https://doi.org/10.1016/j.molcel.2014.10.025",
    },
    "moe_neurotox_1": {
        "name": "moe_neurotox_1",
        "canonical_name": "MOE_Neurotox_1",
        "benchmark_ids": {"oligogym": "Neurotox MOE"},
        "modality": "aso",
        "task": "regression",
        "collection": "acute neurotoxicity",
        "model_system": "in_vivo",
        "description": (
            "Acute neurotoxicity of MOE-modified ASOs from patent data. "
            "Functional Observational Battery (FOB) score in mice."
        ),
        "label_description": "Rounded 3h FOB score in mice (0=safe, 7=toxic)",
        "rec_split": "random",
        "rec_metrics": ["spearmanr", "pearsonr"],
        "source_doi": "https://patents.google.com/patent/WO2020172559A1",
        # Scraped from 13 separate WO (PCT) publications.  Note these are PCT
        # filings, *not* the USPTO filings behind ASO Atlas 2 — which is why
        # the two mouse-FOB collections share only ~2% of their compounds.
        "source_urls": [
            "https://patents.google.com/patent/WO2020172559A1",
            "https://patents.google.com/patent/WO2016168592A2",
            "https://patents.google.com/patent/WO2021021673A1",
            "https://patents.google.com/patent/WO2015153800A2",
            "https://patents.google.com/patent/WO2020205463A1",
            "https://patents.google.com/patent/WO2020006267A1",
            "https://patents.google.com/patent/WO2020023737A1",
            "https://patents.google.com/patent/WO2020243292A1",
            "https://patents.google.com/patent/WO2020106996A1",
            "https://patents.google.com/patent/WO2022026589A1",
            "https://patents.google.com/patent/WO2022165122A1",
            "https://patents.google.com/patent/WO2021174019A1",
            "https://patents.google.com/patent/WO2022032060A2",
        ],
    },
    "martinelli_2023_1": {
        "name": "martinelli_2023_1",
        "canonical_name": "Martinelli_2023_1",
        "benchmark_ids": {"oligogym": "siRNAmod"},
        "modality": "sirna",
        "task": "regression",
        "collection": "activity",
        "model_system": "undefined",
        "description": (
            "Curated siRNA potency dataset with sugar and base information only. "
            "Label: percentage knockdown of target mRNA."
        ),
        "label_description": "Percentage knockdown of target mRNA",
        "rec_split": "random",
        "rec_metrics": ["spearmanr", "pearsonr"],
        "source_doi": "https://doi.org/10.1016/j.ygeno.2024.110815",
    },
    "mcquisten_2007_1": {
        "name": "mcquisten_2007_1",
        "canonical_name": "McQuisten_2007_1",
        "benchmark_ids": {"oligogym": "OpenASO"},
        "modality": "aso",
        "task": "regression",
        "collection": "activity",
        "model_system": "undefined",
        "description": (
            "ASO activity dataset from IDT (full phosphorothioate backbone, "
            "no chimeric sequences). Compiled from a defunct ASO database and patents."
        ),
        "label_description": "Activity 0 (full inhibition) to 1 (no effect) from protein/mRNA assays",
        "rec_split": "random",
        "rec_metrics": ["spearmanr", "pearsonr"],
        "source_doi": "https://doi.org/10.1186/1471-2105-8-184",
        "source_urls": [
            "https://doi.org/10.1186/1471-2105-8-184",
            "https://github.com/lackeylela/openASO",
        ],
    },
    "papargyri_2020_1": {
        "name": "papargyri_2020_1",
        "canonical_name": "Papargyri_2020_1",
        "benchmark_ids": {"oligogym": "Cytotox LNA"},
        "modality": "aso",
        "task": "regression",
        "collection": "toxicity",
        "model_system": "in_vitro",
        "description": (
            "LNA gapmer ASO cytotoxicity study examining nucleobase/LNA "
            "sequence effects. MinMax-scaled caspase levels in HeLa cells."
        ),
        "label_description": "MinMax-scaled average caspase level (N=3) in HeLa cells",
        "rec_split": "random",
        "rec_metrics": ["spearmanr", "pearsonr"],
        "source_doi": "https://doi.org/10.1016/j.omtn.2019.12.011",
    },
    "shmushkovich_2018_1": {
        "name": "shmushkovich_2018_1",
        "canonical_name": "Shmushkovich_2018_1",
        "benchmark_ids": {"oligogym": "Shmushkovich"},
        "modality": "sirna",
        "task": "regression",
        "collection": "activity",
        "model_system": "in_vitro",
        "description": (
            "Cholesterol-conjugated siRNA efficacy screen using dual luciferase "
            "reporter in HeLa cells at 1 μM."
        ),
        "label_description": "Percentage remaining relative to control (dual luciferase, 1 μM)",
        "rec_split": "random",
        "rec_metrics": ["spearmanr", "pearsonr"],
        "source_doi": "https://doi.org/10.1093/nar/gky745",
    },
}

# Single-source datasets get ``source_urls`` derived from ``source_doi`` so
# every entry exposes the same field regardless of how many sources it has.
for _meta in OLIGO_CATALOG.values():
    _meta.setdefault("source_urls", [_meta["source_doi"]])
del _meta


# ---------------------------------------------------------------------------
# Cache helpers
# ---------------------------------------------------------------------------

def _cache_dir() -> Path:
    """Return the local cache directory, creating it if necessary."""
    env = os.environ.get("OLIGOBENCH_CACHE_DIR")
    base = Path(env) if env else Path.home() / ".cache" / "oligobench" / "datasets" / "oligo"
    base.mkdir(parents=True, exist_ok=True)
    return base


def _hf_csv_url(key: str) -> str:
    return f"{_HF_BASE}/{key}.csv.gz"


# ---------------------------------------------------------------------------
# OligoDataSource
# ---------------------------------------------------------------------------

class OligoDataSource:
    """
    Manages the curated oligonucleotide dataset catalog with a local cache.

    Datasets are downloaded once and stored permanently at
    ``~/.cache/oligobench/datasets/oligo/`` (or ``OLIGOBENCH_CACHE_DIR``).
    After the first download, everything works fully offline.

    Parameters
    ----------
    timeout:  HTTP timeout in seconds for downloads (default 120 s).
    """

    def __init__(self, timeout: float = 120.0) -> None:
        self._timeout = timeout

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def cache_dir(self) -> Path:
        return _cache_dir()

    def list_datasets(self) -> list[dict[str, Any]]:
        """Return metadata for all datasets, including measured counts if cached."""
        return [self.metadata(key) for key in OLIGO_CATALOG]

    def is_cached(self, key: str) -> bool:
        """Return ``True`` if *key* has been downloaded to the local cache."""
        self._validate(key)
        return self._local_path(key).exists()

    def download(self, key: str, force: bool = False) -> Path:
        """
        Download dataset *key* to the local cache and return the local path.

        If the file already exists and ``force`` is ``False``, the cached
        copy is returned immediately without re-downloading.

        Parameters
        ----------
        key:    Dataset key from :data:`OLIGO_CATALOG`.
        force:  If ``True``, re-download even if the file is cached.
        """
        self._validate(key)
        local = self._local_path(key)

        if local.exists() and not force:
            return local

        url = _hf_csv_url(key)

        try:
            with httpx.Client(timeout=self._timeout, follow_redirects=True) as client:
                response = client.get(url)
                response.raise_for_status()
        except httpx.HTTPError as exc:
            raise RuntimeError(
                f"Failed to download '{key}' from {url}: {exc}"
            ) from exc

        local.write_bytes(response.content)
        return local

    def load(self, key: str, force_download: bool = False) -> pd.DataFrame:
        """
        Load dataset *key* as a :class:`pandas.DataFrame`.

        Downloads if not yet cached.  Columns: ``x`` (HELM string),
        ``y`` (label), ``targets`` (mRNA target identifier).

        Parameters
        ----------
        key:              Dataset key from :data:`OLIGO_CATALOG`.
        force_download:   Re-download even if cached.
        """
        local = self.download(key, force=force_download)
        with gzip.open(local, "rt", encoding="utf-8") as fh:
            df = pd.read_csv(fh)
        return df

    def stats(self, key: str, download: bool = False) -> dict[str, Any]:
        """Measure dataset *key* directly from the cached file.

        Every count comes from the data, so a refreshed upstream file is
        reflected automatically.  Returns ``{}`` when the dataset is not cached
        and *download* is False, rather than reporting a stale figure.

        Parameters
        ----------
        key:       Dataset key from :data:`OLIGO_CATALOG`.
        download:  Fetch the file first if it is not cached yet.
        """
        self._validate(key)
        if download:
            self.download(key)
        elif not self.is_cached(key):
            return {}

        path = self._local_path(key)

        def _compute() -> dict[str, Any]:
            # Read the cached file directly rather than via load(), which would
            # route through download() and could silently fetch over the network.
            with gzip.open(path, "rt", encoding="utf-8") as fh:
                df = pd.read_csv(fh)
            out = frame_stats(
                df,
                sequence_column=OLIGO_SCHEMA["sequence_column"],
                gene_column=OLIGO_SCHEMA["gene_column"],
                label_columns=[OLIGO_SCHEMA["label_column"]],
            )

            plain = OLIGO_SCHEMA["plain_sequence_column"]
            if plain in df.columns:
                # Distinct from n_compounds: plain sequence ignores chemistry, so
                # the gap between the two is how much modification diversity a
                # sequence-only model would collapse.
                out["n_sequences"] = int(df[plain].nunique())

            gene_col = OLIGO_SCHEMA["gene_column"]
            if gene_col in df.columns:
                usable = df[gene_col].notna() & (
                    df[gene_col].astype(str).str.strip() != MISSING_TARGET
                )
                out["n_usable_target_rows"] = int(usable.sum())
                out["n_targets"] = int(df.loc[usable, gene_col].nunique())

            label, raw = OLIGO_SCHEMA["label_column"], OLIGO_SCHEMA["raw_label_column"]
            for col in (label, raw):
                if col in df.columns:
                    s = pd.to_numeric(df[col], errors="coerce")
                    out[f"{col}_range"] = [
                        round(float(s.min()), 4),
                        round(float(s.max()), 4),
                    ]
                    out[f"{col}_mean"] = round(float(s.mean()), 4)
                    out[f"{col}_n_unique"] = int(s.nunique())
            if label in df.columns and raw in df.columns:
                a = pd.to_numeric(df[label], errors="coerce")
                b = pd.to_numeric(df[raw], errors="coerce")
                both = a.notna() & b.notna()
                # False means OligoGym transformed the label (clip/round/rescale),
                # so y_raw carries information y does not.
                out["y_equals_y_raw"] = bool((a[both] == b[both]).all())

            for col in ("cell_line", "concentration"):
                if col in df.columns:
                    out[f"n_unique_{col}"] = int(df[col].nunique())
            return out

        return measured(path, _compute)

    def metadata(self, key: str) -> dict[str, Any]:
        """Return catalog metadata, plus measured stats when *key* is cached.

        The catalog itself declares no counts — see :meth:`stats`.
        """
        self._validate(key)
        return {
            **OLIGO_CATALOG[key],
            "cached": self.is_cached(key),
            **OLIGO_SCHEMA,
            **self.stats(key),
        }

    def download_all(self, force: bool = False) -> dict[str, Path]:
        """Download all datasets and return a mapping of key → local path."""
        return {key: self.download(key, force=force) for key in OLIGO_CATALOG}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _validate(self, key: str) -> None:
        if key not in OLIGO_CATALOG:
            available = sorted(OLIGO_CATALOG.keys())
            raise KeyError(
                f"Unknown dataset key '{key}'. Available: {available}"
            )

    def _local_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.csv.gz"

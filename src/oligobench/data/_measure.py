"""
Measured dataset statistics — counts are never declared, only observed.

Upstream dataset releases change: rows are added, columns appear, a target
column gets renormalised.  Any count baked into a catalog is therefore wrong
the moment the source is refreshed, and wrong silently.  Every count this
package reports comes from the file that is actually on disk.

Two consequences worth knowing:

* A count is only available once the data is cached locally.  Callers get
  ``None`` rather than a guess when it is not, so a missing measurement is
  visibly missing instead of quietly stale.
* Measurements are memoised on the file's identity (path, size, mtime), so
  repeated metadata calls are cheap but a re-downloaded file is re-measured
  automatically.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import pandas as pd

__all__ = ["frame_stats", "measured", "clear_measurement_cache"]


# key: (path, size, mtime_ns) → measured stats
_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}


def _identity(path: Path) -> tuple[str, int, int] | None:
    """Return a value that changes whenever *path*'s contents could have."""
    try:
        st = path.stat()
    except OSError:
        return None
    return (str(path), st.st_size, st.st_mtime_ns)


def measured(
    path: Path,
    compute: Callable[[], dict[str, Any]],
) -> dict[str, Any]:
    """Return ``compute()`` for *path*, memoised on the file's current identity.

    Returns an empty dict if *path* does not exist, which is how an uncached
    dataset reports "not measured" without fabricating a count.
    """
    ident = _identity(path)
    if ident is None:
        return {}
    if ident not in _CACHE:
        _CACHE[ident] = compute()
    return _CACHE[ident]


def clear_measurement_cache() -> None:
    """Drop all memoised measurements (used by tests)."""
    _CACHE.clear()


def frame_stats(
    df: pd.DataFrame,
    *,
    sequence_column: str | None = None,
    gene_column: str | None = None,
    label_columns: list[str] | None = None,
) -> dict[str, Any]:
    """Measure the counts every dataset in this package reports.

    Only keys whose source column is actually present are included, so the
    result describes the file as it is rather than as a catalog expects it.

    Returns
    -------
    dict with ``n_records`` and ``columns`` always present, plus
    ``n_compounds`` (unique sequences), ``n_targets`` (unique non-null target
    genes), and ``n_labelled`` (rows with at least one non-null label) when the
    corresponding columns exist.
    """
    stats: dict[str, Any] = {
        "n_records": int(len(df)),
        "columns": list(df.columns),
    }

    if sequence_column and sequence_column in df.columns:
        stats["n_compounds"] = int(df[sequence_column].nunique())

    if gene_column and gene_column in df.columns:
        stats["n_targets"] = int(df[gene_column].nunique())
        stats["n_with_target"] = int(df[gene_column].notna().sum())

    present_labels = [c for c in (label_columns or []) if c in df.columns]
    if present_labels:
        # A label may hold a scalar or a variable-length array of replicates;
        # "labelled" means at least one usable value either way.
        def _has_value(col: pd.Series) -> pd.Series:
            if col.dtype == object:
                return col.map(
                    lambda v: v is not None
                    and (len(v) > 0 if hasattr(v, "__len__") else True)
                )
            return col.notna()

        mask = _has_value(df[present_labels[0]])
        for col in present_labels[1:]:
            mask = mask | _has_value(df[col])
        stats["n_labelled"] = int(mask.sum())
        stats["label_columns_present"] = present_labels

    return stats

"""
Binding Site Finder
===================
Locate where an ASO hybridizes to its target mRNA using wobble-aware
reverse-complement search, then extract the mRNA context window for LLM
feature generation.

Two data paths are supported:

* **rna_context** (ASO Atlas paper): a pre-extracted mRNA window is already
  in the dataset.  The finder validates that the ASO's RC actually appears
  there (with wobble tolerance) and returns the window as-is.

* **Gene name + transcript file** (OligoGym and similar): the canonical NM_
  isoform is loaded from a cached .fna file (auto-downloaded via
  NCBIGeneDownloader if ``auto_download=True``).  A wobble-aware sliding
  window search locates the binding site; ``context_window`` nucleotides of
  flanking mRNA are returned.

For rows where no binding site is found the result is marked
``found=False`` and ``context_window_seq`` is an empty string.  The
experiment pipeline should pad LLM features to zero for those rows and use
only the base ASO encoding.

Public API
----------
- ``reverse_complement(seq)``       – DNA/RNA RC, returns RNA alphabet
- ``wobble_search(...)``            – sliding-window search with wobble scoring
- ``BindingResult``                 – dataclass returned by BindingSiteFinder
- ``BindingSiteFinder``             – high-level class; use ``find()`` or
                                      ``find_batch()``
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd


# ---------------------------------------------------------------------------
# Alphabet helpers
# ---------------------------------------------------------------------------

_DNA_TO_RNA = str.maketrans("Tt", "Uu")
_RC_TABLE_RNA = str.maketrans("ACGUacgu", "UGCAugca")


def _to_rna(seq: str) -> str:
    """Normalise a DNA or RNA sequence to uppercase RNA (T → U)."""
    return seq.upper().translate(_DNA_TO_RNA)


def reverse_complement(seq: str) -> str:
    """Return the reverse complement of a DNA or RNA sequence in RNA alphabet.

    Examples
    --------
    >>> reverse_complement("ATCG")   # DNA input
    'CGAU'
    >>> reverse_complement("AUCG")   # RNA input
    'CGAU'
    """
    rna = _to_rna(seq)
    return rna.translate(_RC_TABLE_RNA)[::-1]


# ---------------------------------------------------------------------------
# Per-position wobble scoring
# ---------------------------------------------------------------------------
# We compare rc_aso[i] with mrna_window[i] directly (both in RNA alphabet).
# An exact character match means the ASO base paired Watson-Crick with the
# mRNA base (score 0).  Wobble (G·U) shows up in this comparison as:
#   (C, U)  →  ASO had G, mRNA has U  →  G·U wobble
#   (A, G)  →  ASO had U, mRNA has G  →  U·G wobble (same pair, flipped)
# Everything else is a true mismatch (score 1.0).

_WOBBLE_RC_PAIRS = {("C", "U"), ("A", "G")}


def _pair_score(a: str, b: str, allow_wobble: bool) -> float:
    """Score a single position when comparing RC-of-ASO vs mRNA window.

    Parameters
    ----------
    a:  base from the reverse-complement of the ASO (RNA alphabet).
    b:  base from the mRNA window at the same position (RNA alphabet).

    Returns
    -------
    0.0   Exact match  →  Watson-Crick pairing in the duplex
    0.5   Wobble pair (G·U or U·G) when allow_wobble is True
    1.0   Mismatch (or wobble when allow_wobble is False)
    """
    if a == b:
        return 0.0
    if allow_wobble and (a, b) in _WOBBLE_RC_PAIRS:
        return 0.5
    return 1.0


# ---------------------------------------------------------------------------
# Core search
# ---------------------------------------------------------------------------

@dataclass
class SearchHit:
    """A candidate binding site found by wobble_search."""
    pos: int           # 0-based start in the (RNA) target sequence
    score: float       # total mismatch score (lower is better)
    n_wobble: int      # number of G·U wobble pairs
    matched_seq: str   # mRNA subsequence at the hit


def wobble_search(
    aso_seq: str,
    mrna_seq: str,
    max_mismatches: float = 2.0,
    allow_wobble: bool = True,
) -> list[SearchHit]:
    """Slide the RC of ``aso_seq`` along ``mrna_seq`` with wobble-aware scoring.

    Both sequences are normalised to RNA alphabet internally.

    Parameters
    ----------
    aso_seq:
        ASO base sequence, 5'→3', DNA or RNA alphabet.
    mrna_seq:
        Target mRNA sequence, RNA or DNA alphabet (normalised internally).
    max_mismatches:
        Maximum cumulative mismatch score to accept a hit.  Use 0 for exact
        matching; 0.5–2 for biologically realistic tolerance.  Wobble pairs
        contribute 0.5 each when *allow_wobble* is True.
    allow_wobble:
        If True, G·U pairs score 0.5 instead of 1.0.

    Returns
    -------
    List of :class:`SearchHit` objects sorted by score (best first), then
    position.  Empty list if no hit within *max_mismatches*.
    """
    rc = reverse_complement(aso_seq)          # RC of ASO in RNA alphabet
    mrna = _to_rna(mrna_seq)
    L = len(rc)
    M = len(mrna)
    hits: list[SearchHit] = []

    for i in range(M - L + 1):
        window = mrna[i: i + L]
        score = 0.0
        n_wobble = 0
        for a, b in zip(rc, window):
            s = _pair_score(a, b, allow_wobble)
            score += s
            if s == 0.5:
                n_wobble += 1
            if score > max_mismatches:
                break
        else:
            hits.append(SearchHit(pos=i, score=score,
                                  n_wobble=n_wobble, matched_seq=window))

    hits.sort(key=lambda h: (h.score, h.pos))
    return hits


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class BindingResult:
    """Outcome of a single ASO binding-site search."""
    found: bool
    aso_seq: str                  # normalised DNA sequence used for search
    binding_site_seq: str         # mRNA subsequence at match (RNA alphabet)
    context_window_seq: str       # wider mRNA window for LLM (RNA alphabet)
    match_score: float            # total mismatch score (0.0 = perfect)
    n_wobble: int                 # G·U wobble pairs in the match
    match_pos: Optional[int]      # 0-based position in transcript/context
    source: str                   # "rna_context" | "transcript" | "none"
    isoforms_matched: int = 0
    total_isoforms: int = 0


_NO_RESULT = BindingResult(
    found=False, aso_seq="", binding_site_seq="",
    context_window_seq="", match_score=float("inf"),
    n_wobble=0, match_pos=None, source="none",
)


# ---------------------------------------------------------------------------
# BindingSiteFinder
# ---------------------------------------------------------------------------

class BindingSiteFinder:
    """Locate ASO binding sites on target mRNAs and extract context windows.

    Parameters
    ----------
    reference_dir:
        Directory containing cached ``{GENE}.fna`` files.  Defaults to the
        same cache used by :class:`NCBIGeneDownloader`
        (``~/.cache/oligobench/transcripts/``).
    context_window:
        Number of mRNA nucleotides to include on each side of the binding
        site in ``context_window_seq`` (used as LLM input).
    max_mismatches:
        Maximum total mismatch score accepted by the wobble search.
    allow_wobble:
        Whether G·U pairs count as 0.5 mismatches (recommended: True).
    auto_download:
        If True and a gene's ``.fna`` file is not cached, attempt to
        download it via :class:`NCBIGeneDownloader`.  Requires
        ``NCBI_EMAIL`` env var.

    Usage
    -----
    ::

        finder = BindingSiteFinder()
        df = finder.find_batch(
            df,
            aso_col="aso_sequence_5_to_3",
            gene_col="targets",            # OligoGym
            rna_context_col=None,
        )
        # df now has: binding_site_found, binding_site_seq,
        #             mrna_context_window, binding_match_score columns
    """

    def __init__(
        self,
        reference_dir: Optional[str | Path] = None,
        context_window: int = 60,
        max_mismatches: float = 2.0,
        allow_wobble: bool = True,
        auto_download: bool = True,
    ) -> None:
        self.context_window = context_window
        self.max_mismatches = max_mismatches
        self.allow_wobble = allow_wobble
        self.auto_download = auto_download
        self._gene_cache: dict[str, Optional[dict]] = {}  # gene → transcript info

        # Resolve reference_dir
        if reference_dir is not None:
            self.reference_dir = Path(reference_dir)
        else:
            import os
            env = os.environ.get("OLIGOBENCH_TRANSCRIPTS_DIR")
            self.reference_dir = (
                Path(env)
                if env
                else Path.home() / ".cache" / "oligobench" / "transcripts"
            )
        self.reference_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Internal: transcript loading
    # ------------------------------------------------------------------

    def _fna_path(self, gene_name: str) -> Path:
        return self.reference_dir / f"{gene_name}.fna"

    def _load_gene(self, gene_name: str) -> Optional[dict]:
        """Return {canonical_seq, all_transcripts} for gene_name, or None."""
        if gene_name in self._gene_cache:
            return self._gene_cache[gene_name]

        fna = self._fna_path(gene_name)

        # Auto-download if missing
        if not fna.exists() and self.auto_download:
            try:
                from oligobench.data.ncbi_genes import NCBIGeneDownloader
                dl = NCBIGeneDownloader()
                dl.download_gene_transcripts(gene_name)
            except Exception as e:
                import warnings
                warnings.warn(
                    f"BindingSiteFinder: failed to download transcript for "
                    f"'{gene_name}': {e}. "
                    "Set NCBI_EMAIL env var (required by NCBI Entrez).",
                    RuntimeWarning, stacklevel=2,
                )

        if not fna.exists():
            self._gene_cache[gene_name] = None
            return None

        # Parse transcripts — prefer curated NM_/NR_ isoforms; fall back to
        # predicted XM_/XR_ if no curated isoforms are present in the file.
        _CURATED   = ("NM_", "NR_")
        _PREDICTED = ("XM_", "XR_")

        def _parse_fna(fna_path: Path, prefixes: tuple) -> dict[str, str]:
            seqs: dict[str, str] = {}
            cur_id: Optional[str] = None
            buf: list[str] = []
            for line in fna_path.read_text(errors="replace").splitlines():
                if line.startswith(">"):
                    if cur_id:
                        seqs[cur_id] = "".join(buf).upper()
                    acc = line[1:].split()[0]
                    cur_id = acc if acc.startswith(prefixes) else None
                    buf = []
                elif cur_id:
                    buf.append(line.strip())
            if cur_id:
                seqs[cur_id] = "".join(buf).upper()
            return seqs

        transcripts = _parse_fna(fna, _CURATED)
        if not transcripts:
            transcripts = _parse_fna(fna, _PREDICTED)

        if not transcripts:
            self._gene_cache[gene_name] = None
            return None

        canonical = max(transcripts, key=lambda k: len(transcripts[k]))
        info = {"canonical_seq": transcripts[canonical],
                "canonical_acc": canonical,
                "all_transcripts": transcripts}
        self._gene_cache[gene_name] = info
        return info

    # ------------------------------------------------------------------
    # Internal: extract context window
    # ------------------------------------------------------------------

    def _context(self, mrna_rna: str, pos: int, aso_len: int) -> str:
        """Extract flanked context window around binding site."""
        start = max(0, pos - self.context_window)
        end = min(len(mrna_rna), pos + aso_len + self.context_window)
        return mrna_rna[start:end]

    # ------------------------------------------------------------------
    # Public: single-row search
    # ------------------------------------------------------------------

    def find(
        self,
        aso_seq: str,
        gene_name: Optional[str] = None,
        rna_context: Optional[str] = None,
    ) -> BindingResult:
        """Find binding site for one ASO.

        Search priority
        ---------------
        1. If *rna_context* is provided, validate the ASO binds there.
        2. Else if *gene_name* is provided, search the full transcript.
        3. Otherwise return a ``found=False`` result.

        Parameters
        ----------
        aso_seq:
            ASO base sequence (DNA alphabet, 5'→3').
        gene_name:
            Target gene symbol (e.g. ``"GNA11"``).  Used to locate/download
            the ``.fna`` transcript file.
        rna_context:
            Pre-extracted mRNA context string (ASO Atlas paper).  The finder
            confirms the ASO's RC appears within this window.

        Returns
        -------
        :class:`BindingResult`
        """
        aso_clean = aso_seq.strip().upper().replace("U", "T")  # keep as DNA

        # --- Path 1: validate rna_context ---
        if rna_context and isinstance(rna_context, str) and len(rna_context) > 3:
            hits = wobble_search(
                aso_clean, rna_context,
                max_mismatches=self.max_mismatches,
                allow_wobble=self.allow_wobble,
            )
            if hits:
                h = hits[0]
                ctx_rna = _to_rna(rna_context)
                binding_seq = ctx_rna[h.pos: h.pos + len(aso_clean)]
                return BindingResult(
                    found=True,
                    aso_seq=aso_clean,
                    binding_site_seq=binding_seq,
                    context_window_seq=ctx_rna,  # full rna_context is the window
                    match_score=h.score,
                    n_wobble=h.n_wobble,
                    match_pos=h.pos,
                    source="rna_context",
                    isoforms_matched=1,
                    total_isoforms=1,
                )
            # rna_context present but no match → fall through to transcript
            # (unusual; log-worthy in batch)

        # --- Path 2: full transcript search ---
        if gene_name and isinstance(gene_name, str) and gene_name.strip():
            gene_clean = gene_name.strip()
            if gene_clean.lower() in ("negative_control", "nan", ""):
                return _NO_RESULT
            info = self._load_gene(gene_clean)
            if info is None:
                return _NO_RESULT

            best_hit: Optional[SearchHit] = None
            best_acc: Optional[str] = None
            n_matched = 0

            for acc, seq in info["all_transcripts"].items():
                hits = wobble_search(
                    aso_clean, seq,
                    max_mismatches=self.max_mismatches,
                    allow_wobble=self.allow_wobble,
                )
                if hits:
                    n_matched += 1
                    if best_hit is None or hits[0].score < best_hit.score:
                        best_hit = hits[0]
                        best_acc = acc

            if best_hit is not None:
                # Use canonical if it matched, otherwise best hit
                canonical_seq = info["canonical_seq"]
                canonical_hits = wobble_search(
                    aso_clean, canonical_seq,
                    max_mismatches=self.max_mismatches,
                    allow_wobble=self.allow_wobble,
                )
                if canonical_hits:
                    use_hit = canonical_hits[0]
                    use_seq = canonical_seq
                else:
                    use_hit = best_hit
                    use_seq = info["all_transcripts"][best_acc]

                mrna_rna = _to_rna(use_seq)
                binding_seq = mrna_rna[use_hit.pos: use_hit.pos + len(aso_clean)]
                ctx = self._context(mrna_rna, use_hit.pos, len(aso_clean))
                return BindingResult(
                    found=True,
                    aso_seq=aso_clean,
                    binding_site_seq=binding_seq,
                    context_window_seq=ctx,
                    match_score=use_hit.score,
                    n_wobble=use_hit.n_wobble,
                    match_pos=use_hit.pos,
                    source="transcript",
                    isoforms_matched=n_matched,
                    total_isoforms=len(info["all_transcripts"]),
                )

        return _NO_RESULT

    # ------------------------------------------------------------------
    # Public: batch (DataFrame)
    # ------------------------------------------------------------------

    def find_batch(
        self,
        df: pd.DataFrame,
        aso_col: str = "aso_sequence_5_to_3",
        gene_col: Optional[str] = "targets",
        rna_context_col: Optional[str] = None,
        helm_col: Optional[str] = "x",
    ) -> pd.DataFrame:
        """Add binding-site columns to a DataFrame.

        Parameters
        ----------
        df:
            Input DataFrame.
        aso_col:
            Column containing ASO DNA sequences.  If absent or NaN for a
            row, the method falls back (in order) to: ``fasta`` column,
            then sequence extracted from *helm_col* (HELM notation).
        gene_col:
            Column containing target gene symbols.  Pass ``None`` to skip
            transcript search.
        rna_context_col:
            Column containing pre-extracted mRNA context strings.  Pass
            ``None`` if not available.
        helm_col:
            Last-resort fallback column with HELM strings for ASO sequence
            extraction.

        Returns
        -------
        DataFrame with five new columns:

        ``aso_sequence_5_to_3``  str  — the ASO sequence actually searched for,
                                 5'→3' in the DNA alphabet, resolved from
                                 whichever source column was available.  Empty
                                 when no sequence could be resolved.
        ``binding_site_found``   bool — whether a binding site was located.
        ``binding_site_seq``     str  — mRNA subsequence at the site (RNA).
        ``mrna_context_window``  str  — wider mRNA window for LLM input.
        ``binding_match_score``  float — mismatch score (0 = perfect).

        Rows without a match have empty strings and score = inf.
        """
        results = []
        # The sequence actually searched for, per row.  Emitted as
        # ``aso_sequence_5_to_3`` so that downstream consumers — in particular
        # LLM-generated feature scripts, whose prompts name this column — read
        # exactly the sequence the binding site was located with, rather than
        # having to re-derive it from whichever source column happened to exist.
        aso_seqs: list[str] = []
        n = len(df)
        genes_attempted: set[str] = set()
        n_found = 0

        for i, (_, row) in enumerate(df.iterrows()):
            if (i + 1) % 1000 == 0:
                print(f"  BindingSiteFinder: {i+1}/{n} rows processed "
                      f"({n_found} found so far)...")

            # --- Get ASO sequence (try multiple columns in priority order) ---
            aso: str = ""
            # 1. Explicit aso_col (e.g. aso_sequence_5_to_3)
            if aso_col and aso_col in df.columns:
                val = row.get(aso_col, "")
                if isinstance(val, str) and val.strip():
                    aso = val.strip().upper().replace("U", "T")
            # 2. fasta column (OligoGym datasets)
            if not aso and "fasta" in df.columns:
                val = row.get("fasta", "")
                if isinstance(val, str) and val.strip():
                    aso = val.strip().upper().replace("U", "T")
            # 3. HELM string (last resort)
            if not aso and helm_col and helm_col in df.columns:
                aso = _extract_seq_from_helm(str(row.get(helm_col, "")))

            if not aso:
                results.append(_NO_RESULT)
                aso_seqs.append("")
                continue
            aso_seqs.append(aso)

            # --- Get optional inputs ---
            rna_ctx: Optional[str] = None
            if rna_context_col and rna_context_col in df.columns:
                v = row.get(rna_context_col, "")
                if isinstance(v, str) and v.strip():
                    rna_ctx = v.strip()

            gene: Optional[str] = None
            if gene_col and gene_col in df.columns:
                v = row.get(gene_col, "")
                if isinstance(v, str) and v.strip():
                    gene = v.strip()
                    genes_attempted.add(gene)

            result = self.find(aso, gene_name=gene, rna_context=rna_ctx)
            if result.found:
                n_found += 1
            results.append(result)

        print(f"  BindingSiteFinder done: {n_found}/{n} rows with binding site "
              f"({100*n_found/max(n,1):.1f}%).")
        if genes_attempted:
            genes_found = sum(
                1 for g in genes_attempted if self._gene_cache.get(g) is not None
            )
            print(f"  Genes: {genes_found}/{len(genes_attempted)} with transcript file.")

        out = df.copy()
        out["aso_sequence_5_to_3"] = aso_seqs
        out["binding_site_found"]  = [r.found for r in results]
        out["binding_site_seq"]    = [r.binding_site_seq for r in results]
        out["mrna_context_window"] = [r.context_window_seq for r in results]
        out["binding_match_score"] = [r.match_score for r in results]
        # Transcript-relative position: the proxy for 5'UTR / CDS / 3'UTR
        # targeting, and required to slice a window around the site.
        out["binding_match_pos"]   = [r.match_pos for r in results]
        out["binding_n_wobble"]    = [r.n_wobble for r in results]
        return out


# ---------------------------------------------------------------------------
# HELM sequence extractor (no external deps)
# ---------------------------------------------------------------------------

# Matches any single nucleotide enclosed in parentheses: d(A), r(U), [cEt](G), etc.
# The base is always in the (BASE) notation regardless of the modification prefix.
_HELM_BASE_RE = re.compile(r"\(([ACGTUacgtu])\)")


def _extract_seq_from_helm(helm: str) -> str:
    """Extract bare nucleotide sequence from a HELM string.

    Handles standard and modified monomers: d(A), r(U), [cEt](G), [LNA](C), etc.
    The base letter is always enclosed in parentheses immediately after the
    monomer type — this pattern is invariant across HELM modification schemes.
    Returns uppercase DNA sequence (U→T).
    """
    if not helm or "RNA1{" not in helm:
        return ""
    bases = [m.group(1).upper() for m in _HELM_BASE_RE.finditer(helm)]
    return "".join(bases).replace("U", "T")

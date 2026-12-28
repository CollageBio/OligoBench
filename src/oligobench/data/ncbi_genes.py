"""
NCBI Gene downloader — fetch RefSeq transcript FASTA files via Bio.Entrez.

Credentials (required by NCBI) are read from environment variables:

    NCBI_EMAIL      Required — identifies your requests to NCBI.
    NCBI_API_KEY    Optional — raises rate limit from 3 to 10 req/s.

Output directory (in order of precedence):

1. ``output_dir`` constructor parameter
2. ``OLIGOBENCH_TRANSCRIPTS_DIR`` environment variable
3. ``~/.cache/oligobench/transcripts/`` (default)

Usage
-----
    from oligobench.data.ncbi_genes import NCBIGeneDownloader

    dl = NCBIGeneDownloader()                        # reads creds from env
    gene_id = dl.resolve_gene_symbol("MAPT", "human")
    fna_path = dl.download_gene_transcripts("MAPT")
    results  = dl.batch_download_genes(["MAPT", "APP", "PSEN1"])
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Cache directory
# ---------------------------------------------------------------------------

def _transcript_cache_dir() -> Path:
    """Return the local transcript cache directory, creating it if needed."""
    env = os.environ.get("OLIGOBENCH_TRANSCRIPTS_DIR")
    base = (
        Path(env)
        if env
        else Path.home() / ".cache" / "oligobench" / "transcripts"
    )
    base.mkdir(parents=True, exist_ok=True)
    return base


# ---------------------------------------------------------------------------
# NCBIGeneDownloader
# ---------------------------------------------------------------------------

class NCBIGeneDownloader:
    """
    Fetch gene transcripts from NCBI via Bio.Entrez.

    Parameters
    ----------
    email:      NCBI-required contact email.  Falls back to ``NCBI_EMAIL``.
    api_key:    Optional NCBI API key.  Falls back to ``NCBI_API_KEY``.
    output_dir: Where to save ``.fna`` files.  Falls back to
                ``OLIGOBENCH_TRANSCRIPTS_DIR`` or
                ``~/.cache/oligobench/transcripts/``.
    """

    #: Minimum delay between NCBI requests.
    #: NCBI policy: ≤3 req/s without a key, ≤10 req/s with one.
    _DELAY_NO_KEY: float = 0.34
    _DELAY_WITH_KEY: float = 0.11

    def __init__(
        self,
        email: str | None = None,
        api_key: str | None = None,
        output_dir: str | Path | None = None,
    ) -> None:
        self._email = email or os.environ.get("NCBI_EMAIL", "")
        self._api_key = api_key or os.environ.get("NCBI_API_KEY", "")
        self._output_dir = (
            Path(output_dir) if output_dir else _transcript_cache_dir()
        )
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._delay = self._DELAY_WITH_KEY if self._api_key else self._DELAY_NO_KEY

        if not self._email:
            raise ValueError(
                "NCBI requires an email address.  "
                "Set NCBI_EMAIL in your environment or pass email= explicitly."
            )

        try:
            from Bio import Entrez  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "biopython is required for NCBIGeneDownloader.  "
                "Install it with: pip install biopython"
            ) from exc

        self._configure_entrez()

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def output_dir(self) -> Path:
        """Directory where downloaded ``.fna`` files are stored."""
        return self._output_dir

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def resolve_gene_symbol(self, symbol: str, organism: str = "human") -> int:
        """
        Resolve a gene symbol to its NCBI Gene ID.

        Parameters
        ----------
        symbol:   Gene symbol, e.g. ``"MAPT"``.
        organism: Common or scientific name, e.g. ``"human"``, ``"Mus musculus"``.

        Returns
        -------
        int
            NCBI Gene ID (e.g. ``4137`` for human MAPT).

        Raises
        ------
        ValueError
            If no matching gene is found.
        """
        from Bio import Entrez

        query = (
            f"{symbol}[Gene Name] AND {organism}[Organism] AND alive[prop]"
        )
        with Entrez.esearch(db="gene", term=query, retmax=1) as handle:
            record = Entrez.read(handle)
        time.sleep(self._delay)

        ids = record.get("IdList", [])
        if not ids:
            raise ValueError(
                f"No NCBI Gene ID found for symbol={symbol!r}, "
                f"organism={organism!r}"
            )
        return int(ids[0])

    def download_gene_transcripts(
        self,
        symbol: str,
        organism: str = "human",
        force: bool = False,
    ) -> Path:
        """
        Download all RefSeq transcript isoforms for a gene and save as
        ``{SYMBOL}.fna``.

        Uses the gene→nuccore RefSeq elink so only curated NM_/NR_
        transcripts are retrieved.

        Parameters
        ----------
        symbol:   Gene symbol (e.g. ``"MAPT"``).
        organism: Organism common name (default ``"human"``).
        force:    Re-download even if the file already exists.

        Returns
        -------
        Path
            Path to the saved ``.fna`` file.

        Raises
        ------
        RuntimeError
            If NCBI returns no RefSeq transcripts for the gene.
        """
        from Bio import Entrez

        out_path = self._output_dir / f"{symbol.upper()}.fna"
        if out_path.exists() and not force:
            return out_path

        gene_id = self.resolve_gene_symbol(symbol, organism)

        # gene → nuccore (RefSeq RNA) link
        with Entrez.elink(
            dbfrom="gene",
            db="nuccore",
            id=str(gene_id),
            linkname="gene_nuccore_refseqrna",
        ) as handle:
            link_record = Entrez.read(handle)
        time.sleep(self._delay)

        link_sets = link_record[0].get("LinkSetDb", [])
        if not link_sets:
            raise RuntimeError(
                f"No RefSeq transcripts found for gene {symbol!r} "
                f"(Gene ID {gene_id})."
            )

        nuccore_ids = [link["Id"] for link in link_sets[0]["Link"]]

        # Fetch all isoforms in one call
        with Entrez.efetch(
            db="nuccore",
            id=",".join(nuccore_ids),
            rettype="fasta",
            retmode="text",
        ) as handle:
            fasta_data = handle.read()
        time.sleep(self._delay)

        out_path.write_text(fasta_data)
        return out_path

    def batch_download_genes(
        self,
        symbols: list[str],
        organism: str = "human",
        force: bool = False,
        progress: Callable[[str, dict[str, Any] | None], None] | None = None,
    ) -> dict[str, Any]:
        """
        Download transcripts for a list of gene symbols.

        Parameters
        ----------
        symbols:  List of gene symbols.
        organism: Organism applied to all symbols.
        force:    Re-download already-cached files.
        progress: Optional reporting hook. Called as ``progress(symbol, None)``
                  just before a symbol is fetched and as
                  ``progress(symbol, result)`` once it has finished, where
                  ``result`` is that symbol's entry in the returned dict.

        Returns
        -------
        dict
            ``{symbol: {"status": "success", "path": "..."}}``
            or ``{symbol: {"status": "error", "message": "..."}}``.
        """
        results: dict[str, Any] = {}
        for symbol in symbols:
            if progress is not None:
                progress(symbol, None)
            try:
                path = self.download_gene_transcripts(
                    symbol, organism, force=force
                )
                results[symbol] = {"status": "success", "path": str(path)}
            except Exception as exc:
                results[symbol] = {"status": "error", "message": str(exc)}
            if progress is not None:
                progress(symbol, results[symbol])
        return results

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _configure_entrez(self) -> None:
        from Bio import Entrez

        Entrez.email = self._email
        if self._api_key:
            Entrez.api_key = self._api_key

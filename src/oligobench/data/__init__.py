"""Dataset access: the OligoGym mirror, and reference transcripts from NCBI.

    oligo        the twelve OligoGym datasets -- catalogue, download, local
                 cache. Fetched over HTTP from the HuggingFace mirror; nothing
                 is vendored into this repository.
    ncbi_genes   RefSeq transcript FASTA per gene symbol, via Bio.Entrez. Needs
                 NCBI_EMAIL set. `scripts/fetch_transcripts.py` drives it for
                 the genes the benchmark datasets target.
    _measure     the row-count bookkeeping the catalogue reports against, so a
                 count in a table is measured from the file rather than quoted.

Both caches default under `~/.cache/oligobench/` and are overridable with
OLIGOBENCH_CACHE_DIR and OLIGOBENCH_TRANSCRIPTS_DIR.
"""

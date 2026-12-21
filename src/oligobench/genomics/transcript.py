"""
Transcript analysis utilities — parse RefSeq .fna files and match ASO sites.

All functions are pure (no network calls, no file writes beyond what the
caller explicitly requests) and work on any species/modality, not just
oligonucleotide targets.

Public API
----------
- ``get_transcript_info(fna_path)``      — isoform summary + ORF boundaries
- ``match_sequence_to_transcript(seq, path)`` — search across isoforms (RC or as-is)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _reverse_complement(seq: str) -> str:
    """Return the reverse complement of a DNA sequence (case-preserving)."""
    table = str.maketrans("ACGTacgt", "TGCAtgca")
    return seq.translate(table)[::-1]


def _gc_content(seq: str) -> float:
    """Return GC content as a percentage (0–100), rounded to 2 d.p."""
    seq = seq.upper()
    if not seq:
        return 0.0
    gc = sum(1 for b in seq if b in "GC")
    return round(gc / len(seq) * 100, 2)


def _find_longest_orf(seq: str) -> tuple[int, int]:
    """
    Find the longest open reading frame in a DNA sequence.

    Searches all three forward frames.  Returns 0-based half-open indices
    ``(cds_start, cds_end)`` — i.e. ``seq[cds_start:cds_end]`` is the CDS.
    Returns ``(0, 0)`` if no ORF is found.
    """
    stop_codons = {"TAA", "TAG", "TGA"}
    best_start = best_end = 0
    seq_upper = seq.upper()
    n = len(seq_upper)

    for frame in range(3):
        i = frame
        while i + 3 <= n:
            if seq_upper[i : i + 3] == "ATG":
                j = i + 3
                while j + 3 <= n:
                    if seq_upper[j : j + 3] in stop_codons:
                        if (j + 3 - i) > (best_end - best_start):
                            best_start, best_end = i, j + 3
                        break
                    j += 3
            i += 3

    return best_start, best_end


def _parse_fasta(path: Path) -> list[dict[str, str]]:
    """
    Parse a FASTA file into a list of ``{id, description, seq}`` dicts.

    Works with both nucleotide and protein FASTA files.
    """
    records: list[dict[str, str]] = []
    current_id = current_desc = current_seq = ""

    for line in path.read_text(errors="replace").splitlines():
        if line.startswith(">"):
            if current_id:
                records.append(
                    {"id": current_id, "description": current_desc, "seq": current_seq}
                )
            parts = line[1:].split(None, 1)
            current_id = parts[0]
            current_desc = parts[1] if len(parts) > 1 else ""
            current_seq = ""
        else:
            current_seq += line.strip()

    if current_id:
        records.append(
            {"id": current_id, "description": current_desc, "seq": current_seq}
        )

    return records


def _nm_records(records: list[dict]) -> list[dict]:
    """Filter to NM_ (curated mRNA) RefSeq isoforms."""
    return [r for r in records if r["id"].startswith("NM_")]


def _isoform_summary(record: dict) -> dict[str, Any]:
    """Compute per-isoform metrics."""
    seq = record["seq"].upper()
    cds_start, cds_end = _find_longest_orf(seq)
    return {
        "accession": record["id"],
        "description": record["description"],
        "length": len(seq),
        "gc_content": _gc_content(seq),
        "cds_start": cds_start,
        "cds_end": cds_end,
        "cds_length": cds_end - cds_start,
        "utr5_length": cds_start,
        "utr3_length": len(seq) - cds_end,
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_transcript_info(fna_path: str | Path) -> dict[str, Any]:
    """
    Parse a RefSeq ``.fna`` file and return a structured isoform summary.

    Selects the longest NM_ isoform as the canonical transcript, computes
    ORF boundaries via the longest-ORF heuristic, and reports GC content
    and UTR lengths for every isoform.

    Parameters
    ----------
    fna_path:
        Path to a ``.fna`` FASTA file (e.g. produced by
        :meth:`NCBIGeneDownloader.download_gene_transcripts`).

    Returns
    -------
    dict
        ``canonical``  — metrics for the longest NM_ isoform:
        accession, description, length, gc_content, cds_start, cds_end,
        cds_length, utr5_length, utr3_length.

        ``n_isoforms`` — number of NM_ isoforms found.

        ``isoforms``   — list of the same metrics for every NM_ isoform,
        sorted longest-first.

    Raises
    ------
    FileNotFoundError
        If *fna_path* does not exist.
    ValueError
        If no NM_ isoforms are present in the file.
    """
    path = Path(fna_path)
    if not path.exists():
        raise FileNotFoundError(f"FASTA file not found: {path}")

    all_records = _parse_fasta(path)
    nm_recs = _nm_records(all_records)

    if not nm_recs:
        raise ValueError(
            f"No NM_ RefSeq isoforms found in {path.name}.  "
            "Ensure the file was downloaded with gene_nuccore_refseqrna linkname."
        )

    nm_recs = sorted(nm_recs, key=lambda r: len(r["seq"]), reverse=True)
    summaries = [_isoform_summary(r) for r in nm_recs]

    return {
        "canonical": summaries[0],
        "n_isoforms": len(nm_recs),
        "isoforms": summaries,
    }


def match_sequence_to_transcript(
    sequence: str,
    fna_path: str | Path,
    reverse_complement: bool = True,
) -> dict[str, Any]:
    """
    Find where a short oligonucleotide maps across transcript isoforms.

    Works for any short oligonucleotide: ASOs, siRNA strands, primers, probes.

    When *reverse_complement* is ``True`` (default), the function searches for
    the reverse complement of the input sequence — correct for antisense
    oligonucleotides (ASOs, antisense siRNA strand) whose mRNA binding site is
    the complement of the oligo.  Set to ``False`` to search for the sequence
    as-is, which is appropriate for sense strands, primers, or probes.

    Parameters
    ----------
    sequence:
        Bare DNA sequence of the oligonucleotide, 5'→3', unmodified bases only
        (e.g. ``"TGGCAGTGTCTTCAGCTCCT"``).
    fna_path:
        Path to a ``.fna`` FASTA file containing NM_ isoforms.
    reverse_complement:
        If ``True`` (default), search for the reverse complement of *sequence*.
        If ``False``, search for *sequence* directly.

    Returns
    -------
    dict
        ``input_sequence``      — input sequence (upper-cased).

        ``search_sequence``     — sequence actually searched in the transcript
        (reverse complement of input when *reverse_complement* is ``True``,
        otherwise same as input).

        ``reverse_complement``  — the *reverse_complement* parameter value.

        ``canonical_match``     — dict with ``accession``, ``isoform_length``,
        ``match_position`` (0-based; −1 if not found), ``found``.

        ``isoforms_with_match`` — number of isoforms containing the site.

        ``total_isoforms``      — total NM_ isoform count.

        ``exact_match``         — ``True`` if at least one exact match found.

        ``matches``             — per-isoform match details (same shape as
        ``canonical_match``), sorted by isoform length descending.

    Raises
    ------
    FileNotFoundError
        If *fna_path* does not exist.
    ValueError
        If no NM_ isoforms are present in the file.
    """
    path = Path(fna_path)
    if not path.exists():
        raise FileNotFoundError(f"FASTA file not found: {path}")

    all_records = _parse_fasta(path)
    nm_recs = _nm_records(all_records)

    if not nm_recs:
        raise ValueError(f"No NM_ RefSeq isoforms found in {path.name}.")

    nm_recs = sorted(nm_recs, key=lambda r: len(r["seq"]), reverse=True)
    seq_upper = sequence.strip().upper()
    target = _reverse_complement(seq_upper) if reverse_complement else seq_upper

    matches = []
    for r in nm_recs:
        seq = r["seq"].upper()
        pos = seq.find(target)
        matches.append(
            {
                "accession": r["id"],
                "isoform_length": len(seq),
                "match_position": pos,  # -1 if not found
                "found": pos != -1,
            }
        )

    isoforms_with_match = sum(1 for m in matches if m["found"])

    return {
        "input_sequence": seq_upper,
        "search_sequence": target,
        "reverse_complement": reverse_complement,
        "canonical_match": matches[0] if matches else None,
        "isoforms_with_match": isoforms_with_match,
        "total_isoforms": len(nm_recs),
        "exact_match": isoforms_with_match > 0,
        "matches": matches,
    }

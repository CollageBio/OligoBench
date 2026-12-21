"""
HELM parsing utilities for featurizers.

Provides low-level helpers to extract structured monomer information
(sugar, base, phosphate triplets) from HELM notation strings, going
beyond the basic residue-letter extraction in the data loader.

HELM format primer
------------------
A typical oligonucleotide HELM string::

    RNA1{r(A)p.r([fU])sp.[LR](G)p}|RNA2{r(C)p.r(A)p}$$$$

Each monomer token is: ``sugar(base)phosphate``  where:

* **sugar**       — ``r`` (ribose), ``d`` (deoxyribose), ``[LR]`` (LNA), etc.
* **base**        — ``A``, ``U``, ``G``, ``C``, ``[fA]`` (2'F-A), ``[mU]``, etc.
* **phosphate**   — ``p`` (phosphodiester), ``sp`` / ``ps`` (phosphorothioate), or
                   bracketed equivalents ``[sp]`` / ``[ps]`` (both notations appear
                   in real datasets, e.g. OpenASO uses ``d(G)[sp]`` style).
"""

from __future__ import annotations

import re
from typing import Optional

# ---------------------------------------------------------------------------
# Regex helpers
# ---------------------------------------------------------------------------

# Polymer block: ID{body}
#
# Brace depth is not fixed across sources.  OligoGym writes ``RNA1{d(A)[sp]}``,
# barneyhill/aso-atlas-2 writes ``RNA1{{d(A)[sp]}}$$$$``, and a few aso-atlas-2
# records nest deeper still (``RNA1{{{{{{d(A)}}}}}}``).  Matching a *run* of
# braces handles all of them.  A body can never itself contain a brace, so
# ``[^{}]*`` is safe and keeps the run from being absorbed into the body — which
# is what made the first monomer token unparseable, silently dropping one
# residue from every sequence in the doubled-brace dialect.
_POLYMER_RE = re.compile(r"([A-Za-z0-9_]+)\{+([^{}]*)\}+")

# Single monomer token (within a polymer body):
#   sugar     = [bracketed] or lowercase letters (r, d, ome, …)
#   base      = (X) or ([modX])
#   phosphate = sp | ps | p | s   OR   [sp] | [ps] | … (bracketed variant)
#
# Both notations are valid HELM — e.g. siRNA datasets use bare "sp" while
# the OpenASO dataset uses "[sp]".  We accept both here and normalise later.
#
# The sugar field accepts a *run* of bracketed groups so that a conjugated
# terminal residue stays parseable: GalNAc-conjugated ASOs in aso-atlas-2 write
# the 5' monomer as ``[THA-GalNAc-][cet](T)[sp]`` — a delivery-ligand group
# followed by the sugar.  The whole run is returned as the ``sugar`` field
# rather than being split out, which keeps the triplet arity stable for
# callers; a conjugated residue therefore forms its own sugar category, which
# is what a featurizer should see since it is a chemically distinct monomer.
#
# A bracketed phosphate is only a phosphate when it is *not* followed by "(" —
# otherwise it is the sugar of a following monomer.  That distinction is what
# lets a run of monomers written without their "." separators be recovered (see
# ``_parse_monomers``) without mis-assigning the boundary between them.
_MONOMER_RE = re.compile(
    r"((?:\[[^\]]+\])+[a-z]*|[a-z]+)"      # sugar, optionally conjugate-prefixed
    r"\((\[[^\]]+\]|[A-Za-z0-9+_\-]+)\)"  # base in parens
    r"(\[[^\]]+\](?!\()|sp|ps|p|s)?"      # optional phosphate (bracketed OR bare)
)

# Map modified base codes → canonical RNA base (A/U/G/C)
_CANONICAL_BASE: dict[str, str] = {
    # Standard
    "A": "A", "U": "U", "G": "G", "C": "C",
    # DNA → RNA
    "T": "U",
    # 2'-Fluoro
    "fA": "A", "fU": "U", "fG": "G", "fC": "C",
    # 2'-OMe
    "mA": "A", "mU": "U", "mG": "G", "mC": "C",
    # LNA
    "lA": "A", "lU": "U", "lG": "G", "lC": "C",
    # Deoxy
    "dA": "A", "dT": "U", "dG": "G", "dC": "C",
    # Other common shorthand
    "FA": "A", "FU": "U", "FG": "G", "FC": "C",
}


# ---------------------------------------------------------------------------
# Core helpers
# ---------------------------------------------------------------------------

def _split_polymer_body(body: str) -> list[str]:
    """Split polymer body on '.' respecting bracket nesting."""
    tokens: list[str] = []
    current: list[str] = []
    depth = 0
    for ch in body:
        if ch == "[":
            depth += 1
            current.append(ch)
        elif ch == "]":
            depth -= 1
            current.append(ch)
        elif ch == "." and depth == 0:
            tok = "".join(current).strip()
            if tok:
                tokens.append(tok)
            current = []
        else:
            current.append(ch)
    tok = "".join(current).strip()
    if tok:
        tokens.append(tok)
    return tokens


def _parse_monomers(token: str) -> list[tuple[str, str, str]]:
    """Parse one ``.``-delimited token into its ``(sugar, base, phosphate)`` triplets.

    Normally a token holds exactly one monomer.  Some upstream HELM strings omit
    a ``.`` separator and fuse several monomers into one token — e.g.
    ``"d(T)d(G)[sp]"`` for ``"d(T).d(G)[sp]"``, which occurs in a handful of
    aso-atlas-2 records.  The residues are unambiguous, so they are recovered
    rather than discarded.

    Returns ``[]`` if the token is not fully accounted for by monomer matches,
    so partially-understood tokens are rejected outright instead of contributing
    a truncated residue list.
    """
    triplets: list[tuple[str, str, str]] = []
    pos = 0
    for m in _MONOMER_RE.finditer(token):
        if m.start() != pos:        # unmatched text before this monomer
            return []
        triplets.append((m.group(1), m.group(2), m.group(3) or ""))
        pos = m.end()
    return triplets if pos == len(token) else []


def _parse_triplet(token: str) -> tuple[str, str, str] | None:
    """Parse ``sugar(base)phosphate`` → ``(sugar, base, phosphate)`` or None.

    Single-monomer tokens only; use :func:`_parse_monomers` to also accept a
    fused run of monomers.
    """
    monomers = _parse_monomers(token)
    return monomers[0] if len(monomers) == 1 else None


def parse_helm_triplets(
    helm_str: str,
    strands: Optional[list[str]] = None,
) -> dict[str, list[tuple[str, str, str]]]:
    """
    Parse a HELM string into structured monomer triplets.

    Parameters
    ----------
    helm_str:
        Full HELM notation string.
    strands:
        Strand IDs to include (e.g. ``["RNA1"]``). ``None`` = all strands.

    Returns
    -------
    dict mapping strand_id → list of ``(sugar, base, phosphate)`` tuples,
    ordered as they appear in the HELM string. Strands without any valid
    triplets are omitted.
    """
    parts = helm_str.split("$")
    polymer_section = parts[0] if parts else ""

    result: dict[str, list[tuple[str, str, str]]] = {}
    for pm in _POLYMER_RE.finditer(polymer_section):
        strand_id = pm.group(1)
        if strands and strand_id not in strands:
            continue
        body = pm.group(2)
        tokens = _split_polymer_body(body)
        triplets: list[tuple[str, str, str]] = []
        for tok in tokens:
            triplets.extend(_parse_monomers(tok))
        if triplets:
            result[strand_id] = triplets

    return result


def base_to_canonical(base: str) -> str:
    """
    Map a base token (possibly modified) to its canonical RNA letter (A/U/G/C).

    Strips bracket notation before lookup, then falls back to the last
    uppercase letter in the code (e.g. ``"[2fA]"`` → ``"A"``).
    Returns empty string if mapping fails.
    """
    stripped = base.strip("[]")
    if stripped in _CANONICAL_BASE:
        return _CANONICAL_BASE[stripped]
    # Fall back: last uppercase letter
    for ch in reversed(stripped):
        if ch in "AUGCT":
            return "U" if ch == "T" else ch
    return ""


def helm_to_sequence(
    helm_str: str,
    strands: Optional[list[str]] = None,
) -> str:
    """Extract canonical RNA sequence (AUGC) from HELM string."""
    triplets_by_strand = parse_helm_triplets(helm_str, strands)
    seq = ""
    for strand_id in sorted(triplets_by_strand):
        for _, base, _ in triplets_by_strand[strand_id]:
            seq += base_to_canonical(base)
    return seq


def helm_to_base_tokens(
    helm_str: str,
    strands: Optional[list[str]] = None,
) -> list[str]:
    """
    Extract ordered list of raw base tokens (preserving modifications).

    Examples
    --------
    ``"RNA1{r(A)p.r([fU])sp}"`` → ``["A", "[fU]"]``
    """
    triplets_by_strand = parse_helm_triplets(helm_str, strands)
    tokens: list[str] = []
    for strand_id in sorted(triplets_by_strand):
        for _, base, _ in triplets_by_strand[strand_id]:
            tokens.append(base)
    return tokens

"""Feature blocks for the target-aware baselines.

Four encoders. "The site window" throughout means the ASO's located binding site
on its target transcript plus `config.WINDOWS` nt of flanking transcript each
side -- not the binding site alone.

- `part2_aso_block`  the oligonucleotide itself, no target information
- `site_onehot`      the site window, position by position
- `site_kmer`        the same window, as k-mer counts in three blocks
- `biophysics`       raw ViennaRNA output over that same window

The three target-aware encoders read the SAME window, so a difference between
them is a statement about representation rather than about how much transcript
each was given.
"""
from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd

from oligobench.harness.benchmarks import featurize

from . import config as C
from .rows import load_transcript, site_slots

BASES = {b: i for i, b in enumerate("ACGT")}

_KMER_VOCAB = {k: {"".join(p): i for i, p in enumerate(product("ACGT", repeat=k))}
               for k in (1, 2, 3)}
_KMER_WIDTH = sum(len(_KMER_VOCAB[k]) for k in (1, 2, 3))     # 4 + 16 + 64 = 84


# ---------------------------------------------------------------------------
# The ASO block
# ---------------------------------------------------------------------------

def baseline_featuriser(dataset: str | None,
                        model: str | None = None) -> str | None:
    """Which featuriser the ASO block uses for one (dataset, predictor).

    A featuriser and a predictor are chosen together upstream, so the winner is
    a property of the PAIR, not of the dataset alone. `BEST_CONFIGS` is already
    keyed that way and is consulted first; `BASELINE_FEATURISER` is the
    per-dataset default used when the predictor is unknown or has no entry.

    Resolution order:
      1. `BEST_CONFIGS[(dataset, model)][0]`  -- the pair's own winner
      2. `BASELINE_FEATURISER[dataset]`       -- the dataset default
      3. `None`                               -- caller falls back to the
                                                 ASO_CHEMISTRY / ASO_ORDER switches

    Passing no `model` reproduces the previous behaviour exactly, so every
    result produced before this function existed is unaffected.

    Why it matters: on `ichihara_2007_1` random forest's winner is `ohe_base`
    and the CNN's is `ohe_full`. A per-dataset map can hold only one, so the
    other predictor silently borrowed an encoding chosen for a different model
    family. Nothing raised, because both encodings divide by that dataset's
    `seq_len`.
    """
    if model is not None:
        from oligobench.harness.benchmarks import BEST_CONFIGS
        hit = BEST_CONFIGS.get((dataset, model))
        if hit and hit[0]:
            return hit[0]
    return C.BASELINE_FEATURISER.get(dataset) if dataset else None


def part2_aso_block(helm: list[str],
                    dataset: str | None = None,
                    model: str | None = None) -> tuple[np.ndarray, str]:
    """The OligoBench ASO block: OligoGym's own featurisation for this dataset.

    Carried by EVERY OligoBench arm, including the ASO-only baseline, so the
    target-aware arms stay strict supersets of it and their deltas remain
    like-for-like.

    `dataset` and `model` select the featuriser through `baseline_featuriser`,
    which prefers the winner for that (dataset, predictor) pair and falls back
    to the per-dataset default. This is the whole value of the reproduction: a
    gain measured against a baseline the published work never ran says nothing
    about how it compares to published practice. Getting it wrong is not
    hypothetical -- a single global choice made the ASO datasets right and the
    siRNA datasets wrong by 0.07-0.17 PCC.

    Without `dataset`, or for one not in that map, it falls back to the
    ASO_CHEMISTRY / ASO_ORDER switches, which is the pre-existing behaviour.
    """
    key = baseline_featuriser(dataset, model)
    if key:
        return featurize(helm, key), key
    keys = ["kmer_123_mod" if C.ASO_CHEMISTRY else "kmer_123_nomod"]
    if C.ASO_ORDER:
        keys.append("ohe_full" if C.ASO_CHEMISTRY else "ohe_base")
    return np.hstack([featurize(helm, k) for k in keys]), " + ".join(keys)


# ---------------------------------------------------------------------------
# Arm A -- the window, position by position
# ---------------------------------------------------------------------------

def site_onehot(df: pd.DataFrame, up: int, dn: int, slots: int) -> np.ndarray:
    """One-hot the transcript window plus a site mask.

    Width is fixed at up + slots + dn for every row in the dataset, so vectors
    are directly comparable. Sites shorter than `slots` leave the trailing slots
    holding real downstream transcript, with the mask recording the real extent.
    """
    width = up + slots + dn
    out = np.zeros((len(df), width * 5), dtype=np.float32)   # 4 bases + mask
    tcache: dict[str, str | None] = {}
    for r, (gene, pos, slen) in enumerate(zip(df.gene, df.site_pos, df.site_len)):
        if gene not in tcache:
            tcache[gene] = load_transcript(gene)
        t = tcache[gene]
        if t is None:
            continue
        start = pos - up
        oh = np.zeros((width, 4), dtype=np.float32)
        mask = np.zeros(width, dtype=np.float32)
        for j in range(width):
            k = start + j
            if 0 <= k < len(t):          # outside the transcript -> all-zero, i.e. N
                b = BASES.get(t[k])
                if b is not None:
                    oh[j, b] = 1.0
            if up <= j < up + min(slen, slots):
                mask[j] = 1.0
        out[r] = np.concatenate([oh.ravel(), mask])
    return out


# ---------------------------------------------------------------------------
# Arm A-kmer -- the same window, counted
# ---------------------------------------------------------------------------

def _kmer_counts(seq: str) -> np.ndarray:
    """k=1,2,3 counts over a plain ACGT string. Fixed vocabulary, so no fitting
    and identical column meaning across rows and datasets."""
    out = np.zeros(_KMER_WIDTH, dtype=np.float32)
    off = 0
    for k in (1, 2, 3):
        v = _KMER_VOCAB[k]
        for i in range(len(seq) - k + 1):
            j = v.get(seq[i:i + k])
            if j is not None:            # skips any N or other non-ACGT
                out[off + j] += 1.0
        off += len(v)
    return out


def site_kmer(df: pd.DataFrame, up: int, dn: int, slots: int) -> np.ndarray:
    """k-mer counts of the same window `site_onehot` encodes, in three blocks:
    upstream flank, the site, downstream flank.

    Counts are order-agnostic within a block, so splitting at the site
    boundaries is what preserves the distinction between "in the site" and "in
    the flanks" -- the coarse positional information the one-hot carries per
    base, at 252 dense columns instead of ~600 sparse ones.
    """
    out = np.zeros((len(df), 3 * _KMER_WIDTH), dtype=np.float32)
    tcache: dict[str, str | None] = {}
    for r, (gene, pos, slen) in enumerate(zip(df.gene, df.site_pos, df.site_len)):
        if gene not in tcache:
            tcache[gene] = load_transcript(gene)
        t = tcache[gene]
        if t is None:
            continue
        s = min(slen, slots)
        upf = t[max(0, pos - up):pos]
        site = t[pos:pos + s]
        dnf = t[pos + s:pos + slots + dn]        # matches the one-hot's right edge
        out[r] = np.concatenate([_kmer_counts(upf), _kmer_counts(site),
                                 _kmer_counts(dnf)])
    return out


# ---------------------------------------------------------------------------
# Arm B -- raw ViennaRNA output
# ---------------------------------------------------------------------------

#: Whatever ViennaRNA returns, and nothing else. No arithmetic on the outputs,
#: no GC fractions, no log transforms -- inventing derived features is the job
#: handed to the LLM arms, so this baseline must not arrive with a set already
#: in it. Selecting *which calls to make* is still a choice; what is gone is the
#: layer above them.
#:
#: ViennaRNA is one C library with a family of programs on top of it, so every
#: feature is tagged with the program of that family that reports the same
#: quantity. That is what makes the set auditable against ViennaRNA's own
#: documentation rather than against this file:
#:
#:   RNAfold     one sequence folded on its own -- MFE, partition function,
#:               centroid, MEA, and the per-position quantities derived from
#:               that same fold by ViennaRNA itself
#:   RNAplfold   unpaired-segment probabilities, i.e. how accessible a stretch
#:               is; the quantity ASO target-site selection is actually about
#:   RNAduplex   two strands, intermolecular pairs only -- the ASO/site hybrid
#:               with neither strand allowed to fold back on itself
#:   RNAcofold   the same two strands, but intramolecular pairs allowed too, so
#:               self-structure competes with hybridisation
#:
#: A trailing `*` on the program name marks a quantity the C library computes
#: and the bindings return, but that NO ViennaRNA binary prints -- so it can be
#: audited against the API only, never against a man page.
#:
#: The line drawn: we store what a ViennaRNA *function returns*. We do not store
#: what a ViennaRNA *binary* then computes by arithmetic on those returns, even
#: though it prints it -- that is the derived layer the LLM arms are asked to
#: invent. `VIENNA_EXCLUSIONS` records what that leaves out and why, so the
#: omissions are a decision on the record rather than an oversight.

#: Every executable the ViennaRNA package ships, and where each one stands with
#: respect to this dataset: (program, what it computes, status, note).
#:
#: The point of listing programs we do NOT use is that "raw ViennaRNA" is only a
#: meaningful claim if the reader can see the whole menu. Status values:
#:
#:   used             a feature in the structure arm today
#:   available        runnable here on an ASO/target row and returns numbers,
#:                    but not currently a feature -- the candidates for widening
#:                    the baseline
#:   no-binding       would apply to this data, but ViennaRNA 2.7's Python
#:                    bindings do not expose it and the pip wheel ships no CLI
#:                    binaries, so it is unreachable without a conda/source build
#:   not-applicable   needs an input this dataset does not have (a homologous
#:                    alignment, chemical probing data, a target structure), or
#:                    designs sequences / draws pictures rather than measuring
#:
#: `notebooks/09_viennarna_program_survey.py` runs every `used` and `available`
#: entry on a real row, so this table is checked against a live run rather than
#: against memory.
VIENNA_PROGRAMS: list[tuple[str, str, str, str]] = [
    ("RNAfold", "fold one sequence: MFE, partition function, centroid, MEA",
     "used", "the window, and each strand alone"),
    ("RNAplfold", "unpaired-segment probabilities over a sliding window",
     "used", "site accessibility, the quantity ASO design is about"),
    ("RNAduplex", "hybridise two strands, intermolecular pairs only",
     "used", "the ASO/site duplex"),
    ("RNAcofold", "hybridise two strands, intramolecular pairs allowed",
     "used", "self-structure competing with binding"),
    ("RNAeval", "energy of a given sequence + structure",
     "used", "how centroid_energy and mea_energy are obtained"),
    ("RNAsubopt", "all structures within a delta of the MFE",
     "available", "counts per energy band (the -D density of states); "
                  "18 structures within 1 kcal on a typical window, 7 ms"),
    ("RNAheat", "specific heat over a temperature range",
     "available", "melting behaviour of the window; ~90 ms per window"),
    ("RNALfold", "locally optimal structures in a sliding window",
     "available", "local MFE and its z-score; ~6 ms per window"),
    ("RNAdistance", "distance between two secondary structures",
     "available", "MFE vs centroid vs MEA of the same window, in all four "
                  "metrics the program offers -- base-pair, tree edit, string "
                  "edit, mountain; instant"),
    ("RNApdist", "distance between two base-pair probability profiles",
     "available", "ASO ensemble vs site ensemble; leaks memory under SWIG, so "
                  "it needs care in a per-row loop"),
    ("RNApaln", "align two RNAs by base-pairing propensity profile",
     "available", "same primitives as RNApdist (Make_bp_profile + "
                  "profile_edit_distance); no separate wrapper"),
    ("RNAup", "opening energy + interaction energy of an RNA-RNA interaction",
     "no-binding", "the accessibility half is covered via RNAplfold; the "
                   "dG_int decomposition needs the CLI binary"),
    ("RNA2Dfold", "partition function projected onto distance classes",
     "no-binding", "would apply -- MFE and open chain are the two references"),
    ("RNAPKplex", "predict pseudoknotted structures",
     "no-binding", "would apply; nothing else in the package predicts these"),
    ("RNAplex", "fast approximate duplex prediction",
     "no-binding", "RNAduplex covers the same ground exactly, so no loss"),
    ("RNAsnoop", "snoRNA-target interaction prediction",
     "no-binding", "specialised to snoRNA guides, not gapmer ASOs"),
    ("RNAdos", "number of structures per energy band",
     "no-binding", "no entry point of its own, but the same density of states "
                   "is recoverable from RNAsubopt, which is `available`"),
    ("RNAmultifold", "fold more than two interacting strands",
     "not-applicable", "we have exactly two strands; RNAcofold covers that"),
    ("RNAlocmin", "local minima from a sample of structures",
     "not-applicable", "needs a structure sample, and sampling is stochastic, "
                       "so it would make the baseline irreproducible"),
    ("RNApvmin", "fit pseudo-energies to chemical probing data",
     "not-applicable", "needs SHAPE/DMS probing data we do not have"),
    ("RNAinverse", "design a sequence that folds into a given structure",
     "not-applicable", "generates sequences; measures nothing"),
    ("RNAalifold", "consensus structure of an alignment",
     "not-applicable", "needs a homologous alignment"),
    ("RNALalifold", "local consensus structures of an alignment",
     "not-applicable", "needs a homologous alignment"),
    ("RNAaliduplex", "duplex between two alignments",
     "not-applicable", "needs a homologous alignment"),
    ("RNAconsensus", "consensus sequence and structure of an alignment",
     "not-applicable", "needs a homologous alignment"),
    ("Kinwalker", "co-transcriptional folding trajectory",
     "not-applicable", "no binding; a kinetics simulation, not a measurement "
                       "of the folded window"),
    ("RNAxplorer", "explore structure space, estimate barriers",
     "not-applicable", "no binding, and far too slow per row"),
    ("RNAforester", "align two structures as trees",
     "not-applicable", "no binding, and it compares structures rather than "
                       "measuring one"),
    ("AnalyseSeqs / AnalyseDists", "cluster sequences or distance matrices",
     "not-applicable", "operates on a set, not on one row"),
    ("Kinfold", "stochastic folding kinetics simulation",
     "not-applicable", "no binding, stochastic, and far too slow per row"),
    ("RNAplot / b2ct / ct2db", "draw structures, convert structure formats",
     "not-applicable", "utilities; they produce pictures and files, no numbers"),
    ("RNAparconv / popt", "convert parameter files, filter subopt output",
     "not-applicable", "tooling around the package, not measurements"),
    ("Perl utils (mountain.pl, relplot.pl, coloraln.pl, ...)",
     "manipulate PostScript plots",
     "not-applicable", "plot tooling; the mountain scripts emit coordinates, "
                       "but of a structure we already have in full"),
]


#: Measured cost of one call on a 121 nt window, in milliseconds, from
#: `notebooks/09_viennarna_program_survey.py`.
#:
#: NOT shown to the model. Cost was briefly rendered into the ViennaRNA prompt
#: as a ratio to one RNAfold call and has been removed: the arm measures which
#: features a model judges worth computing, and telling it what each costs
#: invites it to trade that judgement against speed. Kept here as the measured
#: record behind the survey notebook's cost table.
VIENNA_COST_MS: dict[str, float] = {
    "RNAfold": 19.0, "RNAplfold": 16.0, "RNAduplex": 0.1, "RNAcofold": 0.7,
    "RNAeval": 0.02, "RNAsubopt": 8.0, "RNAheat": 88.0, "RNALfold": 18.0,
    "RNAdistance": 0.8, "RNApdist": 0.4, "RNApaln": 12.0,
}


def programs_by_status(status: str) -> list[tuple[str, str, str, str]]:
    """Every ViennaRNA program in one status bucket, in table order."""
    return [p for p in VIENNA_PROGRAMS if p[2] == status]


#: Lowercased program name -> canonical name, for reading a feature's prefix.
_PROG_BY_SLUG = {p[0].lower(): p[0] for p in VIENNA_PROGRAMS
                 if p[2] in ("used", "available")}


def vienna_provenance(names: list[str],
                      vienna: bool = True) -> list[dict[str, str]]:
    """Where each LLM-authored feature came from, read off its name.

    `vienna=False` is the arm where ViennaRNA is forbidden outright, so every
    feature is sequence-derived BY CONSTRUCTION and no naming convention was
    ever requested. Classifying those by prefix would report `unattributed` for
    a rule the model was never given, so they are labelled from the arm instead.

    The ViennaRNA prompt asks for a `<program>__`, `derived__` or `seq__` prefix,
    so attribution is recoverable from the feature list alone -- no change to the
    FEATURE_NOTES contract, which stays what/why/confidence for every arm.

    Four outcomes, which is what error analysis actually needs:
      viennarna  + raw       the name matches a quantity ViennaRNA returns
      viennarna  + computed  a program's output, but combined or reshaped
      derived    + derived   built FROM ViennaRNA output, program not recoverable
      sequence   + sequence  no ViennaRNA involved
      unattributed           the model ignored the convention; counted, not hidden

    Attribution is only as good as the model's naming. `unattributed` is reported
    rather than guessed at, so a run that ignored the convention is visible as
    such instead of quietly scoring as sequence-only.
    """
    if not vienna:
        return [{"feature": f, "source": "sequence", "vienna_program": "",
                 "kind": "sequence"} for f in names]
    raw = {n for n, _, _ in feature_sources(1)}
    out: list[dict[str, str]] = []
    for f in names:
        prefix, _, rest = f.partition("__")
        prog = _PROG_BY_SLUG.get(prefix.lower())
        if prog:
            base = rest.partition("__")[0]
            kind = "raw" if (rest in raw or base in raw) else "computed"
            out.append({"feature": f, "source": "viennarna",
                        "vienna_program": prog, "kind": kind})
        elif prefix == "derived":
            out.append({"feature": f, "source": "derived",
                        "vienna_program": "", "kind": "derived"})
        elif prefix == "seq":
            out.append({"feature": f, "source": "sequence",
                        "vienna_program": "", "kind": "sequence"})
        else:
            out.append({"feature": f, "source": "unattributed",
                        "vienna_program": "", "kind": "unattributed"})
    return out


#: (quantity, ViennaRNA program, why it is not a feature). Carried as data, not
#: prose, because the documentation renders it beside the inclusions -- a reader
#: auditing this arm needs both halves to trust either.
VIENNA_EXCLUSIONS: list[tuple[str, str, str]] = [
    ("dG_u, dG_int, dG_total", "RNAup",
     "dG_u is -kT ln p of the RNAplfold probabilities already here, so a derived "
     "transform; and RNAup's pf_unstru / pf_interact are not exposed by the 2.7 "
     "Python bindings at all, so the dG_int decomposition is CLI-only"),
    ("opening energies (-O)", "RNAplfold",
     "-kT ln p of `p_unpaired`, and likewise has no binding of its own"),
    ("delta G binding", "RNAcofold",
     "printed by the binary, but it is exactly FcAB - FA - FB; all three "
     "components are stored, so nothing is lost"),
    ("frequency of mfe structure", "RNAcofold",
     "likewise exp((FAB - mfe)/kT); both terms are stored"),
    ("bpp matrix, stack_prob", "RNAfold",
     "returned raw, but only become per-row features after an aggregation we "
     "would have to invent"),
    ("suboptimal structures", "RNAsubopt",
     "NOT a permanent exclusion -- the density of states is a direct output and "
     "runs in 7 ms; see VIENNA_PROGRAMS, status `available`"),
    ("specific heat", "RNAheat",
     "NOT a permanent exclusion -- a temperature sweep answers a different "
     "question than the structure of this window at 37 degrees, but it is "
     "runnable; see VIENNA_PROGRAMS, status `available`"),
    ("local MFE and z-scores", "RNALfold",
     "NOT a permanent exclusion -- a sliding-window scan answers a different "
     "question, but it is runnable; see VIENNA_PROGRAMS, status `available`"),
    ("structure and profile distances", "RNAdistance / RNApdist",
     "NOT a permanent exclusion -- both run on this data; see VIENNA_PROGRAMS, "
     "status `available`"),
    ("equilibrium concentrations", "RNAcofold",
     "require input concentrations we would have to choose; not a returned "
     "property of the sequences"),
    ("profile distance", "RNApdist",
     "a distance between two sequences, so not a property of one row at all"),
]

#: Per-position tracks, in column order: (name, ViennaRNA program, binding call).
#: Column j of every track and column j of the one-hot describe the same base.
_TRACK_SOURCES: list[tuple[str, str, str]] = [
    ("p_unpaired",     "RNAplfold", "pfl_fold_up(win, slots, n, n) -> u[i][1]"),
    ("p_unpaired_ext", "RNAplfold*", "probs_window(UP|UP_SPLIT) -> EXT_LOOP"),
    ("p_unpaired_hp",  "RNAplfold*", "probs_window(UP|UP_SPLIT) -> HP_LOOP"),
    ("p_unpaired_int", "RNAplfold*", "probs_window(UP|UP_SPLIT) -> INT_LOOP"),
    ("p_unpaired_mb",  "RNAplfold*", "probs_window(UP|UP_SPLIT) -> MB_LOOP"),
    ("entropy",        "RNAfold*", "fold_compound.positional_entropy()"),
    ("paired",         "RNAfold",   "fold_compound.mfe() structure string"),
    ("pair_partner",   "RNAfold",   "ptable(mfe_struct)"),
]

#: Fixed scalars, in column order. The first nine depend only on the window and
#: are computed once per window in `_window_fold`; the rest need the ASO.
_SCALAR_SOURCES: list[tuple[str, str, str]] = [
    ("mfe",                   "RNAfold",   "fold_compound.mfe()[1]"),
    ("ensemble_free_energy",  "RNAfold",   "fold_compound.pf()[1]"),
    ("mean_bp_distance",      "RNAfold",   "fold_compound.mean_bp_distance()"),
    ("ensemble_defect",       "RNAfold*", "fold_compound.ensemble_defect(mfe_struct)"),
    ("mea",                   "RNAfold",   "fold_compound.MEA()[1]"),
    ("mea_energy",            "RNAfold",   "energy_of_struct(win, MEA()[0])"),
    ("centroid_energy",       "RNAfold",   "energy_of_struct(win, centroid()[0])"),
    ("centroid_distance",     "RNAfold",   "fold_compound.centroid()[1]"),
    ("freq_mfe_ensemble",     "RNAfold",   "fold_compound.pr_structure(mfe_struct)"),
    ("duplex_energy",         "RNAduplex", "duplexfold(aso, site).energy"),
    ("duplex_i",              "RNAduplex", "duplexfold(aso, site).i"),
    ("duplex_j",              "RNAduplex", "duplexfold(aso, site).j"),
    ("cofold_energy",         "RNAcofold", "fold_compound(dimer).mfe_dimer()[1]"),
    ("cofold_fcab",           "RNAcofold", "fold_compound.pf_dimer() -> FcAB"),
    ("cofold_fab",            "RNAcofold", "fold_compound.pf_dimer() -> FAB"),
    ("aso_self_mfe",          "RNAfold",   "fold_compound(aso).mfe()[1]"),
    ("aso_self_ensemble",     "RNAfold",   "fold_compound(aso).pf()[1]"),
    ("aso_self_bp_distance",  "RNAfold",   "fold_compound(aso).mean_bp_distance()"),
    ("site_self_mfe",         "RNAfold",   "fold_compound(site).mfe()[1]"),
    ("site_self_ensemble",    "RNAfold",   "fold_compound(site).pf()[1]"),
    ("site_self_bp_distance", "RNAfold",   "fold_compound(site).mean_bp_distance()"),
    ("p_unpaired_site",       "RNAplfold", "pfl_fold_up -> u[site_end][site_len]"),
]

#: One column per unpaired-segment length, appended after the fixed scalars.
#: `pfl_fold_up` computes the whole u[i][k] matrix regardless; this keeps the
#: slice anchored at the 3' end of the site, which is the one the biology is
#: about, instead of discarding every k but 1.
_PROFILE_SOURCE = ("p_unpaired_site__u{k}", "RNAplfold",
                   "pfl_fold_up -> u[site_end][k]")

#: The four loop contexts RNAplfold splits the unpaired probability into. They
#: sum to `p_unpaired`, so the split refines that track rather than repeating it.
_LOOP_ORDER = ("EXT_LOOP", "HP_LOOP", "INT_LOOP", "MB_LOOP")


def track_names() -> list[str]:
    return [n for n, _, _ in _TRACK_SOURCES]


def scalar_names(slots: int) -> list[str]:
    return ([n for n, _, _ in _SCALAR_SOURCES]
            + [_PROFILE_SOURCE[0].format(k=k) for k in range(1, slots + 1)])


def feature_sources(slots: int) -> list[tuple[str, str, str]]:
    """Every ViennaRNA column as (name, program, binding call), in column order.

    The single source of truth for both the matrix layout and the documentation,
    so a feature cannot be added to one without appearing in the other.
    """
    fmt, prog, call = _PROFILE_SOURCE
    return (list(_TRACK_SOURCES) + list(_SCALAR_SOURCES)
            + [(fmt.format(k=k), prog, call) for k in range(1, slots + 1)])


def _require_rna():
    """ViennaRNA is an optional extra, and a bare `uv sync` removes it.

    Imported here rather than at module scope so the rest of the package -- and
    every arm that does not fold -- keeps working without it, and so the error
    names the fix instead of being an ImportError at CLI startup.
    """
    try:
        import RNA
    except ImportError as exc:
        raise ImportError(
            "The structure arms need ViennaRNA:\n"
            "    uv sync --extra structure\n"
            "Or run without them, e.g. --arms aso-only site-kmer") from exc
    return RNA


def _unpaired_split(RNA, win: str, ulen: int) -> np.ndarray:
    """`p_unpaired` split by the loop type that leaves each position unpaired.

    The same per-loop-type decomposition RNAup reports, reached through
    RNAplfold's sliding-window machinery. The RNAplfold binary never emits it, so
    this one is auditable against the API rather than against a man page.

    Same window and max base-pair span as `pfl_fold_up`, for the same reason: no
    second, hidden context length anywhere in this arm.
    """
    n = len(win)
    md = RNA.md()
    md.window_size = n
    md.max_bp_span = n
    idx = {getattr(RNA, name): k for k, name in enumerate(_LOOP_ORDER)}
    out = np.zeros((len(_LOOP_ORDER), n), dtype=np.float32)

    def cb(pr, pr_size, i, max_size, what, data):
        k = idx.get(what & RNA.ANY_LOOP)
        if k is not None and 0 < i <= n and len(pr) > 1 and pr[1] is not None:
            out[k, i - 1] = pr[1]

    RNA.fold_compound(win, md, RNA.OPTION_WINDOW).probs_window(
        ulen, RNA.PROBS_WINDOW_UP | RNA.PROBS_WINDOW_UP_SPLIT, cb, None)
    return out


def _u(u, i: int, k: int) -> float:
    """u[i][k] = P(the k bases ending at position i are all unpaired).

    Zero where ViennaRNA leaves it undefined -- k longer than the sequence
    ahead of position i, so there is no such segment to be unpaired.
    """
    if not (0 < i < len(u)) or not (0 < k < len(u[i])) or u[i][k] is None:
        return 0.0
    return float(u[i][k])


def _window_fold(win: str, ulen: int):
    """Every ViennaRNA quantity that depends only on the window. Cached per window."""
    RNA = _require_rna()
    n = len(win)
    fc = RNA.fold_compound(win)
    struct, mfe = fc.mfe()
    fc.exp_params_rescale(mfe)
    _, ens = fc.pf()
    # Window and max base-pair span both equal the window itself, so the context
    # width is the only thing controlling scope -- no second, hidden length.
    u = RNA.pfl_fold_up(win, ulen, n, n)
    p_u1 = np.array([_u(u, i, 1) for i in range(1, n + 1)], dtype=np.float32)
    split = _unpaired_split(RNA, win, ulen)
    ent = np.array(fc.positional_entropy()[1:], dtype=np.float32)
    paired = np.array([c != "." for c in struct], dtype=np.float32)
    # More of what mfe() already returned: which base each one pairs WITH,
    # rather than only whether it pairs at all. 0 where unpaired.
    partner = np.array(RNA.ptable(struct)[1:], dtype=np.float32)
    cen = fc.centroid()
    mea_struct, mea = fc.MEA()
    tracks = (p_u1, split[0], split[1], split[2], split[3], ent, paired, partner)
    scal = [mfe, ens, fc.mean_bp_distance(), fc.ensemble_defect(struct),
            mea, RNA.energy_of_struct(win, mea_struct),
            RNA.energy_of_struct(win, cen[0]), cen[1], fc.pr_structure(struct)]
    return tracks, scal, u


def biophysics(df: pd.DataFrame, ctx: int, slots: int) -> tuple[np.ndarray, list[str]]:
    """Raw ViennaRNA output over the site +/- ctx.

    Per-position tracks are aligned to that window exactly as the one-hot is, so
    column j of each track and column j of the one-hot describe the same base.

    `feature_sources(slots)` names every column and the program of the ViennaRNA
    family it comes from, in this exact column order.
    """
    RNA = _require_rna()
    width = ctx + slots + ctx
    tnames = track_names()
    names = ([f"{t}__{j}" for t in tnames for j in range(width)]
             + scalar_names(slots))
    rows = np.zeros((len(df), len(names)), dtype=np.float32)
    tcache: dict[str, str | None] = {}
    fcache: dict[tuple, tuple] = {}

    for r, (gene, pos, slen) in enumerate(zip(df.gene, df.site_pos, df.site_len)):
        if gene not in tcache:
            tcache[gene] = load_transcript(gene)
        t = tcache[gene]
        if t is None:
            continue
        # ctx upstream, `slots` site slots, ctx downstream. Clipped at the
        # transcript ends, with the offset recording how much of the front was
        # clipped so the tracks stay in register.
        start = pos - ctx
        a, b = max(0, start), min(len(t), start + width)
        win = t[a:b].replace("T", "U")
        if len(win) < 20:
            continue
        pad = a - start                        # leading positions off the 5' end
        off = pos - a                          # site offset inside the window

        key = (gene, a, len(win))
        if key not in fcache:
            fcache[key] = _window_fold(win, slots)
        tracks, scal, u = fcache[key]

        m = min(len(win), width - pad)
        for k, tr in enumerate(tracks):
            if tnames[k] == "pair_partner":
                # A partner index is a position in the window, so it needs the
                # same `pad` shift the tracks get to land in the column
                # coordinate everything else uses. Unpaired stays 0.
                tr = np.where(tr > 0, tr + pad, 0.0)
            rows[r, k * width + pad:k * width + pad + m] = tr[:m]

        site = win[off:off + slen]
        # The ASO is the reverse complement of the site, in RNA alphabet.
        aso_rna = site.translate(str.maketrans("ACGU", "UGCA"))[::-1]
        d = RNA.duplexfold(aso_rna, site)
        # RNAcofold: the MFE dimer and the ensemble half of the same calculation.
        fcd = RNA.fold_compound(aso_rna + "&" + site)
        _, cof = fcd.mfe_dimer()
        fcd.exp_params_rescale(cof)
        dimer = fcd.pf_dimer()                       # struct, FA, FB, FcAB, FAB
        # pf_dimer's FA and FB ARE the two single-strand ensemble energies below
        # -- identical by construction, and measured identical on every row -- so
        # they are stored once, under the names that say what they are.
        selfs: list[float] = []
        for s in (aso_rna, site):
            f = RNA.fold_compound(s)
            _, m_self = f.mfe()
            f.exp_params_rescale(m_self)
            _, e_self = f.pf()
            selfs += [m_self, e_self, f.mean_bp_distance()]
        end = off + slen
        rows[r, len(tnames) * width:] = (
            scal
            + [d.energy, d.i, d.j, cof, dimer[3], dimer[4]]
            + selfs
            + [_u(u, end, slen)]
            + [_u(u, end, k) for k in range(1, slots + 1)])
    return np.nan_to_num(rows, nan=0.0, posinf=0.0, neginf=0.0), names


# ---------------------------------------------------------------------------
# Gene identity -- the target named, not described
# ---------------------------------------------------------------------------

def gene_onehot(df: pd.DataFrame) -> np.ndarray:
    """One column per distinct target gene symbol, one-hot per row.

    This encodes WHICH gene is targeted and nothing about it -- not its
    sequence, not the site, not a single base. It is the cheapest possible
    target representation and the ladder's rungs above it must beat it to be
    worth their width.

    READ THE RESULT WITH CARE. Under the OligoGym `random` protocol the folds
    are not grouped by gene, so nearly every gene appears in both train and
    test. A one-hot of gene identity therefore lets a tree recover close to the
    per-gene mean of the endpoint, which is why these arms can score high
    without having learned anything transferable to a NEW target. They belong
    in the ladder as a diagnostic -- how much of the apparent signal is
    per-gene level rather than per-oligonucleotide discrimination -- and NOT as
    the comparator an AI arm has to beat. `EXCLUDE_GENES`-style grouping, or a
    gene-held-out split, is what would make them a fair rung.

    Vocabulary is fitted on the frame passed in, so a column means the same
    gene for every row of one experiment. Sorted so the layout is deterministic
    across runs rather than dependent on row order.
    """
    genes = sorted(df.gene.astype(str).unique())
    idx = {g: i for i, g in enumerate(genes)}
    out = np.zeros((len(df), len(genes)), dtype=np.float32)
    for r, g in enumerate(df.gene.astype(str)):
        out[r, idx[g]] = 1.0
    return out


# ---------------------------------------------------------------------------
# Arm assembly
# ---------------------------------------------------------------------------

#: Human-readable descriptions, keyed by the canonical arm name. `build_arms`
#: keys its output by the arm name itself -- an earlier version used these
#: strings as the keys, which collided because "A" and "A-kmer" both rendered
#: as "A: ...".
def arm_label(arm: str) -> str:
    w = C.WINDOWS[0]
    return {
        "aso-only": "aso-only",
        "aso-only+gene": "aso-only + gene identity",
        "site-onehot": f"site-onehot +/-{w}",
        "site-onehot+gene": f"site-onehot +/-{w} + gene identity",
        "site-kmer": f"site-kmer +/-{w}",
        "site-kmer+gene": f"site-kmer +/-{w} + gene identity",
        "vienna-all": f"vienna-all +/-{w}",
        "site-onehot+vienna-all": f"site-onehot + vienna-all +/-{w}",
        "site-kmer+vienna-all": f"site-kmer + vienna-all +/-{w}",
    }.get(arm, arm)


def build_arms(df: pd.DataFrame, arms: list[str] | None = None,
               verbose: bool = True, dataset: str | None = None,
               model: str | None = None) -> tuple[dict[str, np.ndarray], str]:
    """Every selected arm's feature matrix, keyed by ARM NAME, plus a
    description of the ASO block.

    A block is built only if some selected arm needs it, so dropping the
    ViennaRNA arms skips the folding entirely rather than merely its evaluation.

    EVERY arm is the ASO block with target features CONCATENATED ONTO IT --
    never the target block alone. Each is therefore a strict superset of
    "baseline", and a score below baseline means the added columns diluted the
    model, not that ASO information was taken away. Although the binding site
    contains the ASO's reverse complement, it carries neither its orientation
    nor its chemistry.
    """
    arms = arms if arms is not None else C.OLIGOBENCH_ARMS
    X_aso, aso_desc = part2_aso_block(df["x"].tolist(), dataset, model)
    slots = site_slots(df)
    out: dict[str, np.ndarray] = {}

    if verbose:
        print(f"  ASO block {X_aso.shape[1]}f [{aso_desc}], {slots} site slots "
              f"(longest located site; median {int(df.site_len.median())}, "
              f"0 truncated)")

    if "aso-only" in arms:
        out["aso-only"] = X_aso

    # Built once and appended last wherever it appears, so the gene block always
    # occupies the trailing columns and a `+gene` arm is the same arm plus a
    # known suffix.
    want_gene = any(a.endswith("+gene") for a in arms)
    Xg = gene_onehot(df) if want_gene else None
    if want_gene and verbose:
        print(f"  gene block {Xg.shape[1]}f (one-hot of the target symbol; see "
              f"gene_onehot() on why these arms are a diagnostic, not a "
              f"comparator)")

    if "aso-only+gene" in arms:
        out["aso-only+gene"] = np.hstack([X_aso, Xg])

    want_oh = bool({"site-onehot", "site-onehot+gene",
                    "site-onehot+vienna-all"} & set(arms))
    want_km = bool({"site-kmer", "site-kmer+gene",
                    "site-kmer+vienna-all"} & set(arms))
    want_st = bool({"vienna-all", "site-onehot+vienna-all",
                    "site-kmer+vienna-all"} & set(arms))

    for w in C.WINDOWS:
        Wo = site_onehot(df, w, w, slots) if want_oh else None
        Wk = site_kmer(df, w, w, slots) if want_km else None
        # Same window as the sequence encodings, so every arm describes the
        # identical stretch of transcript.
        Xb = biophysics(df, w, slots)[0] if want_st else None
        if verbose:
            print(f"  +/-{w}: window {2*w + slots} nt -> "
                  f"one-hot {Wo.shape[1] if want_oh else 0}f, "
                  f"k-mer {Wk.shape[1] if want_km else 0}f, "
                  f"structure {Xb.shape[1] if want_st else 0}f")
        if "site-onehot" in arms:
            out["site-onehot"] = np.hstack([X_aso, Wo])
        if "site-kmer" in arms:
            out["site-kmer"] = np.hstack([X_aso, Wk])
        if "site-onehot+gene" in arms:
            out["site-onehot+gene"] = np.hstack([X_aso, Wo, Xg])
        if "site-kmer+gene" in arms:
            out["site-kmer+gene"] = np.hstack([X_aso, Wk, Xg])
        if "vienna-all" in arms:
            out["vienna-all"] = np.hstack([X_aso, Xb])
        if "site-onehot+vienna-all" in arms:
            out["site-onehot+vienna-all"] = np.hstack([X_aso, Wo, Xb])
        if "site-kmer+vienna-all" in arms:
            out["site-kmer+vienna-all"] = np.hstack([X_aso, Wk, Xb])
    return out, aso_desc

"""Which measurements each part of the benchmark runs on.

Three row sets, because the three parts make three different claims:

- **OligoGym** (`load_for_reproduction`) keeps everything the paper had, less
  `negative_control`, so the numbers are directly comparable.
- **OligoBench** (`target_frames`) also drops `EXCLUDE_GENES` and keeps only rows
  whose ASO could be located on its target. Deliberately not comparable, and the
  comparator for every AI arm.
- **Discovery** (`full_frames`) keeps every row whose target gene has a cached
  transcript, located or not, because whether the ASO can be placed is what that
  experiment asks the model rather than a precondition for entering it.

No two of the three are comparable with each other. Each function says so, and
`llm_design` records which one produced a results row.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from oligobench.data.oligo import OligoDataSource

from . import config as C


def keep_mask(targets: pd.Series, genes: list[str]) -> np.ndarray:
    """True for rows to keep."""
    if not genes:
        return np.ones(len(targets), dtype=bool)
    return ~targets.astype(str).isin(genes).to_numpy()


def _load(name: str, genes: list[str], label: str, verbose: bool) -> pd.DataFrame:
    df = OligoDataSource().load(name)
    m = keep_mask(df["targets"], genes)
    if verbose and not m.all():
        dropped = sorted(set(df.loc[~m, "targets"].astype(str)))
        print(f"  {name} [{label}]: dropped {int((~m).sum()):,} rows -> {dropped}")
    return df.loc[m].reset_index(drop=True)


def load_for_reproduction(name: str, verbose: bool = True) -> pd.DataFrame:
    """OligoGym rows: everything the paper had, less non-genes. Comparable."""
    return _load(name, C.ALWAYS_EXCLUDE, "reproduction", verbose)


def baseline_mask(targets: pd.Series) -> np.ndarray:
    """OligoBench row mask, for use where alignment must happen before filtering."""
    return keep_mask(targets, C.ALWAYS_EXCLUDE + C.EXCLUDE_GENES)


def load_transcript(gene: str) -> str | None:
    """The cached reference for a gene, uppercased and in the DNA alphabet.

    WARNING -- THIS CONCATENATES EVERY ISOFORM IN THE FILE. The cache holds one
    FASTA per gene but 89 of the 101 files hold MORE THAN ONE RECORD (1,231
    records over 101 files), and dropping the headers welds them into a single
    string. For MAPT that is 68 isoforms joined into 419,766 nt when the longest
    real MAPT transcript is 6,902 nt.

    Kept exactly as it is because every existing binding-site result was
    produced by it, and changing it would silently move numbers that are already
    written down. `load_isoforms` is the correct reader; new code should use it.
    See the note in `binding_site.py` for what the concatenation costs.
    """
    f = C.TRANSCRIPTS / f"{gene}.fna"
    if not f.exists():
        return None
    return "".join(l.strip() for l in f.read_text().splitlines()
                   if not l.startswith(">")).upper().replace("U", "T")


#: RefSeq accession prefixes by provenance.
#:   NM_/NR_  curated by RefSeq staff (mRNA / non-coding RNA)
#:   XM_/XR_  model-predicted by the automated annotation pipeline, uncurated
#: The split matters here: 704 of the 1,231 cached records are XM_/XR_, so
#: "all isoforms" is mostly machine predictions, and presenting those to a model
#: as this gene's transcripts overstates what is actually known.
CURATED_PREFIXES = ("NM_", "NR_")
PREDICTED_PREFIXES = ("XM_", "XR_")


def load_isoforms(gene: str,
                  policy: str | None = None) -> list[dict[str, str]]:
    """Every cached transcript of a gene, as {accession, description, seq}.

    The reader `load_transcript` should have been. Records stay separate and
    keep their accessions, so nothing is welded into a chimera and a caller can
    say WHICH transcript it is talking about.

    `policy` selects which records survive; None takes `config.ISOFORM_POLICY`.

      "curated"    NM_ and NR_ only -- RefSeq's own curation, and the default.
                   Keeps lncRNAs, which are NR_ and have no NM_ record at all:
                   MALAT1 and SNHG14 are both in this dataset and an NM_-only
                   filter would drop them entirely.
      "all"        every record, model predictions included.
      "canonical"  the single longest curated record, falling back to the
                   longest of anything when a gene has no curated record.

    Returns [] when the gene has no cached file, matching `load_transcript`'s
    None for "we have no reference", and [] after filtering when a policy
    excludes everything the gene has.
    """
    from oligobench.genomics.transcript import _parse_fasta

    policy = policy or C.ISOFORM_POLICY
    if policy not in ("curated", "all", "canonical"):
        raise ValueError(f"unknown isoform policy {policy!r}; choose from "
                         f"'curated', 'all', 'canonical'")
    f = C.TRANSCRIPTS / f"{gene}.fna"
    if not f.exists():
        return []

    recs = [{"accession": r["id"], "description": r["description"],
             "seq": r["seq"].upper().replace("U", "T")}
            for r in _parse_fasta(f) if r["seq"]]
    curated = [r for r in recs if r["accession"].startswith(CURATED_PREFIXES)]

    if policy == "all":
        out = recs
    elif policy == "curated":
        out = curated
    else:
        pool = curated or recs
        out = [max(pool, key=lambda r: len(r["seq"]))] if pool else []
    # Longest first. A stable, meaningful order beats file order, which is the
    # order NCBI happened to return and puts model predictions first.
    return sorted(out, key=lambda r: (-len(r["seq"]), r["accession"]))


def isoform_fasta(records: list[dict[str, str]],
                  descriptions: bool | None = None) -> str:
    """Isoforms as a FASTA string: what a model is actually handed.

    FASTA rather than a delimiter of our own because it is the format these
    sequences arrive in and every model has seen millions of them, so no part of
    the prompt has to explain how to read it. The accession stays attached to
    its sequence, which is the whole point -- a model cannot reason about which
    transcript matters if it cannot tell them apart.

    Sequences are emitted UNWRAPPED, one line each, unlike the 70-column
    wrapping in the cached files. The glossary describes what is emitted rather
    than what is on disk, so a script written to that description parses what it
    actually receives.

    `descriptions` includes the RefSeq definition line; None takes
    `config.ISOFORM_DESCRIPTIONS`. Read the note on that setting before changing
    it -- the definition line names the gene, which every other arm withholds.
    """
    if descriptions is None:
        descriptions = C.ISOFORM_DESCRIPTIONS
    out = []
    for r in records:
        head = r["accession"]
        if descriptions and r.get("description"):
            head += " " + r["description"]
        out.append(f">{head}\n{r['seq']}")
    return "\n".join(out)


def target_frames(diagnosis_csv: Path, verbose: bool = True) -> dict[str, pd.DataFrame]:
    """The OligoBench row set: located sites, exclusions applied, positions attached.

    The diagnosis has one row per *original* dataset row, in order. Filtering the
    dataset before aligning would silently pair each surviving row with a
    different row's binding site, so the mask is applied to the aligned frame.
    """
    diag = pd.read_csv(diagnosis_csv)
    out: dict[str, pd.DataFrame] = {}

    for name in C.DATASETS:
        df = OligoDataSource().load(name).reset_index(drop=True)
        d = diag[diag.dataset == name].reset_index(drop=True)
        if len(d) != len(df):
            raise ValueError(
                f"{name}: diagnosis has {len(d):,} rows, dataset has {len(df):,}. "
                f"Re-run the binding-site stage against this dataset version.")

        site = d.reason.str.startswith("found").values
        gkeep = baseline_mask(df["targets"])
        found = site & gkeep
        keep = df.loc[found].copy()
        keep["gene"] = d.gene[found].values
        keep["site_pos"] = d.pos[found].values.astype(int)
        keep["site_len"] = d.aso_len[found].values.astype(int)
        # The row's ACTUAL ASO, not the reverse complement of the site it
        # matched. Those differ wherever the match carried a mismatch or a
        # wobble, and that difference is real information.
        keep["aso"] = d.aso[found].values
        keep["match_reason"] = d.reason[found].values
        keep["orientation"] = d.orientation[found].values

        # Alignment guard: the located ASO must be the row's own sequence.
        lhs = keep.fasta.astype(str).str.upper().str.replace("U", "T", regex=False)
        if not (lhs.values == d.aso[found].values).all():
            raise ValueError(f"{name}: row misalignment between dataset and diagnosis")

        out[name] = keep.reset_index(drop=True)

        if verbose:
            print(f"\n{name}")
            print(f"  rows in dataset                    {len(df):>7,}")
            print(f"  - dropped by ALWAYS_EXCLUDE+"
                  f"EXCLUDE_GENES {int((~gkeep).sum()):>7,}")
            print(f"  - no binding site located          {int((gkeep & ~site).sum()):>7,}")
            print(f"  = OLIGOBENCH ROWS                  {len(keep):>7,}   "
                  f"({100*len(keep)/len(df):.1f}% of dataset, "
                  f"{keep.gene.nunique()} genes)")
            print("  of which located by: " + ", ".join(
                f"{r}={c:,}" for r, c in d.reason[found].value_counts().items()))
            # An ASO hybridises to its target, so a genuine site is found in
            # revcomp orientation. A "forward" hit is not an antisense binding
            # event and is most likely coincidental. Reported, not dropped:
            # it is well under 1% and removing rows is the analyst's call.
            fwd = int((d.orientation[found] != "revcomp").sum())
            if fwd:
                print(f"  NB {fwd:,} ({100*fwd/len(keep):.2f}%) matched in FORWARD "
                      f"orientation, not revcomp -- see `orientation` column")
    return out


def site_slots(df: pd.DataFrame) -> int:
    """Site slots to reserve: the longest site in this row set.

    Derived from the data rather than set by hand, so nothing is truncated and
    no slot is reserved that no row could use.
    """
    return int(df.site_len.max())


#: Diagnosis reasons that mean "this row could never be given to a model",
#: as opposed to "our search did not place this ASO". The distinction is the
#: whole basis of the discovery row set: a missing FASTA is a gap in OUR
#: reference data, and including such a row would hand the model an empty
#: transcript and score it on the result. A row our search simply failed to
#: place is exactly what the experiment is about.
UNUSABLE_REASONS = ("no_gene", "no_transcript", "control", "bad_sequence")


def _require_rows(out: dict, label: str) -> dict:
    """Refuse an empty row set, naming the cause.

    Every discovery row builder keeps only the measurements whose target gene
    has a cached transcript, so an unpopulated cache yields empty frames rather
    than an error. Those frames then travel a long way before anything notices:
    the k-mer featuriser fits on zero sequences, builds an empty vocabulary and
    fails with "Call fit() before transform()", which says nothing about the
    cache. This is the first thing a fresh clone hits, so it is worth catching
    where the cause is still known.
    """
    empty = [k for k, df in out.items() if len(df) == 0]
    if empty and len(empty) == len(out):
        n_cached = len(list(C.TRANSCRIPTS.glob("*.fna"))) \
            if C.TRANSCRIPTS.exists() else 0
        raise RuntimeError(
            f"no {label} rows in any of {sorted(out)}: every measurement was "
            f"dropped because its target gene has no cached reference "
            f"transcript.\n"
            f"  transcript cache: {C.TRANSCRIPTS} ({n_cached} genes cached)\n"
            f"  populate it first:  scripts/run_experiment.sh fetch-transcripts")
    if empty:
        print(f"  WARNING: no rows for {empty} -- none of their target genes "
              f"have a cached transcript")
    return out


def full_frames(diagnosis_csv: Path | None = None,
                verbose: bool = True) -> dict[str, pd.DataFrame]:
    """The DISCOVERY row set: every row whose target gene has a transcript.

    No binding-site filter. `target_frames` keeps only rows our own
    reverse-complement search placed on the target; this keeps every row whose
    gene has a cached FASTA, placed or not, because whether the ASO can be
    located is part of what the discovery experiment asks the model rather than
    a precondition we settle first.

    NOT interchangeable with `target_frames`. This is a larger and harder row
    set -- on hwang_2024_1 it roughly doubles the rows by adding back precisely
    those our search could not handle -- so a score measured here must never be
    placed beside one measured on the located subset. Nothing in this module
    prevents that; `llm_design` records the row set on every results row so the
    later analysis can.

    `diagnosis_csv` is OPTIONAL here, and that is the point: this row set is
    defined by "the target gene has a cached transcript", which is a fact about
    the transcript cache and needs no binding-site search to establish. Passing
    None derives the row set directly and skips the site columns, which are used
    only by the post-hoc diagnostics in `site_discovery` -- never to build the
    model's frame, never by any arm the discovery experiment fits. The
    experiment is identical either way; what is lost is the ground truth the
    site-awareness probe is checked against, so that probe is simply not
    reported. `target_frames` genuinely does require the diagnosis, since its
    whole definition is the search's outcome.

    With a diagnosis, the site columns are attached, and are honest: `site_pos`
    is -1 on a row nothing was found for, and `site_located` says which is which.
    They exist because `build_arms` reads `site_len` to size its blocks, and as
    the ground truth the discovery audit is checked against. NONE of them reach
    the model -- `llm_design.baseline_columns` is an allowlist and no site
    column is on it in the discovery modes.
    """
    if diagnosis_csv is None:
        return _full_frames_derived(verbose)

    diag = pd.read_csv(diagnosis_csv)
    out: dict[str, pd.DataFrame] = {}

    for name in C.DATASETS:
        df = OligoDataSource().load(name).reset_index(drop=True)
        d = diag[diag.dataset == name].reset_index(drop=True)
        if len(d) != len(df):
            raise ValueError(
                f"{name}: diagnosis has {len(d):,} rows, dataset has {len(df):,}. "
                f"Re-run the binding-site stage against this dataset version.")

        usable = ~d.reason.isin(UNUSABLE_REASONS).values
        # ALWAYS_EXCLUDE only. EXCLUDE_GENES is deliberately NOT applied: it
        # drops HBV, which has no FASTA and so is already gone via
        # `no_transcript`, and applying it here would make the rule two things
        # at once instead of the single rule this row set is defined by --
        # "every row whose target gene has a transcript".
        keep_g = keep_mask(df["targets"], C.ALWAYS_EXCLUDE)
        found = usable & keep_g
        keep = df.loc[found].copy()
        keep["gene"] = d.gene[found].values
        keep["site_pos"] = d.pos[found].values.astype(int)
        # Length of the ASO itself, defined on every row regardless of whether
        # a site was found -- `build_arms` sizes its blocks from this and would
        # otherwise have nothing to read on an unlocated row.
        keep["site_len"] = d.aso_len[found].values.astype(int)
        keep["aso"] = d.aso[found].values
        keep["match_reason"] = d.reason[found].values
        keep["orientation"] = d.orientation[found].fillna("").values
        keep["site_located"] = d.reason[found].str.startswith("found").values

        lhs = keep.fasta.astype(str).str.upper().str.replace("U", "T", regex=False)
        if not (lhs.values == d.aso[found].values).all():
            raise ValueError(f"{name}: row misalignment between dataset and diagnosis")

        out[name] = keep.reset_index(drop=True)

        if verbose:
            n_loc = int(keep.site_located.sum())
            why = ", ".join(f"{r}={c:,}" for r, c
                            in d.reason[keep_g & ~usable].value_counts().items())
            print(f"\n{name}  [DISCOVERY row set -- no binding-site filter]")
            print(f"  rows in dataset                    {len(df):>7,}")
            print(f"  - no usable target                 "
                  f"{int((keep_g & ~usable).sum()):>7,}   ({why or 'none'})")
            print(f"  - dropped by ALWAYS_EXCLUDE        {int((~keep_g).sum()):>7,}")
            print(f"  = DISCOVERY ROWS                   {len(keep):>7,}   "
                  f"({100*len(keep)/len(df):.1f}% of dataset, "
                  f"{keep.gene.nunique()} genes)")
            print(f"  of which OUR search could place    {n_loc:>7,}   "
                  f"({100*n_loc/len(keep):.1f}%) -- not given to the model, "
                  f"kept as ground truth")
    return out


def _full_frames_derived(verbose: bool = True) -> dict[str, pd.DataFrame]:
    """The discovery row set, built without a binding-site run.

    Same rule as `full_frames` with a diagnosis -- keep every measurement whose
    target gene has a cached transcript -- reached without searching for
    anything. A row survives when it names a real gene, is not a control, has a
    parseable sequence, and that gene has a FASTA on disk. Those are exactly the
    conditions `UNUSABLE_REASONS` encodes, which is why the two agree.

    Site columns are omitted rather than filled with placeholders. A `site_pos`
    of -1 everywhere would be indistinguishable from "searched and found
    nothing", and `probe_site_awareness` would then report an AUC against a
    ground truth that does not exist. Absent, it returns nothing and says so.
    """
    from .binding_site import CONTROL_PAT, normalise

    out: dict[str, pd.DataFrame] = {}
    have: dict[str, bool] = {}
    for name in C.DATASETS:
        df = OligoDataSource().load(name).reset_index(drop=True)
        genes = df["targets"].map(lambda g: "" if pd.isna(g) else str(g).strip())
        asos = df["fasta"].map(lambda x: normalise(x)[0])

        for g in genes.unique():
            if g not in have:
                have[g] = (C.TRANSCRIPTS / f"{g}.fna").exists()

        named = ~genes.str.lower().isin({"", "undefined", "nan"})
        control = genes.map(lambda g: bool(CONTROL_PAT.search(g)) if g else False)
        keep_g = keep_mask(df["targets"], C.ALWAYS_EXCLUDE)
        has_tx = genes.map(lambda g: have.get(g, False))
        ok = named & ~control & (asos.str.len() > 0) & has_tx & pd.Series(keep_g)

        keep = df.loc[ok.values].copy()
        keep["gene"] = genes[ok.values].values
        keep["aso"] = asos[ok.values].values
        # Length of the ASO itself. `build_arms` reads this to size its blocks
        # and it is defined without reference to any search.
        keep["site_len"] = keep["aso"].str.len().astype(int)
        out[name] = keep.reset_index(drop=True)

        if verbose:
            n_notx = int((named & ~control & ~has_tx & pd.Series(keep_g)).sum())
            print(f"\n{name}  [DISCOVERY row set -- derived, no binding-site run]")
            print(f"  rows in dataset                    {len(df):>7,}")
            print(f"  - target gene has no cached FASTA  {n_notx:>7,}")
            print(f"  - no gene / control / bad sequence "
                  f"{int((~(named & ~control & (asos.str.len() > 0))).sum()):>7,}")
            print(f"  = DISCOVERY ROWS                   {len(keep):>7,}   "
                  f"({100*len(keep)/len(df):.1f}% of dataset, "
                  f"{keep.gene.nunique()} genes)")
    return _require_rows(out, "discovery")


def sirna_frames(verbose: bool = True) -> dict[str, pd.DataFrame]:
    """The DISCOVERY row set for the siRNA datasets.

    Exactly the rule `_full_frames_derived` applies to the ASO datasets: keep
    every measurement whose target gene has a cached transcript, and nothing
    else. No binding-site search, no locatability filter -- whether the molecule
    can be placed on its target is part of what the experiment asks the model,
    not a precondition for entering it.

    A row is dropped only when it cannot be given to a model at all: the target
    is the sentinel `MISSING_TARGET` ("undefined"), the sequence is empty, or the
    gene has no FASTA on disk.

    ONE CAVEAT WORTH KNOWING, and it is a property of the data rather than of
    this function. On these datasets the recorded target gene frequently does
    not contain the molecule's sequence in ANY isoform, in any orientation --
    8.9% of `ichihara_2007_1` and 15.7% of `ichihara_2007_2` can be located, and
    the split is per-gene rather than per-row (4 genes at 100%, 36 at 0%), which
    points at stale or mismatched annotations in 2005-2007 screens rather than at
    a search that does not work. The transcript handed to a model is therefore
    often not the sequence its molecule was designed against. That is not
    filtered here, deliberately -- see the module docstring on why this row set
    exists -- but it bounds what any result on it can mean.
    """
    from .binding_site import normalise
    from oligobench.data.oligo import MISSING_TARGET

    out: dict[str, pd.DataFrame] = {}
    have: dict[str, bool] = {}
    for name in C.SIRNA_DATASETS:
        df = OligoDataSource().load(name).reset_index(drop=True)
        genes = df["targets"].map(lambda g: "" if pd.isna(g) else str(g).strip())
        for g in genes.unique():
            if g not in have:
                have[g] = bool(g) and (C.TRANSCRIPTS / f"{g}.fna").exists()

        named = ~genes.str.lower().isin({"", MISSING_TARGET.lower(), "nan", "none"})
        has_tx = genes.map(lambda g: have.get(g, False))
        keep_g = keep_mask(df["targets"], C.ALWAYS_EXCLUDE)
        seq_ok = df["fasta"].map(lambda x: bool(str(x).strip()))
        ok = named & has_tx & seq_ok & pd.Series(keep_g)

        keep = df.loc[ok.values].copy()
        keep["gene"] = genes[ok.values].values
        # The duplex as recorded: `fasta` holds both strands separated by a dot,
        # and the HELM in `x` holds them as RNA1 and RNA2 with their StrandType
        # annotations. Neither is taken apart here -- which strand matters is a
        # judgement the experiment is asking the model to make, so the molecule
        # is passed on whole exactly as it arrives.
        keep["aso"] = df["fasta"][ok.values].map(
            lambda x: normalise(str(x).replace(".", ""))[0]).values
        # `build_arms` sizes its blocks from this. There is no located site, so
        # it is the length of the molecule as recorded.
        keep["site_len"] = keep["aso"].str.len().astype(int)
        out[name] = keep.reset_index(drop=True)

        if verbose:
            n_notx = int((named & ~has_tx & pd.Series(keep_g)).sum())
            print(f"\n{name}  [siRNA DISCOVERY row set]")
            print(f"  rows in dataset                    {len(df):>7,}")
            print(f"  - target recorded as {MISSING_TARGET!r:<11} "
                  f"{int((~named).sum()):>7,}")
            print(f"  - target gene has no cached FASTA  {n_notx:>7,}")
            print(f"  = DISCOVERY ROWS                   {len(keep):>7,}   "
                  f"({100*len(keep)/len(df):.1f}% of dataset, "
                  f"{keep.gene.nunique()} genes)")
    return _require_rows(out, "siRNA discovery")

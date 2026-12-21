"""Stage 02 -- the LLM feature-design arm.

A model is shown an oligonucleotide and its target, and asked to write
`compute_features(df)`. It never sees a label. Its features are concatenated
onto an OligoBench baseline arm and that combined matrix is scored.

TWO EXPERIMENTS run through this stage, and they are not comparable with each
other. They differ in what "its target" means:

  located-site   `--rows located --input-mode window --prompts feature_design`
                 THE DEFAULT, and what every result before this existed used.
                 Our own reverse-complement search has already placed the ASO
                 on its target, rows it could not place are dropped, and the
                 model receives the window around the site. The question is what
                 to measure inside that window.

  discovery      `--discovery`, i.e. `--rows full --input-mode transcript
                 --prompts feature_design_discovery`. The model receives the
                 WHOLE transcript and no site information of any kind, and no
                 binding-site filter is applied, so rows our search could not
                 place are in the set. Whether the oligonucleotide has a
                 findable place on the transcript is part of what is being
                 asked rather than settled beforehand -- see
                 `prompts.FEATURE_DESIGN_DISCOVERY_PROMPT` for the rule that
                 keeps it unhinted, and `site_discovery` for how the answer is
                 read off afterwards.

The discovery arm is a larger and harder row set (on hwang_2024_1 it roughly
doubles the rows, adding back exactly those our search failed on), so its scores
must never be placed beside a located-site score. Every results row carries
`row_set` so the later analysis can keep them apart, and
`check_discovery_config` refuses the half-configured combinations that would
produce a plausible-looking number for neither experiment.

The default scores designed features. With `--with-baseline` the same run
also scores the bare arms. `--baselines-only` scores just those arms.
The report compares scores within one run using the same rows and folds.
"""
from __future__ import annotations

import json
import re
import time
from collections import Counter
from collections.abc import Iterable
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from oligobench.harness.benchmarks import BEST_CONFIGS
from oligobench.harness.llm_designer import (
    NOTE_FIELDS, design_feature_script, validate_feature_notes,
)
from oligobench.harness.manager import (
    ExperimentManager, FeatureScriptTimeout,
)
from oligobench.harness.prompts import (
    DISCOVERY_PROMPTS, MODALITY_PROMPTS, PROMPT_REGISTRY, PROMPT_STATUS,
    compose_prompt,
)

from . import config as C
from . import site_discovery
from .evaluate import evaluate
from .features import build_arms, vienna_provenance
from .llm_registry import LLMSpec, resolve as resolve_llms
from .rows import (
    full_frames, sirna_frames, isoform_fasta, load_isoforms, load_transcript, site_slots,
    target_frames,
)
from .splits import GENE_DISJOINT, SPLITTERS

def baseline_columns(mode: str, minimal: bool | None = None) -> list[str]:
    """Exactly the information the OligoBench baselines encode. Nothing else.

    The comparison this stage exists to make -- LLM-designed features against
    the baseline arms -- is only meaningful if both sides are given the same
    inputs. So this is an ALLOWLIST, derived from what `features.build_arms`
    actually reads, and `llm_frame` selects it rather than dropping a list of
    known-bad columns. A column added to the row set later is therefore absent
    from the model's frame by default; the failure mode is a missing input we
    notice, not a silent advantage we don't.

    What the baselines read, and nothing more:

    - `part2_aso_block` encodes the ASO. Under ASO_CHEMISTRY=False that is the
      BASES ONLY -- `kmer_123_nomod` counts them and `ohe_base` positions them,
      and sugar and linkage are discarded. So the model gets the base sequence,
      and gets the HELM string only when the switch is on and the baselines are
      themselves encoding chemistry.
    - `site_onehot` / `site_kmer` / `biophysics` all read one window: the
      located site plus WINDOWS nt either side. The window's SEQUENCE is a
      feature; its absolute position in the transcript is not encoded by any
      arm, so `site_pos` is not given here either.

    Deliberately excluded, each of which a baseline arm never sees:
    `concentration` and `cell_line` (assay covariates -- `concentration`
    correlates with the endpoint at r=0.21 on hwang_2024_1, so a model given it
    is not doing the same task), `smiles` and `x` under ASO_CHEMISTRY=False
    (chemistry the ASO block discards), `gene`/`targets`/`target_gene` (gene
    identity, which the specs leave off so a model cannot memorise per-gene
    means), and `match_reason`/`orientation` (binding-site search metadata).
    """
    if mode == "window":
        cols = ["x"] if C.ASO_CHEMISTRY else []
        cols.append("aso_sequence_5_to_3")
        # The site window, and where the site sits inside it. `site_revcomp` and
        # `binding_site_seq` are pure functions of the window -- views of the
        # same bytes, not extra information.
        cols += ["mrna_context_window", "binding_site_seq", "site_revcomp"]
        return cols

    # The discovery modes. NOT baseline-equivalent by construction: the whole
    # transcript is more sequence than any arm reads, and the site is withheld.
    # These ask a different question, and their results are not comparable with
    # the baselines and must not be reported as if they are.
    #
    # Under `minimal` the frame is pinned to exactly `MINIMAL_INPUT_COLUMNS` --
    # the oligonucleotide's bases and the target, and nothing else. That is a
    # guarantee rather than a consequence of ASO_CHEMISTRY happening to be off:
    # the assay covariates this frame must never carry are strong on their own
    # (`concentration` correlates with the endpoint at r=0.21 on hwang_2024_1),
    # so a discovery result claiming its features came from the oligonucleotide
    # and its transcript is only as good as this list.
    minimal = C.DISCOVERY_MINIMAL_INPUTS if minimal is None else minimal
    target = ("target_isoforms" if mode == "isoforms" else "target_transcript")
    if minimal:
        cols = list(C.minimal_input_columns()) + [target]
    else:
        cols = list(C.minimal_input_columns()) + [target]
    # The exclusion is the invariant, so it is asserted rather than assumed. If
    # an assay covariate ever reaches this list the run stops here, before a
    # model is paid for and before a number exists that would have to be
    # retracted.
    if leak := sorted(set(cols) & C.NEVER_TO_MODEL):
        raise ValueError(
            f"column(s) {leak} would reach the model but are assay covariates "
            f"or identifiers that no arm may see; see config.NEVER_TO_MODEL")
    return cols

#: Every input mode, and which of them are discovery modes.
#:
#: A discovery mode withholds the located site and hands over the target whole,
#: so it is the set that must pair with the discovery prompt and can pair with
#: the `full` row set. Named once here rather than spelled out at each check,
#: because a mode added to one list and forgotten in another is exactly how a
#: half-configured run gets through.
ALL_INPUT_MODES = ("window", "transcript", "isoforms")
DISCOVERY_MODES = ("transcript", "isoforms")

#: The label and anything derived from it.
LABEL_COLS = ("y", "y_raw")


def without_labels(df: pd.DataFrame) -> pd.DataFrame:
    """The frame with every label column removed.

    `llm_frame` applies this before returning, so the label is absent from the
    moment the model's frame is constructed rather than stripped somewhere
    downstream. That ordering is the point: a frame that never holds the label
    cannot leak it through a path nobody thought to check.

    The result is that the contract is enforced by absence, not by instruction.
    A generated script that reaches for the label raises KeyError and the run
    fails loudly, instead of quietly scoring a feature that IS the answer.
    """
    return df.drop(columns=[c for c in LABEL_COLS if c in df.columns])


#: What each column holds, for the model. Generated into the prompt from the
#: real frame, so it can never describe a schema the model will not receive.
#: Per-modality overrides for `COL_DOC`. Only the molecule column differs: the
#: siRNA datasets put a two-strand duplex in `x` where the ASO datasets put a
#: single strand, and a glossary that described one while the frame held the
#: other would be the exact mismatch `dataset_description` exists to prevent.
#:
#: The siRNA entry describes the NOTATION and stops. It says the two strands are
#: present and that the HELM labels them, because a model cannot parse the column
#: otherwise -- and it does NOT say which strand is the guide, which is loaded
#: into RISC, or that the two differ in role. Working that out from labels that
#: are sitting in the input is part of what the experiment measures.
MODALITY_COL_DOC: dict[str, dict[str, str]] = {
    "sirna": {
        "x": "the siRNA duplex in HELM notation, e.g. "
             "RNA1{{r(G)p.r(A)p}}|RNA2{{r(U)p.r(C)p}} -- two strands separated by "
             "`|`, each a dot-separated run of sugar(base)linkage triplets "
             "written 5'->3'. `r` is a ribose sugar, `d` a deoxyribose, and a "
             "bracketed tag such as [fl2r] or [sp] is a modification. A "
             "trailing $...$ section carries HELM annotations, including a "
             "StrandType for each strand. The base letters inside the "
             "parentheses of a strand, read in order, are that strand's "
             "sequence",
    },
}

COL_DOC = {
    # Describes the NOTATION, not what to do with it. A model that has never
    # seen HELM must be able to parse it from this line alone -- the delimiters,
    # the triplet layout, and the fact that the bases are inside it -- because
    # under `ASO_CHEMISTRY` this is the only molecule column it receives and the
    # base sequence is not shipped separately. It names no feature and does not
    # say that any part of the chemistry matters.
    "x": "the ASO in HELM notation, e.g. RNA1{{[cEt](G)[sp].d(A)[sp]}} -- one "
         "sugar(base)linkage triplet per residue, 5'->3', dot-separated inside "
         "RNA1{{...}}. `d` is a DNA sugar and a bracketed tag such as [cEt], "
         "[moe] or [lna] is a modified one; the bracketed tag after each "
         "residue is the linkage to the next. The base letters inside the "
         "parentheses, read in order, are the ASO's sequence",
    "aso_sequence_5_to_3": "the ASO's bases, 5'->3', DNA alphabet",
    "binding_site_seq": "the transcript stretch the ASO was located on",
    "site_revcomp": "reverse complement of binding_site_seq, i.e. what a "
                    "perfectly complementary ASO would be",
    # Says WHAT the column holds and nothing about what to do with it. The
    # earlier wording -- "The ASO binds somewhere in it; the position is not
    # given" -- named the binding site, told the model there was a position to
    # be found, and all but instructed it to go and find one. Under the
    # discovery experiment that sentence IS the finding being tested, so it
    # cannot appear in the glossary the model is handed. See
    # prompts.FEATURE_DESIGN_DISCOVERY_PROMPT for the same rule stated at
    # length.
    "target_transcript": "the complete reference transcript of the target "
                         "gene, DNA alphabet, given in full",
    # Same rule as target_transcript: says what the column holds and stops. It
    # does NOT say that the isoforms differ in relevance, that one of them is
    # the right one to use, or that choosing between them is a thing to do --
    # whether the model works that out is the point of the mode.
    "target_isoforms": "the target gene's reference transcripts in FASTA "
                       "format: one '>' line per record carrying its RefSeq "
                       "accession and definition, followed by that record's "
                       "sequence on a single unwrapped line, DNA alphabet",
    # Columns the row set carries but `baseline_columns()` withholds -- gene
    # identity, assay covariates, SMILES, binding-site metadata, absolute site
    # position -- are deliberately absent from this glossary. No baseline arm
    # encodes them, so none can reach the model; documenting them here would
    # describe a frame that is never built.
    # width is per-run, so this one is completed in dataset_description()
    "mrna_context_window": "{width} nt of transcript with the binding site "
                           "centred, {ctx} nt either side, DNA alphabet",
}


def llm_frame(df: pd.DataFrame, mode: str, ctx: int) -> pd.DataFrame:
    """The baselines' information set, as columns an LLM-authored script can use.

    INPUTS ONLY -- the returned frame carries no label column. Row order is the
    input frame's, so the caller reads the label from there.

    The frame is built by SELECTING `baseline_columns(mode)`, never by dropping
    known-bad ones: the model is given what the baseline arms encode and
    nothing else, which is the precondition for comparing the two at all. See
    `baseline_columns` for what that is and why each exclusion is there.

    mode="window"      the located site and +/-ctx nt around it, exactly the
                       span the sequence baselines encode. The site is a given.
    mode="transcript"  the whole transcript and no site at all. NOT
                       baseline-equivalent -- a different question, off by
                       default.

    `aso_sequence_5_to_3` is the row's real ASO, carried through from the
    binding-site search. `site_revcomp` is what a perfectly complementary ASO
    would be; where the two differ, that is the mismatch or wobble the search
    tolerated.
    """
    if mode not in ("window", "transcript", "isoforms"):
        raise ValueError(f"mode must be 'window', 'transcript' or 'isoforms', "
                         f"got {mode!r}")
    out = df.copy()

    if mode in ("transcript", "isoforms"):
        # THESE MODES DO NOT USE `load_transcript`. That reader drops the FASTA
        # headers and concatenates every record in the file, which for 89 of the
        # 101 cached genes welds several isoforms into one chimeric string --
        # MAPT becomes 68 isoforms joined into 419,766 nt when its longest real
        # transcript is 6,902 nt. Asking a model which part of a sequence matters
        # while that sequence is an artefact of our own loader is not an
        # experiment. `load_isoforms` keeps the records separate.
        #
        # `window` mode still goes through the old path on purpose: every
        # existing binding-site result was produced by it, and quietly swapping
        # the reference underneath would move numbers already written down.
        policy = "canonical" if mode == "transcript" else None
        icache = {g: load_isoforms(g, policy) for g in df.gene.unique()}
        # One pointer per row to the same string object per gene, so the column
        # costs kilobytes rather than the megabytes the sequences imply.
        if mode == "transcript":
            per_gene = {g: (v[0]["seq"] if v else "") for g, v in icache.items()}
            out["target_transcript"] = df.gene.map(per_gene).fillna("").values
        else:
            per_gene = {g: isoform_fasta(v) for g, v in icache.items()}
            out["target_isoforms"] = df.gene.map(per_gene).fillna("").values
    else:
        # Fixed width, site always at offset `ctx` -- the same register
        # site_onehot builds. Where the window runs off either end of the
        # transcript it is padded with N, which is what that encoder's
        # all-zero column means, so a clipped row stays comparable instead of
        # silently shifting the site's offset.
        #
        # Computed here rather than at the top of the function: under the
        # discovery row set an unlocated row has no site, and reserving slots
        # for one is meaningless. The discovery modes never reach this branch.
        #
        # `load_transcript` -- the concatenating reader -- because `site_pos`
        # was measured against exactly that concatenation by the binding-site
        # stage. Reading a different reference here would index the window with
        # a position computed for another string.
        tcache = {g: load_transcript(g) for g in df.gene.unique()}
        slots = site_slots(df)
        width = ctx + slots + ctx
        ctxs, sites, rcs = [], [], []
        for gene, pos, slen in zip(df.gene, df.site_pos, df.site_len):
            t = tcache[gene]
            if t is None:
                ctxs.append("N" * width); sites.append(""); rcs.append("")
                continue
            site = t[pos:pos + slen]
            start = pos - ctx
            lead = max(0, -start)                       # off the 5' end
            win = "N" * lead + t[max(0, start):start + width - lead]
            ctxs.append(win + "N" * (width - len(win)))  # off the 3' end
            sites.append(site)
            rcs.append(site.translate(str.maketrans("ACGT", "TGCA"))[::-1])
        out["binding_site_seq"] = sites
        out["site_revcomp"] = rcs
        out["mrna_context_window"] = ctxs

    out["aso_sequence_5_to_3"] = df.aso.values
    out = out[baseline_columns(mode)]
    # Inputs only. The caller keeps the label alongside, in row order, and the
    # model's side of the experiment never holds it.
    return without_labels(out)


def dataset_description(df: pd.DataFrame, name: str, mode: str,
                        ctx: int, slots: int, modality: str = "aso") -> str:
    """The inputs. Nothing else.

    Not one number about the label: no mean, no spread, no range. The model is
    shown the columns it will be given and nothing about what it is predicting
    beyond the task statement in the prompt itself. Summary statistics could not
    be inverted to recover any row's value, but they are computed over all rows
    including the test folds, and "it is only aggregate" is the argument every
    leak is defended with. Cheaper to not send them.

    Nothing here may describe what our baselines encode, which arm the features
    attach to, how that arm scores, or which features are worth computing -- the
    experiment asks whether the model can find them, and any of that answers it
    for the model.
    """
    if leak := [c for c in LABEL_COLS if c in df.columns]:
        raise ValueError(f"label column(s) {leak} present in the frame being "
                         f"described to the model; llm_frame() must strip them")
    # The comparison against the baselines is only valid if the model was given
    # what the baselines encode and nothing more. Checked here, at the last
    # point before the frame is described and handed over, so a column added
    # upstream cannot reach the model by being forgotten about.
    if extra := [c for c in df.columns if c not in baseline_columns(mode)]:
        raise ValueError(
            f"column(s) {extra} would reach the model but are not part of the "
            f"baselines' information set, so features built on them could not "
            f"be compared with any baseline arm. Add them to "
            f"baseline_columns() only if a baseline arm actually encodes them.")
    def example(c: str) -> str:
        v = str(df[c].iloc[0])
        return f"{v[:46]}... ({len(v)} chars)" if len(v) > 46 else v

    def doc(c: str) -> str:
        d = MODALITY_COL_DOC.get(modality, {}).get(c) or COL_DOC.get(c)
        if d is None:
            raise KeyError(
                f"column {c!r} reaches the model with no description. Add it to "
                f"COL_DOC -- an undocumented column is one the model has to "
                f"guess at.")
        return d.format(width=2 * ctx + slots, ctx=ctx)

    glossary = "\n".join(
        f"  - {c:<22s} {doc(c)}   e.g. {example(c)}"
        for c in df.columns if c not in LABEL_COLS)

    if mode == "window":
        where = ("Each row gives the transcript region the ASO binds and its\n"
                 "position within that region.\n")
        scale = ""
    else:
        # NO chemistry-variation note. An earlier version reported how many
        # distinct HELM strings sat over how many distinct base sequences. It
        # was true and it was generated from the frame, but it is not a
        # description of the SCHEMA -- it is a finding about the data, and it
        # points at chemistry as the thing distinguishing otherwise-identical
        # rows. A model can compute that itself from the column in one line;
        # being told it is a nudge toward treating chemistry as important, which
        # is one of the things this arm exists to find out.
        chem_note = ""

        # Neutral by construction. It states the shape of the data and stops.
        # It does not say that the oligonucleotide has a position in the
        # transcript, that one could be found, or that anywhere in the sequence
        # matters more than anywhere else -- that is the discovery the
        # experiment is measuring.
        if mode == "isoforms":
            # Neutral: says the records are there and what identifies them.
            # Says nothing about them differing in relevance, nothing about one
            # being the right one, and nothing about choosing between them --
            # whether the model treats that as a question is the point.
            where = ("Each row gives the target gene's reference transcripts,\n"
                     "in FASTA format, each with its RefSeq accession.\n")
        else:
            where = ("Each row gives the complete reference transcript of the\n"
                     "target gene.\n")
        # NO length summary. An earlier version reported the min, median, max
        # and the total nucleotides across all rows -- factually true, and
        # exactly the observation the experiment is testing for. Realising that
        # a transcript this size cannot be used indiscriminately, and that some
        # part of it must matter more than the rest, is the judgement under
        # test; stating it converts the test into an instruction.
        #
        # Scale is not hidden, merely not pointed at: the glossary line for
        # every long column already ends with its real length -- "e.g.
        # CTAGGCGGCGG... (32265 chars)" -- because `example()` truncates and
        # says how much it truncated. A model that attends to its inputs sees
        # the size. One that does not, does not, and that difference is a
        # result.
        scale = chem_note

    return (f"Name: {name}\n"
            f"Rows: {len(df)}.\n" + where + scale +
            f"\nThe dataframe contains these columns and no others. The measured\n"
            f"value is not among them and is not available to your code.\n"
            f"\nColumns available to compute_features(df):\n{glossary}\n")


def hopper_providers() -> list[str]:
    """Providers hopper has an adapter for."""
    import pkgutil
    import hopper.adapters as adapters
    return sorted(m.name for m in pkgutil.iter_modules(adapters.__path__)
                  if m.name not in ("base", "shared"))


def check_llm(provider: str, model: str) -> str:
    """Validate one provider/model against hopper. Returns a status note.

    Raises if the provider has no adapter. An unregistered *model* is fine --
    hopper runs it in passthrough -- but passthrough applies no parameter
    filtering, which is worth saying out loud rather than discovering via a 400.
    """
    from hopper.router import resolve
    from hopper.types import CanonicalMessage, CanonicalRequest

    known = hopper_providers()
    alias = {"gemini": "google"}
    prov = alias.get(provider, provider)
    if prov not in known:
        raise ValueError(f"provider {provider!r} has no hopper adapter. "
                         f"Available: {known}")
    probe = CanonicalRequest(model=model,
                             messages=[CanonicalMessage(role="user", content="")])
    try:
        resolve(probe)
        return "registered"
    except ValueError:
        return "passthrough (not in hopper's registry; no parameter filtering)"


def _model_tag(model: str) -> str:
    """A filesystem-safe form of a model id."""
    return re.sub(r"[^A-Za-z0-9]+", "-", model or "default").strip("-")


def known_model_families() -> list[str]:
    """ML family names `evaluate` can resolve, for validating --models.

    Read off `oligobench.ml` rather than listed here, so a family added there
    is selectable without editing this file -- and a typo is caught before the
    generation is paid for rather than after, when `getattr` would fail on the
    first fit.
    """
    import oligobench.ml as ml
    # Membership of `ml.__all__`, not a name ending in "Model". The old rule
    # silently excluded every neural family -- CNN, MLP, GRU, Transformer and
    # both OligoBench CNNs -- so asking for one was rejected as a typo. The
    # export list is what the package says it offers.
    names = getattr(ml, "__all__", None) or dir(ml)
    return sorted(
        n for n in names
        if isinstance(c := getattr(ml, n, None), type)
        and issubclass(c, ml.BaseModel) and c is not ml.BaseModel
        # Abstract bases are named like families but cannot be instantiated;
        # offering one would turn a typo into a TypeError at the first fit.
        and not getattr(c, "__abstractmethods__", frozenset()))


def _ambiguous_tags(llms: list[LLMSpec]) -> set[str]:
    """Model tags that appear under more than one provider in this roster.

    Only those need the provider in their folder name; naming every folder after
    a provider that never varies is noise.
    """
    by_tag: dict[str, set[str]] = {}
    for s in llms:
        by_tag.setdefault(_model_tag(s.model), set()).add(s.provider)
    return {t for t, provs in by_tag.items() if len(provs) > 1}


def _experiment_id(ds: str, spec: LLMSpec, prompt_name: str, mode: str,
                   n_prompts: int, n_modes: int, ambiguous: set[str],
                   used: set[str]) -> str:
    """A short folder name: dataset and model, plus only what actually varies.

    The long form this replaces put the prompt name, the input mode, the
    provider and a per-experiment timestamp into EVERY folder name, none of
    which vary in a typical run -- one prompt, one input mode, one provider per
    model -- so they distinguished nothing and cost 60 characters of path. All
    four are recorded in the folder's config.json and prompt_payload.json.

    A field is added back into the name exactly when it stops being constant.
    """
    tag = _model_tag(spec.model)
    parts = [ds, tag]
    if tag in ambiguous:
        parts.insert(1, spec.provider)
    if n_prompts > 1:
        parts.append(prompt_name)
    if n_modes > 1:
        parts.append(mode)
    eid = "__".join(parts)

    # Backstop: two roster entries can share a provider and model and differ
    # only in their parameters. `mkdir(exist_ok=True)` would let the second
    # silently overwrite the first, so make the name unique instead.
    if eid in used:
        n = 2
        while f"{eid}__{n}" in used:
            n += 1
        eid = f"{eid}__{n}"
    used.add(eid)
    return eid


def _log_gene_partition(frames, split_name: str, out_dir: Path) -> None:
    """Print and persist the gene->fold assignment for a gene-disjoint run.

    Written before any LLM call, so a run that dies mid-generation still
    records the partition its scores would have used. Mirrors what the
    baselines stage writes, so the two stages' partitions can be diffed and
    a joint analysis can confirm they held out the same genes.
    """
    rows = []
    for name, df in frames.items():
        g = df["gene"].to_numpy()
        rng = np.random.default_rng(C.RANDOM_SEED)
        print(f"  {name}: {split_name} partition "
              f"({df['gene'].nunique()} genes -> 5 folds)")
        for k in range(5):
            tr, te = SPLITTERS[split_name](len(df), k, 5, rng, g)
            genes = sorted(set(g[te]))
            rows.append({"dataset": name, "fold": k, "n_test": int(len(te)),
                         "n_train": int(len(tr)), "test_genes": genes})
            extra = f", +{len(genes) - 6} more" if len(genes) > 6 else ""
            print(f"    fold {k}: test {len(te):>6,} rows, {len(genes):>2} genes"
                  f"  [{', '.join(genes[:6])}{extra}]")
    path = out_dir / "gene_disjoint_folds.json"
    path.write_text(json.dumps(rows, indent=2))
    print(f"    -> {path.name}")


def arm_tag(base_arm: str, vienna: bool) -> str:
    """The results label for one LLM arm.

    The generation condition is part of the NAME, not just of the run's
    run.json, because two runs that differ only by `--vienna` would otherwise
    produce identically-labelled rows -- and the whole point of the ViennaRNA
    experiment is to put those two side by side. A label that does not say which
    condition produced it cannot be merged with another run's.

    `llm-with-vienna` is the matched partner of the `vienna-all` baseline: same
    programs, same window, the difference being whether a model chose among the
    columns or the tree ensemble was handed all of them.

    With `vienna` off the labels are byte-identical to what they have always
    been, so results from before the flag existed still line up.
    """
    if not vienna:
        return base_arm if base_arm == C.LLM_ONLY_ARM else f"{base_arm}+LLM"
    if base_arm == C.LLM_ONLY_ARM:
        return "llm-with-vienna-only"   # no ASO block underneath
    return f"{base_arm}+llm-with-vienna"


def _accepts(model_type: str) -> set[str]:
    """Constructor parameter names of an ML family, for optional plumbing.

    Used to hand `n_seq_features` only to models that take it, so a two-branch
    network can be added without every other family growing an argument it has
    no use for.
    """
    import inspect
    import oligobench.ml as ml
    cls = getattr(ml, model_type, None)
    if cls is None:
        return set()
    try:
        return set(inspect.signature(cls.__init__).parameters)
    except (TypeError, ValueError):
        return set()


def predictors_for(
    datasets: Iterable[str], models: list[str] | None = None,
) -> dict[str, list[str]]:
    """Resolve the same predictor names for the run directory and the fits."""
    defaults = C.OLIGOBENCH_MODELS_PER_DATASET
    return {ds: list(models or defaults.get(ds, ["RandomForestModel"]))
            for ds in datasets}


def model_params_for(ds: str, model_type: str) -> dict:
    """Hyperparameters for one (dataset, model family).

    `BEST_CONFIGS` where OligoGym ran a sweep -- all four datasets, ASO and
    siRNA alike -- and `config.FALLBACK_MODEL_PARAMS` where it did not. The
    fallback is announced once per run rather than silently substituted, because
    a reader comparing a score against a published one deserves to know the
    predictor was not tuned for that data.
    """
    if (ds, model_type) in BEST_CONFIGS:
        return BEST_CONFIGS[(ds, model_type)][1]
    if model_type not in C.FALLBACK_MODEL_PARAMS:
        raise ValueError(
            f"no hyperparameters for {model_type!r} on {ds!r}: it is not in "
            f"BEST_CONFIGS and has no entry in config.FALLBACK_MODEL_PARAMS")
    return C.FALLBACK_MODEL_PARAMS[model_type]


def check_discovery_config(prompts: list[str], modes: list[str],
                           row_set: str, base_arms: list[str],
                           modality: str = "aso") -> None:
    """Refuse combinations that would silently run something other than asked.

    The discovery experiment is defined by three settings moving together: the
    discovery prompt, the `transcript` input mode, and the `full` row set. Any
    two of them without the third produces a run that looks legitimate, writes a
    results CSV, and answers a question nobody posed -- so each mismatch is an
    error here rather than a warning nobody reads.

    Checked as a unit rather than as scattered asserts because the failure mode
    is a COMBINATION being wrong while every part of it is individually valid.
    """
    discovery = [p for p in prompts if p in DISCOVERY_PROMPTS]
    located_only = [p for p in prompts if p not in DISCOVERY_PROMPTS]

    # A discovery prompt from the OTHER modality describes a molecule the frame
    # does not hold. Checked before the mode/row-set rules below because it is
    # the mismatch a reader is least likely to spot in the output: both prompts
    # are "discovery", both run, and only the wording of one paragraph differs.
    # Checked first: an unknown modality makes every check below meaningless,
    # and reporting it as "a different modality than 'shrna', whose prompt is
    # None" sends the reader looking for a prompt rather than a typo.
    if modality not in MODALITY_PROMPTS:
        raise ValueError(f"unknown modality {modality!r}; choose from "
                         f"{sorted(MODALITY_PROMPTS)}")

    wrong = [p for p in prompts
             if p in MODALITY_PROMPTS.values()
             and p != MODALITY_PROMPTS.get(modality)]
    if wrong:
        raise ValueError(
            f"prompt(s) {wrong} describe a different modality than "
            f"{modality!r}, whose prompt is "
            f"{MODALITY_PROMPTS.get(modality)!r}. The task text and the frame "
            f"must agree about whether the molecule is a single strand or a "
            f"duplex.")

    if discovery and "window" in modes:
        raise ValueError(
            f"prompt(s) {discovery} describe a whole transcript, but input mode "
            f"'window' gives the model a pre-cut window around a located site. "
            f"The prompt would be describing a frame the model never receives. "
            f"Use --input-mode transcript.")
    if located_only and set(modes) & set(DISCOVERY_MODES):
        raise ValueError(
            f"input mode(s) {sorted(set(modes) & set(DISCOVERY_MODES))} withhold "
            f"every site column, but prompt(s) {located_only} tell the model it "
            f"has the region the ASO binds. Use --prompts "
            f"feature_design_discovery, or --input-mode window.")
    if row_set == "full":
        if "window" in modes:
            raise ValueError(
                "row set 'full' keeps rows whose ASO was never located, so "
                "there is no window to cut for them. Use --input-mode "
                f"{' or '.join(DISCOVERY_MODES)}, or --rows located.")
        if bad := sorted(set(base_arms) - C.SITE_FREE_ARMS):
            raise ValueError(
                f"arm(s) {bad} read the transcript window at the located site, "
                f"which the 'full' row set does not have for every row. Choose "
                f"from {sorted(C.SITE_FREE_ARMS)}, or use --rows located.")
    if row_set == "located" and discovery:
        # Permitted, and worth having -- it holds the prompt and the input mode
        # fixed and varies only the rows, which is the one way to tell "the
        # model could not localise" apart from "the added rows are harder".
        # Announced so it is never mistaken for the headline configuration.
        print("note: discovery prompt on the LOCATED row set. This is the "
              "bridge\n      condition, not the discovery experiment -- it "
              "measures the row\n      set's effect with everything else held "
              "fixed. Use --rows full for\n      the experiment itself.")


def run(out_dir: Path, diagnosis_csv: Path | None = None, *,
        chemistry: bool | None = None, **kwargs) -> pd.DataFrame:
    """The stage, with the chemistry switch applied for its duration.

    `chemistry` overrides `config.ASO_CHEMISTRY` for this run only. It moves the
    baseline block and the model's frame TOGETHER -- on, the baseline encodes
    sugar and linkage (`kmer_123_mod + ohe_full`) and the model additionally
    receives the HELM string; off, both see bases only. They are never allowed
    to disagree, because a baseline that encodes chemistry and a model that
    cannot see it would make the delta a statement about chemistry rather than
    about feature design. None keeps the configured default.
    """
    with aso_chemistry(chemistry):
        return _run(out_dir, diagnosis_csv, **kwargs)


def _run(out_dir: Path, diagnosis_csv: Path | None, dry_run: bool = False,
        llms: list[LLMSpec] | None = None,
        base_arms: list[str] | None = None,
        feature_notes: bool | None = None,
        models: list[str] | None = None,
        use_mcp: bool | None = None,
        use_vienna: bool | None = None,
        split: str | None = None,
        rows: str | None = None,
        prompts: list[str] | None = None,
        input_modes: list[str] | None = None,
        with_baseline: bool = False,
        baselines_only: bool = False,
        modality: str | None = None) -> pd.DataFrame:
    """The whole stage. Per-experiment output goes to the experiments directory.

    `llms`, `base_arms` and `models` override the config defaults for one
    invocation. One generation is appended to every arm in `base_arms`, so
    asking for `aso-only site-kmer` lets the later analysis answer both "does
    the model add anything at all" and "does it add anything beyond the
    strongest non-AI arm" without paying for a second generation.

    `models` names the ML families fitted on those arms, mirroring the flag the
    baselines stage takes. It matters for comparability: a delta is only
    meaningful against a baseline fitted with the same family, so restricting
    the baselines to RandomForest and leaving this at its default would compare
    numbers that were never measured the same way. Overriding here rather than
    editing OLIGOBENCH_MODELS_PER_DATASET keeps the choice per-run, and keeps it
    in the run's own provenance record.

    `baselines_only` implies `with_baseline` and skips the generation loop,
    which makes this stage reachable as a pure baselines run. It exists because
    the discovery row set is built here and nowhere else, so the Table 2
    comparators have no other home -- not because the baseline is an LLM
    experiment. It still costs local compute: the bare arms are fitted, which is
    minutes on the larger ASO dataset.

    Returns the scores for all requested arms.
    """
    # Defaults to the prompt that matches the modality, not to
    # `PROMPTS_TO_RUN` -- that constant names the located-site ASO prompt, and
    # silently pairing it with an siRNA frame is the mismatch this stage
    # refuses when it is asked for explicitly.
    prompts_to_run = (list(prompts) if prompts
                      else [MODALITY_PROMPTS[modality or C.MODALITY]])
    modes = list(input_modes) if input_modes else list(C.LLM_INPUT_MODES)
    row_set = rows or C.LLM_ROW_SET
    modality = modality or C.MODALITY
    # Prompt and datasets are selected together. An siRNA frame under the ASO
    # task text would tell a model it holds a single strand while the column
    # holds a duplex, and the reverse would describe a duplex that is not
    # there -- either way the description would not match the frame, which is
    # the one thing `dataset_description` exists to prevent.
    if modality not in MODALITY_PROMPTS:
        raise ValueError(f"unknown modality {modality!r}; choose from "
                         f"{sorted(MODALITY_PROMPTS)}")
    if row_set not in ("located", "full"):
        raise ValueError(f"rows must be 'located' or 'full', got {row_set!r}")
    if bad := sorted(set(modes) - set(ALL_INPUT_MODES)):
        raise ValueError(f"unknown input mode(s) {bad}; choose from "
                         f"{list(ALL_INPUT_MODES)}")
    # `baselines_only` is a separate flag rather than a meaning layered onto
    # `dry_run`, which says one thing here and upstream -- build everything, log
    # the payloads, call nothing -- and so withholds the bare arms as well.
    # Asking for both asks for opposite things, which is a typo worth naming
    # rather than a run that quietly scores nothing.
    if baselines_only and dry_run:
        raise ValueError("--baselines-only scores the bare arms; --dry-run "
                         "withholds every score. Asking for both leaves "
                         "nothing to do -- pick one.")
    if baselines_only:
        with_baseline = True

    for p in prompts_to_run:
        if p not in PROMPT_REGISTRY:
            raise ValueError(f"prompt {p!r} not in PROMPT_REGISTRY")
        if PROMPT_STATUS.get(p):
            raise ValueError(f"prompt {p!r} is not compatible with the OligoBench "
                             f"frame: {PROMPT_STATUS[p]}")

    if baselines_only:
        llms = []
    else:
        llms = list(llms) if llms else resolve_llms()
    notes_on = C.FEATURE_NOTES if feature_notes is None else feature_notes
    mcp_on = C.USE_MCP if use_mcp is None else use_mcp
    vienna_on = C.USE_VIENNA if use_vienna is None else use_vienna
    split_name = split or C.SPLIT
    if split_name not in SPLITTERS:
        raise ValueError(f"unknown split {split_name!r}; choose from "
                         f"{sorted(SPLITTERS)}")
    if vienna_on:
        # Fail here rather than after the first generation: the model will be
        # told it may `import RNA`, so a missing ViennaRNA turns every script
        # it writes into a failed run.
        import importlib.util
        if importlib.util.find_spec("RNA") is None:
            raise ImportError(
                "the ViennaRNA arm needs ViennaRNA:\n"
                "    uv sync --extra structure\n"
                "Or run without it (drop --vienna).")
    # The discovery row set admits a different default: `site-kmer` needs a
    # located window and cannot be built for every row there.
    base_arms = base_arms or list(C.DISCOVERY_BASE_ARMS if row_set == "full"
                                  else C.LLM_BASE_ARMS)
    check_discovery_config(prompts_to_run, modes, row_set, base_arms,
                           modality)
    if vienna_on and (clash := [a for a in base_arms if "vienna-all" in a]):
        # `vienna-all` already carries EVERY ViennaRNA column, so appending the
        # model's chosen subset onto it measures nothing about the choosing --
        # the tree gets the full set either way, and the arm collapses into
        # `vienna-all` plus noise. Refused rather than warned: it is a confounded
        # run whose number would look meaningful next to the others.
        raise ValueError(
            f"--vienna with base arm(s) {clash}: that base already contains "
            f"every ViennaRNA column, so the model's selection cannot be "
            f"measured against it. Use a base that carries none, e.g. "
            f"--arms aso-only, and compare the result to the `vienna-all` "
            f"baseline instead.")
    # One list for every dataset when given, mirroring the baselines stage's
    # --models; otherwise the per-dataset config default.
    if models and (bad := [m for m in models if m not in known_model_families()]):
        raise ValueError(f"unknown model families {sorted(bad)}; choose from "
                         f"{known_model_families()}")
    _FAIL_ARMS[:] = base_arms
    if bad := set(base_arms) - C.KNOWN_ARMS - {C.LLM_ONLY_ARM}:
        raise ValueError(f"unknown arms {sorted(bad)}; choose from "
                         f"{sorted(C.KNOWN_ARMS)} or {C.LLM_ONLY_ARM!r}")

    # `llm-only` builds no block at all, so it is excluded from the build list
    # rather than handled at concatenation time -- asking for it alone must not
    # fold a single window or fit a single baseline column.
    build_arm_list = [a for a in base_arms if a != C.LLM_ONLY_ARM]

    ctx = C.WINDOWS[0]
    if baselines_only:
        if not build_arm_list:
            raise ValueError("--baselines-only requires at least one baseline arm")
        base_arms = build_arm_list
    else:
        mgr = ExperimentManager(base_dir=out_dir)
        print(f"Designers: {', '.join(spec.id for spec in llms)}")
        print(f"Prompts: {', '.join(prompts_to_run)}")
        print(f"Input modes: {', '.join(modes)}")
        if modality == "aso" and row_set == "full" and diagnosis_csv is None:
            print("No binding-site diagnosis. Skipping the site-awareness probe.")
    print(f"Base arms: {', '.join(base_arms)}")
    print(f"Row set: {row_set} | Split: {split_name}")
    if split_name in GENE_DISJOINT:
        print("Genes are held out across folds. Compare only within this split.")
    print("\nDataset coverage and input features")
    # The siRNA datasets have no binding-site stage and no located row set --
    # the modality selects the row builder outright.
    if modality == "sirna":
        frames = sirna_frames()
    else:
        frames = (full_frames(diagnosis_csv) if row_set == "full"
                  else target_frames(diagnosis_csv))
    # Keyed over the datasets THIS RUN loaded, not over `C.DATASETS`. The
    # siRNA datasets are not in that constant, so keying on it produced a
    # KeyError at the first fit -- after both row sets were built and the
    # generation had been paid for.
    fit_models = predictors_for(frames, models)
    if not baselines_only:
        llm_frames = {(k, m): llm_frame(v, m, ctx)
                      for k, v in frames.items() for m in modes}

    arm_X: dict[tuple[str, str], np.ndarray] = {}
    aso_descs: dict[str, str] = {}
    if split_name in GENE_DISJOINT:
        _log_gene_partition(frames, split_name, out_dir)
    for name, df in frames.items():
        if not build_arm_list:
            for model_type in fit_models[name]:
                aso_descs[(name, model_type)] = "none"
            print(f"  {name:18s} {C.LLM_ONLY_ARM:10s}     0f "
                  f"[no ASO block: the LLM's features are the whole matrix]")
            continue
        # ONE BLOCK PER (dataset, predictor), not per dataset. The featuriser is
        # a property of the pair -- on ichihara_2007_1 random forest's winner is
        # `ohe_base` and the CNN's is `ohe_full` -- so a run fitting two
        # families needs two blocks, and building one would silently hand one
        # family the other's encoding. Distinct featurisers are built once and
        # shared, so the common case of a single model is unchanged.
        for model_type in fit_models[name]:
            built, desc = build_arms(df, build_arm_list, verbose=False,
                                     dataset=name, model=model_type)
            aso_descs[(name, model_type)] = desc
            for arm, X in built.items():
                arm_X[(name, arm, model_type)] = X
                print(f"  {name:18s} {model_type:18s} {arm:10s} {X.shape[1]:>5}f "
                      f"[ASO block: {desc}]")
        if C.LLM_ONLY_ARM in base_arms:
            print(f"  {name:18s} {C.LLM_ONLY_ARM:10s}     0f "
                  f"[no ASO block: the LLM's features are the whole matrix]")

    results = []
    audits: list[dict] = []

    # Fit each bare arm once on the same rows and folds as its comparisons.
    if with_baseline and not dry_run:
        bare = build_arm_list
        if bare:
            print("\nBaseline scores")
            for ds in frames:
                y = frames[ds]["y"].to_numpy(float)
                for arm in bare:
                    for model_type in fit_models[ds]:
                        # Indexed inside the model loop: the block depends on
                        # the (dataset, predictor) pair, not on the dataset.
                        X_base = arm_X[(ds, arm, model_type)]
                        params = model_params_for(ds, model_type)
                        t_fit = time.time()
                        r = evaluate(X_base, y, model_type, params,
                                     splitter=split_name,
                                     groups=frames[ds]["gene"].to_numpy())
                        print(f"  {ds:18s} {model_type:18s} {arm:24s} "
                              f"{X_base.shape[1]:>5}f  "
                              f"pooled_pearson={r['pooled_pearson']:.4f}"
                              f"  ({time.time() - t_fit:.1f}s)", flush=True)
                        results.append({
                            "prompt_name": "", "dataset": ds, "input_mode": "",
                            "provider": "", "llm_model": "", "model": model_type,
                            "base_arm": arm, "arm": arm, "arm_kind": "baseline",
                            "vienna": False, "row_set": row_set,
                            "n_rows": len(y), "aso_block": aso_descs[(ds, model_type)],
                            "experiment_id": "", "n_base_features": X_base.shape[1],
                            "n_llm_features": 0,
                            "n_features": X_base.shape[1],
                            "pooled_pearson": round(r["pooled_pearson"], 4),
                            "pooled_pearson_std": round(r["pooled_pearson_std"], 4),
                            "pooled_spearman": round(r["pooled_spearman"], 4),
                            "splitter": r["splitter"],
                            "fold_pearson": ";".join(
                                f"{v:.4f}" for v in r["fold_pearson"]),
                            "error": None,
                        })
    used_ids: set[str] = set()
    ambiguous = _ambiguous_tags(llms)
    for prompt_name in (() if baselines_only else prompts_to_run):
        # Every task text is composed with the SAME addenda, so the environment,
        # literature and notes sections are byte-identical across them and the
        # only thing that differs between two prompts is the task text itself.
        # The base text is looked up by NAME: selecting it from a `discovery`
        # boolean instead sent the ASO task text under every siRNA prompt.
        prompt_text = compose_prompt(prompt_name, notes_on, literature=mcp_on,
                                     vienna=vienna_on)
        for ds in frames:
            for mode in modes:
                # `X_df` holds inputs only -- llm_frame strips the label at
                # construction. The label is read from the OligoBench frame,
                # which llm_frame copied row-for-row without reordering.
                X_df = llm_frames[(ds, mode)]
                y = frames[ds]["y"].to_numpy(float)
                if len(X_df) != len(y):
                    raise ValueError(f"{ds}: {len(X_df)} feature rows vs "
                                     f"{len(y)} labels; row alignment broken")
                desc = dataset_description(X_df, ds, mode, ctx,
                                           site_slots(frames[ds]), modality)

                for spec in llms:
                    provider, model = spec.provider, spec.model
                    print(f"\n{'='*78}\n{prompt_name} | {ds} | mode={mode} | "
                          f"{provider}/{model}\n{'='*78}")
                    exp_name = f"llm_feat_{prompt_name}_{mode}_{provider}_{ds}"
                    eid = mgr.create(
                        name=exp_name,
                        description=(f"LLM feature design: {provider}/{model} on "
                                     f"{ds}, prompt {prompt_name!r}, input mode "
                                     f"{mode!r}, base arms {base_arms}"),
                        dataset_name=ds, prompt=prompt_name,
                        llm_provider=provider, llm_model=model or "",
                        experiment_id=_experiment_id(
                            ds, spec, prompt_name, mode, len(prompts_to_run),
                            len(modes), ambiguous, used_ids))
                    _log_payload(mgr, eid, prompt_name, prompt_text, desc,
                                 provider, model, ds, mode, base_arms,
                                 row_set=row_set, columns=list(X_df.columns),
                                 n_rows=len(X_df))
                    if dry_run:
                        print("  DRY RUN: payload logged, no LLM call made.")
                        continue

                    envelopes: list = []
                    try:
                        with _phase("LLM", f"asking {provider}/{model} for "
                                           f"compute_features"):
                            code = design_feature_script(
                                prompt=prompt_text, dataset_description=desc,
                                provider=provider, model=model, sample_df=X_df,
                                params=spec.params, feature_notes=notes_on,
                                literature=mcp_on, vienna=vienna_on,
                                envelopes_out=envelopes)
                        # design_feature_script retries on invalid code, so more
                        # than one envelope means the model needed correcting --
                        # worth knowing when a call took a long time.
                        out_tok = sum(e.usage.output_tokens for e in envelopes
                                      if getattr(e, "usage", None))
                        print(f"        {len(envelopes)} call"
                              f"{'s' if len(envelopes) != 1 else ''}, "
                              f"{out_tok:,} output tokens, {len(code):,} chars "
                              f"of code")
                    except Exception as e:
                        _record_envelopes(mgr, eid, envelopes)
                        print(f"  ERROR calling {provider}: {e}")
                        results.append(_fail_row(prompt_name, ds, mode, provider,
                                                 model, eid, str(e), row_set))
                        continue

                    _record_envelopes(mgr, eid, envelopes)
                    mgr.save_feature_script(
                        eid, code,
                        feature_description=f"{provider}/{model}, {prompt_name!r}")
                    # The audit reads the SOURCE, so it happens whether or not
                    # the script goes on to run. A script that scans every
                    # position of a 400,000 nt transcript and times out has told
                    # us the model got the idea and misjudged the cost, and that
                    # is a different finding from a model that never had it.
                    audit = None
                    if mode in DISCOVERY_MODES:
                        audit = site_discovery.audit_script(code)
                        sigs = ", ".join(sorted({e["signal"]
                                                 for e in audit["evidence"]}))
                        print(f"        site discovery: {audit['grade']}"
                              f"  ({sigs or 'no signals'})")
                    try:
                        with _phase("CODE", f"running compute_features on "
                                            f"{len(X_df):,} rows"):
                            feats, names = mgr.run_feature_script(
                                eid, X_df, timeout=C.FEATURE_SCRIPT_TIMEOUT)
                    except Exception as e:
                        # A timeout is a statement about the algorithm the model
                        # chose -- a per-position scan of a whole transcript --
                        # and reads completely differently from a NameError. It
                        # gets its own kind so the two are never counted
                        # together when failures are tallied.
                        kind = ("timeout" if isinstance(e, FeatureScriptTimeout)
                                else "script_error")
                        print(f"  ERROR in feature script ({kind}): {e}")
                        if audit is not None:
                            site_discovery.write_audit(
                                mgr.base_dir / eid / "site_discovery.json", audit)
                            audits.append({**audit, "experiment_id": eid,
                                           "dataset": ds, "input_mode": mode,
                                           "provider": provider,
                                           "llm_model": model or "",
                                           "probe": {}, "failed": kind})
                        results.append(_fail_row(prompt_name, ds, mode, provider,
                                                 model, eid, str(e), row_set,
                                                 failure_kind=kind,
                                                 audit=audit))
                        continue

                    probe: dict = {}
                    if audit is not None:
                        # The probe needs the features, so it can only run now.
                        # It is best-effort: a probe that fails must not destroy
                        # a generation that succeeded.
                        try:
                            probe = site_discovery.probe_site_awareness(
                                feats, list(names), frames[ds])
                        except Exception as exc:
                            print(f"  WARNING: site-awareness probe failed: {exc}")
                        site_discovery.write_audit(
                            mgr.base_dir / eid / "site_discovery.json",
                            audit, probe)
                        audits.append({**audit, "experiment_id": eid,
                                       "dataset": ds, "input_mode": mode,
                                       "provider": provider,
                                       "llm_model": model or "", "probe": probe})
                        if "auc_located" in probe:
                            extra = ""
                            if "r_site_pos" in probe:
                                extra = (f", best r(site_pos)="
                                         f"{probe['r_site_pos']:+.3f} "
                                         f"[{probe['r_site_pos_feature']}]")
                            print(f"        probe: auc(located)="
                                  f"{probe['auc_located']:.3f}{extra}")

                    if mcp_on:
                        from oligobench.harness import paperclip_mcp as _pc
                        # Read off the envelopes rather than a counter we keep:
                        # hopper owns the loop now, and the replayed transcript
                        # is the authoritative record of what was consulted.
                        calls = [c for e in envelopes
                                 for c in _pc.calls_from_envelope(e)]
                        (mgr.base_dir / eid / "mcp_calls.json").write_text(
                            json.dumps({"caveats": _pc.caveats(),
                                        "calls": calls}, indent=2))
                        ok = sum(1 for c in calls if c["ok"])
                        note = ("" if calls else
                                "  (native connector: calls run provider-side "
                                "and are not visible locally)")
                        print(f"        MCP: {len(calls)} call(s), {ok} ok, "
                              f"{sum(c['chars'] for c in calls):,} chars read{note}")
                    print(f"        {feats.shape[1]} features  {names[:4]}")
                    if notes_on:
                        _save_feature_notes(mgr, eid, code, list(names), vienna_on)
                    # The same generated features are appended to every
                    # requested arm, so one generation answers "does this help
                    # at all" and "does it help beyond the strongest non-AI arm".
                    n_fits = sum(len(fit_models[ds]) for _ in base_arms)
                    print(f"  FIT   {datetime.now():%H:%M:%S}  {n_fits} fits "
                          f"({len(base_arms)} arms x "
                          f"{len(fit_models[ds])} model "
                          f"families) on {len(y):,} rows", flush=True)
                    for arm in base_arms:
                        for model_type in fit_models[ds]:
                            # Built inside the model loop: the ASO block the
                            # designed features are appended to depends on the
                            # (dataset, predictor) pair.
                            if arm == C.LLM_ONLY_ARM:
                                n_base, X_comb, X_base = 0, feats, None
                            else:
                                X_base = arm_X[(ds, arm, model_type)]
                                n_base = X_base.shape[1]
                                X_comb = np.hstack([X_base, feats])
                            params = model_params_for(ds, model_type)
                            # A two-branch model must be told where the
                            # sequence block ends and the designed block
                            # begins; every other family ignores this and
                            # sees one flat matrix as before.
                            # `llm-only` has no sequence block at all, so the
                            # second branch has nothing to be told about and the
                            # parameter is left unset.
                            if X_base is not None and \
                                    "n_seq_features" in _accepts(model_type):
                                params = {**params,
                                          "n_seq_features": X_base.shape[1]}
                            t_fit = time.time()
                            r = evaluate(X_comb, y, model_type, params,
                                         splitter=split_name,
                                         groups=frames[ds]["gene"].to_numpy())
                            p = r["pooled_pearson"]
                            tag = arm_tag(arm, vienna_on)
                            print(f"        {model_type:18s} {tag:24s} "
                                  f"{X_comb.shape[1]:>5}f  pooled_pearson={p:.4f}"
                                  f"  ({time.time() - t_fit:.1f}s)", flush=True)
                            results.append({
                                "prompt_name": prompt_name, "dataset": ds,
                                "input_mode": mode, "provider": provider,
                                "llm_model": model or "", "model": model_type,
                                "base_arm": arm, "arm": arm_tag(arm, vienna_on),
                                "arm_kind": "llm",
                                "vienna": vienna_on,
                                # Which rows produced this number. A discovery
                                # score and a located-subset score are two
                                # different experiments, and the one thing that
                                # must never happen is the two being averaged or
                                # differenced because a CSV did not say which
                                # was which.
                                "row_set": row_set,
                                "n_rows": len(y),
                                # The discovery readouts, on the same row as the
                                # score they qualify. Kept here rather than only
                                # in site_discovery.json because the question
                                # "did this arm score well BECAUSE it localised,
                                # or because it identified the gene" is asked of
                                # the results table, and an analyst should not
                                # have to join sixteen JSON files to answer it.
                                "site_discovery": (audit or {}).get("grade", ""),
                                "isoform_aware": (audit or {}).get("isoform_aware"),
                                "auc_located": probe.get("auc_located"),
                                "gene_auc": probe.get("gene_auc"),
                                "aso_block": aso_descs[(ds, model_type)],
                                "experiment_id": eid,
                                "n_base_features": n_base,
                                "n_llm_features": feats.shape[1],
                                "n_features": X_comb.shape[1],
                                "pooled_pearson": round(p, 4),
                                "pooled_pearson_std": round(r["pooled_pearson_std"], 4),
                                "pooled_spearman": round(r["pooled_spearman"], 4),
                                "splitter": r["splitter"],
                                "fold_pearson": ";".join(
                                    f"{v:.4f}" for v in r["fold_pearson"]),
                                "error": None,
                            })

    res = pd.DataFrame(results)
    if not res.empty:
        path = out_dir / "results.csv"
        res.to_csv(path, index=False)
        print(f"\nSaved {len(res)} scores to {path.name}")

    # One table for the whole run, so "which models worked out that the
    # oligonucleotide has a place on the transcript" is answered by opening one
    # file rather than sixteen. Written whenever a discovery mode ran at all,
    # including when every script failed -- that case is exactly when a reader
    # most needs to see what the models attempted.
    if audits:
        print("\n" + "=" * 78 + "\nSite discovery: what each script did with the "
              "target\n" + "=" * 78)
        print(site_discovery.summarise(audits))
        print("\n  grades: tolerant_search > exact_search > complement_only > "
              "reads_only > ignores_target")
        print("  SCREENS, not verdicts -- every signal carries its source line "
              "in site_discovery.json")
        sd = pd.DataFrame([{
            "experiment_id": a["experiment_id"], "dataset": a["dataset"],
            "input_mode": a["input_mode"], "provider": a["provider"],
            "llm_model": a["llm_model"], "grade": a["grade"],
            "uses_transcript": a["uses_transcript"],
            "has_complement": a["has_complement"], "has_search": a["has_search"],
            "is_tolerant": a["is_tolerant"], "isoform_aware": a["isoform_aware"],
            "auc_located": a.get("probe", {}).get("auc_located"),
            "gene_auc": a.get("probe", {}).get("gene_auc"),
            "r_site_pos": a.get("probe", {}).get("r_site_pos"),
            "failed": a.get("failed", ""),
            "signals": ",".join(sorted({e["signal"] for e in a["evidence"]})),
        } for a in audits])
        sd_path = out_dir / "site_discovery.csv"
        sd.to_csv(sd_path, index=False)
        print(f"Saved {len(sd)} audits to {sd_path.name}")
    return res


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------

_FAIL_ARMS: list[str] = []


@contextmanager
def aso_chemistry(on: bool | None):
    """Set `config.ASO_CHEMISTRY` for the duration of a run, then restore it.

    A module global rather than a threaded parameter because `part2_aso_block`
    and `baseline_columns` both read it, and they sit on opposite sides of the
    experiment -- the baseline block and the model's frame. Setting it once here
    is what keeps those two in step: with chemistry on, the baseline encodes
    sugar and linkage AND the model is handed the HELM string, so the comparison
    stays like-for-like. Threading a parameter to one and not the other is
    exactly the bug this avoids.

    Restored on exit so a run cannot leak the setting into whatever runs next in
    the same process -- notebooks and the test suite both do that.
    """
    if on is None:
        yield C.ASO_CHEMISTRY
        return
    prev = C.ASO_CHEMISTRY
    C.ASO_CHEMISTRY = on
    try:
        yield on
    finally:
        C.ASO_CHEMISTRY = prev


@contextmanager
def _phase(tag: str, what: str):
    """Announce a pipeline step before it starts, and time it.

    The opening half-line is printed and flushed immediately, so a run that sits
    for twenty minutes shows WHICH step it is sitting in -- the whole point being
    to tell "the model is still thinking" apart from "the fits are slow". The
    wall-clock stamp is there so a long log can be read against the clock.
    """
    print(f"  {tag:5s} {datetime.now():%H:%M:%S}  {what} ... ", end="", flush=True)
    t0 = time.time()
    try:
        yield
    except BaseException:
        print(f"FAILED after {time.time() - t0:.1f}s", flush=True)
        raise
    print(f"done in {time.time() - t0:.1f}s", flush=True)


def _save_feature_notes(mgr, eid: str, code: str, names: list[str],
                        vienna: bool = True) -> dict:
    """The model's own account of each feature, written next to the features.

    Re-executes the saved script to read its module-level FEATURE_NOTES. The
    validator already passed this code once, before the script was saved, so a
    failure here is a broken invariant rather than a bad generation -- reported,
    never silently swallowed, but not fatal: the features themselves are fine and
    the run should still produce its numbers.
    """
    try:
        ns: dict = {"pd": pd, "np": np}
        exec(code, ns)  # noqa: S102  -- already executed once by the validator
        notes = validate_feature_notes(ns.get("FEATURE_NOTES"), names)
    except Exception as exc:
        print(f"  WARNING: could not read FEATURE_NOTES: {exc}")
        return {}

    # Provenance is read off the feature NAMES, not asked of the model, so the
    # FEATURE_NOTES contract stays identical across every arm. Always attached,
    # since a non-ViennaRNA run is exactly the case where "all sequence, no
    # ViennaRNA" is the fact worth recording.
    prov = {p["feature"]: p for p in vienna_provenance(names, vienna)}
    rows = [{"feature": n, **{f: notes[n][f] for f in NOTE_FIELDS},
             "source": prov[n]["source"],
             "vienna_program": prov[n]["vienna_program"],
             "kind": prov[n]["kind"]} for n in names]
    pd.DataFrame(rows).to_csv(mgr.base_dir / eid / "feature_notes.csv", index=False)

    by_src = Counter(r["source"] for r in rows)
    by_prog = Counter(r["vienna_program"] for r in rows if r["vienna_program"])
    print("  provenance: " + ", ".join(f"{v} {k}" for k, v in by_src.most_common())
          + (f"  [{', '.join(f'{k} {v}' for k, v in by_prog.most_common())}]"
             if by_prog else ""))

    conf = [r["confidence"] for r in rows]
    lo, hi = min(conf), max(conf)
    top = max(rows, key=lambda r: r["confidence"])
    print(f"  notes for {len(rows)} features, confidence {lo}-{hi}"
          f"{' (all identical)' if lo == hi else ''}; "
          f"most confident: {top['feature']} ({top['confidence']})")
    return notes


def _fail_row(prompt, ds, mode, provider, model, eid, err,
              row_set: str = "", failure_kind: str = "llm_error",
              audit: dict | None = None) -> dict:
    """A results row for an experiment that produced no score.

    Carries `row_set` for the same reason a successful row does: a failure that
    cannot be attributed to a row set cannot be counted against one either, and
    the discovery arm is where failures are most expected -- a timed-out scan of
    a 400,000 nt transcript is a result about the model, not a lost run.
    """
    return {"prompt_name": prompt, "dataset": ds, "input_mode": mode,
            "provider": provider, "llm_model": model or "", "model": "",
            "base_arm": ",".join(_FAIL_ARMS), "experiment_id": eid,
            "row_set": row_set, "failure_kind": failure_kind,
            # Present even on a failure: a script that timed out still shows
            # whether the model had the localisation idea, which is the more
            # interesting half of what the discovery arm is asking.
            "site_discovery": (audit or {}).get("grade", ""),
            "isoform_aware": (audit or {}).get("isoform_aware"),
            "error": err}


def _log_payload(mgr, eid: str, prompt_name: str, prompt_text: str,
                 desc: str, provider: str, model: str, ds: str, mode: str,
                 base_arms: list[str], row_set: str = "",
                 columns: list[str] | None = None,
                 n_rows: int | None = None) -> None:
    """The verbatim payload, written BEFORE the call.

    The experiment config identifies the prompt by name. This file holds
    the assembled messages and input details, including on a failed call.
    """
    from oligobench.harness.llm_designer import (
        _CONTRACT, _SYSTEM_PROMPT, _USER_TEMPLATE,
    )
    system = _SYSTEM_PROMPT.format(contract=_CONTRACT)
    user = _USER_TEMPLATE.format(dataset_description=desc, user_prompt=prompt_text)
    d = mgr.base_dir / eid
    d.mkdir(parents=True, exist_ok=True)
    # `inputs` is the answer to "what was this model actually given?", in one
    # place. The prompt text alone does not answer it: the columns are chosen by
    # an allowlist, the target sequence depends on the isoform policy, and the
    # row set decides which rows exist at all. A payload that records the words
    # but not those four things cannot be used to reproduce the run.
    (d / "prompt_payload.json").write_text(json.dumps({
        "experiment_id": eid, "prompt_name": prompt_name, "dataset": ds,
        "input_mode": mode, "base_arms": base_arms,
        "provider": provider, "llm_model": model,
        "inputs": {
            "row_set": row_set,
            "n_rows": n_rows,
            "columns_sent": columns or [],
            "minimal_inputs": C.DISCOVERY_MINIMAL_INPUTS,
            "isoform_policy": (C.ISOFORM_POLICY if mode == "isoforms"
                               else ("canonical" if mode == "transcript"
                                     else None)),
            "isoform_descriptions": (C.ISOFORM_DESCRIPTIONS
                                     if mode == "isoforms" else None),
            "feature_script_timeout_s": C.FEATURE_SCRIPT_TIMEOUT,
            "label_columns_withheld": list(LABEL_COLS),
        },
        "system": system, "user": user,
        "n_chars": {"system": len(system), "user": len(user)},
    }, indent=2))


def _record_envelopes(mgr, eid: str, envelopes: list) -> None:
    """hopper's per-attempt record of what actually went over the wire.

    `_log_payload` records what we intended to send; this records what hopper
    actually sent after its parameter filtering. The two differ whenever a model
    rejects a sampling parameter -- exactly the class of surprise worth having
    on disk.
    """
    if not envelopes:
        return
    path = mgr.base_dir / eid / "prompt_payload.json"
    doc = json.loads(path.read_text()) if path.exists() else {}
    doc["hopper_attempts"] = [
        {"provider": e.provider, "model_id": e.model_id,
         "request_sent": e.request_sent,
         "param_resolution_log": e.param_resolution_log,
         "finish_reason": e.response.finish_reason,
         "usage": ({"input_tokens": e.usage.input_tokens,
                    "output_tokens": e.usage.output_tokens,
                    "total_tokens": e.usage.total_tokens} if e.usage else None),
         "latency_ms": e.latency_ms, "timestamp": e.timestamp}
        for e in envelopes]
    # default=str: never let a serialisation quirk in the provider's request
    # destroy the whole log AFTER the call has already been paid for.
    path.write_text(json.dumps(doc, indent=2, default=str))

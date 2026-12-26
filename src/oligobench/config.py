"""Every knob for the OligoBench experiments, in one place.

These are the settings that define what an experiment *is*, so they live in the
library rather than in a runner script. The batch scripts expose a few of them
as flags; the rest are edited here.
"""
from __future__ import annotations

from pathlib import Path


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for p in (here, *here.parents):
        if (p / "pyproject.toml").exists():
            return p
    return Path.cwd()


ROOT = repo_root()

#: Cached reference transcripts, one FASTA per gene symbol.
TRANSCRIPTS = Path.home() / ".cache" / "oligobench" / "transcripts"

#: Root for all experiment output. Each stage writes a timestamped run below it.
RESULTS = ROOT / "results" / "oligobench"

#: The two OligoGym ASO activity datasets. Restricting to the antisense modality
#: with on-target activity as the endpoint selects exactly these.
DATASETS: list[str] = ["mcquisten_2007_1", "hwang_2024_1"]

RANDOM_SEED = 42
N_FOLDS = 5

# --- binding-site search ---------------------------------------------------

#: Wobble-aware budget: a true mismatch costs 1.0, a G-U wobble 0.5. A site is
#: accepted at up to two mismatches, four wobbles, or any mix. Matches
#: BindingSiteFinder's default.
MAX_SCORE = 2.0

# --- row selection ---------------------------------------------------------

#: Dropped everywhere. "negative_control" is not a gene at all.
ALWAYS_EXCLUDE: list[str] = ["negative_control"]

#: Dropped ONLY from the OligoBench baselines, never from the OligoGym
#: reproduction -- the paper excluded nothing, so any exclusion would break the
#: direct comparison.
#:   "HBV"     1,851 rows, viral, no FASTA available at all, 0% locatable
#:   "SNHG14"  1,890 rows, lncRNA, has a FASTA but only 2.3% locatable
EXCLUDE_GENES: list[str] = ["HBV"]

# --- OligoGym: reproducing the published benchmark --------------------------

#: The model families the paper reports as best per dataset (Table 2, bolded).
#: The reproduction is constrained to these because it makes a comparability
#: claim.
MODELS_PER_DATASET: dict[str, list[str]] = {
    "mcquisten_2007_1": ["RandomForestModel"],
    "hwang_2024_1": ["RandomForestModel", "XGBoostModel"],
}

#: Featurisers tied to within this of the max count as tied, and the paper's
#: choice is kept -- otherwise float ordering is reported as a "preference".
TIE = 0.002

# --- OligoBench: our own baselines ------------------------------------------

#: The OligoBench baselines make no comparability claim, so both tree ensembles
#: run on both datasets. Hyperparameters still come from BEST_CONFIGS.
OLIGOBENCH_MODELS_PER_DATASET: dict[str, list[str]] = {
    "mcquisten_2007_1": ["RandomForestModel", "XGBoostModel"],
    "hwang_2024_1": ["RandomForestModel", "XGBoostModel"],
}

#: What the OligoBench ASO block contains.
#:
#: THE DEFAULTS MAKE IT EXACTLY `BASE_FEAT`, i.e. exactly the featurisation the
#: OligoGym sweep selects on both datasets. That identity is the point. The
#: reproduction exists to show we can replicate OligoGym's encoding; using a
#: *different* encoding as the comparator would throw that away, and any gain we
#: report would be measured against a baseline the published work never ran.
#: With `ASO_CHEMISTRY=True, ASO_ORDER=False`, `part2_aso_block` returns
#: `featurize(helm, "kmer_123_mod")` and nothing else -- 87 features on OpenASO,
#: 151 on ASOptimizer -- which is the published reference configuration.
#:
#:   ASO_CHEMISTRY True  -> `kmer_123_mod`: k-mer counts INCLUDING modified-
#:                            monomer counts, so sugar and linkage are encoded.
#:                            This is OligoGym's winning featuriser.
#:                  False -> `kmer_123_nomod`: bases only. Also an OligoGym
#:                            featuriser, just not the one its sweep selects.
#:   ASO_ORDER     False -> the k-mer block alone, as OligoGym uses it.
#:                  True  -> ALSO append a positional one-hot. This departs from
#:                            OligoGym: no featuriser of theirs is a
#:                            concatenation of two, so the result is no longer
#:                            comparable to the published numbers. It is kept
#:                            because k-mer counts are order-agnostic and cannot
#:                            express where in the molecule anything sits, which
#:                            for gapmers is not cosmetic -- but it is an
#:                            experiment of its own, not the reference.
ASO_CHEMISTRY: bool = True
ASO_ORDER: bool = False

#: Half-widths of transcript context each side of the site. ONE window for every
#: arm -- sequence encodings and folding alike -- so all of them describe the
#: identical stretch of transcript and a difference between them is a statement
#: about representation rather than about how much sequence each was given.
#:
#: Note the trade-off this makes deliberately: folding a wider window predicts
#: more base pairs, because a pair can only be found when its partner is inside
#: the window. A single window costs the structure arm some of that, and buys a
#: clean comparison.
WINDOWS: list[int] = [50]

#: How rows are divided into train and test. Named rules live in `splits.py`;
#: `evaluate(..., splitter=...)` overrides this for one call.
#:
#:   "oligogym-random"  the published protocol, re-implemented from OligoGym's
#:                      released code. THE DEFAULT, and the only valid choice
#:                      for the reproduction: changing it would compare our
#:                      numbers against the paper's under a different rule.
#:   "gene-disjoint"    no target gene appears in both sides of a split, with
#:                      whole genes assigned to folds largest-first so the folds
#:                      stay similar in row count. Asks whether a model
#:                      generalises to a gene it has NEVER seen, which removes
#:                      the per-gene level that carries over half the spread on
#:                      ASOptimizer. Absolute scores drop and are not comparable
#:                      to the random protocol or to any published figure --
#:                      only comparisons WITHIN a gene-disjoint run are valid.
#:
#: Every arm in a run uses the same rule, so a change here moves the whole
#: ladder together and arm-vs-arm comparisons stay like-for-like.
SPLIT: str = "oligogym-random"

#: Which arms to run. Every one of these IS an OligoBench baseline -- the ladder
#: the AI arms are measured against. Dropping an arm skips *building* its block,
#: so removing the `vienna-all` arms skips the ViennaRNA folding entirely, by far
#: the most expensive step.
#:
#: "site" throughout means the ASO's located binding site on the target
#: transcript PLUS `WINDOWS` nt of flanking transcript each side -- not the
#: binding site alone. Every `site-*` arm therefore reads the same span, and the
#: `vienna-all` arm folds that same span. `aso-only` sees no target at all, which
#: is the contrast the whole ladder is built around.
#:   aso-only                the oligonucleotide alone; every delta measured from it
#:   aso-only+gene         + WHICH gene is targeted, and nothing about it
#:   site-onehot           + the site window, one-hot per base
#:   site-onehot+gene      + that window and the gene name
#:   site-kmer             + the site window as k-mer counts, up/site/downstream
#:   site-kmer+gene        + those counts and the gene name
#:   vienna-all            + EVERY raw ViennaRNA column over the site window
#:   site-onehot+vienna-all  + both
#:   site-kmer+vienna-all    + both
#:
#: The `+gene` rungs answer "how much of the signal is per-gene level rather
#: than per-oligonucleotide discrimination", and they are DIAGNOSTICS, not
#: comparators: the OligoGym random protocol does not group folds by gene, so a
#: gene one-hot lets a tree approach the per-gene mean of the endpoint. Expect
#: them to score well for a reason that would not transfer to a new target, and
#: do not report one as the rung an AI arm must beat. See `features.gene_onehot`.
#:
#: `vienna-all` is named for what makes it a baseline: no selection happened.
#: Every quantity the harness can extract goes in and the tree ensemble does
#: whatever selecting there is. That is precisely what `llm-with-vienna` (the
#: llm-design stage, --vienna) is measured against -- same programs, same window,
#: the difference being whether a model chose among them. Renaming this arm from
#: `structure` was to stop those two reading as unrelated things.
OLIGOBENCH_ARMS: list[str] = [
    "aso-only", "aso-only+gene",
    "site-onehot", "site-onehot+gene",
    "site-kmer", "site-kmer+gene",
    "vienna-all", "site-onehot+vienna-all", "site-kmer+vienna-all",
]

KNOWN_ARMS = frozenset(OLIGOBENCH_ARMS)

#: Former names, so an old command runs what it says or says why it cannot,
#: rather than silently running something else. Three generations of them: the
#: original A/B labels, the `window-*` names they were renamed to, and the
#: `structure` names `vienna-all` replaced.
ARM_ALIASES: dict[str, str] = {
    "baseline": "aso-only", "A": "site-onehot", "A-kmer": "site-kmer",
    "B": "vienna-all", "A+B": "site-onehot+vienna-all",
    "A-kmer+B": "site-kmer+vienna-all",
    "window-onehot": "site-onehot", "window-kmer": "site-kmer",
    "window-onehot+structure": "site-onehot+vienna-all",
    "window-kmer+structure": "site-kmer+vienna-all",
    "structure": "vienna-all",
    "site-onehot+structure": "site-onehot+vienna-all",
    "site-kmer+structure": "site-kmer+vienna-all",
}

#: The featuriser the OligoGym sweep selects on both datasets. The reproduction
#: is pinned to it because it is what the paper used.
BASE_FEAT = "kmer_123_mod"

# --- LLM feature design -----------------------------------------------------

#: Not a baseline, and valid ONLY for the llm-design stage: fit on the model's
#: features and nothing else, with no ASO block underneath. It answers a
#: different question from the appended arms -- not "what does this ADD to a
#: representation we already have" but "is this representation sufficient on its
#: own". Expect it to score lower than `aso-only + LLM`; that is the point, and a
#: score anywhere near it is the interesting result.
LLM_ONLY_ARM = "llm-only"

#: Which OligoBench baselines the LLM's features are appended to. One generation
#: is scored on each, so a run answers "does this help at all" (against
#: aso-only) and "does it help beyond the best non-AI arm" without paying for a
#: second generation. Add LLM_ONLY_ARM here, or pass it to --arms, to also fit
#: the model's features alone.
LLM_BASE_ARMS: list[str] = ["aso-only", "site-kmer"]

#: What the model is shown of the target.
#:   "window"      the located site and +/-WINDOWS[0] nt, cut by the same search
#:                 and the same span every baseline uses. Like-for-like.
#:   "transcript"  the whole transcript, every site column withheld, so the model
#:                 must locate the site itself. OFF by default: it answers a
#:                 different question and confounds it with feature design, and
#:                 the largest cached reference is 805 kb.
LLM_INPUT_MODES: list[str] = ["window"]

PROMPTS_TO_RUN: list[str] = ["feature_design"]

# --- the discovery experiment ------------------------------------------------
#
# A SECOND experiment, not a replacement. Everything above continues to describe
# the located-site pipeline and is untouched by anything below.
#
# The located-site pipeline does the hard part for the model: our own
# reverse-complement search finds where each ASO sits on its target, and only
# rows where it succeeded survive. That discards half of hwang_2024_1, and not at
# random -- the genes our search handles well are over-represented in what is
# left. It also settles the question of WHERE to look before the model is asked
# anything, which is the more interesting half of the problem.
#
# The discovery experiment removes both. The model is handed the oligonucleotide
# and the whole transcript and asked what to measure; locating anything within
# that transcript, or deciding not to, is part of what is being tested. No
# binding-site filter is applied, so every row whose gene has a cached transcript
# is in play.

#: Which rows the llm-design stage runs on.
#:   "located"  the OligoBench row set -- rows whose ASO our search placed on its
#:              target. THE DEFAULT, and what every existing result used.
#:   "full"     every row whose target gene has a cached transcript, located or
#:              not. The discovery row set. Not comparable with "located": it is
#:              a larger and harder set of rows, so a score from one must never be
#:              put beside a score from the other.
LLM_ROW_SET: str = "located"

#: Arms that can be built without a located binding site.
#:
#: The site-aware baselines are not merely worse on an unlocated row, they are
#: undefined there: `site_onehot`, `site_kmer` and `biophysics` all read the
#: window at `site_pos`, and there is no window when nothing was found. So the
#: "full" row set admits exactly these, and asking for any other arm alongside it
#: is refused rather than silently given a garbage window.
SITE_FREE_ARMS: frozenset[str] = frozenset({"aso-only", "aso-only+gene",
                                            LLM_ONLY_ARM})

#: The base arm for the discovery experiment. `aso-only` is the oligonucleotide
#: with no target information whatsoever, so `aso-only + LLM` measures everything
#: the model extracted from the transcript. `llm-only` asks the same question
#: without an ASO block underneath.
DISCOVERY_BASE_ARMS: list[str] = ["aso-only", LLM_ONLY_ARM]

#: The featurisation the OligoGym sweep selects for each dataset, and the one
#: the ASO-only baseline therefore uses.
#:
#: PER DATASET, because OligoGym's own winner is per dataset and the whole point
#: of the reproduction is that our comparator reuses it. A single global choice
#: was correct for the two ASO datasets -- both select `kmer_123_mod` -- and
#: silently wrong for the siRNA datasets, which select one-hot encodings:
#: measured against `kmer_123_mod` the siRNA baselines came out at 0.550 and
#: 0.320 against published RF figures of 0.616 and 0.487, so every siRNA delta
#: was inflated by the gap.
#:
#: Values are read off the released results file, not transcribed from the paper.
#: Each is the winner FOR THE PREDICTOR THAT DATASET'S ARMS ACTUALLY FIT, since a
#: featuriser and a predictor are chosen together upstream and a winner carried
#: across model families is not a winner:
#:   openASO / asoptimizer_cleaned  random forest -> kmer_123_mod
#:   siRNA1 (Huesken)               CNN           -> ohe_full
#:   siRNA2 (Ichihara)              CNN           -> ohe_full
#:
#: The siRNA entries name the CNN's winner because `OligoBenchCNN` is what fits
#: the siRNA arms; the ASO entries name random forest's because that is what fits
#: the ASO arms. Both siRNA datasets therefore select `ohe_full`.
#:
#: siRNA1 previously carried `ohe_base`, which is random forest's winner there
#: (0.6162 against 0.6109) while the CNN's is `ohe_full` (0.6537 against 0.6518).
#: Nothing raised, because `seq_len=42` divides both encodings -- 5 channels one
#: way and 9 the other -- so a CNN was quietly fitted on a tree ensemble's
#: preferred encoding. The two are within TIE, so the cost was small, but it was
#: reached by accident rather than chosen.
#:
#: A dataset absent from this map falls back to ASO_CHEMISTRY / ASO_ORDER.
BASELINE_FEATURISER: dict[str, str] = {
    "mcquisten_2007_1": "kmer_123_mod",
    "hwang_2024_1": "kmer_123_mod",
    "ichihara_2007_1": "ohe_full",
    "ichihara_2007_2": "ohe_full",
}

#: The siRNA activity datasets from the OligoGym catalogue that carry target-gene
#: annotations.
#:
#: OligoGym ships four siRNA datasets; the other two -- `martinelli_2023_1` and
#: `shmushkovich_2018_1` -- record `targets` as the sentinel "undefined" on every
#: one of their 1,263 rows, so there is no gene to look up and no transcript to
#: give a model. They are excluded here rather than filtered later, because a
#: dataset that cannot contribute a single row is not a dataset this experiment
#: can run on.
SIRNA_DATASETS: list[str] = ["ichihara_2007_1", "ichihara_2007_2"]

#: Predictor hyperparameters for datasets outside `BEST_CONFIGS`.
#:
#: `BEST_CONFIGS` holds OligoGym's own per-dataset sweep winners. It now covers
#: all four datasets: OligoGym ran the SAME grid on the siRNA datasets as on the
#: ASO ones, so their winners are inherited too and nothing here is guessed.
#:
#: These values are NOT a tuned configuration and must not be described as one.
#: They exist only for a (dataset, model) pair OligoGym never swept, and are
#: chosen to match the SCALE of the ASO entries (500 trees, depth 20).
#:
#: HISTORY, because it invalidated results. This block previously claimed
#: OligoGym published no siRNA sweep. That was wrong -- the released results
#: file carries 9 RandomForest configurations per siRNA dataset, the same as for
#: the ASO ones -- and on that false premise every siRNA RandomForest run used
#: these untuned values instead of the published winners (1000 trees at depth 30
#: on ichihara_2007_1, 1000 at depth 20 on ichihara_2007_2). Deltas between arms
#: survived it, since both arms shared the wrong parameters, but the absolute
#: baselines did not, and those runs were discarded rather than reinterpreted.
FALLBACK_MODEL_PARAMS: dict[str, dict] = {
    "RandomForestModel": {"n_estimators": 500, "max_depth": 20},
    "XGBoostModel": {"n_estimators": 100, "max_depth": 10},
}

#: Which modality the llm-design stage runs on. Selects the datasets, the row
#: builder and the task prompt together -- they only mean anything as a set, and
#: `check_discovery_config` refuses a mismatched combination.
#:   "aso"    the two ASO activity datasets. THE DEFAULT.
#:   "sirna"  `SIRNA_DATASETS`, with the siRNA task prompt.
MODALITY: str = "aso"

#: The siRNA activity datasets from the OligoGym catalogue that carry target-gene
#: annotations.
#:
#: OligoGym ships four siRNA datasets; the other two -- `martinelli_2023_1` and
#: `shmushkovich_2018_1` -- record `targets` as the sentinel "undefined" on every
#: one of their 1,263 rows, so there is no gene to look up and no transcript to
#: hand a model. They are excluded here rather than filtered later, because a
#: dataset that cannot contribute a single row is not one this experiment can run
#: on at all.
SIRNA_DATASETS: list[str] = ["ichihara_2007_1", "ichihara_2007_2"]

#: Which modality the llm-design stage runs on. Selects the datasets, the row
#: builder and the task prompt TOGETHER -- they only mean anything as a set, and
#: `llm_design.check_discovery_config` refuses a mismatched combination rather
#: than running an siRNA dataset under the ASO task text.
#:   "aso"    `DATASETS`, with the ASO task prompt. THE DEFAULT, and what every
#:            existing result used.
#:   "sirna"  `SIRNA_DATASETS`, with the siRNA task prompt.
#:
#: Scores from the two are NOT comparable: different molecules, different
#: datasets, different endpoints. Every results row records the modality.
MODALITY: str = "aso"

#: Which cached records count as "the transcript" of a gene.
#:
#: The cache holds 1,231 FASTA records across 101 genes -- 89 genes have more
#: than one, MAPT has 68 -- and 704 of those records are XM_/XR_, produced by
#: NCBI's automated annotation pipeline rather than curated. "All isoforms" is
#: therefore mostly machine predictions.
#:
#:   "curated"    NM_ and NR_ only. THE DEFAULT. Keeps lncRNAs, which have NR_
#:                records and no NM_ record at all -- MALAT1 and SNHG14 are both
#:                in these datasets and an NM_-only filter would drop them.
#:   "all"        every record, predictions included.
#:   "canonical"  the longest curated record, i.e. one sequence per gene.
#:
#: Applies to `rows.load_isoforms` and the input modes built on it. It does NOT
#: apply to `rows.load_transcript` or to the binding-site stage, which
#: deliberately still concatenate everything -- see those docstrings.
ISOFORM_POLICY: str = "curated"

#: Include the RefSeq definition line in the FASTA handed to the model under
#: `isoforms` mode -- "Homo sapiens KRas proto-oncogene, GTPase (KRAS),
#: transcript variant a, mRNA" rather than the bare accession.
#:
#: THIS NAMES THE TARGET GENE, which every other arm deliberately withholds
#: (see `llm_design.baseline_columns`: `gene`/`targets` are left off so a model
#: cannot lean on per-gene level rather than per-oligonucleotide discrimination,
#: and the `+gene` baseline rungs exist to measure exactly how much that is
#: worth). Two reasons it is on anyway:
#:
#:   1. Gene identity is not actually withheld by turning this off. The
#:      accession alone identifies the gene to anything that knows RefSeq --
#:      NM_033360 IS KRAS -- so hiding the definition line conceals nothing from
#:      a capable model and only removes information from a weaker one, which
#:      would confound the comparison between them.
#:   2. "transcript variant a" is the metadata an isoform judgement is made
#:      from. Withholding it while asking which isoform matters tests recall of
#:      RefSeq accession numbers instead.
#:
#: The consequence must be carried into the analysis rather than argued away:
#: an `isoforms`-mode score is NOT comparable with `aso-only`, and the honest
#: comparator is the `aso-only+gene` rung. `site_discovery.probe_site_awareness`
#: reports `gene_auc` so the size of the effect is measured on every run rather
#: than assumed small.
ISOFORM_DESCRIPTIONS: bool = True

#: In transcript mode, give the model the ASO sequence and the target transcript
#: and NOTHING else -- not the HELM chemistry string, not an assay covariate, not
#: gene identity.
#:
#: The allowlist in `llm_design.baseline_columns` already yields exactly those
#: two under the current settings, but only as a consequence of ASO_CHEMISTRY
#: being False: flip that and the HELM string joins the frame. This makes the
#: two-column set a GUARANTEE rather than a coincidence, so the discovery arm
#: cannot acquire an input because an unrelated switch moved.
#:
#: It matters because the covariates are not weak. `concentration` alone
#: correlates with the endpoint at r=0.21 on hwang_2024_1, so a frame carrying
#: it lets a model post a strong score without having read the target at all --
#: which is precisely the confound the discovery experiment exists to avoid. The
#: claim being made is "these features were derived from the oligonucleotide and
#: its transcript", and that claim is only as good as the frame.
#:
#: Set False only to deliberately run a richer-input variant, and expect its
#: numbers to be incomparable with the standard discovery arm.
DISCOVERY_MINIMAL_INPUTS: bool = True

#: The molecule-and-target columns the model may receive under
#: DISCOVERY_MINIMAL_INPUTS. Written out rather than derived, so the guarantee
#: is a literal a reviewer can read and a test can assert against.
#:
#: `x` (the HELM string) is here CONDITIONALLY, governed by ASO_CHEMISTRY, and
#: that conditionality is the point. "Minimal" means *no assay covariate* --
#: concentration, cell line, plate --- not *no chemistry*. Sugar and linkage are
#: properties of the molecule being designed, on the same footing as its bases;
#: an earlier version of this list dropped `x` unconditionally, which quietly
#: made "minimal" mean "bases only" and left the discovery arm unable to see
#: chemistry even when the baseline beneath it was encoding chemistry.
#:
#: The invariant that matters is the exclusion, not the inclusion: whatever this
#: evaluates to, `concentration`, `cell_line`, `smiles`, `gene` and `targets` are
#: never in it.
def minimal_input_columns(chemistry: bool | None = None) -> tuple[str, ...]:
    """The ONE molecule column a discovery frame carries.

    One, not two. The HELM string already contains the base sequence -- a
    triplet per residue, `sugar(base)linkage` -- so shipping
    `aso_sequence_5_to_3` alongside it would hand the model the same bases
    twice. Under chemistry the HELM string IS the molecule and the bases are
    derivable from it; without chemistry there is nothing in HELM the base
    sequence does not already carry, so the plain sequence is sent instead.
    Either way the model receives exactly the information the baseline block
    encodes, which is the property that makes the delta interpretable.

    The target column is appended per input mode by
    `llm_design.baseline_columns`.
    """
    chem = ASO_CHEMISTRY if chemistry is None else chemistry
    return ("x",) if chem else ("aso_sequence_5_to_3",)


#: Columns that must never reach the model in any configuration. These are
#: properties of the ASSAY, not of the molecule or its target, and each is
#: predictive on its own -- `concentration` correlates with the endpoint at
#: r=0.21 on hwang_2024_1 -- so a model given one is not doing this task.
NEVER_TO_MODEL: frozenset[str] = frozenset({
    "concentration", "cell_line", "smiles", "gene", "targets", "target_gene",
    "y", "y_raw", "site_pos", "site_located", "match_reason", "orientation",
})

#: Wall-clock cap on one generated `compute_features` call, in seconds.
#:
#: The discovery arm makes this necessary. Under "window" the model gets a fixed
#: ~120 nt string per row and anything it writes finishes; under "transcript" it
#: gets up to 805,021 nt, and a plain Python scan of every position of every
#: transcript for every row does not finish in any useful time. That is a real
#: result about the model's judgement and it should be RECORDED as one -- a
#: timed-out script is a failed experiment with a reason, not a hung run that
#: someone kills at 2am and cannot interpret afterwards.
#:
#: None disables the cap, which is the behaviour every pre-existing caller gets.
FEATURE_SCRIPT_TIMEOUT: int | None = 1800

#: The MCP arm: let the model consult Paperclip's literature corpus while it
#: decides what to measure. OFF by default -- it is a SECOND experiment, not an
#: upgrade of the first. Both arms send byte-identical task text and get the
#: same dataframe columns; the only difference is the tool. Switch on with
#: --mcp so the comparison is a deliberate act with its own run directory.
#:
#: Needs PAPERCLIP_API_KEY, and runs only on anthropic and openai -- the tool
#: loop that carries it lives in llm_designer, not in hopper, which has no tool
#: support at all.
USE_MCP: bool = False

#: The ViennaRNA arm: let the model call the ViennaRNA programs while it decides
#: what to measure. OFF by default -- like the MCP arm it is a SECOND experiment,
#: not an upgrade of the first. Both arms send byte-identical task text; the only
#: difference is the environment addendum, which lists the programs that can be
#: run and what each returns. Switch on with --vienna.
#:
#: The prompt names no feature, ranks nothing, and says nothing biological. That
#: is the whole point: the `structure` baseline is what ViennaRNA gives you with
#: NO selection, and this arm asks whether a model choosing for itself beats it.
#: A prompt that hinted at an answer would make the comparison meaningless.
#:
#: Needs `uv sync --extra structure`, the same as the structure baselines.
USE_VIENNA: bool = False

#: Ask the model to also return FEATURE_NOTES -- one sentence on what each
#: feature measures, one on why it chose it, and a 0-100 confidence.
#:
#: OPTIONAL BY DESIGN. The features are the experiment; the notes are commentary
#: for investigating a model's choices afterwards. They cost real generation: one
#: entry per feature, which on a large feature family is a lot of extra output,
#: and at high reasoning effort that is paid for twice -- thinking about it and
#: writing it. Switch off with --no-feature-notes when you want the features and
#: nothing else. Nothing else about the run changes.
FEATURE_NOTES: bool = True

#: Which models to call, and with what parameters, live in the roster file --
#: configs/llms.yaml -- NOT here. A group adding a model edits YAML rather than
#: Python, and the record of what a run used is a versioned file rather than a
#: line in someone's shell history. See llm_registry.py.
#:   scripts/oligobench/run_experiment.sh llm-design --list-llms


def validate() -> None:
    """Fail on a bad configuration before any work is done."""
    if unknown := set(OLIGOBENCH_ARMS) - KNOWN_ARMS:
        raise ValueError(f"unknown OLIGOBENCH_ARMS entries {sorted(unknown)}; "
                         f"choose from {sorted(KNOWN_ARMS)}")
    if bad := set(LLM_BASE_ARMS) - KNOWN_ARMS - {LLM_ONLY_ARM}:
        raise ValueError(f"unknown LLM_BASE_ARMS entries {sorted(bad)}")
    if bad := set(LLM_INPUT_MODES) - {"window", "transcript", "isoforms"}:
        raise ValueError(f"unknown LLM_INPUT_MODES entries {sorted(bad)}")
    if MODALITY not in ("aso", "sirna"):
        raise ValueError(f"MODALITY must be 'aso' or 'sirna', got {MODALITY!r}")
    if MODALITY not in ("aso", "sirna"):
        raise ValueError(f"MODALITY must be 'aso' or 'sirna', got {MODALITY!r}")
    if ISOFORM_POLICY not in ("curated", "all", "canonical"):
        raise ValueError(f"unknown ISOFORM_POLICY {ISOFORM_POLICY!r}; choose "
                         f"from 'curated', 'all', 'canonical'")
    for chem in (True, False):
        cols = minimal_input_columns(chem)
        # Exactly one molecule column: the HELM string already carries the
        # bases, so sending both would duplicate them.
        if len(cols) != 1:
            raise ValueError(
                f"minimal_input_columns({chem}) returned {cols}; it must name "
                f"exactly one molecule column")
        if set(cols) & NEVER_TO_MODEL:
            raise ValueError(f"minimal_input_columns({chem}) names an assay "
                             f"covariate or identifier: {sorted(set(cols) & NEVER_TO_MODEL)}")
    if LLM_ROW_SET not in ("located", "full"):
        raise ValueError(f"LLM_ROW_SET must be 'located' or 'full', got "
                         f"{LLM_ROW_SET!r}")
    if bad := set(DISCOVERY_BASE_ARMS) - SITE_FREE_ARMS:
        raise ValueError(f"DISCOVERY_BASE_ARMS entries {sorted(bad)} need a "
                         f"located binding site, which the 'full' row set does "
                         f"not have; choose from {sorted(SITE_FREE_ARMS)}")
    if not WINDOWS:
        raise ValueError("WINDOWS must not be empty")

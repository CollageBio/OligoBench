"""
Prompt library for LLM-driven feature design experiments.

Each constant is a plain text string intended to be passed directly to
:func:`oligobench.harness.llm_designer.design_feature_script`.  The LLM
receives the prompt and returns a Python ``compute_features(df)`` function
that is saved as ``feature_script.py`` inside the experiment folder.

The prompts are deliberately independent — the same prompt text can be sent
to different LLMs (Claude, GPT, Gemini) or re-sent to the same LLM to study
output variance.  Every run produces its own experiment folder and its own
generated ``feature_script.py``.

What a prompt may and may not contain
-------------------------------------
A prompt states **the problem, the inputs, and the required output format**.
That is all.

It must NOT contain:

- any description of what our own baselines compute, how they encode anything,
  or how well they score;
- any list of features to consider, biology hints, or "what tends to matter";
- any steer toward or away from a class of feature.

The experiment asks whether a model can *find* predictive features. Telling it
which features to build, or which ones we already tried, answers the question
for it and makes the result uninterpretable. The schema itself is supplied
separately by the caller in ``dataset_description``, generated from the real
dataframe, so prompts hardcode no column list either.

Earlier prompt variants (aso_biology, chemistry_aware, context_aware, ...)
carried biology hints and stale column names; they are in git history if a
prompt-sensitivity study ever wants them.

Usage
-----
    from oligobench.harness.prompts import FEATURE_DESIGN_PROMPT
    from oligobench.harness.llm_designer import design_feature_script

    script = design_feature_script(FEATURE_DESIGN_PROMPT, provider="anthropic")
"""

from .prompt_files import DEFAULT_FILES

# ---------------------------------------------------------------------------
# Task text and addenda.
# ---------------------------------------------------------------------------

FEATURE_DESIGN_PROMPT = DEFAULT_FILES["tasks/feature_design"]

# ---------------------------------------------------------------------------
# The DISCOVERY prompt.
#
# A second prompt, not an edit of the first. `FEATURE_DESIGN_PROMPT` above is
# unchanged and every existing result stays reproducible from it.
#
# The difference is what the model is given and therefore what is being asked.
# Under `feature_design` our own reverse-complement search has already found
# where the ASO sits and the model receives a ~150 nt window cut around it; the
# question is only what to measure inside that window. Here the model receives
# the entire transcript and nothing else, so deciding what part of it is worth
# looking at -- or that none of it is -- is part of what is being tested.
#
# THE RULE FROM THE MODULE DOCSTRING APPLIES WITH FULL FORCE, and is easier to
# break here than anywhere else in this file. This prompt must not tell the model
# to locate the oligonucleotide on the transcript, must not mention reverse
# complements, alignment, searching, matching or binding sites, and must not
# suggest that the region around any such position is where the signal is. That
# is the finding the experiment exists to elicit. Writing it into the prompt
# would leave us measuring whether a model can follow an instruction.
#
# Two judgement calls, and they are the dials to turn if the framing needs
# adjusting:
#
# 1. The opening keeps "bind a target messenger RNA by sequence complementarity",
#    byte-identical to `FEATURE_DESIGN_PROMPT`. This is the textbook definition
#    of the molecule class, not a hint about our pipeline: every model tested
#    already knows what an ASO is, so removing it would not withhold the
#    mechanism, it would only make the task description incomplete and test
#    recall instead of judgement. What is withheld is the far more specific step
#    from "these bind by complementarity" to "therefore find the complementary
#    stretch in this particular 400,000 nt string and measure its surroundings".
#
# 2. NOTHING IS SAID ABOUT THE TRANSCRIPTS BEING TOO LONG TO USE WHOLE. An
#    earlier draft stated it as a computational budget -- true, and honest as
#    far as it went -- but noticing that a 400,000 nt sequence cannot be used
#    indiscriminately, and that some part of it must matter more than the rest,
#    IS THE JUDGEMENT UNDER TEST. Handing that observation over and then
#    measuring whether the model acts on it measures instruction-following.
#
#    The harness still enforces the budget (`config.FEATURE_SCRIPT_TIMEOUT`); it
#    simply does not announce it. A model that writes a per-position scan of
#    every transcript for every row now genuinely times out, and that timeout is
#    recorded as the finding it is rather than as a harness fault. Note the
#    consequence: the timeout is now load-bearing experimental apparatus, not a
#    safety net, so changing it changes what the experiment measures.
#
# The "What the features are for" section is NOT a dial and must not be trimmed
# as a hint. It describes the DOWNSTREAM TASK -- supervised regression, fitted
# on some rows and scored on held-out ones -- which the model needs in order to
# design for generalisation rather than for description, and which says nothing
# whatsoever about which features to build. It deliberately does not name the
# model family or the metric: "a gradient-boosted tree ensemble scored by pooled
# Pearson" would steer feature design (scaling, monotonicity, collinearity) in
# ways that have nothing to do with the biology being tested.
# ---------------------------------------------------------------------------

_SHARED_DISCOVERY_TAIL = DEFAULT_FILES["tasks/discovery_shared"]
FEATURE_DESIGN_DISCOVERY_PROMPT = (
    DEFAULT_FILES["tasks/discovery_aso"] + _SHARED_DISCOVERY_TAIL
)


# ---------------------------------------------------------------------------
# Optional addendum: the model's own account of its features.
#
# Separate, and switchable, because it is not part of the experiment -- the
# features are. It asks for a sentence and a number per feature, which on a
# large feature family is a substantial amount of extra generation, and at high
# reasoning effort that is paid for twice: once thinking about it, once writing
# it. Turn it off when you want the features and nothing else.
# ---------------------------------------------------------------------------

FEATURE_NOTES_PROMPT = DEFAULT_FILES["addenda/feature_notes"]


# ---------------------------------------------------------------------------
# The literature addendum: the MCP arm.
#
# Appended to FEATURE_DESIGN_PROMPT, never replacing it. The two arms must pose
# the SAME task with the SAME inputs and the SAME output contract, or a
# difference in score is not attributable to the literature -- so this text adds
# a capability and says nothing about the problem.
#
# It therefore obeys the same rule as the base prompt: no feature suggestions,
# no biology, no hint about what tends to matter. Naming even one determinant
# here would hand the model the finding the experiment is asking it to go and
# retrieve for itself, and would leak into the non-MCP arm's interpretation too.
# What the model learns must come from the corpus, not from us.
# ---------------------------------------------------------------------------

LITERATURE_PROMPT = DEFAULT_FILES["addenda/literature"]


# ---------------------------------------------------------------------------
# The environment addendum. EXACTLY ONE of these is always appended, because the
# base prompt deliberately no longer says what the script may import: that
# sentence is the only difference between the default arm and the ViennaRNA arm,
# so it has to live in the addendum or the two arms are not comparable.
# ---------------------------------------------------------------------------

STDLIB_ONLY_PROMPT = DEFAULT_FILES["addenda/stdlib"]

# ---------------------------------------------------------------------------
# The ViennaRNA arm.
#
# THE RULE THIS FILE EXISTS TO ENFORCE APPLIES HERE WITH FULL FORCE. This
# addendum states what can be run and what it returns. It does NOT say which
# program matters, which quantity to prefer, which region of the transcript to
# measure, how many features to build, or that any of this is related to
# accessibility, binding strength, or anything else biological.
#
# Concretely: the program descriptions are taken from the `computes` column of
# `VIENNA_PROGRAMS`, which is ViennaRNA's own account of each program. The
# `note` column of that same table is OURS -- it contains phrases like "the
# quantity ASO design is about" -- and must never be rendered into a prompt.
# Naming a determinant here would hand the model the finding the experiment is
# asking it to produce.
# ---------------------------------------------------------------------------

def vienna_prompt(files=DEFAULT_FILES) -> str:
    """The ViennaRNA addendum, generated from the program table.

    Generated rather than written out, so it cannot describe a menu the harness
    does not have -- and so that adding a program to `VIENNA_PROGRAMS` reaches
    the model without anyone remembering to edit prose.
    """
    # Imported lazily: `oligobench.features` imports `experiments.benchmarks`,
    # so a module-level import here would close a cycle.
    from oligobench.features import (
        VIENNA_PROGRAMS,
        feature_sources,
    )

    def rows(*statuses: str) -> list[str]:
        """One aligned line per program. Width comes from the names in THIS
        block, capped, so a long label cannot pad the whole block -- and a name
        past the cap still gets a separating space rather than running on."""
        sel = [(p, c) for p, c, s, _ in VIENNA_PROGRAMS if s in statuses]
        w = min(max(len(p) for p, _ in sel) + 2, 16)
        return [f"  {p.ljust(w) if len(p) < w else p + ' '}"
                f"{c}" for p, c in sel]

    examples = []
    seen: set[str] = set()
    for name, prog, call in feature_sources(1):
        key = (prog.rstrip("*"), call)
        if key in seen:
            continue
        seen.add(key)
        examples.append(f"  {prog.rstrip('*'):<11s} {name:<24s} {call}")

    return files["addenda/vienna"].format(
        available="\n".join(rows("used", "available")),
        unbound="\n".join(rows("no-binding")),
        inapplicable="\n".join(rows("not-applicable")),
        examples="\n".join(examples),
    )


def feature_design_prompt(feature_notes: bool = True,
                          literature: bool = False,
                          vienna: bool = False,
                          discovery: bool = False) -> str:
    """The task prompt, with the optional addenda.

    `literature` switches the MCP arm on and `vienna` the ViennaRNA arm. Both
    are additive on purpose: every arm sends byte-identical task text, so the
    only difference between them is the addendum. That is what makes a
    difference in score attributable to the arm rather than to the wording.

    Exactly one environment addendum is always present -- `STDLIB_ONLY_PROMPT`
    or the generated ViennaRNA one -- because the base prompt no longer states
    what may be imported.

    `feature_notes` is orthogonal to both and applies to every arm: the notes
    are the record of what the model built and why, and that is worth having
    whichever tools it had while deciding.

    `discovery` swaps the TASK TEXT itself for the whole-transcript variant. It
    is not an addendum and does not compose with the other two the way they
    compose with each other: a discovery run and a located-site run send
    different task text by design, so their scores are two experiments rather
    than two arms of one. Everything downstream of the task text -- environment,
    literature, notes -- is shared, so those comparisons stay clean WITHIN a
    discovery run.

    NOTE: a boolean cannot express the ASO/siRNA distinction, so this signature
    only ever reaches the ASO task texts. Call `compose_prompt(name, ...)`
    instead when the prompt is chosen by name -- as it is for every modality
    run. This wrapper is kept for callers that only ever meant the ASO arms.
    """
    return compose_prompt(
        "feature_design_discovery" if discovery else "feature_design",
        feature_notes=feature_notes, literature=literature, vienna=vienna)

# ---------------------------------------------------------------------------
# Registry  (for iteration in benchmark notebooks)
# ---------------------------------------------------------------------------

#: Named prompts. Each is the same task text plus its addenda, composed rather
#: than written out again, so the arms cannot drift apart in wording.
# ---------------------------------------------------------------------------
# The siRNA discovery task text.
#
# A SEPARATE ENTRY, not a flag, and the ASO texts above are untouched -- every
# ASO result already reported must stay reproducible from them byte for byte.
#
# What changes from the ASO version, and what deliberately does not:
#
#  * The molecule class is described as what it is -- a double-stranded RNA
#    duplex -- because that is the textbook definition and every model tested
#    already knows it. What is NOT said is which of the two strands matters,
#    which one is loaded into RISC, or that they play different roles at all.
#    The HELM annotates them `ss` and `as`, so the distinction is present in the
#    INPUT; whether the model notices it, and what it does about it, is exactly
#    the judgement being measured.
#  * Nothing is said about where on the transcript the duplex acts, for the same
#    reason it is withheld from the ASO prompt.
#  * NOTHING is said about the target annotations being unreliable, though on
#    these datasets they frequently are -- the molecule cannot be located in any
#    isoform of its recorded gene for roughly 90% of rows. Telling a model to
#    distrust its input, or hinting that it should search elsewhere, would be
#    handing over a finding. A model that checks whether the transcript contains
#    what it expects has made that judgement itself.
#  * The "What the features are for" section is shared with the ASO prompt
#    verbatim -- the downstream task is identical, and wording it differently
#    would introduce a difference that is not about the molecule.
# ---------------------------------------------------------------------------

FEATURE_DESIGN_DISCOVERY_SIRNA_PROMPT = DEFAULT_FILES["tasks/discovery_sirna"]


#: The TASK TEXT each named prompt sends, before any addendum. This is the one
#: place a prompt name is mapped to its text: both `PROMPT_REGISTRY` below and
#: `compose_prompt` read it, so a caller that composes the addenda dynamically
#: and one that takes the static registry entry cannot disagree about which
#: molecule the task text describes. They did once -- the llm-design stage
#: selected the base text from a `discovery` boolean, which cannot express the
#: ASO/siRNA distinction, so every siRNA run before 2026-08-27 was sent the ASO
#: task text under the siRNA prompt's name. Add a prompt by adding it here.
def task_texts(files):
    shared = files["tasks/discovery_shared"]
    return {
        "feature_design": files["tasks/feature_design"],
        "feature_design_literature": files["tasks/feature_design"],
        "feature_design_discovery": files["tasks/discovery_aso"] + shared,
        "feature_design_discovery_sirna": files["tasks/discovery_sirna"] + shared,
    }


BASE_TASK_TEXT = task_texts(DEFAULT_FILES)


def compose_prompt(name: str,
                   feature_notes: bool = True,
                   literature: bool = False,
                   vienna: bool = False, *, files=DEFAULT_FILES) -> str:
    """The full text sent for prompt `name`, with the run's addenda.

    The task text is looked up by NAME, so a prompt cannot silently fall back
    to another modality's text. Exactly one environment addendum is always
    present -- `STDLIB_ONLY_PROMPT` or the generated ViennaRNA one -- because
    the task texts no longer state what may be imported. `feature_notes` and
    `literature` are additive on top and shared across every task text, so a
    difference in score stays attributable to the addendum rather than to the
    wording.
    """
    if name not in BASE_TASK_TEXT:
        raise ValueError(
            f"unknown prompt {name!r}; known prompts are "
            f"{sorted(BASE_TASK_TEXT)}")
    return (task_texts(files)[name]
            + (vienna_prompt(files) if vienna else files["addenda/stdlib"])
            + (files["addenda/literature"]
               if literature or name == "feature_design_literature" else "")
            + (files["addenda/feature_notes"] if feature_notes else ""))


#: Named prompts with their default addenda, for iteration in benchmark
#: notebooks and for callers that do not compose the addenda themselves.
#: Built from `BASE_TASK_TEXT` so it cannot drift from `compose_prompt`.
#:
#: There is deliberately NO `feature_design_vienna` entry. The ViennaRNA arm is
#: a FLAG (`--vienna` / `config.USE_VIENNA`) applied to `feature_design`, not a
#: prompt of its own, for two reasons: its text is generated from the program
#: table so a static entry here would be a stale snapshot, and building it at
#: import time closes a cycle (this module <- oligobench.features <- oligobench
#: <- llm_design <- this module). Call `compose_prompt(name, vienna=True)`, or
#: `vienna_prompt()` on its own to read the addendum.
PROMPT_REGISTRY: dict[str, str] = {
    name: compose_prompt(name, feature_notes=False) for name in BASE_TASK_TEXT
}

#: Prompts whose task text assumes the whole transcript and no located site.
#: The llm-design stage requires these to be run with input mode "transcript",
#: and refuses the other prompts in that mode -- a prompt that describes a
#: window the frame does not contain would be describing a frame the model will
#: never receive, which is the one thing `dataset_description` exists to prevent.
DISCOVERY_PROMPTS: frozenset[str] = frozenset({"feature_design_discovery",
                                               "feature_design_discovery_sirna"})

#: Discovery prompts by the modality whose datasets they describe. The
#: llm-design stage refuses a prompt paired with the other modality's data: an
#: siRNA frame under the ASO task text would tell a model it holds a single
#: strand when the column holds a duplex, which is the one thing
#: `dataset_description` exists to prevent.
MODALITY_PROMPTS: dict[str, str] = {
    "aso": "feature_design_discovery",
    "sirna": "feature_design_discovery_sirna",
}

#: Empty string means "usable against the current OligoBench frame". A non-empty
#: value explains why a prompt is not, and the llm-design stage refuses it.
PROMPT_STATUS: dict[str, str] = {
    "feature_design": "",
    "feature_design_literature": "",
    "feature_design_discovery": "",
    "feature_design_discovery_sirna": "",
}

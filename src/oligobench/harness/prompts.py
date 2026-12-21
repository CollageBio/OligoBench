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

# ---------------------------------------------------------------------------
# The one prompt. Problem, inputs, output contract — nothing else.
# ---------------------------------------------------------------------------

FEATURE_DESIGN_PROMPT = """\
Antisense oligonucleotides (ASOs) are short synthetic nucleic acid strands that
bind a target messenger RNA by sequence complementarity and cause it to be
degraded, reducing the amount of protein the cell makes from that gene. How
well a given ASO does this varies widely between designs, and predicting it
from the molecule and its target is an open problem.

You are given a dataset of ASOs, each with a measured knockdown value. For each
one you have the oligonucleotide itself — its bases and its full chemical
composition — together with the gene it targets and that gene's transcript
sequence. The dataset description that follows lists every available column,
what it holds, and a real example. Use those column names exactly; assume no
column it does not list, and work with the transcript information in the form
it is actually given.

Your task is to decide what to measure about these molecules and their targets,
and to implement it.

Write a function:

    compute_features(df) -> (features, feature_names)

where `features` is a numpy array of shape (n_rows, n_features) and
`feature_names` is a list of that many strings. Row i of the output must
correspond to row i of the input. The output is used directly as the input
matrix of a supervised regression model that predicts the measured value, so it
must be numeric and complete.

Requirements:
  - The dataframe contains input columns only. The measured value is not in it.
  - Every entry must be a finite float. Replace NaN and infinity with 0.0.
  - Never drop, add or reorder rows.
  - feature_names must be snake_case and the same length as the number of
    feature columns.
  - The function must run over the whole dataset in reasonable time. The
    dataset description gives its size.
  - Keep compute_features under 150 lines and close every bracket.
  - End the function with: return features, feature_names
"""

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

FEATURE_DESIGN_DISCOVERY_PROMPT = """\
Antisense oligonucleotides (ASOs) are short synthetic nucleic acid strands that
bind a target messenger RNA by sequence complementarity and cause it to be
degraded, reducing the amount of protein the cell makes from that gene. How
well a given ASO does this varies widely between designs, and predicting it
from the molecule and its target is an open problem.

You are given a dataset of ASOs, each with a measured knockdown value. For each
one you have the oligonucleotide itself and the complete reference transcript of
the gene it targets -- the whole sequence, exactly as it appears in the
reference, with nothing extracted, marked out or precomputed for you. The
dataset description that follows lists every available column, what it holds,
and a real example. Use those column names exactly, and assume no column it does
not list.

Your task is to decide what to measure about these molecules and their targets,
and to implement it. What is worth computing, from which parts of what you are
given, is yours to work out and is the substance of the task.

What the features are for
-------------------------
The numbers you return are not the prediction. They are the input matrix of a
supervised machine learning model, which we then train to predict the measured
knockdown value from them:

  - Each row of your output becomes one training example, paired with that
    row's measured value. That value is held by us and is never in the
    dataframe you receive, so you cannot read it, fit to it, or check yourself
    against it while designing.
  - The model is trained and scored by cross-validation: it is fitted on part
    of the rows and its predictions are compared against the measured values of
    rows it was not fitted on. A feature only helps if it carries signal that
    generalises to those held-out rows.
  - Your feature matrix is the entire representation the model has of each
    (oligonucleotide, target) pair. Anything you do not measure, it cannot use.

Design the features for that use. A quantity that plausibly relates to how well
an ASO works, and that varies across these rows, is worth more than one that is
merely easy to compute.

Write a function:

    compute_features(df) -> (features, feature_names)

where `features` is a numpy array of shape (n_rows, n_features) and
`feature_names` is a list of that many strings. Row i of the output must
correspond to row i of the input, because that is how each row is paired with
its measured value. The output is used directly as the model's input matrix, so
it must be numeric and complete.

Requirements:
  - The dataframe contains input columns only. The measured value is not in it.
  - Every entry must be a finite float. Replace NaN and infinity with 0.0.
  - Never drop, add or reorder rows.
  - feature_names must be snake_case and the same length as the number of
    feature columns.
  - Keep compute_features under 150 lines and close every bracket.
  - End the function with: return features, feature_names
"""


# ---------------------------------------------------------------------------
# Optional addendum: the model's own account of its features.
#
# Separate, and switchable, because it is not part of the experiment -- the
# features are. It asks for a sentence and a number per feature, which on a
# large feature family is a substantial amount of extra generation, and at high
# reasoning effort that is paid for twice: once thinking about it, once writing
# it. Turn it off when you want the features and nothing else.
# ---------------------------------------------------------------------------

FEATURE_NOTES_PROMPT = """\

Alongside it, define a module-level dict `FEATURE_NOTES` with one entry per
feature name:

    FEATURE_NOTES = {
        "<feature_name>": {
            "what":       "<one sentence: what this feature measures>",
            "why":        "<one sentence: why you chose it, i.e. why you expect
                            it to carry signal>",
            "confidence": <integer 0-100: how confident you are in this feature>,
        },
        ...
    }

It must have exactly one entry per name in feature_names — no missing keys, no
keys that are not feature names. Build it in a loop if you generate a family of
features programmatically. Keep "what" and "why" to one sentence each, and vary
"confidence" to reflect real differences between your features rather than
assigning them all the same number.
"""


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

LITERATURE_PROMPT = """\

You have a tool called `paperclip`: a searchable virtual filesystem over roughly
11 million full-text papers (PubMed Central, bioRxiv, medRxiv, arXiv), plus
regulatory documents and clinical trials. Use it. The published literature on
this problem is large, and you are not expected to decide what to measure from
first principles alone.

The tool takes one shell-style command string. It is worth running `skill`
first: it returns the full command reference, and the syntax has required flags
you will otherwise guess wrong.

The shape that works is search, then read:

    search -s pmc "<query>" -n 10        # also: biorxiv, medrxiv, arxiv, trials
    cat /papers/<id>/meta.json           # title, authors, DOI, abstract
    grep -n -i "<pattern>" /papers/<id>/content.lines
    head -n 40 /papers/<id>/content.lines
    ls /papers/<id>/sections/            # Introduction, Methods, Results, ...

Ground what you build in what you actually read. A feature you can trace to a
reported finding is worth more here than one you assumed, and reading a result
in context is worth more than reading its abstract.

Two limits to respect. Only the columns in the dataset description are
available to your code -- the literature may describe a quantity the dataset
cannot express, and `compute_features` must still run on the dataframe as given.
And your generated script may not call this tool or any network: consult the
literature now, while deciding, and hardcode what you conclude into the script.
"""


# ---------------------------------------------------------------------------
# The environment addendum. EXACTLY ONE of these is always appended, because the
# base prompt deliberately no longer says what the script may import: that
# sentence is the only difference between the default arm and the ViennaRNA arm,
# so it has to live in the addendum or the two arms are not comparable.
# ---------------------------------------------------------------------------

STDLIB_ONLY_PROMPT = """\

Requirements on your environment:
  - numpy, pandas and the Python standard library only. No other third-party
    packages, no network access, no file I/O.
"""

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

VIENNA_HEADER = """\

Requirements on your environment:
  - numpy, pandas, the Python standard library, and the ViennaRNA Python
    bindings (`import RNA`). No other third-party packages, no network access,
    no file I/O.

The ViennaRNA package is a library of RNA secondary-structure programs, and this
run makes it available to you. What follows is the whole of what is installed
here and what each part returns.

Deciding which of these programs to call, what to compute from what they return,
and how much of it to keep is part of the task set out above. Using none of them
is a permissible answer if that is your judgement.

This is a description of the tool and nothing more. Nothing below is ranked, no
part of it is suggested to you, and the order things appear in carries no
meaning.
"""

VIENNA_FOOTER = """\

Naming: prefix every feature name so its origin can be recovered afterwards.

    <program>__<name>   a quantity one ViennaRNA program returns, prefixed with
                        that program lowercased -- rnafold__mfe,
                        rnaplfold__p_unpaired_site, rnaduplex__energy
    derived__<name>     computed FROM one or more ViennaRNA outputs, so no
                        single program owns it
    seq__<name>         computed from the dataframe columns alone, with no
                        ViennaRNA call anywhere in it

The distinction between `derived__` and `seq__` is the one that matters: it is
how we tell a feature that used ViennaRNA from one that did not. This is
bookkeeping only. It places no constraint on what you build, and no prefix is
preferred over any other.
"""


def vienna_prompt() -> str:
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

    L = [VIENNA_HEADER, "\nPrograms you can call:\n"]
    L += rows("used", "available")

    L.append("\nAlso in the package, but not callable here.\n"
             "\nNo Python binding, and no command-line binaries are installed:\n")
    L += rows("no-binding")
    L.append("\nNeeds an input this dataset does not have, or produces no "
             "measurement:\n")
    L += rows("not-applicable")

    # `feature_sources` is OUR extraction from those programs. It is offered as
    # a set of worked calls so the model does not have to guess the binding
    # API -- explicitly NOT as a shortlist, which the closing sentence says.
    L.append("\nCalls that are known to work, as a reference for the binding "
             "API. This\nis not a shortlist and not a ranking -- it is every "
             "quantity we happen to\nhave written a call for, in no "
             "significant order. `win`, `site` and `aso`\nbelow are just "
             "variable names for some RNA-alphabet string you supply; they\n"
             "are not columns, and nothing here says which stretch of "
             "sequence to pass:\n")
    seen: set[str] = set()
    for name, prog, call in feature_sources(1):
        key = (prog.rstrip("*"), call)
        if key in seen:
            continue
        seen.add(key)
        L.append(f"  {prog.rstrip('*'):<11s} {name:<24s} {call}")

    L.append("\nYou are not limited to these calls. Any quantity any listed "
             "program returns\nis available to you, whether or not it appears "
             "above.")
    L.append(VIENNA_FOOTER)
    return "\n".join(L)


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

#: Everything the ASO and siRNA discovery prompts say in common: what the
#: features are for, and the output contract.
#:
#: SLICED from `FEATURE_DESIGN_DISCOVERY_PROMPT` rather than copied, so the two
#: task texts cannot drift in anything except their opening description of the
#: molecule. If this marker ever stops appearing in that prompt the slice raises
#: at import rather than silently composing a truncated prompt.
_TAIL_MARKER = "What the features are for"
if _TAIL_MARKER not in FEATURE_DESIGN_DISCOVERY_PROMPT:
    raise RuntimeError(
        f"{_TAIL_MARKER!r} not found in FEATURE_DESIGN_DISCOVERY_PROMPT; the "
        f"siRNA prompt composes its shared sections from that marker onward")
_SHARED_DISCOVERY_TAIL = FEATURE_DESIGN_DISCOVERY_PROMPT[
    FEATURE_DESIGN_DISCOVERY_PROMPT.index(_TAIL_MARKER):]


FEATURE_DESIGN_DISCOVERY_SIRNA_PROMPT = """\
Small interfering RNAs (siRNAs) are short double-stranded RNA duplexes that
reduce the amount of protein a cell makes from a particular gene. How well a
given siRNA does this varies widely between designs, and predicting it from the
molecule and its target is an open problem.

You are given a dataset of siRNAs, each with a measured knockdown value. For
each one you have the duplex itself and the complete reference transcript of the
gene it targets -- the whole sequence, exactly as it appears in the reference,
with nothing extracted, marked out or precomputed for you. The dataset
description that follows lists every available column, what it holds, and a real
example. Use those column names exactly, and assume no column it does not list.

Your task is to decide what to measure about these molecules and their targets,
and to implement it. What is worth computing, from which parts of what you are
given, is yours to work out and is the substance of the task.
"""


#: The TASK TEXT each named prompt sends, before any addendum. This is the one
#: place a prompt name is mapped to its text: both `PROMPT_REGISTRY` below and
#: `compose_prompt` read it, so a caller that composes the addenda dynamically
#: and one that takes the static registry entry cannot disagree about which
#: molecule the task text describes. They did once -- the llm-design stage
#: selected the base text from a `discovery` boolean, which cannot express the
#: ASO/siRNA distinction, so every siRNA run before 2026-08-27 was sent the ASO
#: task text under the siRNA prompt's name. Add a prompt by adding it here.
BASE_TASK_TEXT: dict[str, str] = {
    "feature_design": FEATURE_DESIGN_PROMPT,
    # The MCP arm. Same task text as above; it differs only by the literature
    # addendum, which is a matched pair with it rather than a separate task.
    "feature_design_literature": FEATURE_DESIGN_PROMPT,
    # The discovery experiment: whole transcript, no located site. A different
    # task text, hence its own entry rather than a flag on the one above.
    "feature_design_discovery": FEATURE_DESIGN_DISCOVERY_PROMPT,
    # The siRNA discovery experiment. Same shape as the entry above, different
    # molecule; the shared sections are sliced from the ASO text so the two
    # cannot drift in anything except their opening description of the molecule.
    "feature_design_discovery_sirna": (FEATURE_DESIGN_DISCOVERY_SIRNA_PROMPT
                                       + _SHARED_DISCOVERY_TAIL),
}

#: Addenda that belong to a prompt by name rather than by run configuration.
#: Only the literature arm has one; every other addendum is a run flag.
_NAMED_ADDENDA: dict[str, str] = {"feature_design_literature": LITERATURE_PROMPT}


def compose_prompt(name: str,
                   feature_notes: bool = True,
                   literature: bool = False,
                   vienna: bool = False) -> str:
    """The full text sent for prompt `name`, with the run's addenda.

    The task text is looked up by NAME, so a prompt cannot silently fall back
    to another modality's text. Exactly one environment addendum is always
    present -- `STDLIB_ONLY_PROMPT` or the generated ViennaRNA one -- because
    the task texts no longer state what may be imported. `feature_notes` and
    `literature` are additive on top and shared across every task text, so a
    difference in score stays attributable to the addendum rather than to the
    wording.
    """
    try:
        base = BASE_TASK_TEXT[name]
    except KeyError:
        raise ValueError(
            f"unknown prompt {name!r}; known prompts are "
            f"{sorted(BASE_TASK_TEXT)}") from None
    return (base
            + (vienna_prompt() if vienna else STDLIB_ONLY_PROMPT)
            + (LITERATURE_PROMPT
               if literature or name in _NAMED_ADDENDA else "")
            + (FEATURE_NOTES_PROMPT if feature_notes else ""))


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
    name: base + STDLIB_ONLY_PROMPT + _NAMED_ADDENDA.get(name, "")
    for name, base in BASE_TASK_TEXT.items()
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

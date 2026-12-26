#!/usr/bin/env python3
"""Stage 02 -- the LLM feature-design arm.

    python scripts/run_llm_design.py              # located-site
    python scripts/run_llm_design.py --discovery  # whole transcript
    python scripts/run_llm_design.py --dry-run
    python scripts/run_llm_design.py --discovery --baselines-only

Two experiments, and their scores are not comparable. The default gives the
model the window around a binding site our own search already located, having
dropped every row it could not place. `--discovery` gives it the whole
transcript with no site information at all and applies no binding-site filter,
so locating anything is the model's problem rather than a precondition -- which
on hwang_2024_1 roughly doubles the rows by adding back the ones our search
failed on. `--discovery` is shorthand for `--rows full --input-mode transcript --prompts
<the discovery prompt for --modality>`; the three only mean anything together.
Add `--modality sirna` to run the same experiment on the siRNA datasets, which
switches both the datasets and the task text.

Under `--discovery` each experiment folder also gets `site_discovery.json`:
whether the generated script worked out that the oligonucleotide has a place on
the transcript, read off its source, plus a probe of whether its features
actually know where that place is. Both are screens for sorting scripts into a
reading order, not results to report on their own.

Scored runs write results.csv alongside run.json and console.log.
Each design gets a <dataset>__<model> folder with config.json,
prompt_payload.json, and any generated code, features and diagnostics.
The experiment_id column links each score to its folder.

Folder names carry only what varies within a run: the prompt name and input
mode join the name when a run uses more than one, and the provider joins it when
one model id is served by two of them.

Everything stays under results/oligobench/. The repo-root `experiments/`
directory belongs to the generic oligobench experiment CLI and is never touched
from here, so a run is one self-contained directory.

Costs API calls: one generation per prompt x model x dataset x input mode, plus
retries on invalid code. `--dry-run` does everything except the calls -- rows,
base arms, prompts, payload logs -- and costs nothing.

`--baselines-only` makes no calls either, but is not a dry run: it scores the
bare base arms and skips the generations. That is the one baseline the baselines
stage cannot produce, because the discovery row set is built here and nowhere
else. It costs no API spend and several minutes of local fitting.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _run import newest_run, run_dir  # noqa: E402

from oligobench import config as C, llm_design  # noqa: E402
from oligobench.harness.prompts import MODALITY_PROMPTS  # noqa: E402
from oligobench.llm_registry import (  # noqa: E402
    DEFAULT_ROSTER, as_record, load_roster, resolve as resolve_llms, unlisted,
)

# Keys may live in .env; hopper deliberately never reads the environment
# itself, so resolving them is the caller's job.
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)
    load_dotenv(override=False)
except Exception:
    pass

# IMPORTED, never restated. This is consulted only to fail fast before anything
# is built, but `llm_designer._KEY_ENV` is what actually resolves the key at call
# time -- and a provider present in one map and missing from the other is the
# worst of both: the pre-flight check passes (the lookup falls back to the empty
# string and is skipped), the run builds both row sets, and it then dies on the
# first model call with the vendor's own auth error. Deriving it means adding a
# provider in one place cannot leave the other behind.
from oligobench.harness.llm_designer import _KEY_ENV as KEY_ENV  # noqa: E402


ARM_DOC = {
    "aso-only": "the oligonucleotide alone -- its bases and, if ASO_ORDER, their "
                "positions. No target information at all.",
    "site-onehot": "+ the transcript window, one-hot per base, with a site mask",
    "site-kmer": "+ that same window as k-mer counts, split into upstream "
                   "flank / site / downstream flank",
    "vienna-all": "+ raw ViennaRNA output over that same window "
                 "(needs `uv sync --extra structure`)",
    "site-onehot+vienna-all": "+ the one-hot window AND all the ViennaRNA output",
    "site-kmer+vienna-all": "+ the k-mer window AND all the ViennaRNA output",
    "llm-only": "the LLM's features ALONE -- no ASO block, no target block. "
                "Not a baseline; asks whether the model's representation "
                "stands on its own rather than what it adds.",
}


def list_arms() -> int:
    """What each OligoBench baseline is, and what it costs."""
    print("OligoBench baselines. Every one is the oligonucleotide block with")
    print("target features appended, so each is a strict superset of aso-only,")
    print("and each reads the SAME +/-%d nt window.\n" % C.WINDOWS[0])
    for a in C.OLIGOBENCH_ARMS:
        mark = "  <- default for --arms" if a in C.LLM_BASE_ARMS else ""
        print(f"  {a:24s} {ARM_DOC[a]}{mark}")
    print("\nFor --arms on this stage only, and not a baseline:")
    print(f"  {C.LLM_ONLY_ARM:24s} {ARM_DOC[C.LLM_ONLY_ARM]}")
    print(f"\nWindow: +/-{C.WINDOWS[0]} nt for every arm (config.WINDOWS).")
    print("The structure arms are much slower and need")
    print("    uv sync --extra structure")
    print(f"\nProviders hopper can reach: {llm_design.hopper_providers()}")
    return 0


def list_llms(path: Path | None) -> int:
    """The roster, with each model's parameters as they will actually be sent."""
    try:
        roster = load_roster(path)
    except (ValueError, FileNotFoundError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 64

    print(f"Model roster: {roster['path']}")
    if roster["defaults"]:
        print(f"Defaults applied to every model: {roster['defaults']}")
    print()
    for mid in roster["models"]:
        spec = resolve_llms([mid], [], path)[0]
        mark = "  <- run by default" if mid in roster["run"] else ""
        try:
            note = llm_design.check_llm(spec.provider, spec.model)
        except ValueError as e:
            note = f"UNREACHABLE: {e}"
        print(f"  {spec.describe()}{mark}\n      {note}")
    print(f"\nRun when --llms is omitted: {roster['run'] or '(none set)'}")
    print("\nAdd a model by appending to `models:` in that file -- no code "
          "change.\nOverride for one run:  --llm-param MODEL:KEY=VALUE")
    print(f"\nProviders hopper can reach: {llm_design.hopper_providers()}")
    return 0


def _default_binding_site() -> Path | None:
    """The newest binding-site run that finished ok, announced out loud.

    No `latest` pointer: the timestamps order the runs and run.json says which
    ones are healthy, so the default is derived at call time. It is printed
    because a resolved default you cannot see is worse than a symlink.
    """
    d = newest_run("binding_site")
    if d is None:
        return None
    print(f"binding sites: using {d.name} (newest run with status ok)")
    return d / "binding_site_diagnosis.csv"


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true",
                    help="build everything and log the prompts, but make no "
                         "LLM calls")
    ap.add_argument("--binding-site", type=Path, default=None,
                    help="diagnosis CSV (default: the newest binding_site "
                         "run that finished ok; the choice is printed)")
    ap.add_argument("--llms", nargs="+", metavar="PROVIDER/MODEL", default=None,
                    help="models to run, e.g. anthropic/claude-opus-5 "
                         "openai/gpt-5.6-terra. Defaults to the `run:` list in "
                         "the roster. Validated against hopper.")
    ap.add_argument("--llm-param", action="append", metavar="[MODEL:]KEY=VALUE",
                    default=[], dest="llm_param",
                    help="override a model parameter for this run only, e.g. "
                         "--llm-param anthropic/claude-opus-5:max_tokens=16384. "
                         "Without MODEL: it applies to every selected model. "
                         "Repeatable. Anything hopper does not treat as a "
                         "canonical parameter is forwarded to the provider.")
    ap.add_argument("--llm-config", type=Path, default=None, metavar="PATH",
                    help=f"model roster to read (default: {DEFAULT_ROSTER})")
    ap.add_argument("--list-llms", action="store_true",
                    help="show the roster, with each model's resolved "
                         "parameters, then exit")
    ap.add_argument("--arms", nargs="+", metavar="ARM", default=None,
                    help=f"baseline arms to append the LLM's features to "
                         f"(default: {' '.join(C.LLM_BASE_ARMS)}). One "
                         f"generation is scored on each. "
                         f"Choose from: {' '.join(sorted(C.KNOWN_ARMS))}, or "
                         f"{C.LLM_ONLY_ARM!r} to fit the LLM's features with no "
                         f"ASO block underneath.")
    ap.add_argument("--models", nargs="+", metavar="M", default=None,
                    help="ML families to fit the arms with, applied to every "
                         "dataset (default: per-dataset, from config). Match "
                         "this to the --models the baselines were run with: a "
                         "delta against a baseline fitted with a different "
                         "family is not a like-for-like comparison.")
    ap.add_argument("--mcp", action="store_true", dest="use_mcp", default=None,
                    help="give the model Paperclip literature access while it "
                         "designs features (needs PAPERCLIP_API_KEY; anthropic "
                         "and openai only). This is a SECOND experiment, not an "
                         "upgrade: the task text and dataframe columns are "
                         "identical either way, so a difference in score is "
                         "attributable to the literature. Off by default.")
    ap.add_argument("--no-mcp", action="store_false", dest="use_mcp",
                    help="force the MCP arm off even if config.USE_MCP is True.")
    ap.add_argument("--vienna", action="store_true", dest="use_vienna",
                    default=None,
                    help="let the model call the ViennaRNA programs while it "
                         "designs features (needs `uv sync --extra structure`). "
                         "This is a SECOND experiment, not an upgrade: the task "
                         "text and dataframe columns are identical either way, "
                         "so a difference in score is attributable to ViennaRNA. "
                         "The prompt lists the programs and what each returns "
                         "and nothing else -- it names no feature and ranks "
                         "nothing. Off by default.")
    ap.add_argument("--split", choices=("oligogym-random", "gene-disjoint"),
                    default=None,
                    help="how to divide train/test (default: config.SPLIT). "
                         "'gene-disjoint' guarantees no target gene appears in "
                         "both sides of a split; its scores are NOT comparable "
                         "to random-split or published numbers.")
    ap.add_argument("--no-vienna", action="store_false", dest="use_vienna",
                    help="force the ViennaRNA arm off even if "
                         "config.USE_VIENNA is True.")
    ap.add_argument("--no-feature-notes", action="store_false",
                    dest="feature_notes", default=None,
                    help="do not ask the model to explain each feature. The "
                         "features are unchanged; only the commentary (what / "
                         "why / confidence) is dropped, which is a substantial "
                         "amount of generation on a large feature set.")
    ap.add_argument("--rows", choices=("located", "full"), default=None,
                    help="which rows to run on (default: config.LLM_ROW_SET, "
                         "'located'). 'located' is the OligoBench row set -- "
                         "rows whose ASO our own search placed on its target, "
                         "which is what every existing result used. 'full' is "
                         "the DISCOVERY row set: every row whose target gene "
                         "has a cached transcript, placed or not. The two are "
                         "different experiments and their scores must never be "
                         "compared; the row set is recorded on every results "
                         "row so a later analysis can keep them apart.")
    ap.add_argument("--prompts", nargs="+", metavar="NAME", default=None,
                    help=f"prompts to run (default: {' '.join(C.PROMPTS_TO_RUN)}). "
                         f"'feature_design_discovery' is the whole-transcript "
                         f"task text and must be run with --input-mode "
                         f"transcript --rows full.")
    ap.add_argument("--input-mode", nargs="+", dest="input_modes",
                    choices=("window", "transcript", "isoforms"), default=None,
                    help=f"what the model is shown of the target (default: "
                         f"{' '.join(C.LLM_INPUT_MODES)}). 'window' is the "
                         f"located site plus flanks, the same span the "
                         f"baselines read. 'transcript' is one whole transcript "
                         f"(the longest curated isoform) with every site column "
                         f"withheld. 'isoforms' is every curated isoform as "
                         f"FASTA with accessions, so which one matters is also "
                         f"the model's to work out.")
    ap.add_argument("--discovery", action="store_true",
                    help="shorthand for the discovery experiment: "
                         "--rows full --input-mode transcript "
                         "--prompts feature_design_discovery. The three settings "
                         "only mean anything together, so this sets all of them "
                         "and refuses to override any you also passed by hand.")
    ap.add_argument("--modality", choices=("aso", "sirna"), default=None,
                    help="which molecule class to run on (default: "
                         "config.MODALITY, 'aso'). 'sirna' switches the "
                         "datasets to config.SIRNA_DATASETS and the task prompt "
                         "to feature_design_discovery_sirna together -- they "
                         "only mean anything as a set, and a mismatched pairing "
                         "is refused. siRNA needs no binding-site run: its row "
                         "set is every measurement whose target gene has a "
                         "cached transcript. Scores are NOT comparable across "
                         "modalities; the modality is recorded on every results "
                         "row.")
    ap.add_argument("--aso-chemistry", action="store_true", dest="chemistry",
                    default=None,
                    help="encode the ASO's CHEMISTRY, not just its bases. The "
                         "baseline block becomes kmer_123_mod + ohe_full (sugar "
                         "and linkage included) and the model additionally "
                         "receives the HELM string, so it can derive features "
                         "from the gapmer layout, wing chemistry or backbone if "
                         "it judges them useful. Both move together, so the "
                         "delta stays a statement about feature design. Off by "
                         "default, matching config.ASO_CHEMISTRY. Note "
                         "OligoGym's own best featuriser (kmer_123_mod) DOES "
                         "encode chemistry, so this is the setting that lines "
                         "our baseline up with theirs.")
    ap.add_argument("--no-aso-chemistry", action="store_false", dest="chemistry",
                    help="force chemistry off even if config.ASO_CHEMISTRY is True.")
    ap.add_argument("--with-baseline", action="store_true",
                    help="also score each base arm BARE, once per dataset, on "
                         "the same rows and the same folds. Off by default -- "
                         "this stage is not a baselines run. Turn it on for the "
                         "discovery row set, which has no baseline anywhere "
                         "else: the baselines stage only knows 'all' and "
                         "'located' rows, so `aso-only` on the discovery rows "
                         "cannot be obtained from it, and `aso-only+LLM` with "
                         "no comparator on the same rows answers nothing.")
    ap.add_argument("--baselines-only", action="store_true",
                    help="score the bare base arms and nothing else: implies "
                         "--with-baseline and skips the generations, so no API "
                         "key is needed and no model is called. Still costs "
                         "local compute (minutes on the larger ASO dataset). "
                         "Not a dry run -- it produces the results CSV.")
    ap.add_argument("--list-arms", action="store_true",
                    help="describe every available arm, then exit")
    args = ap.parse_args()

    # Caught here as well as in the stage itself, so the contradiction is
    # reported before a run directory is created for a run that cannot happen.
    if args.baselines_only and args.dry_run:
        print("ERROR: --baselines-only scores the bare arms; --dry-run "
              "withholds every\n       score. Asking for both leaves nothing "
              "to do -- pick one.", file=sys.stderr)
        return 2

    if args.discovery:
        # Refused rather than silently overridden: --discovery --rows located is
        # a contradiction, and guessing which half the user meant is how a run
        # ends up answering a question nobody asked.
        # Spelled as the flag the user would have typed, not as the dest name:
        # `input_modes` is stored under a dest that is not its flag, and an
        # error naming a flag that does not exist is worse than no error.
        conflict = [flag for flag, v in (("--rows", args.rows),
                                         ("--prompts", args.prompts),
                                         ("--input-mode", args.input_modes))
                    if v]
        if conflict:
            print(f"ERROR: --discovery already sets {', '.join(conflict)}; "
                  f"pass those flags or --discovery, not both.", file=sys.stderr)
            return 64
        args.rows = "full"
        args.input_modes = ["transcript"]
        # The prompt follows --modality rather than being hardcoded to the ASO
        # one: --discovery names the EXPERIMENT (whole target, no located site,
        # no row filter), which is the same experiment in either modality. Fixing
        # the ASO prompt here made `--discovery --modality sirna` a contradiction
        # the mismatch guard then refused, which is a confusing way to learn that
        # two flags that read as orthogonal are not.
        args.prompts = [MODALITY_PROMPTS[args.modality or C.MODALITY]]

    if args.list_arms:
        return list_arms()

    if args.list_llms:
        return list_llms(args.llm_config)

    C.validate()

    # The roster is the source of truth; the flags override it for this run.
    try:
        llms = [] if args.baselines_only else resolve_llms(
            args.llms, args.llm_param, args.llm_config)
    except (ValueError, FileNotFoundError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 64

    for spec in llms:
        try:
            llm_design.check_llm(spec.provider, spec.model)
        except ValueError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 64
    if llms and (extra := unlisted(llms, args.llm_config)):
        print(f"  note: {extra} not in the roster; running on defaults plus "
              f"any --llm-param. Add to {args.llm_config or DEFAULT_ROSTER} "
              f"to keep the setting.")

    if args.arms:
        # Announced, not silent: the baselines CLI says so too, and an arm
        # quietly renamed under you runs a different experiment than you typed.
        renamed = [(x, C.ARM_ALIASES[x]) for x in args.arms if x in C.ARM_ALIASES]
        for old, new in renamed:
            print(f'note: arm "{old}" is now "{new}"', file=sys.stderr)
        args.arms = [C.ARM_ALIASES.get(x, x) for x in args.arms]
    # LLM_ONLY_ARM is not in KNOWN_ARMS -- it is not a baseline and the
    # baselines stage must keep rejecting it -- but it is valid here.
    if args.arms and (bad := set(args.arms) - C.KNOWN_ARMS - {C.LLM_ONLY_ARM}):
        print(f"ERROR: unknown arms {sorted(bad)}; choose from "
              f"{sorted(C.KNOWN_ARMS)} or {C.LLM_ONLY_ARM!r}\n"
              f"Run with --list-arms for what each one is.", file=sys.stderr)
        return 64

    # The binding-site diagnosis is required only where the site itself is:
    # the `located` row set IS the search's outcome, and `window` mode cuts a
    # window at `site_pos`. The discovery configuration needs neither -- its row
    # set is "the target gene has a cached transcript", which is a fact about the
    # transcript cache. There the diagnosis is used only as ground truth for the
    # site-awareness probe, so a missing one costs that diagnostic and nothing
    # else, and is a note rather than an error.
    row_set = args.rows or C.LLM_ROW_SET
    modes = args.input_modes or list(C.LLM_INPUT_MODES)
    needs_diag = (row_set == "located") or ("window" in modes)
    diag = args.binding_site or _default_binding_site()
    if (diag is None or not diag.exists()):
        if needs_diag:
            why = ("row set 'located' is defined by the search's outcome"
                   if row_set == "located" else
                   "input mode 'window' cuts a window at the located site")
            print(f"ERROR: no completed binding-site run found, and this run "
                  f"needs one ({why}).\nRun first:\n"
                  "    scripts/run_experiment.sh binding-site\n"
                  "or point at one explicitly with --binding-site PATH.",
                  file=sys.stderr)
            return 2
        diag = None

    # Fail on a missing key before building anything, not after. Neither a dry
    # run nor a baselines-only run calls a provider, so neither needs one.
    if not args.dry_run and not args.baselines_only:
        missing = sorted({s.provider for s in llms
                          if not os.environ.get(KEY_ENV.get(s.provider, ""))})
        if missing:
            print(f"ERROR: no API key for {missing} "
                  f"(expected {[KEY_ENV.get(p) for p in missing]}).\n"
                  f"Set it, or put it in .env.", file=sys.stderr)
            return 2

    modality = args.modality or C.MODALITY
    datasets = C.SIRNA_DATASETS if modality == "sirna" else C.DATASETS
    arms = args.arms or list(C.DISCOVERY_BASE_ARMS if row_set == "full"
                             else C.LLM_BASE_ARMS)
    if args.baselines_only:
        arms = [arm for arm in arms if arm != C.LLM_ONLY_ARM]
        if not arms:
            print("ERROR: --baselines-only requires at least one baseline arm.",
                  file=sys.stderr)
            return 64

    cfg = {
        "modality": modality,
        "datasets": datasets,
        "models": args.models or llm_design.predictors_for(datasets),
        "row_set": row_set,
        "base_arms": arms,
        "split": args.split or C.SPLIT,
        "split_seed": C.RANDOM_SEED,
        "n_folds": C.N_FOLDS,
        "window_context": C.WINDOWS[0],
        "baselines_only": args.baselines_only,
        "aso_chemistry": C.ASO_CHEMISTRY if args.chemistry is None else args.chemistry,
    }
    if diag and modality == "aso":
        cfg["binding_site"] = str(diag)
    if not args.baselines_only:
        cfg.update(
            llms=as_record(llms),
            prompts=args.prompts or [MODALITY_PROMPTS[modality]],
            input_modes=modes,
            dry_run=args.dry_run,
            with_baseline=args.with_baseline,
            feature_script_timeout=C.FEATURE_SCRIPT_TIMEOUT,
            minimal_inputs=C.DISCOVERY_MINIMAL_INPUTS,
            feature_notes=(C.FEATURE_NOTES if args.feature_notes is None
                           else args.feature_notes),
            use_mcp=C.USE_MCP if args.use_mcp is None else args.use_mcp,
            use_vienna=C.USE_VIENNA if args.use_vienna is None else args.use_vienna,
        )
        if "isoforms" in modes:
            cfg.update(isoform_policy=C.ISOFORM_POLICY,
                       isoform_descriptions=C.ISOFORM_DESCRIPTIONS)

    with run_dir("llm_design", cfg) as d:
        llm_design.run(d, diag, dry_run=args.dry_run,
                       llms=llms, base_arms=arms,
                       feature_notes=args.feature_notes,
                       models=args.models, use_mcp=args.use_mcp,
                       use_vienna=args.use_vienna, split=args.split,
                       rows=args.rows, prompts=args.prompts,
                       input_modes=args.input_modes,
                       with_baseline=args.with_baseline,
                       baselines_only=args.baselines_only,
                       chemistry=args.chemistry,
                       modality=args.modality)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

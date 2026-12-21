#!/usr/bin/env python3
"""Engine behind `run_experiment.sh`. Not meant to be called directly."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _run import newest_run, run_dir  # noqa: E402

from oligobench.harness.benchmarks import FEAT_CONFIGS  # noqa: E402
from oligobench import config as C, experiment  # noqa: E402


def _rename(arm: str) -> str:
    """Translate a former arm name, loudly. Silently accepting it would run a
    different experiment than the command says."""
    if arm in C.ARM_ALIASES:
        new = C.ARM_ALIASES[arm]
        print(f'note: arm "{arm}" is now "{new}"', file=sys.stderr)
        return new
    return arm


def build_spec(a) -> experiment.ExperimentSpec:
    """CLI -> spec. A preset supplies defaults; explicit flags override them."""
    if a.preset:
        import copy
        spec = copy.deepcopy(experiment.PRESETS[a.preset])
        if a.name:
            spec.name = a.name
    else:
        spec = experiment.ExperimentSpec(name=a.name or "custom")

    if a.rows:          spec.rows = a.rows
    if a.datasets:      spec.datasets = a.datasets
    if a.featurizers:   spec.featurizers, spec.arms = a.featurizers, None
    if a.arms:          spec.arms, spec.featurizers = a.arms, None
    if a.models:        spec.models = {d: list(a.models) for d in spec.datasets}
    if a.reference:     spec.reference = a.reference
    if a.gene_identity: spec.gene_identity = True
    if a.split: spec.split = a.split
    if a.seed is not None:    spec.seed = a.seed
    if a.folds is not None:   spec.n_folds = a.folds
    return spec


def describe(preset: str) -> int:
    """Every parameter for one preset, with its default. Generated from the
    spec itself, so it cannot fall out of step with what actually runs."""
    if preset not in experiment.PRESETS:
        print(f"unknown preset {preset!r}; choose from "
              f"{sorted(experiment.PRESETS)}", file=sys.stderr)
        return 64
    s = experiment.PRESETS[preset]
    models = s.resolved_models()

    print("=" * 78)
    print(f"run_experiment.sh {preset}")
    print("=" * 78)
    feats = (f"all {len(s.featurizers)}" if s.featurizers
             and len(s.featurizers) == len(FEAT_CONFIGS)
             else (s.featurizers or "-"))
    for flag, default, what in (
        ("--datasets", s.datasets, "which datasets to run"),
        ("--featurizers", feats, "ASO encodings to sweep"),
        ("--arms", s.arms or "-", "target-aware blocks to build"),
        ("--models", "per-dataset, below", "model families to fit"),
        ("--rows", s.rows, "'all' or 'located'"),
        ("--reference", s.reference, "'paper', 'baseline' or 'none'"),
        ("--split", s.split or C.SPLIT, "train/test rule; gene-disjoint holds out whole genes"),
        ("--gene-identity", s.gene_identity, "also run the target-gene one-hot"),
        ("--seed", s.seed, "fold shuffling seed"),
        ("--folds", s.n_folds, "number of evaluation folds"),
        ("--name", s.name, "identifies the run in its directory and run.json"),
        ("--binding-site", "newest ok run", "only used when rows='located'"),
    ):
        print(f"  {flag:17s} {str(default):38s} {what}")

    print("\n  --models defaults to:")
    for k, v in models.items():
        print(f"    {k:20s} {v}")
    print(f"\n  --featurizers accepts: {sorted(FEAT_CONFIGS)}")
    print(f"  --arms accepts       : {sorted(C.KNOWN_ARMS)}")
    print(f"  --datasets accepts   : {C.DATASETS}")
    print("\n  fixed here; edit src/oligobench/oligobench/config.py to change:")
    print(f"    ALWAYS_EXCLUDE  {C.ALWAYS_EXCLUDE}   dropped everywhere, not a gene")
    print(f"    EXCLUDE_GENES   {C.EXCLUDE_GENES}"
          + ("   NOT applied (rows='all')" if s.rows == "all" else "   applied"))
    if s.arms:
        print(f"    WINDOWS         {C.WINDOWS}      half-width, ALL arms")
        print(f"    ASO_CHEMISTRY   {C.ASO_CHEMISTRY}    keep sugar/linkage counts")
        print(f"    ASO_ORDER       {C.ASO_ORDER}     add a positional ASO one-hot")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(prog="run_experiment.sh", add_help=True)
    ap.add_argument("--preset", choices=sorted(experiment.PRESETS))
    ap.add_argument("--name")
    ap.add_argument("--rows", choices=("all", "located"))
    ap.add_argument("--datasets", nargs="+", metavar="DS")
    ap.add_argument("--featurizers", nargs="+", metavar="F")
    ap.add_argument("--arms", nargs="+", metavar="ARM")
    ap.add_argument("--models", nargs="+", metavar="M")
    ap.add_argument("--split", choices=("oligogym-random", "gene-disjoint"),
                    help="how to divide train/test. "
                         "'oligogym-random' (default) is the published protocol; "
                         "'gene-disjoint' guarantees no target gene appears in "
                         "both sides of a split, which asks whether a model "
                         "generalises to an unseen gene. Gene-disjoint scores are "
                         "NOT comparable to random-split or published numbers.")
    ap.add_argument("--reference", choices=("paper", "baseline", "none"))
    ap.add_argument("--gene-identity", action="store_true")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--folds", type=int)
    ap.add_argument("--binding-site", type=Path)
    ap.add_argument("--list", action="store_true",
                    help="print the presets and the available options, then exit")
    ap.add_argument("--describe", metavar="PRESET",
                    help="print every parameter for a preset, with its default")
    a = ap.parse_args()

    if a.list:
        print("presets:")
        for k, s in sorted(experiment.PRESETS.items()):
            what = (f"featurisers={len(s.featurizers)}" if s.featurizers
                    else f"arms={s.arms}")
            print(f"  {k:14s} rows={s.rows:8s} {what}  reference={s.reference}")
        print(f"\nfeaturisers: {sorted(FEAT_CONFIGS)}")
        print(f"arms       : {sorted(C.KNOWN_ARMS)}")
        print(f"datasets   : {C.DATASETS}")
        return 0

    if a.describe:
        return describe(a.describe)

    if not a.preset and not (a.featurizers or a.arms or a.gene_identity):
        ap.error("give --preset, or describe the experiment with "
                 "--featurizers / --arms / --gene-identity  (see --list)")

    C.validate()
    if a.arms:
        a.arms = [_rename(x) for x in a.arms]
    spec = build_spec(a)

    # ViennaRNA is an optional extra, and a bare `uv sync` removes it. Catch
    # that here rather than 10 minutes into a run, when the folding arm is
    # first touched.
    needs_rna = bool({"B", "A+B", "A-kmer+B"} & set(spec.arms or []))
    if needs_rna:
        try:
            import RNA  # noqa: F401
        except ImportError:
            print("ERROR: arms " + str(sorted({"B", "A+B", "A-kmer+B"} &
                                              set(spec.arms))) +
                  " need ViennaRNA, which is not installed.\n"
                  "    uv sync --extra structure\n"
                  "Or drop those arms:  --arms " +
                  " ".join(a_ for a_ in spec.arms
                           if a_ not in {"B", "A+B", "A-kmer+B"}),
                  file=sys.stderr)
            return 2
    try:
        spec.validate()
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 64

    diag = a.binding_site
    if diag is None:
        d = newest_run("binding_site")
        if d is not None:
            print(f"binding sites: using {d.name} (newest run with status ok)")
            diag = d / "binding_site_diagnosis.csv"
    # `diag` is None when no binding-site run finished ok and none was named --
    # a different failure from "the path given does not exist", and previously an
    # AttributeError on the next line rather than either message.
    if spec.rows == "located" and (diag is None or not diag.exists()):
        where = f"{diag} not found" if diag else "no binding-site run found"
        print(f"ERROR: {where}.\n"
              f"rows='located' needs the binding sites. Run first:\n"
              f"    scripts/run_experiment.sh binding-site\n"
              f"or point at an existing diagnosis:\n"
              f"    --binding-site PATH/binding_site_diagnosis.csv",
              file=sys.stderr)
        return 2

    # Keep the logical stage for filtering runs across both layouts.
    stage = "oligogym" if spec.reference == "paper" else f"experiment_{spec.name}"
    models = spec.resolved_models()
    cfg = {"spec": spec.name, "modality": spec.modality, "rows": spec.rows,
           "reference": spec.reference, "datasets": spec.datasets,
           "gene_identity": spec.gene_identity,
           "featurizers": spec.featurizers, "arms": spec.arms,
           "models": {ds: models[ds] for ds in spec.datasets if ds in models},
           "seed": spec.seed,
           "n_folds": spec.n_folds, "split": spec.split or C.SPLIT}

    if spec.rows == "located":
        cfg["binding_site"] = str(diag)
    with run_dir(stage, cfg) as d:
        experiment.run(spec, d, diag if spec.rows == "located" else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

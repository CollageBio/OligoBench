"""One parameterised experiment. Every named experiment is a setting of it.

They all do the same four things -- select rows, build feature blocks, score
them under a fixed protocol, compare against a reference -- and differ only in
*how* each is parameterised:

|                      | rows    | exclusions    | features                | reference |
|----------------------|---------|---------------|-------------------------|-----------|
| oligogym-baselines   | all     | none          | featuriser sweep, ASO   | paper     |
| oligobench-baselines | located | EXCLUDE_GENES | ASO block + target arms | aso-only  |

Writing them as one spec rather than several functions means a new experiment is
a new set of arguments, not new code -- and makes the actual difference between
them explicit instead of buried in similar code paths.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

from oligobench.harness.benchmarks import (
    BEST_CONFIGS, FEAT_CONFIGS, featurize,
)

from . import config as C
from .evaluate import evaluate
from .features import arm_label, build_arms
from .splits import GENE_DISJOINT, SPLITTERS
from .rows import load_for_reproduction, target_frames


@dataclass
class ExperimentSpec:
    """Everything that defines one experiment.

    Serialised into the run record, so a result always carries the exact spec
    that produced it.
    """
    name: str
    datasets: list[str] = field(default_factory=lambda: list(C.DATASETS))

    #: "all"      every measurement, less ALWAYS_EXCLUDE  (comparable to the paper)
    #: "located"  only rows whose ASO was found on its target, less EXCLUDE_GENES
    rows: str = "all"

    #: Featurisers to sweep over the ASO alone. Mutually exclusive with `arms`.
    featurizers: list[str] | None = None

    #: Target-aware arms to build. Mutually exclusive with `featurizers`.
    arms: list[str] | None = None

    #: Add a one-hot of the target gene as its own arm, and alongside the
    #: sequence. Answers whether the gene alone carries the signal.
    gene_identity: bool = False

    models: dict[str, list[str]] | None = None

    #: "paper"     compare each cell against the OligoGym results file
    #: "baseline"  compare each arm against the ASO-only arm in the same run
    #: "none"      report absolute numbers only
    reference: str = "none"

    seed: int = C.RANDOM_SEED
    n_folds: int = 5

    #: Which splitting rule to evaluate under; see `splits.SPLITTERS` and
    #: `config.SPLIT`. `None` takes the configured default.
    split: str | None = None

    def resolved_models(self) -> dict[str, list[str]]:
        if self.models:
            return self.models
        return (C.MODELS_PER_DATASET if self.rows == "all"
                else C.OLIGOBENCH_MODELS_PER_DATASET)

    @property
    def modality(self) -> str:
        """Modality -- "aso", "sirna", or "mixed" -- read off the datasets themselves.

        Derived rather than stored so it cannot contradict `datasets` after a
        `--datasets` override. "mixed" is not a supported experiment; it is
        reported rather than raised so the run record shows what was asked for.
        """
        sirna = set(C.SIRNA_DATASETS)
        kinds = {"sirna" if d in sirna else "aso" for d in self.datasets}
        return kinds.pop() if len(kinds) == 1 else "mixed"

    def validate(self) -> None:
        if self.rows not in ("all", "located"):
            raise ValueError(f"rows must be 'all' or 'located', got {self.rows!r}")
        if self.reference not in ("paper", "baseline", "none"):
            raise ValueError(f"unknown reference {self.reference!r}")
        if self.featurizers and self.arms:
            raise ValueError("give either --featurizers or --arms, not both: "
                             "one sweeps the ASO encoding, the other builds "
                             "target-aware blocks on a fixed ASO block")
        if not self.featurizers and not self.arms and not self.gene_identity:
            raise ValueError("nothing to run: give --featurizers, --arms, "
                             "or --gene-identity")
        if bad := set(self.featurizers or []) - set(FEAT_CONFIGS):
            raise ValueError(f"unknown featurisers {sorted(bad)}; choose from "
                             f"{sorted(FEAT_CONFIGS)}")
        if bad := set(self.arms or []) - C.KNOWN_ARMS:
            raise ValueError(f"unknown arms {sorted(bad)}; choose from "
                             f"{sorted(C.KNOWN_ARMS)}")
        if self.split is not None and self.split not in SPLITTERS:
            raise ValueError(f"unknown split {self.split!r}; choose from "
                             f"{sorted(SPLITTERS)}")
        if (self.split or C.SPLIT) in GENE_DISJOINT and self.rows != "located":
            raise ValueError(
                f"split={(self.split or C.SPLIT)!r} groups folds by target gene, "
                f"which only the located row set carries. Use rows='located'.")
        if (self.split or C.SPLIT) in GENE_DISJOINT and self.reference == "paper":
            raise ValueError(
                "reference='paper' compares against published numbers produced "
                "under the OligoGym random protocol; a gene-disjoint split is "
                "not comparable to them.")
        if self.reference == "paper" and self.rows != "all":
            raise ValueError(
                "reference='paper' requires rows='all'. Excluding rows changes "
                "the data, so a comparison against the published numbers would "
                "be meaningless.")
        if self.reference == "baseline" and self.arms and "aso-only" not in self.arms:
            raise ValueError("reference='baseline' needs the 'aso-only' arm to "
                             "measure against")


# ---------------------------------------------------------------------------

def _frames(spec: ExperimentSpec, diagnosis_csv: Path | None) -> dict[str, pd.DataFrame]:
    if spec.rows == "all":
        out = {}
        for key in spec.datasets:
            df = load_for_reproduction(key)
            out[key] = df
            print(f"  {key}: {len(df):,} rows, {df.targets.nunique()} genes")
        return out
    if diagnosis_csv is None:
        raise ValueError("rows='located' needs the binding-site diagnosis; "
                         "run the binding_site stage first")
    return {k: v for k, v in target_frames(diagnosis_csv).items()
            if k in spec.datasets}


def _blocks(spec: ExperimentSpec, df: pd.DataFrame,
            dataset: str | None = None) -> tuple[dict, str]:
    """The feature matrices this spec asks for, keyed by arm name.

    `dataset` must be passed whenever `spec.arms` is set: it is what selects the
    per-dataset baseline featuriser through `part2_aso_block`, and a single
    global choice is right for the ASO datasets and wrong for the siRNA ones by
    0.07-0.17 PCC. Omitting it silently falls back to the ASO_CHEMISTRY switches
    rather than failing, which is the quiet kind of wrong.
    """
    blocks: dict[str, np.ndarray] = {}
    desc = ""

    if spec.featurizers:
        helm = df["x"].tolist()
        for f in spec.featurizers:
            blocks[f] = featurize(helm, f)
        desc = "sweep: " + ", ".join(spec.featurizers)

    if spec.arms:
        built, desc = build_arms(df, spec.arms, dataset=dataset)
        blocks.update(built)

    if spec.gene_identity:
        Xg = OneHotEncoder(sparse_output=False,
                           handle_unknown="ignore").fit_transform(
            df[["targets"]].astype(str))
        blocks["gene identity ONLY"] = Xg
        # Only meaningful next to a sequence block; pair it with the first one.
        if seq_key := next(iter(k for k in blocks if k != "gene identity ONLY"), None):
            blocks[f"{seq_key} + gene"] = np.hstack([blocks[seq_key], Xg])
    return blocks, desc


def _log_gene_partition(df, spec, split_name, out_dir, key) -> None:
    """Print and persist the gene->fold assignment for a gene-disjoint run.

    Written before any model is fitted, so a run that dies part-way still
    records the partition it was using. The point is auditability: with this in
    the log, "no gene spans train and test" can be checked after the fact from
    the record rather than taken on trust from the code that produced it.
    """
    import numpy as np
    g = df["gene"].to_numpy()
    rng = np.random.default_rng(spec.seed)
    rows = []
    print(f"  {split_name} partition ({df['gene'].nunique()} genes -> "
          f"{spec.n_folds} folds):")
    for k in range(spec.n_folds):
        tr, te = SPLITTERS[split_name](len(df), k, spec.n_folds, rng, g)
        genes = sorted(set(g[te]))
        rows.append({"dataset": key, "fold": k, "n_test": int(len(te)),
                     "n_train": int(len(tr)), "test_genes": genes,
                     "y_mean_test": round(float(df["y"].to_numpy()[te].mean()), 4)})
        pct = 100 * len(te) / len(df)
        extra = f", +{len(genes) - 6} more" if len(genes) > 6 else ""
        shown = ", ".join(genes[:6]) + extra
        print(f"    fold {k}: test {len(te):>6,} rows ({pct:4.1f}%), "
              f"{len(genes):>2} genes  [{shown}]")
    path = out_dir / "gene_disjoint_folds.json"
    prev = json.loads(path.read_text()) if path.exists() else []
    path.write_text(json.dumps(prev + rows, indent=2))
    print(f"    -> {path.name}")


def run(spec: ExperimentSpec, out_dir: Path,
        diagnosis_csv: Path | None = None) -> pd.DataFrame:
    """Run one experiment and write its results. Returns the results frame."""
    spec.validate()
    models = spec.resolved_models()

    kind = ("OligoGym reproduction" if spec.reference == "paper"
            else "OligoBench experiment")
    print("=" * 78)
    print(f"EXPERIMENT: {spec.name}")
    print(f"  {kind} -- modality {spec.modality.upper()}")
    print(f"  datasets   {', '.join(spec.datasets)}")
    print("=" * 78)
    print(f"  rows       {spec.rows}"
          + ("  (all measurements, less ALWAYS_EXCLUDE)" if spec.rows == "all"
             else "  (located sites, less EXCLUDE_GENES)"))
    print("  features   " + (f"featuriser sweep {spec.featurizers}"
                              if spec.featurizers else f"arms {spec.arms}")
          + ("  + gene identity" if spec.gene_identity else ""))
    print(f"  models     {models}")
    print(f"  reference  {spec.reference}")
    split_name = spec.split or C.SPLIT
    print(f"  protocol   {split_name}, n_folds={spec.n_folds}, seed={spec.seed}")
    if split_name in GENE_DISJOINT:
        print("             NO target gene appears in both train and test; "
              "scores are NOT")
        print("             comparable to random-split or published numbers")
    print()

    frames = _frames(spec, diagnosis_csv)

    ref_lookup = None
    if spec.reference == "paper":
        from oligobench.harness.oligogym_reference import best_by_featurizer
        ref_lookup = best_by_featurizer

    results = []
    for key, df in frames.items():
        y = df["y"].to_numpy(float)
        print(f"\n{key}  ({len(df):,} rows)")
        if split_name in GENE_DISJOINT and "gene" in df.columns:
            _log_gene_partition(df, spec, split_name, out_dir, key)
        blocks, desc = _blocks(spec, df, dataset=key)

        for model in models[key]:
            paper_feat, params = BEST_CONFIGS.get((key, model),
                                                  ("kmer_12_nomod", {}))
            for arm, X in blocks.items():
                # `gene` exists only on the located row set; the OligoGym
                # reproduction runs on all rows and has none. Passing None
                # there is fine -- ungrouped splitters ignore it, and a grouped
                # one would refuse rather than silently split wrongly.
                groups = df["gene"].to_numpy() if "gene" in df.columns else None
                res = evaluate(X, y, model, params,
                               n_folds=spec.n_folds, seed=spec.seed,
                               splitter=spec.split, groups=groups)
                row = {"experiment": spec.name, "dataset": key, "model": model,
                       "arm": arm, "arm_label": arm_label(arm),
                       "n_rows": len(df), "n_features": X.shape[1],
                       "aso_block": desc,
                       "pooled_pearson": round(res["pooled_pearson"], 4),
                       "pooled_pearson_std": round(res["pooled_pearson_std"], 4),
                       "pooled_spearman": round(res["pooled_spearman"], 4),
                       "splitter": res["splitter"],
                       "fold_pearson": ";".join(f"{v:.4f}"
                                                for v in res["fold_pearson"]),
                       "fold_test_n": ";".join(str(v) for v in res["fold_test_n"])}
                line = (f"  {model:20s} {arm_label(arm):44s} {X.shape[1]:>5}f  "
                        f"P={res['pooled_pearson']:.4f}"
                        f"+/-{res['pooled_pearson_std']:.4f}")

                if ref_lookup and arm in FEAT_CONFIGS:
                    pp, _ = ref_lookup(key, model, arm, "pearson")
                    ps, _ = ref_lookup(key, model, arm, "spearman")
                    row.update(is_paper_config=(arm == paper_feat),
                               paper_pooled_pearson=round(pp, 4),
                               paper_pooled_spearman=round(ps, 4),
                               delta_pearson=round(res["pooled_pearson"] - pp, 4),
                               delta_spearman=round(res["pooled_spearman"] - ps, 4))
                    line += (f"  (paper {pp:.3f}, d={res['pooled_pearson'] - pp:+.3f})"
                             + ("  <- paper's config" if arm == paper_feat else ""))
                results.append(row)
                print(line)

    res = pd.DataFrame(results)
    path = out_dir / "results.csv"
    res.to_csv(path, index=False)
    print(f"\nSaved {len(res)} scores to {path.name}")

    _summarise(spec, res)
    return res


def _summarise(spec: ExperimentSpec, res: pd.DataFrame) -> None:
    if res.empty:
        return
    print("\n" + "=" * 78 + f"\nSUMMARY -- {spec.name}\n" + "=" * 78)

    if spec.reference == "paper" and "delta_pearson" in res:
        d = res.dropna(subset=["delta_pearson"])
        print(f"reproduction vs the OligoGym results file, {len(d)} configurations")
        print(f"  mean delta   {d.delta_pearson.mean():+.4f}")
        print(f"  worst        {d.delta_pearson.abs().max():.4f}")
        print(f"  within 0.05  {int((d.delta_pearson.abs() < 0.05).sum())}/{len(d)}")
        print("\nbest featuriser per (dataset, model), ours vs theirs:")
        for (ds, m), g in d.groupby(["dataset", "model"]):
            best = g.loc[g.pooled_pearson.idxmax()]
            paper = g[g.is_paper_config]
            tag = ("same as paper" if bool(best.is_paper_config)
                   else f"paper chose {paper.arm.iloc[0] if len(paper) else '-'}")
            print(f"  {ds:18s} {m:20s} {best.arm:16s} "
                  f"{best.pooled_pearson:.4f}   ({tag})")

    elif spec.reference == "baseline":
        for (ds, m), g in res.groupby(["dataset", "model"]):
            base = g[g.arm == "aso-only"]
            if base.empty:
                continue
            b = base.pooled_pearson.iloc[0]
            print(f"\n{ds} / {m}   (aso-only = {b:.4f})")
            for _, r in g[g.arm != "aso-only"].iterrows():
                print(f"  {arm_label(r.arm):44s} {r.pooled_pearson:.4f}  "
                      f"delta={r.pooled_pearson - b:+.4f}")

    else:
        for (ds, m), g in res.groupby(["dataset", "model"]):
            best = g.loc[g.pooled_pearson.idxmax()]
            print(f"  {ds:18s} {m:20s} best: {arm_label(best.arm):44s} "
                  f"{best.pooled_pearson:.4f}")


# ---------------------------------------------------------------------------
# The canonical experiments, as specs rather than code paths
# ---------------------------------------------------------------------------

PRESETS: dict[str, ExperimentSpec] = {
    # Reproducing the published OligoGym benchmark: their data, their protocol,
    # the oligonucleotide alone. Establishes that a difference measured later is
    # a property of the features and not of this implementation.
    "oligogym-baselines": ExperimentSpec(
        name="oligogym-baselines",
        rows="all",
        featurizers=list(FEAT_CONFIGS),
        reference="paper",
    ),
    # The same reproduction for the siRNA half of the catalogue. Not a featuriser
    # sweep like the ASO preset above: OligoGym's own winner on BOTH siRNA
    # datasets is the CNN on `ohe_full`, so the reproduction runs exactly that
    # cell. The per-dataset conv hyperparameters come from `BEST_CONFIGS`, which
    # carries OligoGym's sweep winners (kernel 3 on ichihara_2007_1, kernel 7 on
    # ichihara_2007_2) -- the two datasets differ, which is why this cannot be a
    # single shared configuration.
    "oligogym-baselines-sirna": ExperimentSpec(
        name="oligogym-baselines-sirna",
        datasets=list(C.SIRNA_DATASETS),
        rows="all",
        featurizers=["ohe_full"],
        models={d: ["OligoGymCNN"] for d in C.SIRNA_DATASETS},
        reference="paper",
    ),
    # Does the target gene alone carry the signal, with no oligonucleotide at
    # all? A sanity check on the premise of the whole benchmark.
    "gene-identity": ExperimentSpec(
        name="gene-identity",
        rows="all",
        featurizers=[C.BASE_FEAT],
        gene_identity=True,
        reference="none",
    ),
    # Our own target-aware baselines: the ladder every AI arm is measured
    # against. Not comparable to the published numbers, by construction.
    "oligobench-baselines": ExperimentSpec(
        name="oligobench-baselines",
        rows="located",
        arms=list(C.OLIGOBENCH_ARMS),
        reference="baseline",
    ),
    # The same ladder without the structure arms, which are the slow part.
    "oligobench-baselines-quick": ExperimentSpec(
        name="oligobench-baselines-quick",
        rows="located",
        arms=["aso-only", "site-kmer"],
        reference="baseline",
    ),
}

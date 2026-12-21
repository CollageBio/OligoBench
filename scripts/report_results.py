#!/usr/bin/env python3
"""Turn a feature-discovery run into the two tables the paper reports.

    python scripts/report_results.py                    # newest ok llm_design run
    python scripts/report_results.py --run results/oligobench/<run-folder>
    python scripts/report_results.py --csv summary.csv   # also write it tidy

The report reads results.csv and the optional site_discovery.csv.

  SCORES          one row per designer, one column group per dataset: test PCC,
                  the gain over the baseline, and the number of features
                  returned.
  WHAT WAS BUILT  the site-discovery audit of each generated script -- whether
                  it reached the transcript, reverse-complemented the molecule,
                  searched for the site, and tolerated mismatches.

THE GAIN IS DEFINED BY THE RUN, NOT BY THIS SCRIPT. Every run refits its own
baseline on the identical rows and splits, and that refitted value is the
`arm_kind == "baseline"` row. The delta is taken against the baseline matching
the LLM arm on (dataset, base_arm, predictor, splitter), so a run carrying
several base arms or predictors reports each against its own comparator rather
than against a single global number.

Nothing here is pinned to a published figure. A re-run of the benchmark will not
reproduce the paper's cells exactly -- the model fits are unseeded (~0.001 PCC of
spread) and a designer asked the same question twice does not return the same
function. What is reproducible is the protocol and the comparison.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _run import RESULTS, newest_run  # noqa: E402

RESULTS_CSV = "results.csv"
LEGACY_RESULTS_CSV = "llm_feature_design_results.csv"
AUDIT_CSV = "site_discovery.csv"


def _float(s: str) -> float | None:
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def load_rows(run: Path) -> list[dict]:
    path = run / RESULTS_CSV
    if not path.exists() and (run / LEGACY_RESULTS_CSV).is_file():
        path = run / LEGACY_RESULTS_CSV
    if not path.is_file():
        raise SystemExit(f"no {RESULTS_CSV} in {run}")
    with path.open() as fh:
        reader = csv.DictReader(fh)
        if "experiment" in (reader.fieldnames or []):
            raise SystemExit(f"{path} is not a design or comparator table. "
                             "Open the CSV directly for preset experiment scores.")
        return list(reader)


def scores(rows: list[dict]) -> tuple[dict, dict, list[str], list[str]]:
    """(cells, baselines, datasets, designers) keyed for a side-by-side table.

    The comparator key deliberately includes the predictor and the splitter: an
    arm scored under a CNN must not be differenced against a random-forest
    baseline, and a gene-disjoint arm must not be differenced against a
    random-split one. A cell whose comparator is absent is reported as missing
    rather than silently given a delta of its own PCC.
    """
    def key(r: dict) -> tuple:
        return (r["dataset"], r.get("base_arm", ""), r.get("model", ""),
                r.get("splitter", ""))

    baselines = {key(r): r for r in rows if r.get("arm_kind") == "baseline"}
    cells: dict[tuple, dict] = {}
    for r in rows:
        if r.get("arm_kind") != "llm":
            continue
        cells[(r["dataset"], r.get("llm_model", ""), *key(r)[1:])] = r

    datasets = sorted({r["dataset"] for r in rows})
    designers = sorted({r.get("llm_model", "") for r in rows
                        if r.get("arm_kind") == "llm"})
    return cells, baselines, datasets, designers


def print_scores(rows: list[dict]) -> list[dict]:
    cells, baselines, datasets, designers = scores(rows)
    # One table per (base_arm, predictor, splitter): those are different
    # experiments, not different rows of one.
    #
    # Keyed off the baselines as well as the LLM arms. A `--baselines-only` run
    # has comparators and nothing to compare them with, and so would group on
    # nothing and print no table at all -- which reads as a failed run rather
    # than as the baseline numbers it actually holds. It also means an arm whose
    # every generation failed still shows its baseline instead of vanishing.
    groups = sorted({(r.get("base_arm", ""), r.get("model", ""),
                      r.get("splitter", "")) for r in rows
                     if r.get("arm_kind") in ("llm", "baseline")})
    tidy: list[dict] = []

    for base_arm, model, splitter in groups:
        print(f"\n{'=' * 78}\nSCORES   base arm: {base_arm}   predictor: {model}"
              f"   split: {splitter}\n{'=' * 78}")
        head = f"  {'designer':<18}"
        for ds in datasets:
            head += f"  {ds[:20]:>26}"
        print(head)
        sub = f"  {'':<18}"
        for _ in datasets:
            sub += f"  {'PCC':>8}{'delta':>9}{'nf':>9}"
        print(sub)

        line = f"  {'(baseline)':<18}"
        for ds in datasets:
            b = baselines.get((ds, base_arm, model, splitter))
            if b is None:
                line += f"  {'-':>8}{'-':>9}{'-':>9}"
                continue
            pcc = _float(b.get("pooled_pearson", ""))
            nf = _float(b.get("n_base_features", ""))
            line += (f"  {pcc:>8.3f}{'—':>9}"
                     f"{int(nf) if nf is not None else '-':>9}")
        print(line)

        for d in designers:
            line = f"  {d:<18}"
            for ds in datasets:
                r = cells.get((ds, d, base_arm, model, splitter))
                b = baselines.get((ds, base_arm, model, splitter))
                pcc = _float(r.get("pooled_pearson", "")) if r else None
                if r is None or pcc is None:
                    note = "err" if r and r.get("error") else "-"
                    line += f"  {note:>8}{'-':>9}{'-':>9}"
                    continue
                base = _float(b.get("pooled_pearson", "")) if b else None
                nf = _float(r.get("n_llm_features", ""))
                delta = f"{pcc - base:+.3f}" if base is not None else "?"
                line += (f"  {pcc:>8.3f}{delta:>9}"
                         f"{int(nf) if nf is not None else '-':>9}")
                tidy.append({
                    "dataset": ds, "designer": d, "base_arm": base_arm,
                    "predictor": model, "splitter": splitter,
                    "pcc": f"{pcc:.4f}",
                    "baseline_pcc": f"{base:.4f}" if base is not None else "",
                    "delta": f"{pcc - base:.4f}" if base is not None else "",
                    "n_llm_features": int(nf) if nf is not None else "",
                    "n_base_features": r.get("n_base_features", ""),
                    "n_rows": r.get("n_rows", ""),
                })
            print(line)

        failed = [r for r in rows if r.get("arm_kind") == "llm"
                  and r.get("error") and r.get("base_arm", "") == base_arm]
        if failed:
            print(f"\n  {len(failed)} cell(s) returned no usable function:")
            for r in failed:
                print(f"    {r.get('llm_model','?')} on {r['dataset']}: "
                      f"{r.get('error','')[:90]}")
    return tidy


def print_audit(run: Path) -> None:
    """What each generated script actually did with the transcript."""
    path = run / AUDIT_CSV
    if not path.exists():
        print(f"\n(no {AUDIT_CSV} in this run -- it is written when a "
              f"discovery run\n generates scripts to audit)")
        return
    with path.open() as fh:
        audits = list(csv.DictReader(fh))
    if not audits:
        return

    print(f"\n{'=' * 78}\nWHAT WAS BUILT   site-discovery audit of each "
          f"generated script\n{'=' * 78}")
    print(f"  {'dataset':<18} {'designer':<18} {'grade':<16} "
          f"{'compl':<6} {'search':<7} {'tol':<5} {'iso':<5}")
    flag = {"True": "yes", "False": "-", "": "-"}
    order = ["tolerant_search", "exact_search", "complement_only",
             "reads_only", "ignores_target", "not_parsed"]
    for a in sorted(audits, key=lambda a: (
            order.index(a["grade"]) if a.get("grade") in order else 99,
            a.get("dataset", ""))):
        print(f"  {a.get('dataset',''):<18} {a.get('llm_model',''):<18} "
              f"{a.get('grade',''):<16} "
              f"{flag.get(a.get('has_complement',''), '-'):<6} "
              f"{flag.get(a.get('has_search',''), '-'):<7} "
              f"{flag.get(a.get('is_tolerant',''), '-'):<5} "
              f"{flag.get(a.get('isoform_aware',''), '-'):<5}")

    n = len(audits)
    searched = sum(a.get("has_search") == "True" for a in audits)
    tolerant = sum(a.get("is_tolerant") == "True" for a in audits)
    print(f"\n  {searched}/{n} generations searched the transcript for the "
          f"molecule's complement; {tolerant}/{n} tolerated mismatches.")


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, default=None,
                    help="Run directory (default: newest llm_design run that "
                         "finished ok).")
    ap.add_argument("--stage", default="llm_design",
                    help="Stage to resolve a run from when --run is omitted.")
    ap.add_argument("--csv", type=Path, default=None,
                    help="Also write the scores as a tidy CSV.")
    a = ap.parse_args()

    run = a.run
    if run is None:
        run = newest_run(a.stage)
        if run is None:
            raise SystemExit(
                f"no completed {a.stage} run under {RESULTS}. Run the stage "
                f"first:\n    scripts/run_experiment.sh llm-design")
        print(f"run: {run.name} (newest {a.stage} run with status ok)")
    else:
        print(f"run: {run}")

    rows = load_rows(run)
    tidy = print_scores(rows)
    if (run / AUDIT_CSV).exists() or any(r.get("arm_kind") == "llm" for r in rows):
        print_audit(run)

    if a.csv:
        if not tidy:
            print(f"\nnothing to write to {a.csv}")
        else:
            with a.csv.open("w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(tidy[0]))
                w.writeheader()
                w.writerows(tidy)
            print(f"\nwrote {len(tidy)} rows -> {a.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

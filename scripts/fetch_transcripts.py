#!/usr/bin/env python3
"""Stage 0 -- populate the reference transcript cache every other stage reads.

    python scripts/fetch_transcripts.py            # the four benchmark datasets
    python scripts/fetch_transcripts.py --dry-run  # what it would fetch
    python scripts/fetch_transcripts.py --genes MAPT SOD1

The benchmark varies the target transcript, so every row needs the reference
sequence of the gene it targets. Those sequences are not vendored into this
repository: they are fetched from NCBI RefSeq and cached under
`~/.cache/oligobench/transcripts/` as one FASTA per gene symbol.

WHY A ROW COUNT DEPENDS ON THIS. The feature-discovery experiment keeps every
measurement whose target gene has a cached transcript and drops the rest, so a
partial cache silently produces a smaller benchmark rather than an error. The
summary below reports coverage per dataset for exactly that reason -- check it
against what you expect before reading any result as comparable to another.

Requires NCBI_EMAIL (NCBI mandates it for programmatic access). NCBI_API_KEY is
optional and raises the rate limit from 3 to 10 requests/second.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import oligobench.config as C  # noqa: E402
from oligobench.data.ncbi_genes import NCBIGeneDownloader  # noqa: E402
from oligobench.data.oligo import MISSING_TARGET, OligoDataSource  # noqa: E402

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)
    load_dotenv(override=False)
except Exception:
    pass


def dataset_genes(datasets: list[str]) -> dict[str, list[str]]:
    """Distinct target gene symbols per dataset, as the row builders see them.

    Applies exactly the exclusions `rows.py` applies -- `ALWAYS_EXCLUDE` and the
    `undefined` sentinel -- so this asks for precisely the genes the benchmark
    will later look for, and no transcript is fetched that nothing can use.
    """
    src = OligoDataSource()
    out: dict[str, list[str]] = {}
    skip = {s.lower() for s in C.ALWAYS_EXCLUDE} | {
        MISSING_TARGET.lower(), "", "nan", "none"}
    for name in datasets:
        df = src.load(name)
        genes = (df["targets"].map(lambda g: "" if g is None else str(g).strip())
                 .loc[lambda s: ~s.str.lower().isin(skip)])
        out[name] = sorted(set(genes))
    return out


class FetchProgress:
    """Report each gene as NCBI is asked for it.

    NCBI is rate limited, so a full fetch takes minutes; without this a slow
    fetch and a stalled one look the same. On a terminal one bar line is redrawn
    in place. Anywhere else -- a pipe, a log file, CI -- a carriage return would
    not redraw, so each finished gene gets a line of its own instead.
    """

    BAR_WIDTH = 24

    def __init__(self, total: int) -> None:
        self.total = total
        self.done = 0
        self.failed = 0
        self.started = time.monotonic()
        self.live = sys.stdout.isatty()
        self._drawn = 0

    def elapsed(self) -> str:
        minutes, seconds = divmod(int(time.monotonic() - self.started), 60)
        return f"{minutes}m{seconds:02d}s"

    def __call__(self, gene: str, result: dict | None) -> None:
        """`result` is None when `gene` is about to be fetched, its outcome after."""
        if result is not None:
            self.done += 1
            self.failed += result.get("status") != "success"

        if not self.live:
            if result is not None:
                width = len(str(self.total))
                status = "ok" if result.get("status") == "success" else "failed"
                print(f"  [{self.done:{width}d}/{self.total}] {gene}: {status}",
                      flush=True)
            return

        filled = self.BAR_WIDTH * self.done // self.total
        line = (f"  [{'#' * filled}{'-' * (self.BAR_WIDTH - filled)}] "
                f"{self.done}/{self.total} ({100 * self.done // self.total}%)"
                f"  {self.elapsed()}")
        if self.failed:
            line += f"  {self.failed} failed"
        if result is None:
            line += f"  fetching {gene}"
        # Never reach the last column: a wrapped line cannot be redrawn in place.
        line = line[:max(shutil.get_terminal_size().columns - 1, 1)]
        sys.stdout.write("\r" + line.ljust(self._drawn))
        sys.stdout.flush()
        self._drawn = len(line)

    def close(self) -> None:
        """End the bar line, so whatever prints next starts on a fresh one."""
        if self.live and self._drawn:
            sys.stdout.write("\n")
            sys.stdout.flush()


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", metavar="DS",
                    default=C.DATASETS + C.SIRNA_DATASETS,
                    help="OligoGym keys to collect target genes from "
                         "(default: the four benchmark datasets).")
    ap.add_argument("--genes", nargs="+", metavar="SYMBOL", default=None,
                    help="Fetch these symbols instead of reading the datasets.")
    ap.add_argument("--force", action="store_true",
                    help="Re-download genes already cached.")
    ap.add_argument("--dry-run", action="store_true",
                    help="Report what is missing without contacting NCBI.")
    a = ap.parse_args()

    cache = C.TRANSCRIPTS
    print(f"transcript cache: {cache}")

    if a.genes:
        per_dataset = {"(--genes)": sorted(set(a.genes))}
    else:
        print(f"reading target genes from: {', '.join(a.datasets)}")
        per_dataset = dataset_genes(a.datasets)

    wanted = sorted({g for genes in per_dataset.values() for g in genes})
    have = {g for g in wanted if (cache / f"{g}.fna").exists()}
    missing = [g for g in wanted if g not in have]

    print(f"\n{len(wanted)} distinct target genes, {len(have)} cached, "
          f"{len(missing)} missing")
    for name, genes in per_dataset.items():
        n_have = sum((cache / f"{g}.fna").exists() for g in genes)
        print(f"  {name:20s} {n_have:3d}/{len(genes):3d} genes cached")

    if a.dry_run:
        if missing:
            print("\nwould fetch:", " ".join(missing))
        return 0

    targets = wanted if a.force else missing
    if not targets:
        print("\nNothing to fetch.")
        return 0

    if not os.environ.get("NCBI_EMAIL"):
        print("\nERROR: NCBI_EMAIL is not set. NCBI requires it for "
              "programmatic access.\n  export NCBI_EMAIL=you@example.com "
              "(or put it in .env)", file=sys.stderr)
        return 1

    print(f"\nfetching {len(targets)} gene(s) from NCBI...")
    dl = NCBIGeneDownloader(output_dir=cache)
    progress = FetchProgress(len(targets))
    try:
        results = dl.batch_download_genes(
            targets, force=a.force, progress=progress)
    finally:
        progress.close()

    ok = [g for g, r in results.items() if r.get("status") == "success"]
    failed = {g: r.get("message", "") for g, r in results.items()
              if r.get("status") != "success"}
    print(f"\nsuccessfully fetched {len(ok)} of {len(results)} gene(s) "
          f"in {progress.elapsed()}, {len(failed)} failed")
    for g, msg in sorted(failed.items()):
        print(f"  {g}: {msg[:110]}")

    if failed:
        # Not an error: some targets have no human RefSeq entry at all (a viral
        # target, a non-targeting control), and the benchmark drops those rows
        # by design. Reported so the drop is visible rather than inferred.
        print("\nGenes with no retrievable reference are dropped from the "
              "benchmark; the row counts each stage prints reflect that.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

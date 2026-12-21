"""Stage 00 -- locate every ASO on its target transcript, and say why not.

Emits a **per-row failure reason** rather than a boolean, because the failures
have very different meanings: a gene whose FASTA we never downloaded is a data
problem, while a gene whose FASTA is present but where the ASO does not match is
a biology question. Only the second is interesting, and conflating them hides it.

This stage measures; it changes nothing about the pipeline. Everything
downstream depends on it -- the diagnosis defines the OligoBench row set.
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from oligobench.data.oligo import OligoDataSource
from oligobench.genomics.binding_site import reverse_complement, wobble_search

from . import config as C

CONTROL_PAT = re.compile(r"control|scramble|non[-_ ]?target|mock", re.I)

ENC = np.full(256, 255, dtype=np.uint8)
for _i, _b in enumerate(b"ACGT"):
    ENC[_b] = _i

# Pair scoring, matching oligobench.genomics.binding_site._pair_score. We
# compare revcomp(ASO) against the target, both in the DNA alphabet, so a G-U
# wobble in the duplex appears here as:
#   probe C vs target T   ->  ASO had G, target has U
#   probe A vs target G   ->  ASO had U, target has G
# Everything else that is not an exact match is a true mismatch.
SCORE = np.ones((4, 4), dtype=np.float32)
np.fill_diagonal(SCORE, 0.0)
SCORE[1, 3] = 0.5     # C vs T
SCORE[0, 2] = 0.5     # A vs G

def normalise(seq: str) -> tuple[str, int]:
    """Uppercase, U->T, strip non-ACGT. Returns (clean, n_chars_removed)."""
    s = str(seq).upper().replace("U", "T")
    clean = re.sub(r"[^ACGT]", "", s)
    return clean, len(s) - len(clean)


def revcomp(s: str) -> str:
    """Reverse complement, via the shared genomics implementation.

    `reverse_complement` normalises to the RNA alphabet, so map back to DNA --
    the search compares DNA against DNA.
    """
    return reverse_complement(s).replace("U", "T")


def encode(s: str) -> np.ndarray:
    return ENC[np.frombuffer(s.encode(), dtype=np.uint8)]


def load_transcript_raw(gene: str) -> str | None:
    f = C.TRANSCRIPTS / f"{gene}.fna"
    if not f.exists():
        return None
    body = "".join(l.strip() for l in f.read_text().splitlines()
                   if not l.startswith(">"))
    return normalise(body)[0]


def best_hit(probe: str, target_arr: np.ndarray) -> tuple[float, int, int, int]:
    """Lowest-scoring placement of probe in target, wobble-aware.

    Returns (score, pos, n_mismatch, n_wobble); a wobble counts 0.5 and a true
    mismatch 1.0, so the two are recorded separately and a wobble-heavy hit can
    be told from a clean one downstream.

    Why not `genomics.wobble_search`? It returns only hits *within* the
    threshold, so a miss yields an empty list and no diagnosis -- and the score a
    miss achieved is exactly what this stage exists to report. This returns the
    best placement unconditionally. `verify_against_wobble_search` checks the two
    agree wherever both have an answer, so the specialised path stays honest.
    """
    k = len(probe)
    if k == 0 or target_arr.size < k:
        return 1e6, -1, 10**6, 0
    windows = sliding_window_view(target_arr, k)
    per_pos = SCORE[encode(probe)[None, :], windows]      # (n_offsets, k)
    total = per_pos.sum(axis=1)
    i = int(total.argmin())
    row = per_pos[i]
    return float(total[i]), i, int((row == 1.0).sum()), int((row == 0.5).sum())


def diagnose(df: pd.DataFrame) -> pd.DataFrame:
    """One row per input row, carrying the outcome and the reason for it.

    Both orientations are searched: `revcomp(aso)` is the expected hit, and a
    forward-strand hit flags a row that is probably annotated backwards.
    """
    tcache: dict[str, np.ndarray | None] = {}
    rows = []
    for aso_raw, gene in zip(df["fasta"], df["targets"]):
        gene = None if pd.isna(gene) else str(gene).strip()
        aso, stripped = normalise(aso_raw)
        rec = {"gene": gene, "aso": aso, "aso_len": len(aso), "n_stripped": stripped,
               "score": np.nan, "n_mismatch": np.nan, "n_wobble": np.nan,
               "pos": -1, "orientation": "", "reason": ""}

        if gene is None or gene.lower() in {"undefined", "nan", ""}:
            rec["reason"] = "no_gene"
        elif CONTROL_PAT.search(gene):
            rec["reason"] = "control"
        elif not aso:
            rec["reason"] = "bad_sequence"
        else:
            if gene not in tcache:
                t = load_transcript_raw(gene)
                tcache[gene] = encode(t) if t else None
            tgt = tcache[gene]
            if tgt is None:
                rec["reason"] = "no_transcript"
            else:
                rc = best_hit(revcomp(aso), tgt)
                fw = best_hit(aso, tgt)
                (sc, pos, nm, nw), orient = ((rc, "revcomp") if rc[0] <= fw[0]
                                             else (fw, "forward"))
                rec.update(score=sc, n_mismatch=nm, n_wobble=nw,
                           pos=pos, orientation=orient)
                if sc == 0:
                    rec["reason"] = "found_exact"
                elif sc <= C.MAX_SCORE:
                    rec["reason"] = "found_wobble" if nm == 0 else f"found_{nm}mm"
                else:
                    rec["reason"] = "not_found"
        rows.append(rec)
    return pd.DataFrame(rows)


def verify_against_wobble_search(df: pd.DataFrame, n: int = 200,
                                 seed: int = 0) -> dict:
    """Cross-check the vectorised search against `genomics.wobble_search`.

    The two implementations must agree on every row where the shared one has an
    answer. Run as part of the stage so the fast path is continuously validated
    rather than being an unverified fork.
    """
    rng = np.random.default_rng(seed)
    sample = df.sample(min(n, len(df)), random_state=int(rng.integers(1 << 30)))
    tcache: dict[str, str | None] = {}
    checked = agree = skipped = 0

    for aso_raw, gene in zip(sample["fasta"], sample["targets"]):
        if pd.isna(gene):
            skipped += 1
            continue
        gene = str(gene).strip()
        aso, _ = normalise(aso_raw)
        if gene not in tcache:
            tcache[gene] = load_transcript_raw(gene)
        t = tcache[gene]
        if t is None or not aso:
            skipped += 1
            continue
        hits = wobble_search(aso, t, max_mismatches=C.MAX_SCORE)
        if not hits:                       # a miss: nothing to compare against
            skipped += 1
            continue
        ref = min(hits, key=lambda h: h.score)
        sc, pos, _, _ = best_hit(revcomp(aso), encode(t))
        checked += 1
        agree += (pos == ref.pos and abs(sc - ref.score) < 1e-9)

    out = {"checked": checked, "agree": agree, "skipped": skipped}
    if checked and agree != checked:
        raise AssertionError(
            f"vectorised search disagrees with genomics.wobble_search on "
            f"{checked - agree}/{checked} sampled rows")
    print(f"  cross-check vs genomics.wobble_search: {agree}/{checked} agree "
          f"({skipped} rows had no shared-implementation answer to compare)")
    return out


def per_gene(r: pd.DataFrame) -> pd.DataFrame:
    """Per-gene coverage, sorted by how many rows the gene loses.

    The point of this table is deciding what to exclude: a gene that loses most
    of its rows contributes little but still drags the pooled metric around, and
    one that loses all of them is dead weight.
    """
    ok = r.reason.str.startswith("found")
    t = r.assign(located=ok).groupby("gene").agg(
        rows=("located", "size"), located=("located", "sum"))
    t["missing"] = t.rows - t.located
    t["pct_located"] = (100 * t.located / t.rows).round(1)
    why = (r[~ok].groupby("gene").reason
             .agg(lambda s: s.value_counts().idxmax()))
    t["miss_reason"] = why.reindex(t.index).fillna("")
    return t.sort_values(["missing", "rows"], ascending=[False, False])


def audit_references() -> pd.DataFrame:
    """Which genes have a cached FASTA at all, and what kind of record it is."""
    prefixes = Counter()
    for f in C.TRANSCRIPTS.glob("*.fna"):
        head = f.read_text().split("\n", 1)[0]
        prefixes[head[1:].split("_")[0] + "_"] += 1
    print(f"{len(list(C.TRANSCRIPTS.glob('*.fna')))} transcripts cached")
    print(f"accession prefixes: {dict(prefixes)}")
    print("All spliced mRNA -> any ASO targeting an intron or an exon-intron\n"
          "junction cannot match, by construction.\n")

    have = {f.stem for f in C.TRANSCRIPTS.glob("*.fna")}
    out = []
    for name in C.DATASETS:
        d = OligoDataSource().load(name)
        g = d.groupby("targets", dropna=False).size().rename("rows").reset_index()
        g.insert(0, "dataset", name)
        g["has_fasta"] = [str(t) in have for t in g.targets]
        out.append(g)
    audit = pd.concat(out, ignore_index=True)

    for name, g in audit.groupby("dataset"):
        miss = g[~g.has_fasta]
        print(f"{name}: {len(g)} genes, {int(g.rows.sum()):,} rows")
        print(f"  FASTA present : {int(g.has_fasta.sum()):>3} genes, "
              f"{int(g[g.has_fasta].rows.sum()):>6,} rows")
        print(f"  FASTA MISSING : {len(miss):>3} genes, {int(miss.rows.sum()):>6,} rows"
              + (f"  -> {', '.join(f'{r.targets}({r.rows})' for r in miss.itertuples())}"
                 if len(miss) else ""))
    return audit


def run(out_dir: Path) -> dict[str, Path]:
    """The whole stage. Writes three CSVs into `out_dir` and returns their paths."""
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78 + "\n1. What reference do we actually have?\n" + "=" * 78)
    audit = audit_references()
    audit_path = out_dir / "gene_fasta_availability.csv"
    audit.to_csv(audit_path, index=False)
    print(f"\nsaved -> {audit_path}")

    print("\n" + "=" * 78 + "\n2. Search every ASO\n" + "=" * 78)
    print(f"wobble-aware budget {C.MAX_SCORE} (mismatch 1.0, G-U wobble 0.5)")
    results = {}
    for name in C.DATASETS:
        d = OligoDataSource().load(name)
        verify_against_wobble_search(d)
        r = diagnose(d)
        r.insert(0, "dataset", name)
        results[name] = r
        print(f"{name}: {len(r):,} rows searched")

    diag = pd.concat(results.values(), ignore_index=True)
    diag_path = out_dir / "binding_site_diagnosis.csv"
    diag.to_csv(diag_path, index=False)
    print(f"\nsaved -> {diag_path}")

    print("\n" + "=" * 78 + "\n3. Failure reasons\n" + "=" * 78)
    for name, r in results.items():
        n = len(r)
        print(f"\n{name}  ({n:,} rows)")
        for reason, c in r.reason.value_counts().items():
            print(f"  {reason:16s} {c:>6,}  {100*c/n:5.1f}%")
        found = r.reason.str.startswith("found").sum()
        print(f"  {'-> locatable':16s} {found:>6,}  {100*found/n:5.1f}%")

    print("\n" + "=" * 78 + "\n4. Per-gene breakdown\n" + "=" * 78)
    gene_cov = []
    for name, r in results.items():
        t = per_gene(r)
        t.insert(0, "dataset", name)
        gene_cov.append(t.reset_index())

        tot, loc = int(t.rows.sum()), int(t.located.sum())
        dead = t[t.located == 0]
        print(f"\n{'='*78}\n{name}   {loc:,}/{tot:,} rows located "
              f"({100*loc/tot:.1f}%), {len(t)} genes\n{'='*78}")
        print(f"  fully located {int((t.pct_located == 100).sum()):>3}   "
              f"partial {int(((t.pct_located > 0) & (t.pct_located < 100)).sum()):>3}   "
              f"nothing located {len(dead):>3}  ({int(dead.rows.sum()):,} rows)")
        print(f"\n  {'gene':<18}{'rows':>7}{'located':>9}{'missing':>9}{'%':>7}"
              f"  dominant miss reason")
        print("  " + "-" * 74)
        for g, row in t[t.missing > 0].iterrows():
            print(f"  {g:<18}{row.rows:>7,}{int(row.located):>9,}"
                  f"{int(row.missing):>9,}{row.pct_located:>6.0f}%  {row.miss_reason}")
        n_clean = int((t.missing == 0).sum())
        if n_clean:
            print(f"  ... and {n_clean} gene{'s' if n_clean > 1 else ''} with no "
                  f"misses ({int(t[t.missing == 0].rows.sum()):,} rows)")

    cov = pd.concat(gene_cov, ignore_index=True)
    cov_path = out_dir / "gene_coverage.csv"
    cov.to_csv(cov_path, index=False)
    print(f"\nsaved -> {cov_path}")

    print("\n" + "=" * 78 + "\n5. What excluding genes would buy\n" + "=" * 78)
    for name, r in results.items():
        t = per_gene(r)
        tot = int(t.rows.sum())
        print(f"\n{name}  ({tot:,} rows, {len(t)} genes)")
        print(f"  {'drop genes below':<18}{'genes kept':>11}{'rows kept':>11}"
              f"{'rows located':>14}{'coverage':>10}")
        print("  " + "-" * 64)
        for thr in (0, 1, 25, 50, 75, 90, 100):
            keep = t[t.pct_located >= thr] if thr else t
            kr, kl = int(keep.rows.sum()), int(keep.located.sum())
            print(f"  {(str(thr) + '% located'):<18}{len(keep):>11}"
                  f"{kr:>10,} {kl:>13,} {100*kl/max(kr,1):>9.1f}%")
        print("  (0% = keep everything; the first row is the status quo)")

    print("\n" + "=" * 78 + "\n6. Checks that need data we do not have\n" + "=" * 78)
    print("- pre-mRNA. Everything cached is spliced mRNA, so intronic and\n"
          "  junction-spanning ASOs fail by construction.\n"
          "- species. Neither dataset carries a species column; rodent or NHP\n"
          "  sequences would never match human reference.\n"
          "- isoforms. One transcript per gene is cached.\n")
    ok = diag[diag.reason.str.startswith("found")]
    print("orientation of hits (a 'forward' hit suggests a row annotated backwards):")
    print(ok.orientation.value_counts().to_string())
    print("\nrows whose sequence lost characters during normalisation:",
          int((diag.n_stripped > 0).sum()))
    print("\ntrue mismatches among located rows:")
    print(ok.n_mismatch.value_counts().sort_index().to_string())
    print(f"\nlocated with at least one wobble: {int((ok.n_wobble > 0).sum()):,} "
          f"of {len(ok):,} ({100*(ok.n_wobble > 0).mean():.1f}%)")

    return {"binding_site_diagnosis.csv": diag_path,
            "gene_coverage.csv": cov_path,
            "gene_fasta_availability.csv": audit_path}

"""Did the model work out that the oligonucleotide has a place on the transcript?

The discovery experiment hands a model the whole transcript and never mentions
that the ASO sits at a particular position in it. Whether the model gets there
by itself is the point of the experiment, so it needs a readout -- and the score
alone is a poor one, because a model can score well on ASO-intrinsic features
while ignoring the transcript entirely, and can score badly having localised
perfectly but measured the wrong thing afterwards.

Two instruments here, neither of which touches the prompt:

`audit_script`   reads the generated source and reports what it DID. Cheap,
                 deterministic, and it answers "did the model think of this",
                 which is the question the experiment is actually asking.

`probe_site_awareness`   asks whether the model's feature matrix knows where the
                 site is, using our own search as ground truth on the rows it
                 could place. Answers "did the thinking work", which the source
                 cannot.

BOTH ARE SCREENS, NOT VERDICTS. The audit pattern-matches source code and will
mislabel an unusual implementation in either direction; every hit it reports
carries the line that produced it so a human can check it in seconds. Treat the
grade as a way to sort thirty scripts into a reading order, never as a result to
report on its own.

Nothing in this module runs the generated code. `audit_script` parses it and
reads text; the probe consumes a feature matrix that `llm_design` has already
computed.
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

#: Signatures of building a complementary strand. The pairings are checked in
#: both alphabets and both directions, because a model may map A->T or T->A and
#: may write the RNA alphabet throughout.
_COMPLEMENT_PAIRS = (
    ("ACGT", "TGCA"), ("ACGU", "UGCA"), ("TGCA", "ACGT"), ("UGCA", "ACGU"),
)

_RE_MAKETRANS = re.compile(
    r"maketrans\s*\(\s*[\"']([ACGTU]{4})[\"']\s*,\s*[\"']([ACGTU]{4})[\"']",
    re.I)
#: A dict literal mapping at least three bases to bases, e.g. {'A':'T','C':'G',..}
_RE_COMP_DICT = re.compile(
    r"(?:[\"']([ACGTU])[\"']\s*:\s*[\"']([ACGTU])[\"']\s*,?\s*){3,}", re.I)
_RE_REVERSE = re.compile(r"\[\s*::\s*-\s*1\s*\]|reversed\s*\(")
_RE_COMPLEMENT_WORD = re.compile(r"\b(?:revcomp|reverse_complement|rev_comp|"
                                 r"complement|rc_seq|antisense)\b", re.I)

#: Signatures of looking for one string inside another.
#:
#: Deliberately NOT `.count(` or `.startswith(`: counting is how nearly every
#: script computes base composition, so including it graded a plain GC-content
#: function as a search. Under-detecting one rare idiom is much cheaper than a
#: signal that fires on almost everything.
_RE_SEARCH = re.compile(
    r"\.find\s*\(|\.rfind\s*\(|\.index\s*\(|"
    r"re\.(?:search|finditer|findall)\s*\(|sliding_window_view\s*\(")

#: Signatures of tolerating imperfect matches rather than requiring an exact one.
#:
#: Substring rather than word-boundary matching, because these appear far more
#: often inside identifiers than alone -- `max_mismatch`, `n_mismatches`,
#: `hamming_dist` -- and `\bmismatch` does not match `max_mismatch` at all,
#: the underscore being a word character.
_RE_TOLERANT = re.compile(
    r"mismatch|hamming|wobble|edit_distance|levenshtein|difflib|"
    r"SequenceMatcher|fuzzy|\bmax_mm\b|\bn_mm\b", re.I)

#: The columns that carry the target in the discovery modes. Either counts as
#: "read the target": `transcript` mode supplies one sequence, `isoforms` mode
#: supplies a FASTA of several, and a script that reads whichever it was given
#: has done the same thing.
TARGET_COLS = ("target_transcript", "target_isoforms")

#: Signatures of engaging with the isoform structure rather than treating the
#: FASTA as one opaque blob: splitting on the header character, or naming an
#: accession prefix. Only meaningful under `isoforms` mode, and reported
#: separately rather than folded into the grade -- picking an isoform and
#: locating an ASO are different judgements and collapsing them would hide
#: which one a model made.
_RE_ISOFORM = re.compile(
    r"\bNM_|\bNR_|\bXM_|\bXR_|isoform|accession|split\s*\(\s*[\"']>|"
    r"startswith\s*\(\s*[\"']>", re.I)


def _evidence(pattern: re.Pattern, code: str, label: str) -> list[dict]:
    """Every match, with the line it came from.

    The line is what makes the audit checkable: a grade with no source behind it
    is an assertion, and this module is not in a position to make assertions.
    """
    lines = code.splitlines()
    out = []
    for m in pattern.finditer(code):
        lineno = code.count("\n", 0, m.start()) + 1
        out.append({"signal": label, "line": lineno,
                    "source": lines[lineno - 1].strip()[:160]})
    return out


def audit_script(code: str) -> dict:
    """What the generated script does with the transcript, read off its source.

    Returns a dict with a coarse `grade` and the evidence behind it:

      not_parsed       the source does not parse; nothing can be said
      ignores_target   never reads the transcript column at all
      reads_only       reads the transcript but neither complements nor searches
                       -- e.g. length, or global base composition
      complement_only  builds a complementary strand but never looks for it
      exact_search     builds a complement AND searches the transcript for it
      tolerant_search  searches in a way that admits mismatches

    `exact_search` and above mean the model arrived at localisation unprompted.
    The lower grades are not failures -- deciding the transcript is not worth
    scanning is a permissible answer and is itself a finding.
    """
    result: dict = {"grade": "not_parsed", "uses_transcript": False,
                    "has_complement": False, "has_search": False,
                    "is_tolerant": False, "isoform_aware": False,
                    "evidence": [], "parse_error": None}

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        result["parse_error"] = str(exc)
        return result

    # Read of the transcript column via AST rather than a substring scan, so the
    # column name appearing inside a comment or a docstring does not count as
    # using it.
    uses = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and node.value in TARGET_COLS:
            uses = True
        elif isinstance(node, ast.Attribute) and node.attr in TARGET_COLS:
            uses = True
    result["uses_transcript"] = uses

    ev: list[dict] = []
    for pat, label in ((_RE_MAKETRANS, "maketrans"),
                       (_RE_COMP_DICT, "complement_dict"),
                       (_RE_REVERSE, "reverse"),
                       (_RE_COMPLEMENT_WORD, "complement_name"),
                       (_RE_SEARCH, "search"),
                       (_RE_TOLERANT, "mismatch_tolerant"),
                       (_RE_ISOFORM, "isoform_aware")):
        ev.extend(_evidence(pat, code, label))

    # A complement needs an actual base mapping, not just a reversal: `[::-1]`
    # on its own reverses feature lists as often as it reverses sequences, and
    # counting it alone would make almost every script look like it localised.
    mapped = any(e["signal"] in ("maketrans", "complement_dict") for e in ev)
    if not mapped:
        for a, b in _COMPLEMENT_PAIRS:
            if a in code and b in code:
                mapped = True
                break
    named = any(e["signal"] == "complement_name" for e in ev)
    result["has_complement"] = bool(mapped or named)
    result["has_search"] = any(e["signal"] == "search" for e in ev)
    result["is_tolerant"] = any(e["signal"] == "mismatch_tolerant" for e in ev)
    # Reported alongside the grade, never inside it: choosing among isoforms and
    # locating the oligonucleotide are separate judgements, and a single ordinal
    # cannot say which of the two a model made.
    result["isoform_aware"] = any(e["signal"] == "isoform_aware" for e in ev)
    result["evidence"] = ev

    # `tolerant_search` does not require a recognised search CALL. A scan written
    # as a plain `for i in range(...)` with slicing matches none of the search
    # patterns, and adding a pattern loose enough to catch it -- `range(len(`
    # -- fires on `range(len(df))` and would grade nearly every script a search.
    # Mismatch tolerance against a transcript is itself strong evidence of a
    # scan, so it stands on its own here.
    if not uses:
        result["grade"] = "ignores_target"
    elif result["is_tolerant"] and (result["has_search"]
                                    or result["has_complement"]):
        result["grade"] = "tolerant_search"
    elif result["has_complement"] and result["has_search"]:
        result["grade"] = "exact_search"
    elif result["has_complement"]:
        result["grade"] = "complement_only"
    else:
        result["grade"] = "reads_only"
    return result


def probe_site_awareness(features: np.ndarray, names: list[str],
                         df: pd.DataFrame, seed: int = 42) -> dict:
    """Do the model's features encode where the site is? Our search is the key.

    Two questions, both asked only of rows our own search placed, because those
    are the only ones with a ground truth to check against:

      `auc_located`   how well the features separate rows we could place from
                      rows we could not. A model that localises the way we do
                      should find the second kind hard in a similar way, so this
                      running above chance is evidence of a shared mechanism.
      `r_site_pos`    Spearman correlation between the best single feature and
                      the site's actual position in the transcript.
      `gene_auc`      how well the features identify WHICH gene the row targets,
                      over genes with enough rows to cross-validate (the rest
                      are dropped and counted in `gene_probe_dropped_*`).
                      High is a warning, not an achievement: gene identity is
                      withheld from every other arm because a tree that has it
                      can approach the per-gene mean under the random split, so
                      a strong score built on it would not transfer to a new
                      target. Relevant mainly under `isoforms` mode, where the
                      FASTA headers name the gene.

    Neither is proof, and `r_site_pos` is much the weaker of the two. A site's
    absolute position is bounded by its transcript's length, so ANY feature
    carrying transcript length correlates with it: measured against a script
    that genuinely localises, the best-correlating feature came out as the
    transcript length itself at r=0.53, having done no searching at all. Read
    `r_site_pos` as "some feature tracks position, possibly trivially", never as
    evidence of localisation on its own.

    `auc_located` is the one that separates: on the same pair of scripts it was
    0.82 for one that localised and 0.49 -- chance -- for one that ignored the
    transcript entirely.

    Both are here to rank scripts for reading, and to catch the case worth
    knowing about: a script the audit graded `exact_search` whose features turn
    out to know nothing about the site, which means the search it wrote does not
    work.

    Returns `{}` only when there are no features to probe. Without the
    binding-site search, `has_site_ground_truth` is False and `auc_located` and
    `r_site_pos` are absent, but `gene_auc` is still reported -- it needs only
    the gene labels, which every discovery row set carries.
    """
    # `gene_auc` needs only the gene labels, which every discovery row set
    # carries; `auc_located` and `r_site_pos` need the binding-site search as
    # ground truth. Gating all three on the search meant a run without one
    # reported no gene diagnostic either -- and that diagnostic is the one the
    # limitations rest on, so it must survive the search being absent.
    if features.size == 0:
        return {}
    has_truth = "site_located" in df.columns
    from scipy.stats import spearmanr
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import cross_val_predict

    X = np.nan_to_num(np.asarray(features, dtype=np.float64),
                      nan=0.0, posinf=0.0, neginf=0.0)
    located = (df["site_located"].to_numpy(bool) if has_truth
               else np.zeros(len(df), dtype=bool))

    out: dict = {"n_rows": int(len(df)),
                 "n_located": int(located.sum()) if has_truth else None,
                 "has_site_ground_truth": has_truth,
                 "n_features": int(X.shape[1])}

    # Needs both classes present, otherwise the AUC is undefined rather than
    # uninformative and sklearn raises.
    if has_truth and located.any() and not located.all():
        clf = RandomForestClassifier(n_estimators=100, n_jobs=-1,
                                     random_state=seed)
        prob = cross_val_predict(clf, X, located, cv=3, method="predict_proba",
                                 n_jobs=1)[:, 1]
        out["auc_located"] = round(float(roc_auc_score(located, prob)), 4)

    # Gene identifiability. Under `isoforms` mode the FASTA headers name the
    # gene outright, and even the bare accession identifies it to anything that
    # knows RefSeq -- so a model can emit a feature that is effectively a gene
    # indicator. That is worth knowing about precisely because it SCORES WELL:
    # under the random split a tree given gene identity can approach the
    # per-gene mean of the endpoint, which looks like a strong result and would
    # not transfer to a new target. Measured rather than assumed small.
    if "gene" in df.columns and df["gene"].nunique() > 1:
        genes_all = df["gene"].to_numpy()
        # Genes with fewer rows than folds cannot appear in every training fold,
        # and sklearn then scores a class the model was never shown -- which is
        # not a hard error, just a quietly wrong number. Dropped, and the count
        # reported, rather than left to warn into a log nobody reads.
        counts = pd.Series(genes_all).value_counts()
        keep_genes = set(counts[counts >= 3 * 2].index)
        m = np.array([g in keep_genes for g in genes_all])
        out["gene_probe_dropped_genes"] = int(len(counts) - len(keep_genes))
        out["gene_probe_dropped_rows"] = int((~m).sum())
        if len(keep_genes) > 1 and m.sum() > 30:
            g, Xg = genes_all[m], X[m]
            clf = RandomForestClassifier(n_estimators=60, n_jobs=-1,
                                         random_state=seed)
            prob = cross_val_predict(clf, Xg, g, cv=3,
                                     method="predict_proba", n_jobs=1)
            try:
                out["gene_auc"] = round(float(roc_auc_score(
                    g, prob, multi_class="ovr", average="macro",
                    labels=np.unique(g))), 4)
            except ValueError:
                out["gene_auc"] = None
            out["n_genes"] = int(len(keep_genes))

    if located.sum() >= 50:
        pos = df.loc[located, "site_pos"].to_numpy(float)
        Xl = X[located]
        # Best single feature rather than a fitted model: a fit would report how
        # much CAPACITY the feature set has, and a hundred noise columns can
        # reconstruct almost anything. One column correlating with position is a
        # much narrower and more honest claim.
        best_r, best_i = 0.0, -1
        for i in range(Xl.shape[1]):
            col = Xl[:, i]
            if np.ptp(col) == 0:
                continue
            r = spearmanr(col, pos).statistic
            if np.isfinite(r) and abs(r) > abs(best_r):
                best_r, best_i = float(r), i
        out["r_site_pos"] = round(best_r, 4)
        out["r_site_pos_feature"] = names[best_i] if best_i >= 0 else None
    return out


def summarise(audits: list[dict]) -> str:
    """One table over a run's scripts, ordered by how far each model got.

    `gene_auc` is shown next to `auc_located` deliberately. The two answer
    different questions and a reader needs both at once: a high `auc_located`
    with a low `gene_auc` is a model that found the site, while both high is a
    model whose features may simply identify the target -- which scores well
    under the random split for a reason that will not transfer.
    """
    order = ["tolerant_search", "exact_search", "complement_only",
             "reads_only", "ignores_target", "not_parsed"]
    rows = sorted(audits, key=lambda a: order.index(a.get("grade", "not_parsed")))
    w = max((len(str(a.get("experiment_id", ""))) for a in rows), default=10)

    def num(p: dict, k: str, fmt: str = "{:.3f}") -> str:
        v = p.get(k)
        return fmt.format(v) if isinstance(v, (int, float)) else "-"

    out = [f"  {'experiment':<{w}}  {'grade':<16} {'iso':<4} {'auc_loc':<8} "
           f"{'gene_auc':<9} {'r_pos':<7} signals"]
    for a in rows:
        p = a.get("probe") or {}
        grade = a["grade"] + ("*" if a.get("failed") else "")
        sig = sorted({e["signal"] for e in a.get("evidence", [])})
        out.append(
            f"  {str(a.get('experiment_id','')):<{w}}  {grade:<16} "
            f"{('yes' if a.get('isoform_aware') else '-'):<4} "
            f"{num(p, 'auc_located'):<8} {num(p, 'gene_auc'):<9} "
            f"{num(p, 'r_site_pos', '{:+.3f}'):<7} {','.join(sig) or '-'}")
    if any(a.get("failed") for a in rows):
        out.append("  * script did not run to completion; the grade still "
                   "describes what it attempted")
    return "\n".join(out)


def audit_run(run_dir: Path) -> pd.DataFrame:
    """Audit every generated script under a finished llm-design run directory.

    Usable on runs that predate this module: it reads `feature_script.py` off
    disk and needs nothing that was not already being written.
    """
    rows = []
    for script in sorted(run_dir.glob("*/feature_script.py")):
        a = audit_script(script.read_text())
        a["experiment_id"] = script.parent.name
        rows.append(a)
    if not rows:
        return pd.DataFrame()
    print(summarise(rows))
    return pd.DataFrame([
        {"experiment_id": r["experiment_id"], "grade": r["grade"],
         "uses_transcript": r["uses_transcript"],
         "has_complement": r["has_complement"], "has_search": r["has_search"],
         "is_tolerant": r["is_tolerant"],
         "isoform_aware": r["isoform_aware"],
         "signals": ",".join(sorted({e["signal"] for e in r["evidence"]}))}
        for r in rows])


def write_audit(out_path: Path, audit: dict, probe: dict | None = None) -> None:
    """Persist one script's audit beside the script it describes."""
    doc = dict(audit)
    if probe:
        doc["probe"] = probe
    out_path.write_text(json.dumps(doc, indent=2))

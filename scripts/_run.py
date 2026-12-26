"""Shared machinery for the OligoBench batch scripts.

The experiments themselves live in `oligobench`. This module is only
the harness around a run: a timestamped directory, a full console transcript,
and a record of exactly which code and configuration produced it.
"""
from __future__ import annotations

import hashlib
import json
import platform
import re
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from fnmatch import fnmatch
from pathlib import Path


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for p in (here, *here.parents):
        if (p / "pyproject.toml").exists():
            return p
    raise RuntimeError("could not locate the repo root (no pyproject.toml above "
                       f"{here})")


ROOT = repo_root()
RESULTS = ROOT / "results" / "oligobench"


# ---------------------------------------------------------------------------
# Run directory
# ---------------------------------------------------------------------------

class _Tee:
    """Write to the terminal and the transcript at once."""

    def __init__(self, *streams):
        self._streams = streams

    def write(self, data):
        for s in self._streams:
            s.write(data)
            s.flush()
        return len(data)

    def flush(self):
        for s in self._streams:
            s.flush()

    def isatty(self):
        return False


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                              text=True, timeout=10).stdout.strip() or None
    except Exception:
        return None


def _code_hash() -> str:
    """One hash over the experiment package, so a run identifies its own code."""
    pkg = ROOT / "src" / "oligobench"
    h = hashlib.sha256()
    sources = [*pkg.rglob("*.py"), *pkg.glob("prompts/*/*.md")]
    for f in sorted(sources):
        h.update(f.relative_to(pkg).as_posix().encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def _versions() -> dict[str, str]:
    from importlib.metadata import PackageNotFoundError, version
    out = {}
    for pkg in ("oligobench", "medicalsphere-hopper", "anthropic", "openai",
                "google-genai", "numpy", "pandas", "scipy", "scikit-learn",
                "xgboost", "catboost", "torch", "lightning", "ViennaRNA"):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            pass
    return out


#: Every run directory is named this way, by the one function that makes them.
STAMP_FORMAT = "%Y-%m-%d_%H%M%S"
STAMP_GLOB = "20[0-9][0-9]-[0-1][0-9]-[0-3][0-9]_[0-9][0-9][0-9][0-9][0-9][0-9]*"


def run_label(stage: str, config: dict) -> str:
    """Describe the run independently of the CLI stage used to launch it."""
    datasets = config.get("datasets", [])
    models = config.get("models", [])
    if isinstance(models, dict):
        models = [m for ds in datasets for m in models.get(ds, [])]
    predictors = list(dict.fromkeys(m.removesuffix("Model") for m in models))

    kind = config.get("spec", stage)
    designers = []
    if stage == "llm_design":
        if config.get("baselines_only"):
            kind = "baseline"
        else:
            kind = "design+baseline" if config.get("with_baseline") else "design"
            if config.get("dry_run"):
                kind = "dry-run"
            designers = [spec["model"] for spec in config.get("llms", [])]
    elif stage == "binding_site":
        kind = "binding-site"

    # Datasets and the evaluation protocol live in run.json. Keep the
    # distinguishing model in the name and summarize large sweeps.
    names = designers or predictors
    model = names[0][:36] if names else ""
    if len(names) > 1:
        model += f"+{len(names) - 1}"
    modality = config.get("modality")
    if modality and kind.endswith(f"-{modality}"):
        kind = kind.removesuffix(f"-{modality}")
    parts = [kind[:40], modality, model]
    label = "__".join(part for part in parts if part)
    return re.sub(r"[^a-zA-Z0-9_.+-]+", "-", label)


def run_records():
    """Yield (stage, directory, metadata) for flat and legacy nested runs."""
    if not RESULTS.is_dir():
        return
    for entry in RESULTS.iterdir():
        if not entry.is_dir():
            continue
        flat = fnmatch(entry.name, STAMP_GLOB)
        for d in ([entry] if flat else entry.glob(STAMP_GLOB)):
            if not d.is_dir():
                continue
            try:
                record = json.loads((d / "run.json").read_text())
            except (OSError, ValueError):
                record = {}
            stage = record.get("stage", "unknown") if flat else entry.name
            yield stage, d, record


def list_runs(stage: str) -> list[tuple[Path, str]]:
    """Return the stage's runs by timestamp across both layouts."""
    runs = [(d, record.get("status", "unknown"))
            for name, d, record in run_records() if name == stage]
    return sorted(runs, key=lambda run: run[0].name)


def newest_run(stage: str, require_ok: bool = True) -> Path | None:
    """The most recent run of a stage, skipping ones that did not finish.

    Replaces the old `latest` symlink. Nothing extra is written to disk: the
    directory names already carry the ordering, and `run.json` already carries
    the outcome, so the answer is derived when it is needed rather than
    maintained as a second source of truth that can point at the wrong run.

    Failed and half-finished runs are skipped, so a crash never silently
    becomes the input to the next stage. Callers print what they resolved.
    """
    runs = list_runs(stage)
    if require_ok:
        runs = [(d, st) for d, st in runs if st == "ok"]
    return runs[-1][0] if runs else None


@contextmanager
def run_dir(stage: str, config: dict | None = None):
    """A timestamped directory, a tee'd transcript, and a provenance record.

    Yields the directory. `run.json` is written on entry with everything known
    up front and rewritten on exit with the outcome, so a crashed run still
    leaves a record of what it was.
    """
    stamp = datetime.now().strftime(STAMP_FORMAT)
    name = f"{stamp}__{run_label(stage, config or {})}"
    d = RESULTS / name
    # Two invocations with the same settings can start within one second.
    attempt = 1
    while True:
        try:
            d.mkdir(parents=True)
            break
        except FileExistsError:
            attempt += 1
            d = RESULTS / f"{name}__{attempt:03d}"

    record = {
        "stage": stage,
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "run_dir": str(d.relative_to(ROOT)),
        # Hash the experiment package so a result traces to the exact code
        # that produced it, even when the tree is dirty and the commit does not
        # identify it.
        "code_sha256": _code_hash(),
        "argv": sys.argv,
        "config": config or {},
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": _versions(),
        # Folds are seeded (config.RANDOM_SEED); the model fits are NOT --
        # RandomForestModel and XGBoostModel never set random_state, so
        # repeating a run reproduces the folds but not the fit exactly.
        # Observed spread on a repeated arm: ~0.001 pooled Pearson.
        "deterministic_folds": True,
        "deterministic_model_fit": False,
        "status": "running",
    }
    (d / "run.json").write_text(json.dumps(record, indent=2))

    log = (d / "console.log").open("w")
    real_out, real_err = sys.stdout, sys.stderr
    sys.stdout = _Tee(real_out, log)
    sys.stderr = _Tee(real_err, log)
    t0 = time.time()
    print(f"OligoBench | {d.name}")
    if record["git_dirty"]:
        print("NOTE: working tree is dirty -- this run is not reproducible from "
              "the recorded commit alone.")
    print()
    try:
        yield d
        record["status"] = "ok"
    except BaseException as exc:                       # noqa: BLE001
        record["status"] = "failed"
        record["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        record["finished_at"] = datetime.now().isoformat(timespec="seconds")
        record["elapsed_s"] = round(time.time() - t0, 1)
        print(f"\n{record['status'].upper()} in {record['elapsed_s']}s "
              f"-> {d}")
        sys.stdout, sys.stderr = real_out, real_err
        log.close()
        (d / "run.json").write_text(json.dumps(record, indent=2))


def snapshot(paths: dict[str, Path], dest: Path) -> None:
    """Report the artifacts a stage produced, for the transcript."""
    print("\nartifacts:")
    for name, src in paths.items():
        if src.exists():
            print(f"  {name:38s} {src.stat().st_size:>10,} B")
        else:
            print(f"  {name:38s} MISSING ({src})")

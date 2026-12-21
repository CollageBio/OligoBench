"""ExperimentManager — create, track, and persist experiment artifacts on disk."""

from __future__ import annotations

import json
import os
import re
import signal
import threading
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


class FeatureScriptTimeout(TimeoutError):
    """A generated `compute_features` exceeded its wall-clock budget.

    Its own type so a caller can tell it apart from the script raising: a
    timeout is a statement about the algorithm the model chose, and it belongs
    in the results as such rather than lumped in with a NameError.
    """


@contextmanager
def _time_limit(seconds: int | None):
    """Raise `FeatureScriptTimeout` if the block runs longer than `seconds`.

    SIGALRM, which interrupts the running Python code wherever it has got to.
    That is the point -- the runaway case this exists for is a per-position scan
    of a several-hundred-kilobase transcript, which is a tight loop inside the
    generated script and would ignore any cooperative cancellation.

    Silently inactive when there is no limit, when the platform has no SIGALRM
    (Windows), or off the main thread, where signal handlers cannot be
    installed. Inactive means the previous behaviour -- run to completion --
    rather than a failure, since a missing safety net should not stop the work.
    """
    if (seconds is None or seconds <= 0 or not hasattr(signal, "SIGALRM")
            or threading.current_thread() is not threading.main_thread()):
        yield
        return

    def _fire(signum, frame):
        raise FeatureScriptTimeout(
            f"compute_features did not finish within {seconds}s. This is "
            f"recorded as a failed experiment, not a harness fault: the script "
            f"the model wrote does not scale to this dataset.")

    prev = signal.signal(signal.SIGALRM, _fire)
    signal.alarm(int(seconds))
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, prev)


def _repo_root() -> Path | None:
    """Walk up from cwd until we find pyproject.toml or .git, then return that dir."""
    current = Path.cwd()
    for parent in [current, *current.parents]:
        if (parent / "pyproject.toml").exists() or (parent / ".git").exists():
            return parent
    return None


def _default_base_dir() -> Path:
    env = os.environ.get("OLIGOBENCH_EXPERIMENTS_DIR")
    if env:
        return Path(env)
    root = _repo_root()
    return (root / "experiments") if root else (Path.cwd() / "experiments")


def _slugify(text: str) -> str:
    """Convert free-form text to a filesystem-safe slug."""
    slug = text.lower().strip()
    slug = re.sub(r"[^\w\s-]", "", slug)
    slug = re.sub(r"[\s_-]+", "_", slug)
    return slug[:60]


class ExperimentManager:
    """Create and manage experiment folders on disk.

    Each experiment gets a unique folder under ``base_dir`` containing:

    - ``config.json``      — metadata (name, dataset, prompt, LLM used, timestamps)
    - ``feature_script.py`` — LLM-generated (or user-provided) ``compute_features`` script
    - ``features.npz``     — feature matrix and ordered feature names
    - ``results.json``     — CV results saved by :func:`save_results`

    The class is intentionally generic — ``experiment_type`` is just a metadata
    field; the same pattern works for hyperparameter sweeps, ablations, etc.

    Usage::

        mgr = ExperimentManager()
        eid = mgr.create("gc_features", "GC-based features for siRNA", "OpenASO")
        mgr.save_feature_script(eid, script_code)
        features, names = mgr.run_feature_script(eid, df)
        mgr.save_results(eid, results)
    """

    def __init__(self, base_dir: str | Path | None = None) -> None:
        self.base_dir = Path(base_dir) if base_dir else _default_base_dir()

    # ------------------------------------------------------------------
    # Experiment lifecycle
    # ------------------------------------------------------------------

    def create(
        self,
        name: str,
        description: str,
        dataset_name: str,
        experiment_type: str = "llm_feature_extraction",
        prompt: str = "",
        llm_provider: str = "",
        llm_model: str = "",
        experiment_id: str | None = None,
        agent: str = "",
    ) -> str:
        """Create the experiment folder and write ``config.json``.

        Validates that ``experiment_type`` is registered before creating anything.

        Args:
            experiment_id: Pre-computed ID (used by the plan/run system so the
                           folder name encodes agent + model + timestamp).
                           Auto-generated as ``{slug}_{YYYYMMDD_HHMMSS}`` when None.
            agent:         Agent identifier recorded in config (e.g. "claude-code").

        Returns the experiment_id.
        """
        from oligobench.harness.types import EXPERIMENT_TYPE_REGISTRY

        if experiment_type not in EXPERIMENT_TYPE_REGISTRY:
            available = list(EXPERIMENT_TYPE_REGISTRY)
            raise ValueError(
                f"Unknown experiment_type '{experiment_type}'. "
                f"Available: {available}"
            )

        if experiment_id is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            experiment_id = f"{_slugify(name)}_{timestamp}"
        exp_dir = self.base_dir / experiment_id
        exp_dir.mkdir(parents=True, exist_ok=True)

        config = {
            "experiment_id": experiment_id,
            "name": name,
            "description": description,
            "experiment_type": experiment_type,
            "dataset_name": dataset_name,
            "prompt": prompt,
            "agent": agent,
            "llm_provider": llm_provider,
            "llm_model": llm_model,
            "created_at": datetime.now().isoformat(),
            "status": "created",
        }
        (exp_dir / "config.json").write_text(json.dumps(config, indent=2))
        return experiment_id

    # ------------------------------------------------------------------
    # Feature script
    # ------------------------------------------------------------------

    def save_feature_script(
        self,
        experiment_id: str,
        script_code: str,
        feature_description: str = "",
    ) -> Path:
        """Write the feature script to disk and update config status."""
        exp_dir = self._exp_dir(experiment_id)
        script_path = exp_dir / "feature_script.py"

        header = (
            f"# Feature script for experiment: {experiment_id}\n"
            f"# Generated: {datetime.now().isoformat()}\n"
        )
        if feature_description:
            header += f"# Description: {feature_description}\n"
        header += "\n"

        script_path.write_text(header + script_code)
        self._update_config(experiment_id, {"status": "script_saved", "feature_description": feature_description})
        return script_path

    def run_feature_script(
        self,
        experiment_id: str,
        df: pd.DataFrame,
        timeout: int | None = None,
    ) -> tuple[np.ndarray, list[str]]:
        """Execute the saved feature script on ``df`` and persist results.

        Calls ``compute_features(df)`` defined in the script.
        Saves the matrix and names together in ``features.npz``.

        Args:
            timeout: wall-clock budget in seconds, or None for no limit (the
                default, so every pre-existing caller behaves exactly as before).
                Needed once a model is handed whole transcripts rather than a
                fixed-width window: a plain per-position scan of several hundred
                kilobases per row does not finish, and without a limit the run
                hangs instead of recording that.

        Raises:
            FeatureScriptTimeout: the script exceeded ``timeout``.

        Returns:
            features: np.ndarray of shape (n_samples, n_features), float32
            feature_names: list of feature name strings
        """
        script_path = self._exp_dir(experiment_id) / "feature_script.py"
        if not script_path.exists():
            raise FileNotFoundError(
                f"No feature script found for experiment '{experiment_id}'. "
                "Call save_feature_script() first."
            )

        namespace: dict[str, Any] = {"pd": pd, "np": np}
        exec(script_path.read_text(), namespace)  # noqa: S102

        if "compute_features" not in namespace:
            raise ValueError(
                "Feature script must define a top-level function: "
                "compute_features(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]"
            )

        with _time_limit(timeout):
            result = namespace["compute_features"](df)

        # Coerce common mis-returns before hard validation
        if isinstance(result, list) and len(result) == 2:
            result = tuple(result)
        if not (isinstance(result, tuple) and len(result) == 2):
            raise ValueError(
                "compute_features must return a 2-tuple: (np.ndarray, list[str]). "
                f"Got {type(result).__name__}"
                + (f" of length {len(result)}" if hasattr(result, "__len__") else "")
            )

        features, feature_names = result

        # Coerce feature_names: LLMs sometimes return a numpy array of strings
        if hasattr(feature_names, "tolist"):
            feature_names = feature_names.tolist()
        feature_names = [str(n) for n in feature_names]
        feature_names = list(feature_names)

        # Coerce features to 2-D float32 array.
        # LLMs sometimes return a list of per-row lists with inconsistent lengths
        # (e.g. rows with empty mrna_context_window get fewer features).
        # Detect inhomogeneous output and pad shorter rows with zeros.
        if not isinstance(features, np.ndarray):
            try:
                features = np.asarray(features, dtype=np.float32)
            except ValueError:
                # inhomogeneous shape — pad each row to the max length
                rows = [np.asarray(r, dtype=np.float32).ravel() for r in features]
                max_len = max(len(r) for r in rows)
                padded = np.zeros((len(rows), max_len), dtype=np.float32)
                for i, r in enumerate(rows):
                    padded[i, : len(r)] = r
                features = padded
        else:
            features = features.astype(np.float32)

        # Ensure 2-D
        if features.ndim == 1:
            features = features.reshape(-1, 1)

        # Replace inf/nan with 0.0 — LLM scripts sometimes divide by zero
        # for empty-context rows
        if not np.all(np.isfinite(features)):
            n_bad = np.sum(~np.isfinite(features))
            import warnings as _warnings
            _warnings.warn(
                f"run_feature_script: replaced {n_bad} inf/nan value(s) with 0.0",
                RuntimeWarning, stacklevel=2,
            )
            features = np.where(np.isfinite(features), features, 0.0).astype(np.float32)

        if features.ndim != 2:
            raise ValueError(
                f"compute_features returned array with {features.ndim} dims; expected 2 (n_samples, n_features)"
            )
        if features.shape[0] != len(df):
            raise ValueError(
                f"Feature array has {features.shape[0]} rows but DataFrame has {len(df)} rows"
            )
        if len(feature_names) != features.shape[1]:
            raise ValueError(
                f"feature_names length ({len(feature_names)}) != n_features ({features.shape[1]})"
            )

        self.save_features(experiment_id, features, feature_names)
        return features, feature_names

    # ------------------------------------------------------------------
    # Persistence helpers
    # ------------------------------------------------------------------

    def save_features(
        self,
        experiment_id: str,
        features: np.ndarray,
        feature_names: list[str],
    ) -> None:
        """Persist feature matrix and names together in a single .npz file.

        ``features.npz`` contains two arrays:
        - ``features``      — float32 matrix, shape (n_samples, n_features)
        - ``feature_names`` — str array of length n_features
        """
        exp_dir = self._exp_dir(experiment_id)
        np.savez_compressed(
            exp_dir / "features.npz",
            features=features,
            feature_names=np.array(feature_names),
        )
        self._update_config(
            experiment_id,
            {
                "status": "features_computed",
                "n_samples": int(features.shape[0]),
                "n_features": int(features.shape[1]),
            },
        )

    def load_features(self, experiment_id: str) -> tuple[np.ndarray, list[str]]:
        """Load persisted feature matrix and names from disk.

        Supports both the current ``.npz`` format and legacy ``.npy`` + ``.json``.
        """
        exp_dir = self._exp_dir(experiment_id)
        npz_path = exp_dir / "features.npz"
        npy_path = exp_dir / "features.npy"

        if npz_path.exists():
            with np.load(npz_path, allow_pickle=False) as data:
                features = data["features"]
                feature_names = data["feature_names"].tolist()
        elif npy_path.exists():
            # Legacy fallback
            features = np.load(npy_path)
            names_path = exp_dir / "feature_names.json"
            feature_names = json.loads(names_path.read_text()) if names_path.exists() else []
        else:
            raise FileNotFoundError(
                f"No features found for experiment '{experiment_id}'. "
                "Run run_feature_script() first."
            )
        return features, feature_names

    def save_results(self, experiment_id: str, results: dict) -> None:
        """Persist experiment results (CV scores, model info, etc.) to ``results.json``."""
        exp_dir = self._exp_dir(experiment_id)
        (exp_dir / "results.json").write_text(json.dumps(results, indent=2, default=str))
        self._update_config(experiment_id, {"status": "completed"})

    # ------------------------------------------------------------------
    # Listing & info
    # ------------------------------------------------------------------

    def list_experiments(self) -> list[dict]:
        """Return a list of config dicts for all experiments, newest first."""
        if not self.base_dir.exists():
            return []
        configs = []
        for exp_dir in sorted(self.base_dir.iterdir(), reverse=True):
            config_path = exp_dir / "config.json"
            if config_path.exists():
                try:
                    configs.append(json.loads(config_path.read_text()))
                except json.JSONDecodeError:
                    pass
        return configs

    def get_info(self, experiment_id: str) -> dict:
        """Return full experiment info: config + file status + results if available."""
        exp_dir = self._exp_dir(experiment_id)
        config = json.loads((exp_dir / "config.json").read_text())

        info: dict[str, Any] = {"config": config, "files": {}}
        for fname in ("feature_script.py", "features.npz", "feature_names.json", "results.json", "experiment.ipynb"):
            info["files"][fname] = (exp_dir / fname).exists()

        if (exp_dir / "results.json").exists():
            info["results"] = json.loads((exp_dir / "results.json").read_text())

        if info["files"]["features.npz"]:
            # Read only the names, without unpacking the feature matrix.
            with np.load(exp_dir / "features.npz", allow_pickle=False) as data:
                info["feature_names"] = data["feature_names"].tolist()
        elif info["files"]["feature_names.json"]:
            names_path = exp_dir / "feature_names.json"
            info["feature_names"] = json.loads(names_path.read_text())
        if "feature_names" in info:
            info["n_features"] = len(info["feature_names"])

        return info

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _exp_dir(self, experiment_id: str) -> Path:
        exp_dir = self.base_dir / experiment_id
        if not exp_dir.exists():
            raise FileNotFoundError(
                f"Experiment '{experiment_id}' not found in {self.base_dir}. "
                "Call create() first."
            )
        return exp_dir

    def _update_config(self, experiment_id: str, updates: dict) -> None:
        config_path = self._exp_dir(experiment_id) / "config.json"
        config = json.loads(config_path.read_text())
        config.update(updates)
        config["updated_at"] = datetime.now().isoformat()
        config_path.write_text(json.dumps(config, indent=2))

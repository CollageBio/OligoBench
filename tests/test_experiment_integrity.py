"""Regression tests for the Track A LLM-feature-design pipeline.

Each test here pins a defect that was silent in production: the run completed,
produced numbers, and those numbers were wrong. Assert on values, not on
"it didn't raise".
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from oligobench.harness.llm_designer import (
    _build_dry_run_frame,
    _extract_and_validate,
)
from oligobench.harness.runner import run_cv


# A feature script of exactly the shape the prompts invite: it reads the
# column the prompt promises. The prompts name `aso_sequence_5_to_3`, so a
# faithful LLM writes this — and it must not pass validation against a frame
# that lacks the column.
SCRIPT_USING_PROMISED_COLUMN = """
import numpy as np
import pandas as pd

def compute_features(df):
    seqs = df["aso_sequence_5_to_3"].fillna("").astype(str)
    gc = np.array([(s.count("G") + s.count("C")) / len(s) if len(s) else 0.0 for s in seqs])
    return gc.reshape(-1, 1).astype(np.float32), ["aso_gc"]
"""

SCRIPT_DROPPING_EMPTY_ROWS = """
import numpy as np
import pandas as pd

def compute_features(df):
    kept = df[df["mrna_context_window"].astype(str).str.len() > 0]
    gc = np.array([0.5] * len(kept))
    return gc.reshape(-1, 1).astype(np.float32), ["ctx_gc"]
"""


def _real_like_frame(with_aso_col: bool) -> pd.DataFrame:
    """A frame with the column set OligoGym actually produces."""
    df = pd.DataFrame({
        "x": ["RNA1{d(G)[sp].d(C)[sp]}", "RNA1{d(A)[sp].d(T)[sp]}"],
        "y": [50.0, 30.0],
        "targets": ["GNA11", "KRAS"],
        "fasta": ["GCAGATATTTCAATATACAG", "ATCGATCGATCGATCGATCG"],
        "smiles": ["CCO", "CCC"],
        "mrna_context_window": ["AUGAUUAAAAGAAACAUUUCUUGCUU", ""],
        "binding_site_found": [True, False],
    })
    if with_aso_col:
        df["aso_sequence_5_to_3"] = ["GCAGATATTTCAATATACAG", "ATCGATCGATCGATCGATCG"]
    return df


class TestDryRunValidation:
    def test_missing_column_is_caught_when_validating_on_real_rows(self):
        """The promised column is absent -> the script must be rejected.

        This is the defect that made every ASO-sequence feature meaningless:
        validation passed against a synthetic frame that had the column, then
        the real frame did not, and the generated fallbacks quietly produced
        zeros (or read the SMILES string instead).
        """
        with pytest.raises(ValueError, match="aso_sequence_5_to_3"):
            _extract_and_validate(
                SCRIPT_USING_PROMISED_COLUMN,
                sample_df=_real_like_frame(with_aso_col=False),
            )

    def test_same_script_passes_once_the_column_is_present(self):
        # feature_notes=False because this test pins the COLUMN check, and the
        # fixture script predates FEATURE_NOTES becoming part of the contract.
        # Left on, the notes check fires first and the test passes or fails for
        # a reason that has nothing to do with what it is pinning.
        code = _extract_and_validate(
            SCRIPT_USING_PROMISED_COLUMN,
            sample_df=_real_like_frame(with_aso_col=True),
            feature_notes=False,
        )
        assert "compute_features" in code

    def test_row_dropping_script_is_rejected(self):
        """Dropping unhandled rows misaligns features against labels."""
        with pytest.raises(ValueError, match="expected"):
            _extract_and_validate(
                SCRIPT_DROPPING_EMPTY_ROWS,
                sample_df=_real_like_frame(with_aso_col=True),
            )

    def test_dry_run_frame_always_exercises_the_empty_context_path(self):
        # Both rows have a context window; the builder must still manufacture
        # an empty one, because that is the path that breaks feature scripts.
        df = _real_like_frame(with_aso_col=True)
        df.loc[:, "mrna_context_window"] = ["AUGC", "AUGG"]
        frame = _build_dry_run_frame(df.iloc[[0]])
        lengths = [len(str(v)) for v in frame["mrna_context_window"]]
        assert 0 in lengths, f"no empty-context row in dry-run frame: {lengths}"

    def test_dry_run_frame_prefers_real_columns_over_synthetic(self):
        frame = _build_dry_run_frame(_real_like_frame(with_aso_col=False))
        assert "aso_sequence_5_to_3" not in frame.columns
        assert "fasta" in frame.columns


class TestBindingSiteEmitsSequence:
    def test_finder_emits_the_sequence_it_searched_for(self):
        """Downstream feature scripts must read the same sequence that was searched."""
        from oligobench.genomics.binding_site import BindingSiteFinder

        df = pd.DataFrame({
            "fasta": ["GATGGACTCCAGAGTCAT", ""],
            "targets": ["NOSUCHGENE", "NOSUCHGENE"],
        })
        out = BindingSiteFinder(auto_download=False).find_batch(
            df, aso_col="aso_sequence_5_to_3", gene_col="targets"
        )
        assert "aso_sequence_5_to_3" in out.columns
        assert len(out) == len(df)
        assert out["aso_sequence_5_to_3"].iloc[0] == "GATGGACTCCAGAGTCAT"
        # Unresolvable rows stay in the frame with an empty sequence.
        assert out["aso_sequence_5_to_3"].iloc[1] == ""


class TestGroupedCV:
    def test_groups_keep_duplicate_compounds_out_of_both_sides(self):
        rng = np.random.default_rng(0)
        # 20 compounds, each measured 5 times.
        groups = np.repeat(np.arange(20), 5)
        X = rng.normal(size=(100, 4)).astype(np.float32)
        y = rng.normal(size=100)

        res = run_cv(X, y, model_type="LinearModel", n_folds=5, groups=groups)
        assert res["grouped"] is True
        assert res["n_folds"] == 5

        ungrouped = run_cv(X, y, model_type="LinearModel", n_folds=5)
        assert ungrouped["grouped"] is False

    def test_groups_length_mismatch_is_an_error(self):
        X = np.zeros((10, 3), dtype=np.float32)
        y = np.zeros(10)
        with pytest.raises(ValueError, match="groups has"):
            run_cv(X, y, model_type="LinearModel", n_folds=2, groups=np.zeros(9))

    def test_too_few_groups_is_an_error(self):
        X = np.zeros((10, 3), dtype=np.float32)
        y = np.zeros(10)
        with pytest.raises(ValueError, match="group-disjoint"):
            run_cv(X, y, model_type="LinearModel", n_folds=5, groups=np.repeat([0, 1], 5))


class TestRunDiscovery:
    """A run that finished must be findable by the stage that reads it."""

    @staticmethod
    def _run_helpers():
        """`scripts/_run.py`, loaded by path -- scripts/ is not a package."""
        import importlib.util
        import sys
        from pathlib import Path
        path = Path(__file__).resolve().parents[1] / "scripts" / "_run.py"
        spec = importlib.util.spec_from_file_location("_run_helpers", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["_run_helpers"] = mod
        spec.loader.exec_module(mod)
        return mod

    def test_the_glob_matches_a_run_directory_that_carries_a_suffix(self):
        """`report` could never find an llm-design run.

        `run_dir` appends `__<suffix>` to name what varies between runs of a
        stage, and llm-design always passes one (the model tag). A glob
        anchored to the bare timestamp therefore matched none of its runs, so
        `newest_run` reported that no completed run existed while the
        directory sat right there -- a silent defect: both commands exited 0.
        """
        from fnmatch import fnmatch
        glob = self._run_helpers().STAMP_GLOB
        assert fnmatch("2026-12-20_154531__claude-opus-5", glob)
        assert fnmatch("2026-12-20_154531", glob)
        # Still anchored: it is a timestamp, not any directory at all.
        assert not fnmatch("latest", glob)
        assert not fnmatch("claude-opus-5", glob)

    def test_newest_run_finds_a_suffixed_run_and_skips_an_unfinished_one(
            self, tmp_path, monkeypatch):
        import json
        mod = self._run_helpers()
        monkeypatch.setattr(mod, "RESULTS", tmp_path)
        stage = tmp_path / "llm_design"
        stage.mkdir()
        for name, status in (("2026-12-20_120000__m", "ok"),
                             ("2026-12-20_130000__m", "failed")):
            d = stage / name
            d.mkdir()
            (d / "run.json").write_text(json.dumps({"status": status}))
        # The newest is the failed one; the newest *usable* is the older.
        assert mod.newest_run("llm_design").name == "2026-12-20_120000__m"

    def test_baselines_use_predictor_and_modality_without_designer(self):
        from oligobench import config as C
        from oligobench.llm_design import predictors_for

        mod = self._run_helpers()
        cfg = {"baselines_only": True, "llms": [{"model": "unused-designer"}],
               "modality": "sirna", "datasets": C.SIRNA_DATASETS,
               "models": predictors_for(C.SIRNA_DATASETS),
               "row_set": "full", "split": "oligogym-random"}
        assert mod.run_label("llm_design", cfg) == "baseline__sirna__RandomForest"
        cfg.update(modality="aso", datasets=C.DATASETS, models=["XGBoostModel"])
        assert mod.run_label("llm_design", cfg) == "baseline__aso__XGBoost"

    def test_labels_only_include_selected_predictors_and_safe_names(self):
        mod = self._run_helpers()
        cfg = {"modality": "aso", "datasets": ["first"],
               "models": {"first": ["RandomForestModel"], "second": ["XGBoostModel"]},
               "spec": "oligogym-baselines"}
        assert mod.run_label("oligogym", cfg) == (
            "oligogym-baselines__aso__RandomForest")
        cfg.update(llms=[{"model": "org/designer"}], with_baseline=True)
        assert mod.run_label("llm_design", cfg) == (
            "design+baseline__aso__org-designer")
        assert mod.run_label("llm_design", dict(cfg, dry_run=True)).startswith(
            "dry-run__aso__org-designer")
        binding = {"modality": "aso", "datasets": ["a"]}
        assert mod.run_label("binding_site", binding) == "binding-site__aso"

    def test_flat_runs_and_legacy_runs_share_stage_filter_and_order(
            self, tmp_path, monkeypatch):
        import json

        mod = self._run_helpers()
        monkeypatch.setattr(mod, "ROOT", tmp_path)
        monkeypatch.setattr(mod, "RESULTS", tmp_path / "results")
        monkeypatch.setattr(mod, "STAMP_FORMAT", "2026-12-20_130000")
        legacy = mod.RESULTS / "llm_design" / "2026-12-20_120000__old"
        legacy.mkdir(parents=True)
        (legacy / "run.json").write_text('{"status":"ok"}')
        with mod.run_dir("llm_design", {"baselines_only": True}) as first:
            assert first.parent == mod.RESULTS
            assert mod.newest_run("llm_design") == legacy
        with mod.run_dir("llm_design", {"baselines_only": True}) as second:
            assert first != second
            assert mod.newest_run("llm_design") == first
        with mod.run_dir("binding_site") as other:
            pass
        assert mod.newest_run("binding_site") == other
        assert mod.list_runs("llm_design") == [
            (legacy, "ok"), (first, "ok"), (second, "ok")]
        assert json.loads((second / "run.json").read_text())["run_dir"] == str(
            second.relative_to(tmp_path))

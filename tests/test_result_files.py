"""Check the files produced by the CLIs without fitting models or making calls."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from oligobench import config, experiment, llm_design
from oligobench.harness.manager import ExperimentManager
from oligobench.llm_registry import LLMSpec


@pytest.fixture
def output(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import _run

    monkeypatch.setattr(_run, "ROOT", tmp_path)
    monkeypatch.setattr(_run, "RESULTS", tmp_path / "results")
    ds = config.DATASETS[0]
    monkeypatch.setattr(config, "DATASETS", [ds])
    frames = {ds: pd.DataFrame({"gene": ["a", "b"], "y": [1., 2.]})}

    def blocks(*args, **kwargs):
        return {"aso-only": np.ones((2, 1))}, "test"

    def scores(*args, **kwargs):
        return dict(pooled_pearson=0.25, pooled_pearson_std=0.1, pooled_spearman=0.3,
                    fold_pearson=[0.25], fold_test_n=[1], splitter="oligogym-random")

    monkeypatch.setattr(llm_design, "full_frames", lambda *args: frames)
    monkeypatch.setattr(experiment, "_frames", lambda *args: frames)
    monkeypatch.setattr(llm_design, "build_arms", blocks)
    monkeypatch.setattr(experiment, "_blocks", blocks)
    for module in (llm_design, experiment):
        monkeypatch.setattr(module, "evaluate", scores)
    return _run.RESULTS


def test_baseline_files_and_legacy_reporting(output, monkeypatch):
    import report_results
    import run_llm_design as cli

    def unexpected(*args, **kwargs):
        pytest.fail("Baseline requested designer inputs")

    monkeypatch.setattr(cli, "resolve_llms", unexpected)
    monkeypatch.setattr(llm_design, "resolve_llms", unexpected)
    monkeypatch.setattr(llm_design, "llm_frame", unexpected)
    monkeypatch.setattr(sys, "argv", ["run", "--discovery", "--baselines-only",
                                      "--models", "RandomForestModel"])
    assert cli.main() == 0
    run, = output.iterdir()
    assert {p.name for p in run.iterdir()} == {
        "console.log", "run.json", "results.csv", "replay.zip"
    }
    cfg = json.loads((run / "run.json").read_text())["config"]
    assert cfg["base_arms"] == ["aso-only"]
    assert cfg["datasets"] == config.DATASETS
    assert "llms" not in cfg and "prompts" not in cfg
    log = (run / "console.log").read_text()
    assert "llm-only" not in log and "config     :" not in log
    rows = report_results.load_rows(run)
    assert rows[0]["arm_kind"] == "baseline"
    assert float(rows[0]["pooled_pearson"]) == 0.25
    (run / "results.csv").rename(run / "llm_feature_design_results.csv")
    assert report_results.load_rows(run) == rows


def test_preset_settings_are_in_run_json(output, monkeypatch):
    import _experiment_cli as cli

    monkeypatch.setattr(sys, "argv", ["run", "--preset", "gene-identity",
                                      "--datasets", config.DATASETS[0]])
    assert cli.main() == 0
    run, = output.iterdir()
    assert {p.name for p in run.iterdir()} == {"console.log", "run.json", "results.csv"}
    cfg = json.loads((run / "run.json").read_text())["config"]
    assert cfg["gene_identity"] and cfg["spec"] == "gene-identity"
    assert pd.read_csv(run / "results.csv").iloc[0]["pooled_pearson"] == 0.25


@pytest.mark.parametrize("dry", [True, False])
def test_design_artifacts(output, monkeypatch, dry):
    import run_llm_design as cli

    spec = LLMSpec("openai", "example", {"max_tokens": 500})
    monkeypatch.setattr(cli, "resolve_llms", lambda *args: [spec])
    monkeypatch.setattr(cli, "unlisted", lambda *args: [])
    monkeypatch.setattr(llm_design, "check_llm", lambda *args: "test")
    monkeypatch.setenv(cli.KEY_ENV[spec.provider], "test")
    monkeypatch.setattr(llm_design, "llm_frame", lambda df, *args: df[["gene"]])
    monkeypatch.setattr(llm_design, "site_slots", lambda *args: 0)
    monkeypatch.setattr(llm_design, "dataset_description", lambda *args: "sample")

    def generate(**kwargs):
        assert not dry
        return ("def compute_features(df):\n"
                "    return np.ones((len(df), 1)), ['constant']\n")

    monkeypatch.setattr(llm_design, "design_feature_script", generate)
    monkeypatch.setattr(sys, "argv", ["run", "--discovery", "--no-feature-notes",
                                      "--models", "RandomForestModel",
                                      "--dry-run" if dry else "--with-baseline"])
    assert cli.main() == 0
    run, = output.iterdir()
    assert not (run / "llms.json").exists() and not (run / "experiments.json").exists()
    cfg = json.loads((run / "run.json").read_text())["config"]
    assert cfg["llms"][0]["params"] == spec.params
    folder, = (p for p in run.iterdir() if p.is_dir())
    payload = json.loads((folder / "prompt_payload.json").read_text())
    assert payload["experiment_id"] == folder.name and "sample" in payload["user"]
    assert not (folder / "prompt_payload.md").exists()
    if dry:
        assert not (run / "results.csv").exists()
        return
    rows = pd.read_csv(run / "results.csv")
    assert set(rows.arm_kind) == {"baseline", "llm"}
    assert set(rows.experiment_id.dropna()) == {folder.name}
    assert (run / "site_discovery.csv").is_file()
    assert not (folder / "feature_names.json").exists()
    mgr = ExperimentManager(run)
    assert mgr.get_info(folder.name)["feature_names"] == ["constant"]
    assert mgr.load_features(folder.name)[1] == ["constant"]

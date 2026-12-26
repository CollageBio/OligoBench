"""Verify prompt and scoring artifacts without calling a provider."""

import hashlib
import json
import shutil
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest
from scipy.stats import pearsonr

from oligobench import config, llm_design
from oligobench.harness import llm_designer, prompt_files
from oligobench.llm_registry import LLMSpec


@pytest.fixture
def run(tmp_path, monkeypatch):
    root = tmp_path / "prompts"
    shutil.copytree(prompt_files.PROMPT_DIR, root)
    monkeypatch.setattr(prompt_files, "PROMPT_DIR", root)
    x = np.arange(30, dtype=float)
    frames = {
        config.DATASETS[0]: pd.DataFrame(
            {
                "gene": ["a", "b"] * 15,
                "y": x**2,
                "site_len": 5,
            }
        )
    }
    monkeypatch.setattr(llm_design, "full_frames", lambda *_: frames)
    monkeypatch.setattr(
        llm_design,
        "llm_frame",
        lambda *_: pd.DataFrame(
            {
                "target_transcript": ["abc", "def"] * 15,
            }
        ),
    )
    monkeypatch.setattr(
        llm_design, "build_arms", lambda *a, **kw: ({"aso-only": x[:, None]}, "test")
    )
    monkeypatch.setattr(llm_design, "site_slots", lambda *_: 5)

    def invoke(label, **options):
        path = tmp_path / label
        spec = LLMSpec("google", "test-model", {"max_tokens": 500})
        llm_design.run(
            path,
            llms=[spec],
            models=["LinearModel"],
            rows="full",
            input_modes=["transcript"],
            base_arms=["aso-only"],
            **options,
        )
        (payload,) = path.glob("*/prompt_payload.json")
        return path, json.loads(payload.read_text())

    return invoke


@pytest.mark.parametrize("notes", [True, False])
def test_markdown_is_read_per_run_and_snapshotted(run, notes):
    path, before = run("original", dry_run=True, feature_notes=notes)
    assert before["system"] == llm_designer._SYSTEM_PROMPT.format(
        contract=llm_designer._contract(notes)
    )
    assert ("FEATURE_NOTES" in before["system"]) == notes
    assert "hopper_attempts" not in before
    assert not (path / "replay.zip").exists()
    name = "tasks/discovery_aso.md"
    file = prompt_files.PROMPT_DIR / name
    original = file.read_bytes()
    updated = "Edited Ω  \r\n".encode() + original
    file.write_bytes(updated)
    new_path, after = run("edited", dry_run=True, feature_notes=notes)
    assert after["task_prompt"].startswith(updated.decode())
    assert after["user"] == before["user"].replace(
        before["task_prompt"], after["task_prompt"]
    )
    assert after["system"] == before["system"]
    assert before["prompt_sha256"] != after["prompt_sha256"]
    assert before["task_sha256"] != after["task_sha256"]
    for directory, expected in [(path, original), (new_path, updated)]:
        with ZipFile(directory / "prompt_sources.zip") as archive:
            assert archive.read(name) == expected


@pytest.mark.parametrize("failed", [True, False])
def test_retry_messages_and_streamed_responses(run, monkeypatch, tmp_path, failed):
    calls = []

    def call(system, user, *args, **kwargs):
        calls.append((system, user))
        # The log has to exist even when a transport never returns an envelope.
        (log,) = (tmp_path / "live").glob("*/prompt_payload.json")
        attempt = json.loads(log.read_text())["hopper_attempts"][-1]
        assert (attempt["system"], attempt["user"]) == calls[-1]
        assert attempt["status"] == "started"
        if failed and len(calls) == 2:
            raise TimeoutError("mock timeout")
        env = SimpleNamespace(
            provider="google",
            model_id="test-model",
            usage=None,
            timestamp="now",
            response=SimpleNamespace(finish_reason="stop"),
            latency_ms=10,
            request_sent={
                "streamed": True,
                "tools": [{"headers": {"X-API-Key": "key"}}],
            },
            param_resolution_log=[],
        )
        return ("bad" if len(calls) == 1 else "answer"), env

    def validate(raw, **kwargs):
        if raw == "bad":
            raise ValueError("mock validation failure")
        return (
            "def compute_features(df):\n"
            "    return np.arange(len(df)).reshape(-1, 1), ['index']\n"
        )

    monkeypatch.setattr(llm_designer, "_hopper_call", call)
    monkeypatch.setattr(llm_designer, "_extract_and_validate", validate)
    path, doc = run("live", feature_notes=False, with_baseline=True)
    assert calls[0] == (doc["system"], doc["user"])
    pair = json.dumps(calls[0], separators=(",", ":"), ensure_ascii=False)
    assert hashlib.sha256(pair.encode()).hexdigest() == doc["prompt_sha256"]
    first, second = doc["hopper_attempts"]
    assert first["status"] == "invalid" and first["response_text"] == "bad"
    assert "headers" not in first["request_sent"]["tools"][0]
    assert second["user"] == calls[1][1] and "mock validation failure" in calls[1][1]
    rows = pd.read_csv(path / "results.csv")
    assert set(rows.prompt_sha256.dropna()) == {doc["prompt_sha256"]}
    assert set(rows.task_sha256.dropna()) == {doc["task_sha256"]}
    if failed:
        assert (
            second["status"] == "call_failed" and second["error_type"] == "TimeoutError"
        )
        return
    assert second["status"] == "accepted" and second["response_text"] == "answer"
    assert set(rows.arm_kind) == {"baseline", "llm"}
    with ZipFile(path / "replay.zip") as archive:

        def array(name):
            with archive.open(name + ".npy") as f:
                return np.load(f, allow_pickle=False)

        ds = config.DATASETS[0]
        frame = json.loads(archive.read(f"{ds}/transcript.json"))
        col = frame["columns"]["target_transcript"]
        assert [col["values"][i] for i in col["indices"]] == ["abc", "def"] * 15
        y = array(f"{ds}/y")
        for row in rows.itertuples():
            prefix = f"fits/{row.fit_id}"
            fit = json.loads(archive.read(f"{prefix}/fit.json"))
            assert fit["model_params"] == {"type": "standard"}
            scores = []
            for k in range(config.N_FOLDS):
                train = array(f"{prefix}/{k}/train")
                test = array(f"{prefix}/{k}/test")
                assert not set(train) & set(test)
                scores.append(pearsonr(y[test], array(f"{prefix}/{k}/pred"))[0])
            assert round(np.mean(scores), 4) == row.pooled_pearson

"""Local records for reproducing LLM design runs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd


def save_prompt_sources(out_dir: Path, files: dict[str, str]) -> None:
    """Archive the in-memory snapshot, including any uncommitted edits."""
    with ZipFile(out_dir / "prompt_sources.zip", "w", ZIP_DEFLATED) as archive:
        for name, text in files.items():
            archive.writestr(name + ".md", text.encode("utf-8"))


def _without_credentials(value):
    """Provider tool definitions can carry connection headers."""
    if isinstance(value, dict):
        return {
            k: _without_credentials(v)
            for k, v in value.items()
            if str(k).lower().replace("-", "_")
            not in {"headers", "authorization", "api_key", "x_api_key", "access_token"}
        }
    if isinstance(value, (list, tuple)):
        return [_without_credentials(item) for item in value]
    return value


class PromptLog:
    """Persist local messages even if the adapter never returns a request."""

    def __init__(self, path: Path, payload: dict):
        self.path = path
        self.payload = payload
        pair = json.dumps(
            [payload["system"], payload["user"]],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        self.prompt_sha256 = hashlib.sha256(pair.encode("utf-8")).hexdigest()
        payload["prompt_sha256"] = self.prompt_sha256
        self.task_sha256 = hashlib.sha256(
            payload["task_prompt"].encode("utf-8")
        ).hexdigest()
        payload["task_sha256"] = self.task_sha256
        payload["llm_params"] = _without_credentials(payload["llm_params"])
        self._save()

    def _save(self) -> None:
        # A partial update must never destroy the last complete request.
        temp = self.path.with_suffix(".tmp")
        temp.write_text(
            json.dumps(self.payload, indent=2, default=str), encoding="utf-8"
        )
        temp.replace(self.path)

    def record_attempt(self, index: int, *, envelope=None, **fields) -> None:
        attempts = self.payload.setdefault("hopper_attempts", [])
        if index == len(attempts):
            attempts.append({})
        entry = attempts[index]
        entry.update(fields)
        if envelope is not None:
            usage = envelope.usage
            entry.update(
                provider=envelope.provider or self.payload["provider"],
                model_id=envelope.model_id,
                request_sent=_without_credentials(envelope.request_sent),
                param_resolution_log=envelope.param_resolution_log,
                finish_reason=envelope.response.finish_reason,
                usage={
                    "input_tokens": usage.input_tokens,
                    "output_tokens": usage.output_tokens,
                    "total_tokens": usage.total_tokens,
                }
                if usage
                else None,
                latency_ms=envelope.latency_ms,
                timestamp=envelope.timestamp,
            )
        self._save()


def _write_array(archive, name, values):
    with archive.open(name + ".npy", "w", force_zip64=True) as stream:
        np.save(stream, values, allow_pickle=False)


def save_inputs(path, frames, llm_frames, baseline_blocks):
    """Store ordered data once per run, separately from model-visible messages."""
    with ZipFile(path, "w", ZIP_DEFLATED) as archive:
        for ds, frame in frames.items():
            _write_array(archive, f"{ds}/y", frame["y"].to_numpy(float))
            cols = [c for c in ("gene", "site_located", "site_pos") if c in frame]
            archive.writestr(f"{ds}/rows.csv", frame[cols].to_csv())
        for (ds, mode), frame in llm_frames.items():
            # Long reference strings repeat across thousands of rows. Keep each
            # distinct value once and store its index for each row.
            columns = {}
            for name, series in frame.items():
                indices, values = pd.factorize(series, use_na_sentinel=False)
                columns[name] = {
                    "dtype": str(series.dtype),
                    "values": values.tolist(),
                    "indices": indices.tolist(),
                }
            archive.writestr(
                f"{ds}/{mode}.json",
                json.dumps(
                    {
                        "index": frame.index.tolist(),
                        "columns": columns,
                    },
                    default=str,
                ),
            )
        for (ds, arm, model), matrix in baseline_blocks.items():
            _write_array(archive, f"{ds}/baseline/{model}/{arm}", matrix)


def save_fit(path, fit_id, ds, arm, model, params, eid, scores, folds):
    """Preserve the actual test predictions, including for stochastic fits."""
    with ZipFile(path, "a", ZIP_DEFLATED) as archive:
        prefix = f"fits/{fit_id}"
        archive.writestr(
            f"{prefix}/fit.json",
            json.dumps(
                {
                    "dataset": ds,
                    "base_arm": arm,
                    "model": model,
                    "model_params": params,
                    "experiment_id": eid,
                    "scores": scores,
                },
                indent=2,
                default=str,
            ),
        )
        for k, (train, test, prediction) in enumerate(folds):
            for name, array in (("train", train), ("test", test), ("pred", prediction)):
                _write_array(archive, f"{prefix}/{k}/{name}", array)

"""The model roster: which LLMs to call, and with what parameters.

The roster lives in a YAML file rather than in Python. A group that wants to run
OligoBench against a model we have never heard of edits one file, and no code
changes -- which is the difference between "extensible" and "extensible by us".
YAML also means the roster is reviewable in a diff and carried in git, so the
record of what a paper actually ran is a versioned artifact rather than a line
in somebody's shell history.

The command line overrides the file for one-off runs. That division is the whole
design: the file is what you intend to repeat, the flags are what you are trying
once.

Parameters are routed by name, not by an allow-list:

- hopper's canonical parameters go to their fields on the request;
- `provider_options` goes to the field hopper passes through untouched;
- ANYTHING ELSE goes to `extra_params`, which hopper also forwards.

So a parameter invented after this file was written reaches the provider without
anyone editing this module. That is deliberate. The cost is that a typo is
forwarded just as faithfully as a real parameter, which is why `check` reports
what each model will actually be sent.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from . import config as C

#: Default roster location. Overridable per run with --llm-config.
DEFAULT_ROSTER = C.ROOT / "configs" / "llms.yaml"

#: hopper's canonical parameters -- fields on CanonicalRequest rather than
#: provider-specific extras.
CANONICAL_PARAMS = ("max_tokens", "temperature", "reasoning", "thinking")

#: Handed to the provider adapter with no inspection at all.
PROVIDER_OPTIONS = "provider_options"


@dataclass(frozen=True)
class LLMSpec:
    """One model and the exact parameters it will be called with."""
    provider: str
    model: str
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def id(self) -> str:
        return f"{self.provider}/{self.model}"

    def split_params(self) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        """(canonical, provider_options, extra) -- how hopper wants them."""
        canonical = {k: v for k, v in self.params.items() if k in CANONICAL_PARAMS}
        popts = dict(self.params.get(PROVIDER_OPTIONS) or {})
        extra = {k: v for k, v in self.params.items()
                 if k not in CANONICAL_PARAMS and k != PROVIDER_OPTIONS}
        return canonical, popts, extra

    def describe(self) -> str:
        if not self.params:
            return f"{self.id}  (no parameters set)"
        return f"{self.id}  " + " ".join(
            f"{k}={v!r}" for k, v in sorted(self.params.items()))


def parse_id(spec: str) -> tuple[str, str]:
    """"provider/model" -> (provider, model). Model ids may contain slashes."""
    if "/" not in spec:
        raise ValueError(
            f"model id must be PROVIDER/MODEL, got {spec!r} "
            f"(e.g. anthropic/claude-opus-5)")
    provider, model = spec.split("/", 1)
    if not provider or not model:
        raise ValueError(f"model id must be PROVIDER/MODEL, got {spec!r}")
    return provider, model


def parse_value(raw: str) -> Any:
    """CLI values keep their YAML type: 8192 is an int, high is a string.

    Uses the same parser as the roster file, so `--llm-param max_tokens=8192`
    and `max_tokens: 8192` in YAML produce an identical value. Falls back to the
    string itself for anything YAML cannot parse.
    """
    try:
        value = yaml.safe_load(raw)
    except yaml.YAMLError:
        return raw
    return raw if value is None and raw.strip().lower() not in ("null", "~", "") \
        else value


def parse_override(text: str) -> tuple[str | None, str, Any]:
    """`model:key=value` or `key=value` -> (model_or_None, key, value).

    The model part is optional; without it the override applies to every
    selected model. Split on the LAST colon before the first `=`, so a model id
    containing a colon still parses.
    """
    if "=" not in text:
        raise ValueError(
            f"--llm-param takes KEY=VALUE or MODEL:KEY=VALUE, got {text!r}")
    lhs, raw = text.split("=", 1)
    if ":" in lhs:
        target, key = lhs.rsplit(":", 1)
    else:
        target, key = None, lhs
    key = key.strip()
    if not key:
        raise ValueError(f"--llm-param has an empty parameter name: {text!r}")
    return (target.strip() if target else None), key, parse_value(raw)


def load_roster(path: Path | None = None) -> dict[str, Any]:
    """The roster file as {defaults, models, run}, validated."""
    path = Path(path) if path else DEFAULT_ROSTER
    if not path.exists():
        raise FileNotFoundError(
            f"model roster {path} not found. Create it, or pass --llm-config.")

    doc = yaml.safe_load(path.read_text()) or {}
    if not isinstance(doc, dict):
        raise ValueError(f"{path}: top level must be a mapping")

    models = doc.get("models") or {}
    if not isinstance(models, dict):
        raise ValueError(f"{path}: `models` must be a mapping of id -> entry")
    for mid, entry in models.items():
        parse_id(str(mid))
        if entry is not None and not isinstance(entry, dict):
            raise ValueError(f"{path}: models[{mid!r}] must be a mapping")
        params = (entry or {}).get("params")
        if params is not None and not isinstance(params, dict):
            raise ValueError(f"{path}: models[{mid!r}].params must be a mapping")

    defaults = doc.get("defaults") or {}
    if not isinstance(defaults, dict):
        raise ValueError(f"{path}: `defaults` must be a mapping")

    run = doc.get("run") or []
    if isinstance(run, str):
        run = [run]
    if not isinstance(run, list):
        raise ValueError(f"{path}: `run` must be a list of model ids")
    if unknown := [r for r in run if r not in models]:
        raise ValueError(
            f"{path}: `run` names {unknown}, which are not under `models`")

    return {"path": path, "defaults": defaults, "models": models, "run": run}


def resolve(selected: list[str] | None = None,
            overrides: list[str] | None = None,
            path: Path | None = None) -> list[LLMSpec]:
    """The models to call, with parameters merged in precedence order.

    defaults < the model's own params < --llm-param for all < --llm-param for
    this model. A selected model absent from the roster is still allowed -- it
    runs on defaults plus whatever the flags give it, so trying one model does
    not require editing a file first. It is reported, because an unlisted model
    is more often a typo than an intention.
    """
    roster = load_roster(path)
    ids = list(selected) if selected else list(roster["run"])
    if not ids:
        raise ValueError(
            f"no models selected: pass --llms, or add ids under `run:` in "
            f"{roster['path']}")

    parsed = [parse_override(o) for o in (overrides or [])]
    if bad := [t for t, _, _ in parsed
               if t is not None and t not in ids]:
        raise ValueError(
            f"--llm-param targets {sorted(set(bad))}, which "
            f"{'is' if len(set(bad)) == 1 else 'are'} not being run. "
            f"Selected: {ids}")

    specs = []
    for mid in ids:
        entry = roster["models"].get(mid)
        params: dict[str, Any] = dict(roster["defaults"])
        if entry:
            params.update(entry.get("params") or {})
        for target, key, value in parsed:
            if target is None or target == mid:
                params[key] = value
        provider, model = parse_id(mid)
        specs.append(LLMSpec(provider=provider, model=model, params=params))
    return specs


def unlisted(specs: list[LLMSpec], path: Path | None = None) -> list[str]:
    """Selected ids that the roster does not list. Worth saying out loud."""
    roster = load_roster(path)
    return [s.id for s in specs if s.id not in roster["models"]]


def as_record(specs: list[LLMSpec]) -> list[dict[str, Any]]:
    """Provenance: exactly what each model was called with."""
    return [{"id": s.id, "provider": s.provider, "model": s.model,
             "params": s.params} for s in specs]

"""LLM-based feature script designer.

Every model call goes through **hopper** (``medicalsphere-hopper``), the unified
interface, rather than each vendor's own SDK. One request shape, one response
shape, one place where provider quirks are handled.

Two things hopper does that matter here:

- **Parameter filtering.** Its model registry records which sampling parameters
  each model accepts, so an unsupported one is dropped with a note in
  ``param_resolution_log`` instead of returning a 400. This is what previously
  broke Claude calls with ``temperature``.
- **Full provenance.** Every call returns an envelope carrying the exact request
  sent, the parameter decisions made, token usage, and latency -- so the
  experiment log records what actually went over the wire.

Providers are named by ``provider=`` (``anthropic``, ``openai``, ``google``,
plus everything else hopper adapts). A model that is not in hopper's registry
still works via passthrough mode, with the caveat noted in ``_hopper_call``.
"""

from __future__ import annotations

import ast
import asyncio
import os
import threading
import time
from datetime import datetime, timezone

import hopper
from hopper.types import (
    CanonicalMessage, CanonicalRequest, Credentials, ModelResponse,
    ResponseEnvelope,
)

# ---------------------------------------------------------------------------
# Interface contract embedded in every LLM prompt
# ---------------------------------------------------------------------------

_CONTRACT = """\
def compute_features(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    \"\"\"Compute novel features for each record in the dataset.

    Args:
        df: The dataset as a pandas DataFrame. All original columns are available.

    Returns:
        features:      np.ndarray of shape (n_samples, n_features), dtype float32.
                       Must have exactly one row per row of df.
        feature_names: list[str] of length n_features — descriptive names for
                       each feature column.
    \"\"\""""

#: Appended to the contract only when feature notes are switched on.
_CONTRACT_NOTES = """

You must ALSO define, at module level, a dict named FEATURE_NOTES with one entry
per name in feature_names:

FEATURE_NOTES = {
    "<feature_name>": {
        "what":       "<one sentence: what this feature measures>",
        "why":        "<one sentence: why you expect it to carry signal>",
        "confidence": <integer 0-100: how confident you are in this feature>,
    },
    ...
}

Every name in feature_names must appear as a key. Build the dict in a loop if
you generate a family of features programmatically."""


def _contract(feature_notes: bool = True) -> str:
    return _CONTRACT + (_CONTRACT_NOTES if feature_notes else "")

_SYSTEM_PROMPT = """\
You are an expert computational biologist and Python programmer.

Your task: generate a Python function that computes biologically meaningful features
from a dataset. You MUST implement exactly the following function signature and contract:

{contract}

Rules:
- Return ONLY valid Python code. No markdown code fences. No prose explanations.
- The first two lines of your response must be the required imports:
      import numpy as np
      import pandas as pd
- You may import additional standard-library or installed packages
  (e.g. scipy, math, re, collections).
- Every feature value must be a finite float. Handle edge-cases (empty strings,
  NaN inputs) with sensible defaults (e.g. 0.0).
- Do NOT make network requests or file I/O inside compute_features.
- feature_names must be descriptive snake_case strings, one per feature column.
- CRITICAL — return type: the function MUST end with exactly:
      return features, feature_names
  where features is np.ndarray shape (n_samples, n_features) and
  feature_names is a plain Python list of strings. Do NOT wrap them in a dict,
  a list, or any other container. The last line of the function must be the return.
- CRITICAL — syntax correctness: every opening parenthesis (, bracket [, and
  brace {{ must have a matching closing symbol. Keep the script under 150 lines.
  Short, focused implementations are preferred over long complex ones.\
"""

_RETRY_TEMPLATE = """\
The code you returned has an error:

{error}

Offending code (last 20 lines):
{tail}

Fix the error and return the complete corrected Python code.
Common mistakes to check:
- Variable names: make sure the variable you return is named exactly what you defined.
  E.g. if you built 'feats = np.hstack(...)', return 'feats', not 'features'.
- Empty mrna_context_window rows: always return 0.0 for those rows, never skip them.
- Every row must produce the same number of features.
Rules still apply: no markdown fences, no explanations — just valid Python.\
"""

_USER_TEMPLATE = """\
Dataset description:
{dataset_description}

Your task:
{user_prompt}

Remember: return ONLY valid Python code implementing compute_features(df).
No markdown fences, no explanations — just the code.\
"""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def design_feature_script(
    prompt: str,
    dataset_description: str,
    provider: str = "anthropic",
    model: str | None = None,
    api_key: str | None = None,
    params: dict | None = None,
    feature_notes: bool = True,
    max_retries: int = 3,
    sample_df: "pd.DataFrame | None" = None,  # noqa: F821
    envelopes_out: "list | None" = None,
    literature: bool = False,
    vienna: bool = False,
) -> str:
    """Ask an LLM to design and return a ``compute_features(df)`` Python script.

    If the LLM returns syntactically invalid code, the error is fed back and the
    LLM is asked to fix it — up to ``max_retries`` attempts total.

    Args:
        prompt: Natural language description of what features to generate.
        dataset_description: Schema/summary of the dataset (columns, sample values, task).
        provider: A hopper provider -- ``"anthropic"``, ``"openai"``,
            ``"google"`` (``"gemini"`` is accepted), and the rest hopper adapts.
        model: Model name. Defaults to the latest capable model for the provider.
        api_key: API key override. Falls back to the relevant environment variable.
        params: Parameters for this model, resolved from the roster and the
            command line. Names hopper knows (``max_tokens``, ``temperature``,
            ``reasoning``, ``thinking``) go to their request fields;
            ``provider_options`` is passed through untouched; anything else is
            forwarded as a provider-specific parameter. Omit it to send none,
            which is what current Claude models require.
        max_retries: Maximum total attempts (initial call + retries). Default 3.
        sample_df: A few real rows from the dataset the script will be run on.
            **Strongly recommended.** The generated code is dry-run against
            these rows, so a script that references a column the real data does
            not have fails here — while the LLM can still be asked to fix it —
            instead of at feature-computation time or, worse, silently
            returning zeros. Without it, validation falls back to a synthetic
            frame whose columns may not match the real dataset.
        envelopes_out: If given, hopper's ResponseEnvelope for every attempt is
            appended to it -- exact request sent, parameter decisions, token
            usage, latency. Use it to record what actually went over the wire.
        vienna: The ViennaRNA arm is running, so the generated script is
            permitted to ``import RNA``. Must track the ``vienna`` flag used to
            build the prompt: that flag grants the capability and this one
            permits the import, and the two disagreeing means either a valid
            script rejected or an allowance never enforced.

    Returns:
        Valid Python source code (string) containing ``compute_features``.

    Raises:
        ValueError: If the generated code is still invalid after all retries.
        ImportError: If hopper's adapter for the provider needs an SDK that is
            not installed (its per-provider extras cover these).
    """
    resolved_model = model or _DEFAULT_MODELS.get(provider, "")

    system = _SYSTEM_PROMPT.format(contract=_contract(feature_notes))

    envelopes: list[ResponseEnvelope] = (
        envelopes_out if envelopes_out is not None else [])

    # The MCP arm resolves its server once, up front: a missing key should fail
    # before the first generation is paid for, not after.
    mcp_servers = None
    if literature:
        from . import paperclip_mcp as pc
        mcp_servers = [pc.server()]

    def _call(user_msg: str) -> str:
        text, env = _hopper_call(system, user_msg, resolved_model, provider,
                                 api_key, params, mcp_servers=mcp_servers)
        envelopes.append(env)
        return text

    user = _USER_TEMPLATE.format(
        dataset_description=dataset_description,
        user_prompt=prompt,
    )

    last_error: Exception | None = None
    for attempt in range(max_retries):
        raw = _call(user)
        try:
            return _extract_and_validate(raw, sample_df=sample_df,
                                         extra_allowed_imports=(
                                             {"RNA"} if vienna else None),
                                         feature_notes=feature_notes)
        except ValueError as exc:
            last_error = exc
            if attempt < max_retries - 1:
                # Feed the error back so the LLM can self-correct
                code = raw.strip()
                tail = "\n".join(code.splitlines()[-20:])
                user = _RETRY_TEMPLATE.format(error=str(exc), tail=tail)
            # else: fall through to raise

    raise ValueError(
        f"LLM ({provider}) failed to produce valid code after {max_retries} attempts. "
        f"Last error: {last_error}"
    )


# ---------------------------------------------------------------------------
# The single call path -- hopper handles every provider
# ---------------------------------------------------------------------------

#: provider -> model used when a caller names no model. A fallback only: every
#: OligoBench run passes an explicit identifier from `configs/llms.yaml`, which
#: is what the results record, so nothing reported here was chosen by default.
_DEFAULT_MODELS: dict[str, str] = {
    "anthropic": "claude-opus-5",
    "openai": "gpt-5.6-sol",
    "gemini": "gemini-3.7-flash",
}

#: provider -> environment variable holding its key. Hopper deliberately never
#: reads the environment itself, so secret resolution stays here.
_KEY_ENV: dict[str, str] = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "google": "GEMINI_API_KEY",
    "gemini": "GEMINI_API_KEY",     # accepted alias for "google"
    "grok": "XAI_API_KEY",
    "together": "TOGETHER_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "perplexity": "PERPLEXITY_API_KEY",
    "meta": "META_API_KEY",
    "zai": "ZAI_API_KEY",
    "kimi": "MOONSHOT_API_KEY",
    "qwen": "DASHSCOPE_API_KEY",
}

_PROVIDER_ALIASES = {"gemini": "google"}

def _run_sync(coro):
    """Await `coro` from synchronous code.

    hopper exposes `complete` as a coroutine function only -- there is no sync
    variant -- while everything here is a plain script. `asyncio.run` covers
    that, but it raises if a loop is already running, which is exactly the case
    inside a Jupyter kernel. So fall back to a dedicated loop on a worker
    thread: the notebooks call the same designer as the batch scripts, and a
    path that works in one and not the other is a trap.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    result: dict = {}

    def _target() -> None:
        try:
            result["value"] = asyncio.run(coro)
        except BaseException as exc:          # re-raised on the calling thread
            result["error"] = exc

    t = threading.Thread(target=_target, daemon=True)
    t.start()
    t.join()
    if "error" in result:
        raise result["error"]
    return result["value"]


#: hopper's canonical request fields. Everything else the caller supplies is a
#: provider-specific parameter and rides in extra_params.
_CANONICAL_PARAMS = ("max_tokens", "temperature", "reasoning", "thinking")
_PROVIDER_OPTIONS = "provider_options"

#: The largest `max_tokens` a NON-STREAMING request can carry.
#:
#: Not a policy of ours -- the Anthropic SDK computes an expected generation
#: time of `3600s * max_tokens / 128_000` and refuses any non-streaming request
#: that exceeds its ten-minute ceiling. Solving for that bound gives
#: `128_000 * 10/60 = 21_333.3`, so 21_333 is accepted and 21_334 raises
#: ValueError -- locally, before the request is ever sent.
#:
#: Anything above it streams instead. That is Anthropic's own guidance for long
#: output, and it is what lets `max_tokens` be set to a model's real ceiling
#: (128k on current Claude models) rather than to a transport artefact.
_NONSTREAMING_MAX_TOKENS = 21_333


def _complete_streaming(request: CanonicalRequest, key: str,
                        base_url: str | None = None) -> ResponseEnvelope:
    """`hopper.stream()`, accumulated back into the envelope `complete()` returns.

    Streaming is here only to lift the `max_tokens` ceiling, so it must be
    invisible downstream: the retry loop, the provenance log and the results row
    all read a ResponseEnvelope and must not learn which transport produced it.

    hopper's streaming path does no retrying of its own -- but neither does its
    completion path as we call it, since `complete()` defaults to
    `max_attempts=1` and this module passes no RetryConfig. So nothing is given
    up here; the retry that matters is the regenerate-on-invalid-code loop in
    `design_feature_script`, which wraps both transports equally.
    """
    async def _drain() -> tuple[str, str | None, object]:
        parts: list[str] = []
        finish, usage = None, None
        async for chunk in hopper.stream(request, Credentials(api_key=key, base_url=base_url)):
            parts.append(chunk.delta)
            # Both ride the final chunk; read them wherever they appear rather
            # than assuming which chunk carries them.
            finish = chunk.finish_reason or finish
            usage = chunk.usage or usage
        return "".join(parts), finish, usage

    timestamp = datetime.now(timezone.utc).isoformat()
    start = time.monotonic()
    content, finish_reason, usage = _run_sync(_drain())
    latency_ms = (time.monotonic() - start) * 1000

    return ResponseEnvelope(
        response=ModelResponse(content=content,
                               finish_reason=finish_reason or "end_turn"),
        # `stream()` gives the caller no rendered request, so record what we
        # know rather than leaving the provenance file emptier than the
        # non-streaming one.
        request_sent={"model": request.model, "streamed": True,
                      **request.extra_params,
                      **({"max_tokens": request.max_tokens}
                         if request.max_tokens is not None else {}),
                      **({"thinking": request.thinking}
                         if request.thinking is not None else {})},
        param_resolution_log=["Streamed: max_tokens exceeds the SDK's "
                              "non-streaming ceiling."],
        provider=request.provider or "",
        model_id=request.model,
        latency_ms=latency_ms,
        timestamp=timestamp,
        usage=usage,
    )


def _hopper_call(system: str, user: str, model: str, provider: str,
                 api_key: str | None, params: dict | None = None,
                 mcp_servers: list | None = None,
                 ) -> tuple[str, ResponseEnvelope]:
    """One model call through hopper. Returns (text, envelope).

    `params` is whatever the roster and the command line resolved for this
    model. Names hopper knows go to their fields; everything else is forwarded
    as a provider parameter, so calling a model with an option this code has
    never heard of needs no change here.
    """
    provider = _PROVIDER_ALIASES.get(provider, provider)
    params = dict(params or {})

    # `base_url` is a CONNECTION setting, not a model parameter, so it is taken
    # out of `params` before anything else looks at them -- left in, it would be
    # forwarded to the provider as an unrecognised sampling parameter.
    #
    # It exists because hopper's per-provider default is not always the URL the
    # account is provisioned for. DashScope is the case in point: hopper defaults
    # to the `/api/v2/apps/protocols/...` Application surface, while a plain
    # model key is issued against `/compatible-mode/v1`, and the two fail with
    # different errors ("access to app denied" vs "access to model denied").
    params = dict(params or {})
    base_url = params.pop("base_url", None)
    key = api_key or os.environ.get(_KEY_ENV.get(provider, ""))
    if not key:
        env = _KEY_ENV.get(provider, "<unknown provider>")
        raise ValueError(f"no API key for provider {provider!r}; set {env} "
                         f"or pass api_key=")

    # Is this model in hopper's registry? A registered model gets its parameters
    # filtered against what it actually accepts. An unregistered one runs in
    # passthrough mode, where NOTHING is filtered -- so the caller's parameters
    # go straight to the provider, and a parameter the model rejects becomes a
    # 400 rather than a warning. Current Claude models refuse `temperature`
    # outright, which is exactly how that failure looks in practice.
    probe = CanonicalRequest(model=model,
                             messages=[CanonicalMessage(role="user", content="")])
    try:
        hopper.router.resolve(probe)
        registered = True
    except ValueError:
        registered = False

    canonical = {k: params.pop(k) for k in _CANONICAL_PARAMS if k in params}
    provider_options = dict(params.pop(_PROVIDER_OPTIONS, None) or {})

    request = CanonicalRequest(
        model=model,
        provider=None if registered else provider,   # provider= selects passthrough
        system=system,
        messages=[CanonicalMessage(role="user", content=user)],
        provider_options=provider_options,
        extra_params=params,                         # whatever is left
        # hopper >=0.10 runs these itself: natively where the provider's own
        # connector can express the auth, otherwise via its own client-side MCP
        # loop. Either way the tool round-trips never surface here.
        mcp_servers=mcp_servers,
        **canonical,
    )
    # Threshold above which we stream. For Anthropic it is a hard requirement --
    # below this line the SDK refuses the request locally. For every other
    # provider it is merely the point where a single non-streaming HTTP response
    # becomes long enough to risk a transport timeout, so streaming is the safe
    # default there too and the shared threshold costs nothing. Either way a
    # configuration that works today keeps its current transport, because the
    # switch only engages above a budget nothing was previously allowed to set.
    max_tokens = canonical.get("max_tokens")
    if mcp_servers:
        # The MCP arm is boxed in from both sides and must run non-streaming:
        # hopper's Anthropic adapter refuses MCP with streaming ("use complete()
        # for MCP requests"), while the Anthropic SDK refuses a non-streaming
        # request above _NONSTREAMING_MAX_TOKENS. The intersection is
        # non-streaming at or below that ceiling, so a roster max_tokens set for
        # the streaming path is lowered here rather than failing the run.
        #
        # This is a per-CALL ceiling, not a budget for the whole tool loop --
        # every turn gets it afresh -- and a finished feature script runs about
        # 200 lines, so the cap is not a limiting factor. Measured: generations
        # at 16k produced complete scripts with no truncation.
        if max_tokens is not None and max_tokens > _NONSTREAMING_MAX_TOKENS:
            request.max_tokens = _NONSTREAMING_MAX_TOKENS
        envelope = _run_sync(hopper.complete(request, Credentials(api_key=key, base_url=base_url)))
        if max_tokens != request.max_tokens:
            envelope.param_resolution_log.append(
                f"MCP arm: max_tokens lowered {max_tokens} -> "
                f"{request.max_tokens}; MCP cannot stream and non-streaming "
                f"caps there. Per call, not per tool loop.")
    elif max_tokens is not None and max_tokens > _NONSTREAMING_MAX_TOKENS:
        envelope = _complete_streaming(request, key, base_url)
    else:
        envelope = _run_sync(hopper.complete(request, Credentials(api_key=key, base_url=base_url)))
    return envelope.response.content, envelope


#: Fields every FEATURE_NOTES entry must carry.
NOTE_FIELDS = ("what", "why", "confidence")


def validate_feature_notes(notes, feature_names: list[str]) -> dict:
    """Check the model's own account of its features, or raise.

    The notes are the record of WHY each feature was built, so they are only
    worth having if they are complete and aligned with the features actually
    returned. A note for a column that does not exist, or a column with no note,
    would quietly break that correspondence later.
    """
    if not isinstance(notes, dict):
        raise ValueError(
            "script must define a module-level dict FEATURE_NOTES with one "
            f"entry per feature name; got {type(notes).__name__}")

    missing = [n for n in feature_names if n not in notes]
    extra = [k for k in notes if k not in set(feature_names)]
    if missing or extra:
        raise ValueError(
            "FEATURE_NOTES must have exactly one entry per feature name. "
            f"Missing {missing[:6]}{'...' if len(missing) > 6 else ''}; "
            f"unknown {extra[:6]}{'...' if len(extra) > 6 else ''}")

    for name in feature_names:
        e = notes[name]
        if not isinstance(e, dict) or any(f not in e for f in NOTE_FIELDS):
            raise ValueError(
                f"FEATURE_NOTES[{name!r}] must be a dict with keys "
                f"{list(NOTE_FIELDS)}; got {e!r}")
        c = e["confidence"]
        if isinstance(c, bool) or not isinstance(c, (int, float)):
            raise ValueError(
                f"FEATURE_NOTES[{name!r}]['confidence'] must be a number "
                f"0-100, got {c!r}")
        if not 0 <= c <= 100:
            raise ValueError(
                f"FEATURE_NOTES[{name!r}]['confidence'] is {c}, outside 0-100")
    return notes


def _build_dry_run_frame(sample_df=None):
    """Return the DataFrame the generated code is dry-run against.

    When real rows are supplied, two are chosen deliberately: one that has a
    binding site and one that does not.  The empty-context row is the one that
    catches the most damaging class of bug — code that drops or skips rows it
    cannot handle, which silently misaligns the feature matrix against the
    labels.  Falling back to a synthetic frame is a last resort, because its
    columns can disagree with the real dataset and let a script that references
    a non-existent column pass validation.
    """
    import pandas as _pd

    if sample_df is not None and len(sample_df) > 0:
        df = sample_df
        rows = []
        # The column that carries the target differs by input mode, and so does
        # which row is the awkward one. Handled as one rule per mode rather than
        # a shared path, because "the empty one" and "the shortest one" are
        # different rows and picking the wrong one wastes the check.
        target_col = next((c for c in ("mrna_context_window",
                                       "target_transcript",
                                       "target_isoforms") if c in df.columns),
                          None)
        if target_col is not None:
            seq = df[target_col].fillna("").astype(str)
            if target_col in ("target_transcript", "target_isoforms"):
                # Shortest first: the dry run happens on every generation and
                # once per retry, and a model that writes a per-position scan
                # would make validation itself take minutes against the 805,021
                # nt reference. The shortest row exercises exactly the same code
                # path in a fraction of the time.
                order = seq.str.len().sort_values().index
                rows.append(df.loc[[order[0]]])
            else:
                with_site = df[seq.str.len() > 0]
                if len(with_site):
                    rows.append(with_site.iloc[[0]])
            without = df[seq.str.len() == 0]
            if len(without):
                rows.append(without.iloc[[0]])
        if not rows:
            rows = [df.iloc[[0]]]
        out = _pd.concat(rows, ignore_index=True)
        # Guarantee the empty-target path is exercised even when every sampled
        # row happens to have one. This is the check that catches the most
        # damaging bug -- code that skips rows it cannot handle, silently
        # misaligning the feature matrix against the labels -- so it must not
        # depend on the sample happening to contain an awkward row.
        if target_col is not None and len(out) == 1:
            extra = out.iloc[[0]].copy()
            extra.loc[:, target_col] = ""
            out = _pd.concat([out, extra], ignore_index=True)
        return out

    return _pd.DataFrame({
        "aso_sequence_5_to_3": ["GCAGATATTTCAATATACAG", "ATCGATCGATCGATCGATCG"],
        "fasta": ["GCAGATATTTCAATATACAG", "ATCGATCGATCGATCGATCG"],
        "mrna_context_window": [
            "AUGAUUAAAAGAAACAUUUCUUGCUUAAAUUUUUUUUGUGUG",
            "",  # intentionally empty — tests the zero-fallback path
        ],
        "binding_site_found": [True, False],
        "x": ["RNA1{d(G)[sp].d(C)[sp]}", "RNA1{d(A)[sp].d(T)[sp]}"],
        "y": [50.0, 30.0],
        "targets": ["GNA11", "KRAS"],
    })


#: Third-party packages a generated script may import. Everything in the
#: standard library is allowed on top of these; see `forbidden_imports`.
ALLOWED_THIRD_PARTY = frozenset({"numpy", "pandas", "scipy"})

#: Never importable, whatever else is allowed. This is the harness itself, and
#: it contains `genomics.binding_site.wobble_search` and `reverse_complement` --
#: a working, wobble-tolerant binding-site search. A generated script that
#: imports those has not solved the task, it has called our solution, and the
#: run would report the harness's own search as the model's judgement.
FORBIDDEN_ROOTS = frozenset({"oligobench"})


def forbidden_imports(code: str, extra_allowed: "set[str] | None" = None
                      ) -> list[str]:
    """Modules the script imports that it is not permitted to import.

    The prompt says "numpy, pandas and the standard library only", but a prompt
    is an instruction and this is the enforcement. It matters most for the
    discovery arm, whose entire claim is that the MODEL worked out how to relate
    an oligonucleotide to a transcript: `from oligobench.genomics.binding_site
    import wobble_search` would silently convert that claim into a measurement
    of our own search, and the generated source would look perfectly reasonable.

    Checked by AST rather than by string matching, so an import inside a
    docstring or a comment does not trip it and one hidden by odd formatting
    does not slip past. Dynamic imports (`__import__`, `importlib`) are caught
    only insofar as those names are themselves flagged -- `importlib` is stdlib,
    so it is reported explicitly here.

    Returns the offending top-level module names, sorted. Empty means clean.
    """
    import sys

    allowed = set(ALLOWED_THIRD_PARTY) | set(sys.stdlib_module_names)
    allowed |= set(extra_allowed or ())
    # Stdlib, but they defeat the check by construction.
    allowed -= {"importlib", "runpy"}

    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []          # the syntax check reports this properly

    bad: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots = [a.name.split(".")[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            # `from . import x` has no module; relative imports cannot resolve
            # in the exec namespace anyway, so flag them by their level.
            roots = [(node.module or "").split(".")[0]] if node.level == 0 \
                else ["<relative import>"]
        else:
            continue
        for r in roots:
            if r in FORBIDDEN_ROOTS or r not in allowed:
                bad.add(r)
    return sorted(bad)


def _extract_and_validate(raw: str, sample_df=None,
                          feature_notes: bool = True,
                          extra_allowed_imports: "set[str] | None" = None) -> str:
    """Strip markdown fences if present, then validate syntax and interface."""
    code = raw.strip()

    # Strip ```python ... ``` or ``` ... ``` fences
    if code.startswith("```"):
        lines = code.splitlines()
        # Drop opening fence line
        lines = lines[1:]
        # Drop closing fence line if present
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        code = "\n".join(lines).strip()

    # Syntax check
    try:
        compile(code, "<llm_generated_feature_script>", "exec")
    except SyntaxError as exc:
        raise ValueError(
            f"LLM-generated script has a syntax error: {exc}\n\n--- Script ---\n{code}"
        ) from exc

    if "def compute_features" not in code:
        raise ValueError(
            "LLM-generated script does not contain 'def compute_features'. "
            f"Raw output was:\n{raw[:500]}"
        )

    # Enforced BEFORE the dry run, because the dry run would execute the import.
    # A retryable ValueError like any other contract breach, so the model is
    # told and given the chance to write the thing itself -- which is the whole
    # point of the arm.
    if bad := forbidden_imports(code, extra_allowed_imports):
        raise ValueError(
            f"LLM-generated script imports {bad}, which it may not. Permitted: "
            f"numpy, pandas, scipy and the Python standard library"
            + (f", plus {sorted(extra_allowed_imports)}"
               if extra_allowed_imports else "")
            + ". In particular `oligobench` is the harness running this "
              "experiment and contains a ready-made binding-site search; "
              "importing it would substitute our implementation for yours. "
              "Everything the features need must be computed inside "
              "compute_features from the dataframe columns.")

    # Dry-run on a minimal dummy DataFrame to catch runtime errors
    # (NameError, AttributeError, wrong return type, etc.) before saving.
    try:
        import numpy as _np
        import pandas as _pd

        _dummy = _build_dry_run_frame(sample_df)

        _ns: dict = {"pd": _pd, "np": _np}
        exec(code, _ns)  # noqa: S102
        _result = _ns["compute_features"](_dummy)

        # Coerce list→tuple
        if isinstance(_result, list) and len(_result) == 2:
            _result = tuple(_result)
        if not (isinstance(_result, tuple) and len(_result) == 2):
            raise ValueError(
                f"compute_features must return a 2-tuple, got {type(_result).__name__}"
            )
        _feats, _names = _result
        _feats = _np.asarray(_feats, dtype=_np.float32)
        if _feats.ndim != 2 or _feats.shape[0] != len(_dummy):
            raise ValueError(
                f"compute_features returned shape {_feats.shape}, "
                f"expected ({len(_dummy)}, n_features)"
            )
        # Checked here so a missing or malformed FEATURE_NOTES is a retryable
        # failure like any other contract breach, rather than something noticed
        # after the call has been paid for. Skipped entirely when notes are off,
        # so nothing asks for something the prompt never requested.
        if feature_notes:
            validate_feature_notes(_ns.get("FEATURE_NOTES"), list(_names))
    except Exception as exc:
        raise ValueError(
            f"LLM-generated script failed dry-run: {exc}"
        ) from exc

    return code

"""The prompt text is a published artifact; pin it byte-for-byte.

`test_discovery_experiment.py` asserts the PROPERTIES the experiment depends on
-- that the task text never names the search, that the two modalities share
their tail, that no covariate reaches the model. This file asserts something
narrower and dumber: that the bytes have not changed at all.

Why both. A property test passes as long as the new wording still satisfies it,
so a rewrite that keeps every invariant still silently changes what the models
were asked. The paper's appendix reproduces these blocks verbatim, and a figure
in it is only honest while the harness still sends what the appendix shows. So
an edit to a prompt must fail here -- not to forbid the edit, but to make it
deliberate, and to say that the appendix now needs regenerating.

To accept an intended change:

    python scripts/show_prompts.py            # read what it now sends
    pytest tests/test_prompts.py --snapshot-update

and update the paper's appendix from `scripts/show_prompts.py` output in the
same commit.

The per-dataset schema blocks are deliberately NOT snapshotted: they are
generated from the frame the model actually receives, so they depend on the
dataset files and the transcript cache. `scripts/show_prompts.py --dataset KEY`
prints one live.
"""
from __future__ import annotations

import difflib
from pathlib import Path

import pytest

from oligobench.harness import llm_designer as L
from oligobench.harness import prompts as P

SNAPSHOTS = Path(__file__).parent / "prompt_snapshots"


def _blocks() -> dict[str, str]:
    """Every static block, keyed by its snapshot filename.

    Composed exactly as `compose_prompt` and `design_feature_script` compose
    them, so this cannot pass against text the harness does not send.
    """
    return {
        "system_prompt": L._SYSTEM_PROMPT.format(contract=L._contract(True)),
        "task_discovery_aso": P.BASE_TASK_TEXT["feature_design_discovery"],
        "task_discovery_sirna": P.BASE_TASK_TEXT["feature_design_discovery_sirna"],
        "env_stdlib": P.STDLIB_ONLY_PROMPT,
        "feature_notes": P.FEATURE_NOTES_PROMPT,
    }


@pytest.mark.parametrize("name", sorted(_blocks()))
def test_block_matches_its_snapshot(name: str, request):
    current = _blocks()[name]
    path = SNAPSHOTS / f"{name}.txt"

    if request.config.getoption("--snapshot-update", default=False):
        path.write_text(current)
        pytest.skip(f"snapshot updated: {path.name}")

    assert path.exists(), (
        f"no snapshot for {name!r}. Create it with:\n"
        f"    pytest tests/test_prompts.py --snapshot-update")

    expected = path.read_text()
    if current != expected:
        diff = "\n".join(difflib.unified_diff(
            expected.splitlines(), current.splitlines(),
            fromfile=f"{name}.txt (snapshot)", tofile=f"{name} (harness)",
            lineterm=""))
        pytest.fail(
            f"the harness no longer sends what the snapshot records.\n\n{diff}\n\n"
            f"If this change is intended, re-run with --snapshot-update and "
            f"regenerate the paper's appendix from scripts/show_prompts.py.")


def test_every_snapshot_has_a_block():
    """A snapshot left behind by a deleted prompt would assert nothing."""
    on_disk = {p.stem for p in SNAPSHOTS.glob("*.txt")}
    assert on_disk == set(_blocks()), (
        f"snapshots on disk: {sorted(on_disk)}\n"
        f"blocks in the harness: {sorted(_blocks())}")


def test_the_composed_message_is_exactly_its_parts():
    """No glue text sneaks in between the blocks at composition time.

    The appendix shows the blocks separately and states that one task text and
    one environment addendum are always present, with feature notes on top. If
    `compose_prompt` added a connecting sentence, every box would be accurate
    and the assembled prompt would still be something the paper never showed.
    """
    for modality, task in P.MODALITY_PROMPTS.items():
        composed = P.compose_prompt(task, feature_notes=True, vienna=False)
        assert composed == (P.BASE_TASK_TEXT[task]
                            + P.STDLIB_ONLY_PROMPT
                            + P.FEATURE_NOTES_PROMPT), modality

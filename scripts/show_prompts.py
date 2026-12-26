#!/usr/bin/env python3
"""Print the exact text the harness sends to a designer.

    python scripts/show_prompts.py                     # every static block
    python scripts/show_prompts.py --modality sirna     # the siRNA task text
    python scripts/show_prompts.py --dataset hwang_2024_1   # + its schema block

The prompt is assembled from a task text, exactly one environment addendum, and
the feature-notes addendum (`prompts.compose_prompt`), under a system prompt
that fixes the output contract and says nothing about the problem. This script
composes them the same way the stage does, so what it prints is what a model
receives -- there is no second copy of the text to drift out of step.

With `--dataset` it also prints the per-dataset schema block, which is generated
from the frame the model will actually be handed rather than written by hand.
That requires the dataset, so it downloads it on first use; the transcript cache
must be populated too (`scripts/fetch_transcripts.py`).

The paper's appendix reproduces these blocks verbatim. `tests/test_prompts.py`
asserts the static ones still match the snapshots under `tests/prompt_snapshots/`,
so an edit to a prompt fails a test rather than silently invalidating a figure.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from oligobench.harness import llm_designer as L  # noqa: E402
from oligobench.harness import prompts as P  # noqa: E402


def static_blocks(modality: str, feature_notes: bool = True,
                  vienna: bool = False) -> dict[str, str]:
    """Every block that is a constant, keyed by the name the paper gives it."""
    task = P.MODALITY_PROMPTS[modality]
    return {
        "System prompt": L._SYSTEM_PROMPT.format(contract=L._contract(feature_notes)),
        f"Task prompt (discovery, {modality})": P.BASE_TASK_TEXT[task],
        "Environment addendum": (P.vienna_prompt() if vienna
                                 else P.STDLIB_ONLY_PROMPT),
        **({"Feature-notes addendum": P.FEATURE_NOTES_PROMPT}
           if feature_notes else {}),
    }


def _box(title: str, body: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")
    print(body.rstrip())


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modality", choices=("aso", "sirna"), default="aso",
                    help="Which task text to show (default: aso).")
    ap.add_argument("--dataset", default=None, metavar="KEY",
                    help="Also generate this dataset's schema block, from the "
                         "real frame. Downloads the dataset if not cached.")
    ap.add_argument("--vienna", action="store_true",
                    help="Show the ViennaRNA environment addendum instead of "
                         "the standard-library one.")
    ap.add_argument("--no-feature-notes", action="store_false",
                    dest="feature_notes",
                    help="Omit the feature-notes addendum.")
    ap.add_argument("--composed", action="store_true",
                    help="Combine the task and addenda. Supply --dataset to "
                         "include the full user message.")
    a = ap.parse_args()

    task = P.MODALITY_PROMPTS[a.modality]

    description = None
    if a.dataset:
        from oligobench import config as C
        from oligobench import llm_design, rows

        # The same path the stage takes: select the allowlisted columns into the
        # frame the model is handed, then describe that frame -- so the block
        # cannot describe a schema the model will not receive.
        mode, ctx = "transcript", C.WINDOWS[0]
        frames = (rows.sirna_frames(verbose=False) if a.modality == "sirna"
                  else rows.full_frames(verbose=False))
        if a.dataset not in frames:
            raise SystemExit(
                f"{a.dataset!r} is not one of the {a.modality} datasets: "
                f"{sorted(frames)}")
        df = frames[a.dataset]
        X_df = llm_design.llm_frame(df, mode, ctx)
        description = llm_design.dataset_description(
            X_df, a.dataset, mode, ctx, llm_design.site_slots(df), a.modality)

    if a.composed:
        text = P.compose_prompt(task, feature_notes=a.feature_notes, vienna=a.vienna)
        messages = L.build_messages(text, description or "", a.feature_notes)
        _box("System prompt", messages.system)
        if description is None:
            _box(f"Task and addenda ({a.modality})", text)
        else:
            _box(f"User message ({a.dataset})", messages.user)
    else:
        for title, body in static_blocks(a.modality, a.feature_notes, a.vienna).items():
            _box(title, body)
        if description is not None:
            _box(f"Dataset description ({a.dataset}, as sent)", description)
    return 0


if __name__ == "__main__":
    sys.exit(main())

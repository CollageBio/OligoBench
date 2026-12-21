#!/usr/bin/env python3
"""Stage 00 -- locate every ASO on its target transcript, and audit coverage.

    python scripts/run_binding_site.py

Takes roughly four minutes. Everything downstream depends on this stage: the
diagnosis it writes is what defines the Part 2 row set.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _run import run_dir, snapshot  # noqa: E402

from oligobench import binding_site, config as C  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()
    C.validate()

    if not C.TRANSCRIPTS.exists():
        print(f"ERROR: no cached transcripts at {C.TRANSCRIPTS}", file=sys.stderr)
        return 2

    with run_dir("binding_site", {"modality": "aso", "datasets": C.DATASETS,
                                  "max_score": C.MAX_SCORE}) as d:
        snapshot(binding_site.run(d), d)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

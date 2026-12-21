#!/usr/bin/env python3
"""Every OligoBench run on disk, with its outcome.

There is no `latest` pointer. Run directories are timestamped in a sortable
fixed-width format, and `run.json` records what happened, so this reads both and
shows you which run to use rather than maintaining a symlink that claims to know.
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _run import RESULTS, run_records  # noqa: E402

MARK = {"ok": "ok    ", "failed": "FAILED", "running": "unfinished",
        "unknown": "?     "}


def main() -> int:
    stages = defaultdict(list)
    for stage, d, record in run_records():
        if len(sys.argv) == 1 or stage in sys.argv[1:]:
            stages[stage].append((d, record))
    if not stages:
        print(f"No runs under {RESULTS}")
        return 0

    for stage, runs in sorted(stages.items()):
        print(f"\n{stage}")
        runs.sort(key=lambda run: run[0].name)
        latest = next((d for d, rec in reversed(runs) if rec.get("status") == "ok"),
                      None)
        for d, rec in runs:
            status = rec.get("status", "unknown")
            elapsed = rec.get("elapsed_s")
            dirty = " dirty-tree" if rec.get("git_dirty") else ""
            newest = "  <- newest ok" if d == latest else ""
            print(f"  {d.relative_to(RESULTS)}  {MARK.get(status, status):10s}"
                  f"{f'{elapsed:>8.1f}s' if elapsed else '':>10s}"
                  f"  sha {rec.get('code_sha256', '?')}{dirty}{newest}")
    print(f"\nPaths are relative to {RESULTS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

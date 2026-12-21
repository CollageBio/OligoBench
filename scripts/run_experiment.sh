#!/usr/bin/env bash
#
# OligoBench — the single entry point for running an experiment.
#
#   run_experiment.sh <command> [options]
#
# COMMANDS
#   fetch-transcripts           Populate the reference transcript cache from
#                               NCBI. Run this FIRST: every stage drops rows
#                               whose target gene has no cached transcript, so a
#                               partial cache quietly shrinks the benchmark.
#   binding-site                Locate every ASO on its target. Needed only by
#                               the site-aware and ViennaRNA arms, not by the
#                               feature-discovery experiment.
#   oligogym-baselines          Reproduce the published OligoGym benchmark on the
#                               two ASO datasets (their data, their protocol,
#                               oligonucleotide only).
#   oligogym-baselines-sirna    The same reproduction on the two siRNA datasets:
#                               OligoGym's own winner there is the CNN on
#                               ohe_full, so it runs that cell rather than a
#                               featuriser sweep.
#   oligobench-baselines        Our target-aware baselines — the ladder every
#                               AI arm is measured against.
#   oligobench-baselines-quick  The same, minus the ViennaRNA arms (much faster).
#   gene-identity               Does the target gene alone carry the signal?
#   llm-design                  The LLM feature-design arm. Reports its own
#                               scores only; comparing them to the baselines is
#                               a separate step, done from the results CSVs.
#   custom [options]            Any other combination — see OPTIONS.
#   list                        Show the presets and every valid option value.
#   report [--run DIR]          Score table + the site-discovery audit for a
#                               feature-discovery run (default: the newest).
#   prompts [options]           Print the exact text sent to a designer.
#   runs [stage ...]            Every run on disk, with its outcome, so you can
#                               pick one by timestamp and health.
#   params <preset>             Every parameter for a preset, with its default.
#   all [--with-llm]            binding-site, then both baseline experiments.
#                               The AI arm is EXCLUDED unless --with-llm, because
#                               it spends API calls and the others do not.
#
# OPTIONS  (accepted by the preset commands and by `custom`; a flag overrides
#           whatever the preset set)
#   --rows {all,located}       which measurements to use
#   --datasets DS [DS ...]     restrict to some datasets
#   --featurizers F [F ...]    sweep these ASO encodings (oligogym shape)
#   --arms ARM [ARM ...]       build these target-aware blocks (oligobench shape)
#   --models M [M ...]         model families to fit
#   --reference {paper,baseline,none}
#   --gene-identity            also run the target-gene one-hot
#   --seed N / --folds N
#   --binding-site PATH        diagnosis CSV (default: newest ok run; printed)
#   --name NAME                names the run directory and experiment in results.csv
#
#   llm-design also accepts:
#   --dry-run                  build and log everything, make no API calls
#   --baselines-only           score only the bare comparator arms: no API key,
#                              no model call, local compute only
#   --llms PROVIDER/MODEL ...  which models to run (default: `run:` in the roster)
#   --llm-param [MODEL:]K=V    override a parameter for this run; repeatable
#   --llm-config PATH          use a different roster file
#   --list-llms                show the roster and each model's parameters
#   --vienna / --no-vienna     let the model call the ViennaRNA programs while
#                              it designs features. A SECOND experiment, not an
#                              upgrade: identical task text and columns either
#                              way, so a score difference is attributable to
#                              ViennaRNA. Needs `uv sync --extra structure`.
#   --mcp / --no-mcp           same idea, for Paperclip literature access
#
#   Models and their parameters live in configs/llms.yaml. Add a model by
#   appending to that file -- no code change.
#
# EXAMPLES
#   run_experiment.sh binding-site
#   run_experiment.sh oligogym-baselines
#   run_experiment.sh oligogym-baselines --datasets mcquisten_2007_1
#   run_experiment.sh oligobench-baselines --arms aso-only site-kmer
#   run_experiment.sh custom --rows located --arms aso-only structure \
#                            --models RandomForestModel --reference baseline \
#                            --name structure-only
#   run_experiment.sh llm-design --dry-run
#   run_experiment.sh llm-design --discovery --baselines-only
#   run_experiment.sh llm-design --list-llms
#   run_experiment.sh llm-design --llms anthropic/claude-opus-5 \
#                                --llm-param anthropic/claude-opus-5:max_tokens=32000
#   run_experiment.sh llm-design --vienna --llms anthropic/claude-opus-5
#
# Results land in results/oligobench/<timestamp>__<description>/, one directory per
# run, never overwritten. Timestamps are YYYY-MM-DD_HHMMSS, which sorts
# chronologically; `run.json` records the outcome. `run_experiment.sh runs`
# lists both. Where a stage needs an earlier stage's output it defaults to the
# newest run that finished ok, and prints which one it picked.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"

# Interpreter, in order of preference:
#   1. $PYTHON, if you set it
#   2. the active virtualenv -- this is the `uv run ...` case, where uv has
#      already synced the environment and put it on PATH
#   3. uv itself, so a bare `./run_experiment.sh` still gets a synced env
#   4. the project .venv, then whatever python3 is around
if [[ -n "${PYTHON:-}" ]]; then
  PY=("$PYTHON")
elif [[ -n "${VIRTUAL_ENV:-}" && -x "$VIRTUAL_ENV/bin/python" ]]; then
  PY=("$VIRTUAL_ENV/bin/python")
elif command -v uv >/dev/null 2>&1; then
  PY=(uv run --project "$ROOT" --quiet python)
elif [[ -x "$ROOT/.venv/bin/python" ]]; then
  PY=("$ROOT/.venv/bin/python")
else
  PY=(python3)
fi

usage() { sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//; $d'; }

[[ $# -eq 0 ]] && { usage; exit 0; }

cmd="$1"; shift || true

case "$cmd" in
  -h|--help|help)
    usage ;;

  list)
    "${PY[@]}" "$HERE/_experiment_cli.py" --list ;;

  params|describe)
    [[ $# -ge 1 ]] || { echo "usage: run_experiment.sh params <preset>" >&2; exit 64; }
    "${PY[@]}" "$HERE/_experiment_cli.py" --describe "$1" ;;

  fetch-transcripts)
    exec "${PY[@]}" "$HERE/fetch_transcripts.py" "$@" ;;

  report)
    exec "${PY[@]}" "$HERE/report_results.py" "$@" ;;

  prompts)
    exec "${PY[@]}" "$HERE/show_prompts.py" "$@" ;;

  binding-site)
    exec "${PY[@]}" "$HERE/run_binding_site.py" "$@" ;;

  runs)
    exec "${PY[@]}" "$HERE/run_list.py" "$@" ;;
  llm-design)
    exec "${PY[@]}" "$HERE/run_llm_design.py" "$@" ;;

  oligogym-baselines|oligogym-baselines-sirna|oligobench-baselines|oligobench-baselines-quick|gene-identity)
    exec "${PY[@]}" "$HERE/_experiment_cli.py" --preset "$cmd" "$@" ;;

  part1|part2|part1-gene|part2-quick)
    # Former names, kept so existing commands and notes still work.
    declare -A _ALIAS=( [part1]=oligogym-baselines [part2]=oligobench-baselines
                        [part1-gene]=gene-identity
                        [part2-quick]=oligobench-baselines-quick )
    printf 'note: "%s" is now "%s"\n\n' "$cmd" "${_ALIAS[$cmd]}" >&2
    exec "${PY[@]}" "$HERE/_experiment_cli.py" --preset "${_ALIAS[$cmd]}" "$@" ;;

  custom)
    exec "${PY[@]}" "$HERE/_experiment_cli.py" "$@" ;;

  all)
    # Sequential and fail-fast: each stage consumes the previous one's output,
    # so continuing past a failure would score against stale inputs.
    with_llm=0
    for arg in "$@"; do
      case "$arg" in
        --with-llm) with_llm=1 ;;
        *) echo "unknown option for 'all': $arg" >&2; exit 64 ;;
      esac
    done
    # Idempotent and nearly free once the cache is warm, but it has to come
    # first: every later stage silently drops rows whose gene it cannot find.
    "${PY[@]}" "$HERE/fetch_transcripts.py"
    "${PY[@]}" "$HERE/run_binding_site.py"
    "${PY[@]}" "$HERE/_experiment_cli.py" --preset oligogym-baselines
    "${PY[@]}" "$HERE/_experiment_cli.py" --preset oligobench-baselines
    if [[ "$with_llm" -eq 1 ]]; then
      "${PY[@]}" "$HERE/run_llm_design.py"
      "${PY[@]}" "$HERE/report_results.py"
    else
      printf '\nSkipped llm-design (it spends API calls).\n'
      printf 'Add --with-llm to include it, or run it separately:\n'
      printf '    %s llm-design\n' "${BASH_SOURCE[0]}"
      printf 'Its comparator baselines need no key and can be run now:\n'
      printf '    %s llm-design --discovery --baselines-only\n' \
        "${BASH_SOURCE[0]}"
    fi
    printf '\nAll stages complete. Results: %s\n' "$ROOT/results/oligobench" ;;

  *)
    printf 'unknown command: %s\n\n' "$cmd" >&2
    usage >&2
    exit 64 ;;
esac

# OligoBench experiment guide

Run commands from the repository root. The [quickstart](../README.md#quickstart)
walks through installation, transcript fetching and a first discovery run.

## Setup

```bash
uv sync
scripts/run_experiment.sh list
scripts/run_experiment.sh params oligogym-baselines
scripts/run_experiment.sh llm-design --help
```

The wrapper uses `$PYTHON` if set, then an active virtual environment,
`uv run`, the project's `.venv`, or `python3`, in that order. For optional
dependencies, include the extras you need when syncing the environment.

| Extra | Used by |
|---|---|
| `uv sync --extra structure` | ViennaRNA baselines, `all` and `llm-design --vienna` |
| `uv sync --extra catboost` | `CatBoostModel` |
| `uv sync --extra dev` | pytest and Ruff |

## Choose a workflow

### Reproduce OligoGym

These presets use public datasets and published reference scores. They need
neither a transcript cache nor provider keys. Each excludes `negative_control`.

```bash
scripts/run_experiment.sh oligogym-baselines
scripts/run_experiment.sh oligogym-baselines-sirna
```

The ASO preset sweeps eight encodings. It fits random forest on OpenASO and
both random forest and XGBoost on ASOptimizer. The siRNA preset fits
`OligoGymCNN` with `ohe_full` on Huesken and Ichihara. Both presets write to
the `oligogym` stage. Their result CSVs include reference comparisons where
available.

### Discover features from whole transcripts

Set `NCBI_EMAIL` in the environment or in the repository's `.env` before
downloading transcripts. `fetch-transcripts --dry-run` reads the datasets
and checks local coverage without making NCBI requests.

```bash
scripts/run_experiment.sh fetch-transcripts
scripts/run_experiment.sh llm-design --discovery --dry-run
scripts/run_experiment.sh llm-design --discovery --baselines-only \
    --models RandomForestModel
scripts/run_experiment.sh report
```

`--discovery` selects the full row set, transcript input and the discovery
prompt for the chosen modality. Add `--modality sirna` to any of these
`llm-design` commands for the two siRNA datasets. The default is ASO.
A binding-site run is optional for ASO discovery and unused for siRNA.

| Design option | Provider calls | What the run produces |
|---|---|---|
| `--dry-run` | No | Input descriptions and prompt files, without scores |
| `--baselines-only` | No | Scores for the bare base arms, excluding `llm-only` |
| `--with-baseline` | Yes | Generated features and scores, plus matching bare baselines |
| None of these | Yes | Generated features and scores |

The following command makes billable calls with the
[configured designer](../README.md#llm-api-keys) and executes generated code
locally. Each generation is reused across the selected arms and predictors.

```bash
scripts/run_experiment.sh llm-design --discovery --with-baseline \
    --models RandomForestModel
scripts/run_experiment.sh report --csv summary.csv
```

The default discovery arms are `aso-only` and `llm-only`. The first appends
generated features to the oligonucleotide encoding. The second scores them
alone. `aso-only+gene` is also available on full rows as a diagnostic. The
default predictor list includes random forest for both modalities and XGBoost
for ASO. Inspect `aso_block` in the CSV for the actual baseline encoding.

### Evaluate located ASO sites

After fetching transcripts, create the diagnosis and run the two-arm preset.

```bash
scripts/run_experiment.sh binding-site
scripts/run_experiment.sh oligobench-baselines-quick
scripts/run_experiment.sh llm-design --prompts feature_design --dry-run
```

Located experiments keep ASOs found by the search and exclude
`negative_control` and `HBV`. The window includes the site and 50 nucleotides
on each side. The search and window reader concatenate the FASTA records for
each gene. Whole-transcript discovery selects a single record instead.

**Specify `--prompts feature_design` for window input.** The current CLI
defaults to located rows and a window, while the Python runner selects a
whole-transcript prompt if no prompt is supplied. That combination fails
validation. To score a window design with matching comparators, replace
`--dry-run` above with `--with-baseline`. The default window arms are
`aso-only` and `site-kmer`.

The full preset requires ViennaRNA. It evaluates all nine arms below.
The quick preset runs only `aso-only` and `site-kmer`.

```bash
uv sync --extra structure
scripts/run_experiment.sh oligobench-baselines
```

| Baseline arm | What it adds to the oligonucleotide encoding |
|---|---|
| `aso-only` | Nothing |
| `site-onehot` | Per-base window encoding with a site mask |
| `site-kmer` | Separate k-mer counts for the upstream flank, site and downstream flank |
| `aso-only+gene`, `site-onehot+gene`, `site-kmer+gene` | Target-gene indicators added to the respective arm |
| `vienna-all` | ViennaRNA features for the window |
| `site-onehot+vienna-all`, `site-kmer+vienna-all` | Window sequence encoding plus ViennaRNA features |

`all` runs `fetch-transcripts`, `binding-site`, `oligogym-baselines` and
`oligobench-baselines` in order. It omits the siRNA reproduction and
discovery. `all --with-llm` then invokes bare `llm-design` and requests a
report, so it encounters the prompt mismatch above. Run the explicit design
command for your experiment separately.

## Customise an experiment

### Baseline presets

`gene-identity` compares the ASO encoding, target-gene indicators alone, and
their combination on the same rows as the ASO reproduction. `custom` builds a
specification from flags. Use `params` to inspect any named preset.

```bash
scripts/run_experiment.sh params gene-identity
scripts/run_experiment.sh oligogym-baselines --datasets mcquisten_2007_1 \
    --featurizers kmer_123_mod
scripts/run_experiment.sh custom --rows located --arms aso-only site-kmer \
    --models RandomForestModel --reference baseline --name site-comparison
```

| Option | Effect |
|---|---|
| `--rows all` or `--rows located` | Select reproduction or located rows |
| `--datasets DS ...` | Restrict the preset to selected dataset keys |
| `--featurizers F ...` or `--arms ARM ...` | Sweep encodings or build baseline arms |
| `--models M ...` | Set the predictor families for all selected datasets |
| `--reference paper` | Compare to published scores on all rows with the random split |
| `--reference baseline` | Compare to `aso-only`, which must be included in the arms |
| `--reference none` | Score without a comparator |
| `--gene-identity` | Add gene indicators alone and alongside the first feature block |
| `--split gene-disjoint` | Hold out whole genes. Baseline presets require located rows for this split. |
| `--seed N`, `--folds N` | Set the shuffle seed and fold count |
| `--binding-site PATH` | Pin a diagnosis CSV. The default is the newest successful binding-site run. |
| `--name NAME` | Name the experiment in the directory and score table |

### Designer settings

[`configs/llms.yaml`](../configs/llms.yaml) contains shared `defaults`, per-model
`params` under `models`, and the default selection under `run`. The flags below
override the roster for one run.

```bash
scripts/run_experiment.sh llm-design --list-llms
scripts/run_experiment.sh llm-design --discovery --dry-run \
    --llms openai/your-model-id \
    --llm-param openai/your-model-id:max_tokens=16384
```

| Option | Effect |
|---|---|
| `--llms PROVIDER/MODEL ...` | Select one or more designers |
| `--llm-config PATH` | Read an alternative YAML roster |
| `--llm-param KEY=VALUE` | Override a setting for all selected designers. Prefix it with `PROVIDER/MODEL:` to limit the override. Repeat for multiple settings. |
| `--models M ...`, `--arms ARM ...` | Select downstream predictors and base arms |
| `--split gene-disjoint` | Hold out entire target genes on discovery or located rows |
| `--no-aso-chemistry` | Use the plain molecule sequence in discovery inputs. The default uses HELM. Baseline encoding still follows the dataset and predictor lookup. |
| `--no-feature-notes` | Omit the request for explanations of individual features |
| `--vienna` | Allow generated scripts to use ViennaRNA. Requires the `structure` extra and conflicts with `vienna-all` arms. |
| `--mcp` | Enable Paperclip literature access for Anthropic or OpenAI. Set `PAPERCLIP_API_KEY`. |

For an explicit input configuration, omit `--discovery` and set `--rows`,
`--input-mode` and `--prompts` together. For example, the following dry run
uses curated isoforms with their FASTA headers. The descriptions can reveal
gene names, unlike the default transcript input.

```bash
scripts/run_experiment.sh llm-design --dry-run --rows full \
    --input-mode isoforms --prompts feature_design_discovery
```

## Output

Each run has one directory under `results/oligobench/`. A standard discovery
baseline looks like this.

```text
2026-12-20_173305__baseline__aso__RandomForest/
├── results.csv
├── replay.zip
├── run.json
└── console.log
```

Folder names show the timestamp, run type or preset, modality and model.
Baseline and preset runs show the predictor. Design runs show the designer.
For a sweep, `RandomForest+1` means one additional model. Check `run.json`
for all models, datasets, row selection and splits.

The stage in `run.json` still supports the filters `binding_site`, `oligogym`,
`experiment_<name>` and `llm_design`. The last includes `--baselines-only`.
The commands also find older runs inside stage directories.

```bash
scripts/run_experiment.sh runs
scripts/run_experiment.sh runs llm_design
scripts/run_experiment.sh report
```

| File | Contents |
|---|---|
| `results.csv` | Scores for a baseline, preset, custom experiment or design run. Dry runs omit this file. |
| `run.json` | Resolved settings, command, code hash, package versions, Git state, timing and status. Design runs include the roster in `config.llms`. |
| `console.log` | Progress, dataset coverage, warnings and fit summaries |
| `gene_disjoint_folds.json` | Held-out genes for each fold when using a gene-disjoint split |
| `site_discovery.csv` | Summary of generated-script audits when available |
| `prompt_sources.zip` | Markdown sources read at the start of a design or dry run, including uncommitted edits |
| `replay.zip` | Local scoring inputs and fold predictions for scored `llm-design` runs, including `--baselines-only` |

The binding-site stage produces `binding_site_diagnosis.csv`, `gene_coverage.csv`
and `gene_fasta_availability.csv` for downstream use.

For a design score, `experiment_id` names its subfolder. Each folder contains
`config.json` for the experiment identity and status, and `prompt_payload.json`
for the initial system and user messages, composed task, dataset description
and settings. Each entry in `hopper_attempts` records the messages passed to
Hopper before the call, including any corrective message. Returned text,
validation errors and provider request details are saved when available.
Streaming and provider-managed tools can limit what the adapter exposes.
Dry runs prepare the initial messages without calling a provider.

A successful generation can also produce `feature_script.py`, `features.npz`
(matrix and ordered names), `feature_notes.csv` and `site_discovery.json`.
Literature-enabled runs record tool activity in `mcp_calls.json`.

### Rechecking a score

Use `dataset` and `fit_id` from a scored row of `results.csv` to find the
corresponding files in `replay.zip`. Keep the archive private if the inputs
are sensitive. It includes the local scoring labels, which are excluded
from the prompt.

- `<dataset>/y.npy` holds labels in row order. `rows.csv` holds the groups
  and any available site annotations.
- `<dataset>/<input_mode>.json` records the input frame for generated code.
  To recover a column, read `values[i]` for each `i` in its `indices` array.
- `<dataset>/baseline/<model>/<base_arm>.npy` holds the baseline matrix when
  present. The experiment folder stores the generated matrix in `features.npz`.
- `fits/<fit_id>/fit.json` records the predictor settings and unrounded scores.
  Each numbered fold contains `train.npy`, `test.npy` and `pred.npy`. Compute
  the correlation between `y[test]` and `pred` for each fold, then average the
  fold correlations to reproduce the reported score.

These files let you check a result without repeating a generation or fit.
Fresh API responses and stochastic model fits can vary.

### Reading the results

`report` defaults to the newest successful `llm_design` run, including dry runs.
Use `report --run DIR` to choose a scored design or comparator run. The report
also reads the older `llm_feature_design_results.csv` filename. Open preset and
custom experiment scores directly in `results.csv`.

The report reads one run at a time. A separate `--baselines-only` run cannot supply the delta for a
later design run. Use `--with-baseline` for that comparison.

The table groups results by base arm, predictor and split. For each dataset,
`PCC` is the mean test-set Pearson correlation, `delta` is the change from the
matching baseline, and `nf` counts features in the baseline or generated block.
`?` indicates a missing comparator. `--csv FILE` exports successful designer
rows. Check the original CSV for failures even when `run.json` says `ok`.

The [evaluation protocol](../README.md#results-and-reproducibility) fixes
splits for a given row set. Compare runs only when the inputs, splits and
predictors match. Model fits and generated code can vary.

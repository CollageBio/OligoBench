# OligoBench 🧬

OligoBench is a framework for evaluating how well foundation models discover
biological features that can guide the design of therapeutic oligonucleotides.
It uses experimental data to test whether those features help predict RNA
knockdown, the reduction in target RNA levels after treatment.

![OligoBench compares activity predictions from oligonucleotide features alone with predictions that also use features proposed by a foundation model.](assets/oligobench-overview.png)

## What the benchmark asks

**Which properties of an oligonucleotide and its RNA target are worth measuring?**

A model might propose measuring how accessible a binding site is or how
strongly the two sequences could pair. OligoBench asks the model to write
code to compute features without seeing the measured activity. It then tests
whether those features improve on a predictor that uses the oligonucleotide
alone and checks how the code uses the target RNA.

## Quickstart

### 1. Install OligoBench

You'll need Git, Bash, [uv](https://docs.astral.sh/uv/) and Python 3.11 or
newer. Run the following commands, then stay in the repository root.

```bash
git clone https://github.com/CollageBio/OligoBench.git
cd OligoBench
uv sync
cp -n .env.example .env
```

### 2. Download the data

Set `NCBI_EMAIL` in `.env` to your contact address. `NCBI_API_KEY` is optional.
The first run downloads the activity datasets and fetches reference transcripts
from NCBI. Subsequent runs reuse cached files.

```bash
scripts/run_experiment.sh fetch-transcripts
```

### 3. Run the baselines

Each baseline uses a random forest to predict activity from the oligonucleotide
alone. Each run covers both datasets for its modality and needs no LLM API key.
Run `report` after each experiment to see its scores.

**Antisense oligonucleotides (ASO)**

```bash
scripts/run_experiment.sh llm-design --discovery --modality aso --baselines-only --models RandomForestModel
scripts/run_experiment.sh report
```

**Small interfering RNA (siRNA)**

```bash
scripts/run_experiment.sh llm-design --discovery --modality sirna --baselines-only --models RandomForestModel
scripts/run_experiment.sh report
```

### 4. Run an LLM feature design experiment

Pass the model directly to `--llms` as `provider/model-id`. This ASO discovery
example uses Gemini 3.8 Flash to design features and `RandomForestModel` to
score them.

**Dry run** (no API key required)

Preview the prompts and input descriptions in each dataset's
`prompt_payload.json` without calling Gemini or fitting a predictor.

```bash
scripts/run_experiment.sh llm-design --discovery --modality aso \
  --llms google/gemini-3.8-flash --dry-run --models RandomForestModel
```

The `not in the roster` notice is expected for this model. OligoBench uses
the shared defaults from [`configs/llms.yaml`](configs/llms.yaml) plus any
`--llm-param` overrides.

**Live run with a baseline**

Set [`GEMINI_API_KEY`](#llm-api-keys) in `.env` and make sure your account
can access the model. **This step makes billable API calls and executes
generated Python locally.** The `--with-baseline` flag refits the baseline
on the same rows and splits for a direct comparison.

```bash
scripts/run_experiment.sh llm-design --discovery --modality aso \
  --llms google/gemini-3.8-flash --with-baseline --models RandomForestModel
scripts/run_experiment.sh report
```

For siRNA, use `--modality sirna` in both commands.

**Optional** — List the models and settings in [`configs/llms.yaml`](configs/llms.yaml).
The `models` section defines the list, and `run` selects the default when
you omit `--llms`.

```bash
scripts/run_experiment.sh llm-design --list-llms
```

## Currently supported datasets

The activity datasets come from [OligoGym](https://github.com/Roche/OligoGym).
The discovery benchmark uses measurements with a valid target and a cached
reference transcript. The number of scored rows can vary with transcript coverage.

| Dataset | Modality | Source measurements | Rows scored in the paper |
|---|---|---:|---:|
| OpenASO | ASO | 3,913 | 3,912 |
| ASOptimizer | ASO | 32,602 | 30,749 |
| Huesken | siRNA | 2,431 | 2,431 |
| Ichihara | siRNA | 419 | 407 |
| **Total** | | **39,365** | **37,499** |

## LLM API keys

OligoBench uses [Hopper](https://pypi.org/project/medicalsphere-hopper/) to
call LLMs through a common interface. The paper uses the eight providers
below. Set only the keys you need in your private `.env` file or shell
environment.

| Provider | Prefix for `--llms` | Environment variable |
|---|---|---|
| Anthropic | `anthropic/` | `ANTHROPIC_API_KEY` |
| OpenAI | `openai/` | `OPENAI_API_KEY` |
| Google | `google/` or `gemini/` | `GEMINI_API_KEY` |
| xAI | `grok/` | `XAI_API_KEY` |
| Meta | `meta/` | `META_API_KEY` |
| Alibaba Cloud | `qwen/` | `DASHSCOPE_API_KEY` |
| Z.ai | `zai/` | `ZAI_API_KEY` |
| Moonshot AI | `kimi/` | `MOONSHOT_API_KEY` |

See [`.env.example`](.env.example) for the key template and
[`configs/llms.yaml`](configs/llms.yaml) for model settings.

## Results and reproducibility

`report` defaults to the latest successful design or baseline run, which
can be a dry run without scores. To inspect a specific run, list the folders
and replace `RUN_FOLDER` with the name of a scored run.

```bash
scripts/run_experiment.sh runs llm_design
scripts/run_experiment.sh report --run results/oligobench/RUN_FOLDER
```

Each scored run stores scores in `results.csv`, settings and software versions
in `run.json`, and progress and warnings in `console.log`.

The report shows mean test Pearson correlation (PCC) across five random
splits. A positive `delta` means the added features improved PCC over the
matching baseline. The splits repeat for the same rows and settings, while
model fits and generated features can vary.

See the [experiment guide](scripts/README.md) for more options and output details.

## Citing OligoBench

If you use OligoBench, please cite our [paper on arXiv](https://arxiv.org/abs/2612.36282).

```bibtex
@article{hosseini2026oligobench,
  title   = {OligoBench: Benchmarking Foundation Models for Biological Feature Discovery in Oligonucleotide Design},
  author  = {Hosseini, Pedram and Kral, Alexander J and Hosseini, Poorya},
  journal = {arXiv preprint arXiv:2612.36282},
  year    = {2026}
}
```

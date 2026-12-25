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

First, add your [provider's API key](#llm-api-keys) to `.env` and make sure
your account can access the model. List the configured models and their settings.

```bash
scripts/run_experiment.sh llm-design --list-llms
```

Replace `openai/your-model-id` with your chosen `provider/model-id`. The dry run
saves the prompts and input descriptions in `prompt_payload.json` for each
dataset without making an API call or fitting a predictor.

```bash
DESIGNER="openai/your-model-id"
scripts/run_experiment.sh llm-design --discovery --modality aso --llms "$DESIGNER" --dry-run --models RandomForestModel
```

In the same shell, run the comparison. **This step makes billable API calls
and executes generated Python locally.** For siRNA, use `--modality sirna`
in both the dry run and the live run.

```bash
scripts/run_experiment.sh llm-design --discovery --modality aso --llms "$DESIGNER" --with-baseline --models RandomForestModel
scripts/run_experiment.sh report
```

`--llms` selects the model that designs features. `--models` selects the
predictor that scores them. `--with-baseline` refits the baseline in the same
run so both predictions use identical rows and splits.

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

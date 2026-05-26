# EpiCurveBench

A benchmark for evaluating Vision Language Models (VLMs) on extracting numerical data from epidemic curve chart images.

- **Dataset:** https://huggingface.co/datasets/tberkane/EpiCurveBench
- **Paper:** arXiv link coming soon <!-- TODO: replace with https://arxiv.org/abs/XXXX.XXXXX once the preprint is live -->

## Overview

EpiCurveBench measures how accurately VLMs can read epidemiological charts and extract tabular data. The benchmark includes:

- **Data extraction pipeline** supporting multiple VLM providers (GPT, Claude, Gemini, Qwen)
- **Evaluation metrics** tailored for epidemiological time series data
- **Error analysis** with detailed breakdown by error category

## Installation

```bash
# Clone the repository
git clone https://github.com/tberkane/EpiCurveBench.git
cd EpiCurveBench

# Install dependencies
pip install -r requirements.txt
```

## Data

The benchmark images, ground-truth tables, and metadata are hosted on the Hugging Face Hub at
[tberkane/EpiCurveBench](https://huggingface.co/datasets/tberkane/EpiCurveBench).
Download them into `data/EpiCurveBench/` so the default paths below resolve:

```bash
pip install huggingface_hub
hf download tberkane/EpiCurveBench --repo-type dataset --local-dir data/EpiCurveBench
```

This populates `data/EpiCurveBench/{images,tables,metadata.csv}`.

## Configuration

Create a `.env` file with your API keys:

```bash
OPENAI_API_KEY=your_openai_key
ANTHROPIC_API_KEY=your_anthropic_key
GOOGLE_API_KEY=your_google_key
OPENROUTER_API_KEY=your_openrouter_key
```

## Usage

### Data Extraction

Extract numerical data from epidemic curve images using VLMs:

```bash
# Run extraction with all models on a subset of images
python extract.py --subset 100

# Run with specific model(s)
python extract.py --model gpt claude --subset 50

# Run on all images
python extract.py --all
```

**Arguments:**
| Argument | Description | Default |
|----------|-------------|---------|
| `--dataset` | Path to image directory | `data/EpiCurveBench/images` |
| `--output` | Output directory for predictions | `outputs` |
| `--model` | Model(s) to use: `gpt`, `claude`, `gemini`, `qwen` | all |
| `--subset` | Number of random images to process | - |
| `--all` | Process all images | False |
| `--seed` | Random seed for reproducibility | 42 |

### Evaluation

Evaluate extracted data against ground truth:

```bash
# Evaluate all models with RMS_F1 metric
python evaluate.py

# Evaluate specific model with ECS metric
python evaluate.py --model claude --metric ecs

# Generate detailed error analysis
python evaluate.py --error-breakdown --error-analysis-file error_analysis.json

# Evaluate specific image range
python evaluate.py --images 1-100
```

**Arguments:**
| Argument | Description | Default |
|----------|-------------|---------|
| `--output-dir` | Directory with model predictions | `outputs/EpiCurveBench` |
| `--gt-dir` | Directory with ground truth CSVs | `data/EpiCurveBench/tables` |
| `--model` | Model(s) to evaluate | all |
| `--metric` | Metric(s): `rms_f1`, `ecs`, `scrm`, `dtw` | `rms_f1` |
| `--images` | Image range (e.g., `1-100` or `1,5,10`) | all |
| `--error-breakdown` | Show error category breakdown | False |
| `--verbose` | Detailed debug output | False |
| `--save-per-image` | Save per-image results | False |
| `--save-per-series` | Save per-series analysis | False |

## Data Format

### Ground Truth Tables

CSV files with the following structure:

```csv
Time,Case Count,Death Count
MIN,0,0
MAX,1000,100
Jan 1,10,1
Jan 2,15,2
...
```

- First row: Column headers (time axis label, followed by series names)
- `MIN` row: Minimum axis values for normalization
- `MAX` row: Maximum axis values for normalization
- Subsequent rows: Time points with corresponding values

### Model Predictions

TSV files extracted by VLMs with time points and series values.

## Metrics

### RMS_F1 (Table Datapoints F1)

Measures accuracy of extracted table datapoints using the Hungarian algorithm for optimal matching between predicted and ground truth values. Combines text matching (ANLS) with numerical tolerance.

### ECS (EpiCurveSimilarity)

A domain-specific metric based on Edit Distance with Real Penalty (ERP). ECS aligns
predicted and ground-truth series via dynamic programming, tolerating local temporal
shifts and gaps while penalizing them proportionally, and normalizes substitution
penalties by each series' own y-axis range. Returns a score in [0, 1].

### SCRM and DTW

Additional comparison metrics available via `--metric`: **SCRM** (a chart-type-aware
key-value metric) and **DTW** (Dynamic Time Warping). See the paper for how ECS compares
against each.

**Error Categories:**
- `refusal`: Model refused to extract data
- `missed_series`: Expected series not found in prediction
- `label_mismatch`: Series labels do not match ground truth
- `missed_datapoints`: Expected values missing from prediction
- `surplus_datapoints`: Extra values in prediction
- `numerical_error`: Normalized value differences

## Supported Models

| Model | Provider | Model ID |
|-------|----------|----------|
| gpt | OpenAI | gpt-5.2 |
| claude | Anthropic | claude-opus-4-5-20251101 |
| gemini | Google | gemini-2.5-pro |
| qwen | OpenRouter | qwen/qwen3-vl-235b-a22b-instruct |

## Project Structure

```
EpiCurveBench/
├── extract.py          # Data extraction using VLMs
├── evaluate.py         # Evaluation metrics and analysis
├── requirements.txt    # Python dependencies
├── data/
│   └── EpiCurveBench/  # Downloaded from Hugging Face (see "Data" above)
│       ├── images/     # Epidemic curve chart images
│       ├── tables/     # Ground truth CSV files
│       └── metadata.csv # Image metadata
└── outputs/            # Model predictions (generated)
```

## Citation

If you use EpiCurveBench, please cite:

```bibtex
@misc{berkane2026epicurvebench,
  title         = {EpiCurveBench: Evaluating VLMs on Epidemic Curve Digitization},
  author        = {Berkane, Thomas and Majumder, Maimuna S.},
  year          = {2026},
  eprint        = {XXXX.XXXXX},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL}
}
```
<!-- TODO: fill in the arXiv eprint id once the preprint is live -->
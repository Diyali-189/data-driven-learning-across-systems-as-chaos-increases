# Data-driven learning across systems as chaos increases

## Summary

This repository contains the core analysis for *Learning across systems as chaos increases*. It computes short-window statistics from supplied trajectories, compares how systems respond across regimes, and evaluates cross-system ordinal transfer. The repository contains no trajectories or generated results.

## Contents

- `config.yaml`: paths, statistics, model settings, thresholds, and seed.
- `statistics.py`: the twelve short-window statistics and trajectory-window extraction.
- `responses.py`: regime profiles, response vectors, cosine similarity, and groups.
- `transfer.py`: ridge ordinal transfer, AUROC, and same-group advantage.
- `requirements.txt`: tested Python dependencies.
- `LICENSE`: MIT license.

## Keywords

chaos, nonlinear dynamics, transfer learning, time-series statistics, ordinal classification, Lorenz systems

## Requirements

Use Python 3.10 or newer and install the pinned requirements:

```bash
python -m pip install -r requirements.txt
```

## Usage

Set `input.manifest` and `output.features` in `config.yaml`. The manifest is a Parquet table with columns `system`, `label`, `trajectory_id`, and `path`. `label` is the regime index `0`, `1`, or `2`; `path` points to an `.npz` file containing an array named `trajectory`, shaped `(samples, channels)` or `(samples,)`.

Run the core stages in order:

```python
from pathlib import Path
import yaml
from statistics import extract_features
from responses import analyze_responses
from transfer import evaluate_transfer, transfer_pairs

config = yaml.safe_load(Path("config.yaml").read_text())
features = extract_features(config)
groups, vectors, similarity = analyze_responses(features, config)
pairs = transfer_pairs(features, groups, config)
results = evaluate_transfer(pairs, config)
```

The functions return pandas tables. Save them under the configured output path as needed.

## Analysis conventions

Before profiling, non-finite feature values are replaced with missing values and
filled by the corresponding system-level feature median. Response deltas are
divided by the same system's feature standard deviation pooled over all three
regimes before cosine similarities and response groups are computed. Source
ordinal models use source-only imputation and standardization, with each regime
weighted inversely by its source window count (weights normalized to mean one).

# Reproducing fineQComp

Run commands from the repository root with Python 3.11+ and `uv`. Scoring saved results and rebuilding plots run on CPU; NF4 training and model evaluation require a Linux NVIDIA GPU host and Hugging Face downloads.

## Getting started

```bash
uv run scripts/get_started.py
```

Outputs go to `.cache/reproduction/` (override with `--out DIR`): figure PDFs in `figures/`, PNG previews in `previews/`, the breadth table in `tables/`, and verified predictor reports in `results/`. `summary.json` records the scope and scores. The script then checks `configs/rate/compressibility_smoke.yaml` offline with `--no-data` and `--dry-run`.

Useful flags:

```bash
uv run scripts/get_started.py --reproduce-only   # saved results and plots only
uv run scripts/get_started.py --list             # list main experiment configs
uv run scripts/get_started.py --gpu-smoke        # 8-row GPU train + eval + analyze
```

## Layout

| Path | Owns |
|---|---|
| `src/fineqcomp/` | Run contracts, data, training, codec, evaluation, and shared analysis |
| `src/fineqcomp/studies/` | Rate, recovery, spectral-filter, and payload studies |
| `configs/rate/` | Dataset/receiver panels and rate controls |
| `configs/recovery/` | Corruptions, matched controls, window searches, and transfer probes |
| `configs/payload/` | Synthetic source-information controls |
| `results/` | Saved summary tables, audits, and locks behind the paper |
| `scripts/` | `get_started.py`, `reproduce.py`, `bootstrap.sh`, and `analysis/` helpers |
| `paper/` | Plot code (`plots/`), figure data (`data/`), preserved assets (`assets/`), and map |
| `.cache/` | Local prepared data, runs, predictions, and scratch outputs (git-ignored) |

Dependencies are pinned in `pyproject.toml` and `uv.lock`. Run `uv run fineqcomp --help` for the CLI.

## Running a campaign

Prepare a pinned dataset manifest, run training and compression scoring, and aggregate results:

```bash
uv run fineqcomp prepare --config configs/rate/compressibility_smoke.yaml \
  --manifest .cache/prepared/smoke.jsonl
uv run fineqcomp run --config configs/rate/compressibility_smoke.yaml \
  --manifest .cache/prepared/smoke.jsonl --limit 1
uv run fineqcomp analyze --root .cache/runs --out .cache/reports/smoke
```

Add `--no-data` to `prepare` and `--dry-run` to `run` to validate a config on CPU without downloading models or data. Add `--pilot-rows 8` to `run` for a quick execution check.

Each run writes its config, metrics, predictions, serialized codec files, and status under its run ID. Reported rates include decoding metadata and are measured from files that the evaluator reloads.

## Study entry points

Study modules reuse the shared runner and codec. Run `--help` on any module for its phases:

```bash
uv run python -m fineqcomp.studies.spectral_transfer --help
uv run python -m fineqcomp.studies.generalisation --help
uv run python -m fineqcomp.studies.matched_budget --help
uv run python -m fineqcomp.studies.information_scaling --help
```

- `spectral_transfer`: window search, independent finalist selection, and frozen transfer tests.
- `generalisation`: fixed compression controls on existing adapters.
- `matched_budget`: rank/precision and shrinkage controls.
- `information_scaling`: synthetic known-payload control.

## Tests

```bash
uv run --extra dev python -m pytest
```

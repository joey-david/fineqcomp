# fineQComp

<p align="center">Measure the bits needed to preserve a LoRA update's learned behavior.</p>

<p align="center"><b>The Behavioral Rate of Fine-Tuning: Compression as a Measure of Useful Information</b><br>
Accepted at <b>ICLR 2027</b> &middot; <a href="https://arxiv.org/abs/2611.06598">arXiv:2611.06598</a> &middot; <a href="final.pdf">Paper PDF</a></p>

<p align="center"><img src="paper/assets/recovery.png" width="850" alt="Frozen, corrupted, and compressed adapter accuracy across three model families"></p>

## Quickstart

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/getting-started/installation/). Run from the repo root:

```bash
uv run scripts/get_started.py
```

This installs the locked environment, checks the four rate-prediction reports against the saved scores, rebuilds the paper figures and breadth table into `.cache/reproduction/`, and validates a smoke experiment manifest offline (CPU only).

To inspect the main experiment configs or launch a small GPU smoke test on a Linux NVIDIA host:

```bash
uv run scripts/get_started.py --list
uv run scripts/get_started.py --gpu-smoke
```

See [docs/reproduce.md](docs/reproduce.md) for running full experiments, [paper/README.md](paper/README.md) for the figure map, and [results/](results/) for the saved summary tables. Fresh training and model evaluation require a Linux NVIDIA GPU host and Hugging Face model/data downloads.

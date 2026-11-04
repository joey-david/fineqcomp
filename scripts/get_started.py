"""Getting started with fineQComp: reproduce paper results or launch experiments."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

EXPERIMENTS = (
    ("Smoke test (single run)", "configs/rate/compressibility_smoke.yaml"),
    ("Rate: receiver panel", "configs/rate/transposed_receiver_panel.yaml"),
    ("Rate: training content diversity", "configs/rate/model_panel.yaml"),
    ("Rate: budget-matched rank", "configs/rate/budget_matched_rank.yaml"),
    ("Recovery: corrupted rationale panel", "configs/recovery/conditional_trace_rate.yaml"),
    ("Recovery: aligned baseline panel", "configs/recovery/aligned_panel.yaml"),
    ("Recovery: spectral window transfer", "configs/recovery/spectral_transfer.yaml"),
    ("Recovery: generalization breadth", "configs/recovery/spectral_breadth.yaml"),
    ("Recovery: scale and tasks", "configs/recovery/scale_and_tasks_h100.yaml"),
    ("Payload: synthetic source control", "configs/payload/information_scaling.yaml"),
)


def _run(cmd: list[str]) -> None:
    print(f"$ {' '.join(cmd)}", flush=True)
    result = subprocess.run(cmd, cwd=ROOT)
    if result.returncode != 0:
        raise SystemExit(result.returncode)


def list_experiments() -> None:
    print("Main experiment configs:\n")
    for label, config in EXPERIMENTS:
        print(f"  {label:<38} {config}")
    print("\nRun any campaign on a Linux NVIDIA GPU host with:\n")
    print("  uv run fineqcomp prepare --config <config> --manifest .cache/prepared/<name>.jsonl")
    print("  uv run fineqcomp run     --config <config> --manifest .cache/prepared/<name>.jsonl")
    print("  uv run fineqcomp analyze --root .cache/runs --out .cache/reports/<name>")


def check_smoke_manifest() -> None:
    manifest = ".cache/prepared/smoke.jsonl"
    config = "configs/rate/compressibility_smoke.yaml"
    _run([
        sys.executable, "-m", "fineqcomp", "prepare",
        "--config", config, "--manifest", manifest, "--no-data",
    ])
    _run([
        sys.executable, "-m", "fineqcomp", "run",
        "--config", config, "--manifest", manifest, "--dry-run", "--limit", "1",
    ])


def run_gpu_smoke(pilot_rows: int) -> None:
    manifest = ".cache/prepared/smoke.jsonl"
    config = "configs/rate/compressibility_smoke.yaml"
    _run([
        sys.executable, "-m", "fineqcomp", "prepare",
        "--config", config, "--manifest", manifest,
    ])
    _run([
        sys.executable, "-m", "fineqcomp", "run",
        "--config", config, "--manifest", manifest,
        "--limit", "1", "--pilot-rows", str(pilot_rows),
    ])
    _run([
        sys.executable, "-m", "fineqcomp", "analyze",
        "--root", ".cache/runs", "--out", ".cache/reports/smoke",
    ])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--reproduce-only",
        action="store_true",
        help="only rebuild paper figures, table, and score checks from saved measurements",
    )
    mode.add_argument(
        "--gpu-smoke",
        action="store_true",
        help="download a smoke slice, train/score one adapter on GPU, and analyze the result",
    )
    mode.add_argument(
        "--list",
        action="store_true",
        help="list the main experiment configs and CLI commands",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / ".cache/reproduction",
        help="output directory for reproduced figures and score reports",
    )
    parser.add_argument(
        "--pilot-rows",
        type=int,
        default=8,
        help="rows per split for --gpu-smoke (default: 8)",
    )
    args = parser.parse_args()

    if args.list:
        list_experiments()
        return

    if args.gpu_smoke:
        run_gpu_smoke(args.pilot_rows)
        return

    _run([sys.executable, str(ROOT / "scripts/reproduce.py"), "--out", str(args.out)])
    if args.reproduce_only:
        return

    print("\nChecking offline GPU campaign setup...", flush=True)
    check_smoke_manifest()
    print(
        "\nSetup verified.\n"
        f"  Paper figures and score checks: {args.out}\n"
        "  List main experiment configs:   uv run scripts/get_started.py --list\n"
        "  Run an 8-row GPU smoke test:    uv run scripts/get_started.py --gpu-smoke"
    )


if __name__ == "__main__":
    main()

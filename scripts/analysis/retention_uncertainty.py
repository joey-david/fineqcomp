"""Collect paired response losses and bootstrap a fixed adapter's rate curve.

Run model forwards in a compute allocation. Reuse completion_nll, the saved
codec files, and the same first calibration rows as RunEngine. No training.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from fineqcomp.adapters import apply_adapter_tensors
from fineqcomp.artifacts import read_json, sha256, write_json
from fineqcomp.codec import decode_adapter_tensor_map
from fineqcomp.config import RunSpec
from fineqcomp.data import read_jsonl
from fineqcomp.evaluation import completion_nll
from fineqcomp.modeling import CausalExampleDataset, ModelSession
from fineqcomp.rstar import r_star


def scoring_examples(tokenizer, examples, run):
    """Keep the existing tokenizer's scored IDs, including its truncation rule."""
    if run.training.label_span != "all":
        raise ValueError("This audit measures the all-response loss only")
    by_id = {e.example_id: e for e in examples}
    if len(by_id) != len(examples):
        raise ValueError("Calibration IDs must be unique")
    dataset = CausalExampleDataset(tokenizer, examples, run.model, run.training.max_length)
    return [by_id[key] for key in dataset.example_ids]


def rate_summary(gains, raw_gain, rates, target):
    gains, raw_gain = [float(g) for g in gains], float(raw_gain)
    result = {}
    for mode, reference in (("raw", raw_gain), ("best_decoded", max(raw_gain, max(gains)))):
        points = [{"effective_bits_per_value": rate, "heldout_bits_saved_per_token": gain}
                  for rate, gain in zip(rates, gains, strict=True)]
        value = r_star(points, reference=reference, target=target)
        feasible = [rate for rate, gain in zip(rates, gains, strict=True)
                    if reference > 0 and gain >= target * reference]
        result[mode] = {"reference": reference, "interpolated": value["r_star"],
                        "first_measured_file": min(feasible) if feasible else None,
                        "bracketed": value.get("bracketed", False)}
    return result


def bootstrap_rates(channels, draws, seed, target=.9, include_samples=False):
    """Resample the same questions for base, raw and every codec, by token sum."""
    base, raw, *coded = channels
    ids = base["example_ids"]
    counts = np.asarray(base["tokens"], dtype=float)
    if not coded or len(set(ids)) != len(ids):
        raise ValueError("Need distinct examples and a codec ladder")
    for channel in channels:
        if channel["example_ids"] != ids or not np.array_equal(channel["tokens"], counts):
            raise ValueError("All channels must have identical IDs and token counts")
    losses = np.asarray([c["sum_nll"] for c in channels], dtype=float) / math.log(2)
    if not ids or counts.sum() <= 0 or not np.isfinite(losses).all():
        raise ValueError("Need finite losses and scored tokens")
    rates = [c["file_bits_per_value"] for c in coded]
    means = losses.sum(1) / counts.sum()
    point = rate_summary((means[0] - means[2:]).tolist(), means[0] - means[1], rates, target)
    samples = {mode: {axis: [] for axis in ("interpolated", "first_measured_file")}
               for mode in point}
    invalid = {mode: 0 for mode in point}
    unreached = {mode: 0 for mode in point}
    boundary = {mode: 0 for mode in point}
    draw_ids = {mode: [] for mode in point}
    raw_gains = [None] * draws
    rng = np.random.default_rng(seed)
    for start in range(0, draws, 100):
        indices = rng.integers(len(ids), size=(min(100, draws - start), len(ids)))
        totals = counts[indices].sum(1)
        for column, total in enumerate(totals):
            if total <= 0:
                for mode in point:
                    invalid[mode] += 1
                continue
            values = losses[:, indices[column]].sum(1) / total
            raw_gains[start + column] = float(values[0] - values[1])
            for mode, estimate in rate_summary((values[0] - values[2:]).tolist(),
                    values[0] - values[1], rates, target).items():
                if estimate["reference"] <= 0:
                    invalid[mode] += 1
                elif estimate["interpolated"] is None:
                    unreached[mode] += 1
                else:
                    draw_ids[mode].append(start + column)
                    boundary[mode] += not estimate["bracketed"]
                    for axis in samples[mode]:
                        samples[mode][axis].append(estimate[axis])
    intervals = {mode: {axis: np.quantile(values, [.025, .975]).tolist() if values else None
                        for axis, values in axes.items()} for mode, axes in samples.items()}
    result = {"target": target, "draws": draws, "seed": seed, "point": point,
            "ci95_conditional_on_valid_reference_and_crossing": intervals,
            "invalid_reference_draws": invalid, "unreached_draws": unreached,
            "boundary_crossing_draws": boundary,
            "scope": "Question-sampling uncertainty conditional on this checkpoint. "
                     "Invalid and unbracketed draws are reported, not silently discarded. "
                     "This is not uncertainty over training seeds."}
    if include_samples:
        result["bootstrap_samples"] = samples
        result["bootstrap_draw_ids"] = draw_ids
        result["raw_gain_samples"] = raw_gains
    return result


def selected_codecs(record, keys=None):
    if keys is not None:
        available = {c["codec_key"] for c in record["codecs"]}
        if len(set(keys)) != len(keys) or set(keys) - available:
            raise ValueError("Codec selection must name distinct recorded codecs")
    return [c for c in record["codecs"] if keys is None or c["codec_key"] in keys]


def collect(run_dir, prepared, out, row_limit, tolerance, codec_keys=None, loss_unit="example",
            codec_metadata_dir=None, reproduction_policy="strict"):
    if reproduction_policy not in {"strict", "record_drift"}:
        raise ValueError("Unknown reproduction policy")
    run = RunSpec.from_dict(read_json(run_dir / "config.json"))
    record = read_json(run_dir / "metrics.json")
    data_path = prepared / "natural" / run.dataset_key / f"seed{run.seed}" / "calibration.jsonl"
    raw_path = run_dir / "raw_channel.pt"
    metadata_files = sorted(Path(codec_metadata_dir).glob("*.json")) if codec_metadata_dir is not None else []
    if codec_metadata_dir is not None and not metadata_files:
        raise ValueError("Declared codec metadata directory is empty")
    reference_path = Path(codec_metadata_dir) / "run_summary.json" if codec_metadata_dir is not None else None
    if reference_path is not None:
        record = read_json(reference_path)
        if record is None or record.get("run_id") != run.run_id:
            raise ValueError("Canonical run summary does not match the checkpoint")
    codec_record = {"codecs": [read_json(p) for p in metadata_files if p != reference_path]} if metadata_files else record
    codecs = selected_codecs(codec_record, codec_keys)
    codec_paths = {c["codec_key"]: run_dir / "codecs" / f"adapter_{c['codec_key']}.fqcb"
                   for c in codecs}
    inputs = {str(p): sha256(p) for p in [run_dir / "config.json", run_dir / "metrics.json",
                                         data_path, raw_path, *codec_paths.values(), *metadata_files]}
    lock = {"run_id": run.run_id, "inputs": inputs, "rows": row_limit,
            "codec_keys": [c["codec_key"] for c in codecs], "loss_unit": loss_unit,
            "reproduction_policy": reproduction_policy, "reproduction_tolerance": tolerance,
            "source": {str(p): sha256(p) for p in [Path(__file__),
                Path("src/fineqcomp/evaluation.py"), Path("src/fineqcomp/modeling.py"),
                Path("src/fineqcomp/training.py")]}}
    previous = read_json(out / "lock.json")
    if previous is not None and previous != lock:
        raise ValueError("Audit inputs changed; use a fresh output directory")
    write_json(out / "lock.json", lock)
    original = read_jsonl(data_path)[:row_limit]
    session = ModelSession.load(run.model)
    channels = []
    try:
        kept = scoring_examples(session.tokenizer, original, run)
        kept_ids = {e.example_id for e in kept}
        position = {e.example_id: i for i, e in enumerate(original)}
        base_expected = (record["raw_information"]["heldout"]["bits_per_token"]
                         + record["raw_behavioral_write"]["heldout_bits_saved_per_token"])

        def measure(key, expected, storage=None):
            path = out / f"{key}.json"
            cached = read_json(path)
            if cached is not None:
                if cached["expected_bits_per_token"] != expected:
                    raise ValueError("Cached loss reference changed")
                channels.append(cached)
                return
            if loss_unit == "native_batch":
                from fineqcomp.training import causal_nll
                native = causal_nll(session.model, session.tokenizer, kept, run.model,
                                    run.training.max_length, run.training.micro_batch_size,
                                    return_batches=True)
                measured = native["batches"]
                measured_ids = [json.dumps(r["example_ids"]) for r in measured]
                sums = [r["sum_nll"] for r in measured]
                counts = [r["tokens"] for r in measured]
            else:
                measured = completion_nll(session.model, session.tokenizer, kept, run.model,
                                          run.training.max_length, run.training.micro_batch_size)
                sums, counts = [0.] * len(original), [0] * len(original)
                for example, row in zip(kept, measured, strict=True):
                    index = position[example.example_id]
                    sums[index], counts[index] = row["sum_nll"], row["tokens"]
                measured_ids = [e.example_id for e in original]
            pooled = sum(sums) / sum(counts) / math.log(2)
            if not math.isfinite(pooled):
                raise ValueError(f"{key} has nonfinite native loss")
            reproduction_passed = abs(pooled - expected) <= tolerance
            if not reproduction_passed and reproduction_policy == "strict":
                from fineqcomp.training import causal_nll

                native = causal_nll(session.model, session.tokenizer, kept, run.model,
                                    run.training.max_length, run.training.micro_batch_size)
                raise ValueError(f"{key} pooled loss {pooled}, native aggregate "
                                 f"{native['bits_per_token']}, saved {expected}")
            result = {"key": key, "example_ids": measured_ids,
                      "resampling_unit": loss_unit,
                      "sum_nll": sums, "tokens": counts, "bits_per_token": pooled,
                      "expected_bits_per_token": expected,
                      "reproduction_error": pooled - expected,
                      "reproduction_passed": reproduction_passed,
                      "dropped_ids": [e.example_id for e in original if e.example_id not in kept_ids],
                      **(storage or {})}
            write_json(path, result)
            channels.append(result)
            print(f"{key}: {pooled:.9f} bits/token, error {pooled - expected:+.3g}", flush=True)

        measure("base", base_expected)
        session.attach(run.adapter, run.seed)
        raw = torch.load(raw_path, map_location="cpu", weights_only=True)
        apply_adapter_tensors(session.model, raw)
        measure("raw", record["raw_information"]["heldout"]["bits_per_token"])
        for codec in codecs:
            key = codec["codec_key"]
            path = codec_paths[key]
            if path.stat().st_size * 8 != codec["storage"]["file_bits"]:
                raise ValueError(f"Encoded file size changed: {path}")
            _, decoded = decode_adapter_tensor_map(path)
            apply_adapter_tensors(session.model, decoded)
            measure(key, base_expected - codec["behavioral_write"]["heldout_bits_saved_per_token"],
                    {"file_bits": path.stat().st_size * 8,
                     "file_bits_per_value": codec["storage"]["effective_bits_per_value"]})
    finally:
        session.unload()
    return channels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=256)
    parser.add_argument("--tolerance", type=float, default=1e-4)
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261107)
    parser.add_argument("--codecs", nargs="+")
    parser.add_argument("--loss-unit", choices=["example", "native_batch"], default="example")
    args = parser.parse_args()
    torch.set_num_threads(4)
    channels = collect(args.run_dir, args.prepared, args.out, args.rows, args.tolerance,
                       args.codecs, args.loss_unit)
    result = bootstrap_rates(channels, args.draws, args.seed)
    if args.loss_unit == "native_batch":
        result["scope"] = ("Paired native-forward-batch cluster bootstrap, conditional on this checkpoint. "
                           "Native batch loss and token weighting match the original scorer; "
                           "this is not individual-question or training-seed uncertainty.")
    result["loss_unit"] = args.loss_unit
    write_json(args.out / "summary.json", result)


if __name__ == "__main__":
    main()

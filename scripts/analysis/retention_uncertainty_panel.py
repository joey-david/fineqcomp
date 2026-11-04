"""Resumable Figure 6 audit and conditional ordering probabilities.

GPU workers reuse the single-checkpoint collector. Cohort reporting uses only
saved native-batch losses and runs on the worker that finishes the panel.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch

from fineqcomp.artifacts import claim_run, read_json, sha256, write_json
from retention_uncertainty import bootstrap_rates, collect, rate_summary


def audit_case(manifest, row, out):
    case = out / "cases" / row["run_id"]
    with claim_run(case) as acquired:
        if not acquired:
            raise RuntimeError("Case already claimed by another worker")
        if (case / "summary.json").exists() or (case / "failure.json").exists():
            return
        state = Path(manifest["input_state"])
        channels = collect(state / "runs" / row["run_id"], state / "prepared", case,
                           256, manifest["tolerance"], row["codecs"], "native_batch",
                           Path(manifest["codec_metadata_root"]) / row["run_id"],
                           manifest.get("reproduction_policy", "strict"))
        case_lock = read_json(case / "lock.json")
        data_hash = next(v for k,v in case_lock["inputs"].items() if k.endswith("/calibration.jsonl"))
        signature = hashlib.sha256(json.dumps([row["dataset"], data_hash, channels[0]["example_ids"]]).encode()).hexdigest()
        seed = int(signature[:8], 16) ^ manifest["seed"]
        arrays, summaries, archived = {}, {}, {}
        for tau in manifest["thresholds"]:
            report = bootstrap_rates(channels, manifest["draws"], seed, tau, include_samples=True)
            for mode, axes in report.pop("bootstrap_samples").items():
                indices = report["bootstrap_draw_ids"][mode]
                for axis, samples in axes.items():
                    values = np.full(manifest["draws"], np.nan)
                    values[indices] = samples
                    arrays[f"{tau}:{mode}:{axis}"] = values
            report.pop("bootstrap_draw_ids")
            gain = np.array([np.nan if v is None else v for v in report.pop("raw_gain_samples")])
            report["raw_gain_ci95"] = np.nanquantile(gain, [.025, .975]).tolist()
            report["scope"] = "Native-forward-batch cluster bootstrap; fixed trained checkpoint."
            summaries[str(tau)] = report
            losses = [c["expected_bits_per_token"] for c in channels]
            archived[str(tau)] = rate_summary([losses[0]-x for x in losses[2:]],
                losses[0]-losses[1], [c["file_bits_per_value"] for c in channels[2:]], tau)
        np.savez_compressed(case / "replicates.npz", **arrays)
        write_json(case / "summary.json", {"run": row, "cohort_signature": signature,
            "resampling_units": len(channels[0]["example_ids"]), "seed": seed,
            "max_reproduction_error": max(abs(c["reproduction_error"]) for c in channels),
            "strict_reproduction_passed": all(c["reproduction_passed"] for c in channels),
            "drift_over_tolerance": {c["key"]:c["reproduction_error"] for c in channels if not c["reproduction_passed"]},
            "archival_points": archived, "thresholds": summaries, "unit": "native_forward_batch"})


def panel_report(manifest, out):
    cases = {r["run_id"]: read_json(out / "cases" / r["run_id"] / "summary.json") for r in manifest["runs"]}
    failed = {r["run_id"]: read_json(out / "cases" / r["run_id"] / "failure.json") for r in manifest["runs"]}
    missing = [key for key, value in cases.items() if value is None]
    if missing:
        with claim_run(out / "progress") as acquired:
            if acquired:
                write_json(out / "panel_progress.json", {"complete": len(cases) - len(missing),
                    "total": len(cases), "missing": missing, "failures": {k:v for k,v in failed.items() if v}})
        return
    with claim_run(out / "report") as acquired:
        if not acquired or (out / "panel_report.json").exists():
            return
        arrays = {rid: np.load(out / "cases" / rid / "replicates.npz") for rid in cases}
        arms = {}
        for rid, case in cases.items():
            row = case["run"]
            arms.setdefault((row["model"], row["dataset"]), []).append(rid)
        records = []
        for tau, mode, axis in itertools.product(manifest["thresholds"], ["raw", "best_decoded"],
                                                ["interpolated", "first_measured_file"]):
            key = f"{tau}:{mode}:{axis}"
            values = {arm: np.mean([arrays[rid][key] for rid in runs], axis=0) for arm, runs in arms.items()}
            archive_values = {arm: float(np.mean([cases[rid]["archival_points"][str(tau)][mode][axis]
                                      for rid in runs])) for arm,runs in arms.items()}
            for kind in ["corpus_within_receiver", "receiver_within_corpus"]:
                for a, b in itertools.combinations(sorted(arms), 2):
                    if (kind == "corpus_within_receiver" and a[0] != b[0]) or (kind == "receiver_within_corpus" and a[1] != b[1]):
                        continue
                    x, y = values[a], values[b]
                    valid = np.isfinite(x) & np.isfinite(y)
                    overlap = bool({cases[r]["cohort_signature"] for r in arms[a]} &
                                   {cases[r]["cohort_signature"] for r in arms[b]})
                    records.append({"tau": tau, "reference": mode, "axis": axis, "comparison": kind,
                        "a": a, "b": b, "valid_draws": int(valid.sum()),
                        "archival_point_difference": archive_values[a] - archive_values[b],
                        "invalid_draws": int((~valid).sum()),
                        "probability_a_cheaper_conditional_valid": float(np.mean(x[valid] < y[valid])) if valid.any() else None,
                        "difference_ci95_conditional_valid": np.quantile(x[valid]-y[valid], [.025,.975]).tolist() if valid.any() else None,
                        "shared_native_batch_signature": overlap})
            corpora = sorted({a[1] for a in arms})
            for ca, cb in itertools.combinations(corpora, 2):
                receivers = sorted({a[0] for a in arms if (a[0],ca) in arms and (a[0],cb) in arms})
                for ra, rb in itertools.combinations(receivers, 2):
                    x, y = values[ra,ca]-values[ra,cb], values[rb,ca]-values[rb,cb]
                    valid = np.isfinite(x) & np.isfinite(y)
                    records.append({"tau":tau,"reference":mode,"axis":axis,"comparison":"corpus_order_reversal",
                        "receivers":[ra,rb],"corpora":[ca,cb],"valid_draws":int(valid.sum()),
                        "invalid_draws":int((~valid).sum()),
                        "probability_reversal_conditional_valid":float(np.mean(x[valid]*y[valid]<0)) if valid.any() else None})
        for array in arrays.values():
            array.close()
        write_json(out / "panel_report.json", {"status":"complete","checkpoints":len(cases),
            "arms":len(arms),"comparisons":records,
            "strict_reproduction_passed":all(c["strict_reproduction_passed"] for c in cases.values()),
            "reproduction_failures":{rid:c["drift_over_tolerance"] for rid,c in cases.items() if not c["strict_reproduction_passed"]},
            "scope":"Re-measured native-loss batch sampling conditional on the saved trained checkpoints; archival point differences and unchanged strict-reproduction failures remain explicit. No means are recentered or corrected. Seed means use all recorded seeds, not a seed bootstrap. Identical ordered native-batch cohorts share draws. Different signatures use separate draws; their cross-cohort covariance is not estimated. Invalid/unreached draws remain counted. This limitation also applies to reversal probabilities."})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=2)
    parser.add_argument("--max-seconds", type=int, default=6000)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    manifest = read_json(args.manifest)
    lock = {"manifest_sha256":sha256(args.manifest),"collector_sha256":sha256(Path(__file__).with_name("retention_uncertainty.py")),
            "driver_sha256":sha256(Path(__file__)),"training_sha256":sha256(Path("src/fineqcomp/training.py"))}
    lock_path = args.out / f"cohort_lock_{args.shard}.json"
    previous = read_json(lock_path)
    if previous is not None and previous != lock:
        raise ValueError("Cohort inputs changed; use a fresh output directory")
    write_json(lock_path, lock)
    started = time.monotonic()
    rows = ([r for r in manifest["runs"] if r["run_id"] in manifest["pilot_runs"]] if args.pilot
            else manifest["runs"][args.shard::args.shards])
    for row in rows:
        if time.monotonic() - started >= args.max_seconds:
            break
        try:
            audit_case(manifest, row, args.out)
        except Exception as error:
            write_json(args.out / "cases" / row["run_id"] / "failure.json",
                       {"type":type(error).__name__,"error":str(error),"action":"Preserve failure; do not retry without diagnosis and a fixed source version."})
            print(f"FAILED {row['run_id']}: {error}", flush=True)
            raise
        else:
            print(f"CHECKED {row['run_id']}", flush=True)
        panel_report(manifest, args.out)
    panel_report(manifest, args.out)
    if args.pilot:
        if not rows or not all((args.out / "cases" / r["run_id"] / "summary.json").exists() for r in rows):
            raise RuntimeError("Pilot did not complete every declared case")
        write_json(args.out / "pilot_passed.json", {"run_ids":[r["run_id"] for r in rows],"lock":lock})


if __name__ == "__main__":
    main()

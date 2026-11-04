"""Does the singular-direction gain profile predict who benefits from aggressive compression?

For each finished LoRA adapter, using only its weights and a small clean calibration
sample (never the task test set and never a compressed file):

  probe     calibration NLL with every direction scaled by g (uniform curve), and with
            one band of singular directions alone at g (band curves).        [GPU]
  gains     each codec's gain on each singular direction, from the weights:
            gamma_j = u_j^T (B_hat A_hat) v_j / s_j, pooled by energy per band. [CPU]
  forecast  per-band quadratic fit -> alpha*_b, c_b; predicted loss of every codec
            and of the raw update; frozen and hashed before outcomes are read. [CPU]
  score     read stored task outcomes and compare.                            [CPU]

The rule has no fitted threshold: an adapter is predicted to benefit when the best
codec's predicted calibration loss is below the raw update's.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path

import numpy as np
import torch

BANDS = ((0, 1), (1, 2), (2, 3), (3, 5), (5, 8), (8, 16))
UNIFORM_GAINS = (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)
BAND_GAINS = (0.25, 0.5, 1.0)
CALIBRATION_ROWS = 128
MARKER = "The answer is:"


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2) + "\n")


def site_svd(a: torch.Tensor, b: torch.Tensor):
    """Thin SVD of b @ a (b: out x r, a: r x in) without forming the d x d product."""
    qb, rb = torch.linalg.qr(b.double())
    qa, ra = torch.linalg.qr(a.double().T)
    u, s, vh = torch.linalg.svd(rb @ ra.T)
    return qb @ u, s, qa @ vh.T  # u: out x r, s: r, v: in x r


def pairs(tensors):
    for name in sorted(n for n in tensors if ".lora_A." in n):
        yield name, name.replace(".lora_A.", ".lora_B.")


def scaled(tensors, gains):
    """Rebuild every site as sum_j gains[j] s_j u_j v_j^T in balanced rank-r factors."""
    out = {}
    g = torch.tensor(gains, dtype=torch.float64)
    for an, bn in pairs(tensors):
        u, s, v = site_svd(tensors[an], tensors[bn])
        r = s.numel()
        root = s.sqrt() * g[:r]
        out[bn] = (u * root).to(tensors[bn].dtype)
        out[an] = (v * s.sqrt()).T.to(tensors[an].dtype)
    return out


def gain_vector(condition, rank=16):
    if condition["kind"] == "uniform":
        return [condition["gain"]] * rank
    lo, hi = condition["band"]
    return [condition["gain"] if lo <= j < hi else 0.0 for j in range(rank)]


def conditions():
    rows = [{"key": f"uniform_{g:g}", "kind": "uniform", "gain": g} for g in UNIFORM_GAINS]
    rows += [{"key": f"band{lo}-{hi}_{g:g}", "kind": "band", "band": [lo, hi], "gain": g}
             for lo, hi in BANDS for g in BAND_GAINS]
    return rows


# --------------------------------------------------------------------------- probe (GPU)
def calibration_rows(entry):
    from fineqcomp.data import read_jsonl, restore_aligned_rationales
    rows = read_jsonl(Path(entry["calibration"]))
    if entry.get("restore_aligned"):
        try:
            rows = restore_aligned_rationales(rows, MARKER)
            source = "aligned rationales restored within the calibration split"
        except ValueError:
            rows = read_jsonl(Path(entry["fallback_calibration"]))
            source = "fallback clean calibration split"
    else:
        source = "clean calibration split"
    return rows[:CALIBRATION_ROWS], source


def probe(manifest: Path, out: Path, shard: int, shards: int) -> None:
    from fineqcomp.config import RunSpec
    from fineqcomp.adapters import apply_adapter_tensors
    from fineqcomp.modeling import ModelSession
    from fineqcomp.studies.gain_landscape import row_nll
    entries = read(manifest)["adapters"][shard::shards]
    session, loaded = None, None
    try:
        for entry in entries:
            target = out / "probe" / f"{entry['id']}.json"
            if target.exists():
                continue
            run = RunSpec.from_dict(read(Path(entry["run_dir"]) / "config.json"))
            if loaded != (run.model.key, run.adapter.key, run.seed) or session is None:
                if session is not None:
                    session.unload()
                session = ModelSession.load(run.model)
                session.attach(run.adapter, run.seed)
                loaded = (run.model.key, run.adapter.key, run.seed)
            raw = torch.load(Path(entry["run_dir"]) / "raw_channel.pt", map_location="cpu", weights_only=True)
            rows, source = calibration_rows(entry)
            result = {"id": entry["id"], "calibration_source": source, "rows": len(rows), "nll": {}}
            for cond in conditions():
                apply_adapter_tensors(session.model, scaled(raw, gain_vector(cond)))
                per = row_nll(session.model, session.tokenizer, rows, run.model, run.training.max_length)
                result["nll"][cond["key"]] = sum(r["nll"] for r in per) / sum(r["tokens"] for r in per) / math.log(2)
            write(target, result)
            print(entry["id"], "done", flush=True)
    finally:
        if session is not None:
            session.unload()


# --------------------------------------------------------------------------- task (GPU)
TASK_GAINS = (0.1, 0.2, 0.3, 0.5, 0.75)
TASK_CHECK_SEED = 11  # gain 1 is re-scored on these adapters to reproduce the stored raw accuracy


def task_cells(manifest: Path) -> list[tuple[dict, float]]:
    """Uniform gains on the corrupted non-Qwen adapters, grouped so a shard keeps one base model."""
    entries = [e for e in read(manifest)["adapters"] if e["group"] == "corrupted" and "qwen" not in e["id"]]
    cells = [(e, g) for e in entries for g in TASK_GAINS]
    cells += [(e, 1.0) for e in entries if e["id"].endswith(f"s{TASK_CHECK_SEED}")]
    return cells


def task(manifest: Path, out: Path, shard: int, shards: int) -> None:
    """GSM8K exact match of the full-precision update at one gain on all directions."""
    from fineqcomp.config import RunSpec
    from fineqcomp.adapters import apply_adapter_tensors
    from fineqcomp.data import read_jsonl
    from fineqcomp.evaluation import evaluate_natural, write_predictions
    from fineqcomp.modeling import ModelSession
    session, loaded = None, None
    try:
        for entry, gain in task_cells(manifest)[shard::shards]:
            target = out / "task" / entry["id"] / f"uniform_{gain:g}.json"
            if target.exists():
                continue
            run = RunSpec.from_dict(read(Path(entry["run_dir"]) / "config.json"))
            if loaded != (run.model.key, run.adapter.key, run.seed) or session is None:
                if session is not None:
                    session.unload()
                session = ModelSession.load(run.model)
                session.attach(run.adapter, run.seed)
                loaded = (run.model.key, run.adapter.key, run.seed)
            raw = torch.load(Path(entry["run_dir"]) / "raw_channel.pt", map_location="cpu", weights_only=True)
            rows = read_jsonl(Path(entry["calibration"]).with_name("test.jsonl"))
            apply_adapter_tensors(session.model, scaled(raw, [gain] * 16))
            metrics, predictions = evaluate_natural(session.model, session.tokenizer, rows, run.model,
                                                    str(run.dataset_key), 16, generation_seed=run.seed)
            write_predictions(target.with_suffix(".jsonl"), predictions)
            write(target, {"id": entry["id"], "gain": gain, "examples": len(rows),
                           "exact_match": metrics["exact_match"]})
            print(entry["id"], gain, metrics["exact_match"], flush=True)
    finally:
        if session is not None:
            session.unload()


# --------------------------------------------------------------------------- gains (CPU)
def codec_gains(manifest: Path, out: Path, shard: int = 0, shards: int = 1) -> None:
    from fineqcomp.codec import decode_adapter_tensor_map, encode_tensor_map
    for entry in read(manifest)["adapters"][shard::shards]:
        target = out / "gains" / f"{entry['id']}.json"
        if target.exists():
            continue
        cfg = read(Path(entry["run_dir"]) / "config.json")
        raw = torch.load(Path(entry["run_dir"]) / "raw_channel.pt", map_location="cpu", weights_only=True)
        svd = {an: site_svd(raw[an], raw[bn]) for an, bn in pairs(raw)}
        energy = {an: (s ** 2) for an, (_, s, _) in svd.items()}
        result = {"id": entry["id"], "band_energy": {}, "codecs": {}}
        total = sum(e.sum() for e in energy.values())
        for lo, hi in BANDS:
            result["band_energy"][f"{lo}-{hi}"] = float(sum(e[lo:hi].sum() for e in energy.values()) / total)
        for codec in cfg["codecs"]:
            if codec.get("method", "uniform") != "uniform":
                continue
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "c.fqcb"
                encode_tensor_map(raw, path, int(codec["bits"]), codec.get("quantizer", "midrise"),
                                  blend=codec.get("blend", 0.0))
                _, dec = decode_adapter_tensor_map(path)
            num = np.zeros(16)
            den = np.zeros(16)
            for an, bn in pairs(raw):
                u, s, v = svd[an]
                proj = ((u.T @ dec[bn].double()) * (dec[an].double() @ v).T).sum(1)  # u_j^T B A v_j
                gam = (proj / s).numpy()
                w = (s ** 2).numpy()
                num[:len(gam)] += w * gam
                den[:len(gam)] += w
            per_dir = num / np.maximum(den, 1e-30)
            result["codecs"][codec["key"]] = {
                "bits": codec["bits"], "blend": codec.get("blend", 0.0),
                "task_scored": bool(codec.get("score_task", False)),
                "band_gain": {f"{lo}-{hi}": float((num[lo:hi]).sum() / den[lo:hi].sum()) for lo, hi in BANDS},
                "direction_gain": per_dir.tolist()}
        write(target, result)
        print(entry["id"], "gains done", flush=True)


# --------------------------------------------------------------------------- forecast (CPU)
def fit_band(l0, points):
    """L(g) = L0 - c (2 a g - g^2) / 2 = L0 + p g + q g^2 with q = c/2, p = -c a."""
    g = np.array([p[0] for p in points])
    y = np.array([p[1] for p in points]) - l0
    X = np.stack([g, g ** 2], 1)
    p, q = np.linalg.lstsq(X, y, rcond=None)[0]
    c = 2 * q
    a = -p / c if c > 0 else (np.inf if p < 0 else 0.0)
    return float(a), float(c), float(p), float(q)


def predicted(l0, fits, band_gain):
    return l0 + sum(f["p"] * band_gain[k] + f["q"] * band_gain[k] ** 2 for k, f in fits.items())


def forecast(manifest: Path, out: Path) -> None:
    rows = []
    for entry in read(manifest)["adapters"]:
        pr = read(out / "probe" / f"{entry['id']}.json")["nll"]
        ga = read(out / "gains" / f"{entry['id']}.json")
        l0 = pr["uniform_0"]
        fits = {}
        for lo, hi in BANDS:
            k = f"{lo}-{hi}"
            a, c, p, q = fit_band(l0, [(0.0, l0)] + [(g, pr[f"band{lo}-{hi}_{g:g}"]) for g in BAND_GAINS])
            fits[k] = {"alpha_star": a, "curvature": c, "p": p, "q": q}
        ones = {k: 1.0 for k in fits}
        raw_pred = predicted(l0, fits, ones)
        # Amendment 1 (before outcomes were read): aggressive codecs only, i.e. task-scored and <= 2 bits.
        scored = {k: c for k, c in ga["codecs"].items() if c["task_scored"] and c["bits"] <= 2}
        codec_pred = {key: predicted(l0, fits, c["band_gain"]) for key, c in scored.items()}
        best = min(codec_pred, key=codec_pred.get)
        # Comparator 1: uniform curve only, codec placed at its energy-weighted mean gain.
        ug = np.array(UNIFORM_GAINS)
        ul = np.array([pr[f"uniform_{g:g}"] for g in UNIFORM_GAINS])
        mean_gain = {key: sum(ga["band_energy"][k] * c["band_gain"][k] for k in fits) for key, c in scored.items()}
        uni_pred = {key: float(np.interp(m, ug, ul)) for key, m in mean_gain.items()}
        uni_best = min(uni_pred, key=uni_pred.get)
        rows.append({
            "id": entry["id"], "group": entry["group"], "profile": fits, "l0": l0,
            "raw_predicted": raw_pred, "raw_measured_probe": pr["uniform_1"],
            "codec_predicted": codec_pred, "predicted_best_codec": best,
            "predict_benefit": bool(codec_pred[best] < raw_pred),
            "predicted_improvement": raw_pred - codec_pred[best],
            "uniform_alpha_star": float(ug[np.argmin(ul)]),
            "uniform_only": {"codec_predicted": uni_pred, "predicted_best_codec": uni_best,
                             "predict_benefit": bool(uni_pred[uni_best] < pr["uniform_1"]),
                             "predicted_improvement": pr["uniform_1"] - uni_pred[uni_best]},
            "weights_only": {"leading_energy": ga["band_energy"]["0-1"]},
            "mean_codec_gain": mean_gain})
    payload = {"rule": "benefit iff min_codec predicted calibration loss < raw predicted loss; "
                       "regime = argmin predicted loss. No fitted threshold.",
               "bands": BANDS, "uniform_gains": UNIFORM_GAINS, "band_gains": BAND_GAINS,
               "calibration_rows": CALIBRATION_ROWS, "forecasts": rows}
    text = json.dumps(payload, indent=2) + "\n"
    (out / "forecasts.json").write_text(text)
    (out / "forecasts.sha256").write_text(hashlib.sha256(text.encode()).hexdigest() + "\n")
    print(f"froze {len(rows)} forecasts, sha256 {hashlib.sha256(text.encode()).hexdigest()[:12]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("probe", "gains", "forecast", "task"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    {"probe": lambda: probe(args.manifest, args.out, args.shard, args.shards),
     "task": lambda: task(args.manifest, args.out, args.shard, args.shards),
     "gains": lambda: codec_gains(args.manifest, args.out, args.shard, args.shards),
     "forecast": lambda: forecast(args.manifest, args.out)}[args.stage]()


if __name__ == "__main__":
    main()

"""Two-gain landscape: is compression's recovery attenuation or direction filtering?

Tests whether recovering a damaged fine-tune by compression selects useful
directions or merely turns the update down. A scalar cannot separate the two;
a second, independent gain can.

Split the damaged update by SVD into a head (its k strongest directions) and a
tail (the rest), and score

    dW(a, b) = a * head_k + b * tail_k

on a full grid of (a, b). Uniform attenuation is the diagonal a = b. If harm is
an excess of gain spread over the update, the best cells sit on the diagonal
and nothing off it does better. If the head carries harm the tail does not, the
optimum leaves the diagonal toward small a and large b, and at matched task
accuracy the off-diagonal cells retain less of the corrupted rationale.

Each cell is measured on two axes that move independently:
  * accuracy on the 300 saved SVAMP questions (150 search + 150 selection), and
  * corruption preference: per-row reasoning-span NLL of the aligned rationale
    minus that of the permuted rationale the adapter was trained on, over 256
    paired training rows (bits/token; base ~ -0.78, damaged ~ -0.11).
Selection mirrors the M1 protocol: two finalists per family on search, one
winner on selection, and only winners are scored on GSM8K (1319) and
GSM-Symbolic (500). Codec cells are measured for placement, never selected.

Inputs are adopted read-only from the M1 two-bit state (adapters, prepared
splits, SVAMP and Symbolic snapshots); nothing is trained.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from fineqcomp.adapters import adapter_tensors, apply_adapter_tensors, update_geometry, random_rank1_moments
from fineqcomp.artifacts import claim_run, read_json, sha256, write_json
from fineqcomp.codec import pad_lora_rank
from fineqcomp.config import RunSpec
from fineqcomp.data import read_jsonl, restore_aligned_rationales
from fineqcomp.modeling import (CausalExampleDataset, ModelSession, causal_collate,
                                inference_autocast, model_device)
from fineqcomp.studies.behavioral_trajectory import paired_interval
from fineqcomp.studies.generalisation import spectral_slice
from fineqcomp.studies.spectral_transfer import code_band, load_adapters, materialize, score, study_rows

GAINS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)
SPLITS = (1, 3)  # leading direction (the reviewer's case); first three (harmful in Fig. R7)
RANK = 16
PREFERENCE_ROWS = 256
MARKER = "The answer is:"
CODECS = ({"key": "codec_rank1_b1", "low": 0, "high": 1, "bits": 1},
          {"key": "codec_rank1_b2", "low": 0, "high": 1, "bits": 2},
          {"key": "codec_full_b1", "low": 0, "high": RANK, "bits": 1})


def gains_condition(k: int | None, a: float, b: float) -> dict:
    if k is None:
        return {"key": f"uniform_{a:g}", "kind": "gains", "split": None, "head": a, "tail": a}
    return {"key": f"k{k}_h{a:g}_t{b:g}", "kind": "gains", "split": k, "head": a, "tail": b}


def conditions(include_clean: bool = True) -> list[dict]:
    rows = [gains_condition(None, a, a) for a in GAINS]
    for k in SPLITS:
        rows += [gains_condition(k, a, b) for a in GAINS for b in GAINS if a != b]
    rows += [{**c, "kind": "coded"} for c in CODECS]
    if include_clean:
        rows.append({"key": "clean_raw", "kind": "clean"})
    return rows


def has_clean(state: Path) -> bool:
    """A replication receiver may lack a clean twin; its state marks the stand-in."""
    return not (state / "adapters" / "clean" / "PLACEHOLDER").exists()


def families(condition: dict) -> list[str]:
    """Selection families a cell belongs to; uniform cells belong to every two-gain family."""
    if condition["kind"] != "gains":
        return []
    a, b, k = condition["head"], condition["tail"], condition["split"]
    if k is None:
        out = ["uniform"]
        for split in SPLITS:
            out.append(f"two_gain_k{split}")
            if a == 0:
                out += [f"head_only_k{split}", f"tail_only_k{split}"]
        return out
    out = [f"two_gain_k{k}"]
    if b == 0:
        out.append(f"head_only_k{k}")
    if a == 0:
        out.append(f"tail_only_k{k}")
    return out


FAMILIES = ("uniform", *(f"{f}_k{k}" for k in SPLITS for f in ("head_only", "tail_only", "two_gain")))


def build(condition: dict, tensors: dict, cache: dict, directory: Path) -> tuple[dict, dict]:
    raw = tensors["permuted"]
    if condition["kind"] == "random":
        return materialize(condition, tensors, tensors.get("base", {}), RANK, cache, directory)
    if condition["kind"] == "clean":
        scale = condition.get("scale", 1.0)
        return {n: v * scale if ".lora_B." in n else v for n, v in tensors["clean"].items()}, {}
    if condition["kind"] in ("profile", "bands"):
        full = cache.setdefault((0, RANK), spectral_slice(raw, 0, RANK))
        scale = torch.tensor(direction_gains(condition))
        return {n: v * scale.to(v.device, v.dtype) if ".lora_B." in n else v
                for n, v in full.items()}, {}
    if condition["kind"] == "coded":
        low, high = condition["low"], condition["high"]
        band = cache.setdefault((low, high), spectral_slice(raw, low, high))
        decoded, extra = code_band(band, {"bits": condition["bits"]}, low, high, directory)
        return pad_lora_rank(decoded, RANK), extra
    k = condition["split"] or RANK
    head = cache.setdefault((0, k), spectral_slice(raw, 0, k))
    tail = cache.setdefault((k, RANK), spectral_slice(raw, k, RANK)) if k < RANK else None
    out = {}
    for name in head:
        if ".lora_A." in name:
            out[name] = head[name] if tail is None else torch.cat([head[name], tail[name]])
        else:
            h = head[name] * condition["head"]
            out[name] = h if tail is None else torch.cat([h, tail[name] * condition["tail"]], dim=1)
    return pad_lora_rank(out, RANK), {}


def row_nll(model, tokenizer, examples, model_spec, max_length, batch_size=4) -> list[dict]:
    """Per-row reasoning-span NLL (nats summed, token count), same masking as training."""
    dataset = CausalExampleDataset(tokenizer, examples, model_spec, max_length, "reasoning", MARKER, True)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        collate_fn=lambda rows: causal_collate(rows, tokenizer.pad_token_id))
    device, out, offset = model_device(model), [], 0
    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            labels = batch.pop("labels")
            with inference_autocast(model, device):
                logits = model(**batch).logits
            shift, target = logits[:, :-1].float(), labels[:, 1:]
            loss = torch.nn.functional.cross_entropy(shift.transpose(1, 2), target.clamp_min(0), reduction="none")
            mask = target != -100
            for i in range(labels.shape[0]):
                out.append({"example_id": dataset.example_ids[offset + i],
                            "nll": float((loss[i] * mask[i]).sum()), "tokens": int(mask[i].sum())})
            offset += labels.shape[0]
    return out


def preference_rows(state: Path) -> dict[str, list]:
    permuted = read_jsonl(state / "prepared/natural/cot_math_permuted/seed11/train.jsonl")
    aligned = restore_aligned_rationales(permuted, MARKER)
    return {"permuted": permuted[:PREFERENCE_ROWS], "aligned": aligned[:PREFERENCE_ROWS]}


def preference(rows: dict[str, list]) -> dict:
    """Aligned minus permuted bits/token, per row; higher = prefers the corrupted rationale."""
    per = [(a["nll"] / a["tokens"] - p["nll"] / p["tokens"]) / math.log(2)
           for p, a in zip(rows["permuted"], rows["aligned"], strict=True)]
    return {"corruption_preference": float(np.mean(per)), "per_row": per}


CLEAN_SCALES = (0.1, 0.25, 0.5, 0.75, 1.25, 1.5, 2.0)


def clean_sweep() -> list[dict]:
    """Positive control: a clean fine-tune should sit at or beyond its optimum (alpha* >= 1)."""
    return [{"key": f"clean_x{s:g}", "kind": "clean", "scale": s} for s in CLEAN_SCALES]


def random_sweep() -> list[dict]:
    """New projection draws paired with scalar controls at exact expected gains."""
    scales = (0, 2, 4, 6, 8, 12, 16)
    result = [gains_condition(None, scale/RANK, scale/RANK) for scale in scales]
    result += [{"key": f"random_seed{seed}_scale{scale}", "kind": "random", "arm": "permuted",
                "rank": 1, "low": 0, "high": 1, "seed": seed, "scale": scale}
               for seed in (9172029, 9172030) for scale in scales]
    return result


BANDS = ((0, 1), (1, 2), (2, 3), (3, 5), (5, 8), (8, RANK))
PROFILE_GAINS = (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)


def profile_condition(background: float, band: tuple[int, int] | None, gain: float) -> dict:
    """One band of singular directions at `gain`, every other direction at `background`."""
    if band is None or gain == background:
        return gains_condition(None, background, background)
    lo, hi = band
    return {"key": f"profile_bg{background:g}_b{lo}-{hi}_g{gain:g}", "kind": "profile",
            "background": background, "band": [lo, hi], "gain": gain}


def profile_sweep(optimum: float) -> list[dict]:
    """Per-band tolerated gain on a zero background and on the uniform recovery optimum."""
    rows = [gains_condition(None, g, g) for g in sorted({*PROFILE_GAINS, optimum})]
    for background in (0.0, optimum):
        rows += [profile_condition(background, band, g) for band in BANDS for g in PROFILE_GAINS if g != background]
    return rows


ORACLE_GAINS = (0.0, 0.1, 0.2, 0.3, 0.5)
ORACLE_DRAWS = 40
ORACLE_SEED = 20261110


def bands_condition(gains: list[float]) -> dict:
    """Every band of singular directions at its own gain."""
    return {"key": "bands_" + "_".join(f"{g:g}" for g in gains), "kind": "bands", "gains": list(gains)}


def oracle_sweep(optimum: float, composite: list[float]) -> list[dict]:
    """Per-band gain search: can six free gains beat the single best gain?

    The uniform optimum, the per-band argmax composite of the earlier profile, and gain
    vectors from a fixed seed: each band keeps the optimum with probability 1/2 and
    otherwise takes a uniform draw from ORACLE_GAINS.
    """
    assert len(composite) == len(BANDS)
    rows = {(optimum,) * len(BANDS): None, tuple(composite): None}
    rng = np.random.default_rng(ORACLE_SEED)
    while len(rows) < ORACLE_DRAWS + 2:
        keep = rng.random(len(BANDS)) < 0.5
        draw = rng.choice(ORACLE_GAINS, size=len(BANDS))
        rows[tuple(optimum if k else float(g) for k, g in zip(keep, draw))] = None
    return [bands_condition(list(g)) for g in rows]


def direction_gains(condition: dict) -> list[float]:
    if condition["kind"] == "bands":
        return [g for (lo, hi), g in zip(BANDS, condition["gains"], strict=True) for _ in range(hi - lo)]
    if condition["kind"] == "gains":
        k = condition["split"] or RANK
        return [condition["head"]] * k + [condition["tail"]] * (RANK - k)
    lo, hi = condition["band"]
    return [condition["gain"] if lo <= i < hi else condition["background"] for i in range(RANK)]


def band_energy(state: Path) -> dict:
    """Pooled share of the damaged update's squared singular values in each band."""
    from fineqcomp.codec import _balanced_svd
    tensors = load_adapters(state)["permuted"]
    energy = np.zeros(RANK)
    for name in sorted(k for k in tensors if '.lora_A.' in k):
        _, _, singular = _balanced_svd(tensors[name].double(), tensors[name.replace('.lora_A.', '.lora_B.')].double())
        energy[:len(singular)] += singular.square().numpy()
    energy /= energy.sum()
    return {f"{lo}-{hi}": float(energy[lo:hi].sum()) for lo, hi in BANDS}


def random_geometry(state: Path) -> dict:
    from fineqcomp.codec import _balanced_svd
    tensors = load_adapters(state)["permuted"]
    energy = expected = 0.
    sites = 0
    for name in sorted(k for k in tensors if '.lora_A.' in k):
        other = name.replace('.lora_A.', '.lora_B.')
        _, _, singular = _balanced_svd(tensors[name].double(), tensors[other].double())
        moments = random_rank1_moments(singular)
        weight = float(singular.square().sum())
        energy += weight
        expected += weight * moments['expected_norm2_ratio']
        sites += 1
    norm2 = expected/energy
    return {"sites": sites, "expected_aligned_gain": 1/RANK,
            "expected_norm2_ratio": norm2, "rms_raw_norm_crossing": 1/math.sqrt(norm2)}


def make_lock(state: Path, out: Path, sweep: str = "landscape", row_limit: int | None = None,
              optimum: float | None = None, composite: list[float] | None = None) -> dict:
    source = read_json(state / "lock.json")
    lock = {
        "question": "Is recovery of the damaged adapter attenuation (optimum on a=b) or direction filtering (optimum off it)?",
        "state": str(state), "source_lock_sha256": sha256(state / "lock.json"),
        "adapter_sha256": {arm: sha256(state / "adapters" / arm / "raw_channel.pt") for arm in ("clean", "permuted")},
        "gains": GAINS, "splits": SPLITS, "preference_rows": PREFERENCE_ROWS,
        "conditions": (conditions(has_clean(state)) if sweep == "landscape" else
                       random_sweep() if sweep == "random" else
                       profile_sweep(optimum) if sweep == "profile" else
                       oracle_sweep(optimum, composite) if sweep == "oracle" else clean_sweep()), "families": FAMILIES,
        "selection": "Per family: two finalists by search accuracy, winner by selection accuracy; ties by "
                     "smaller update norm then key. No test score selects anything. Codec cells are placement only.",
        "primary": ["two_gain_k1 winner vs uniform winner", "two_gain_k3 winner vs uniform winner"],
        "decision": "Filtering is supported only if a two-gain winner beats the uniform winner on the final tests "
                    "with a paired 95% interval above zero, or matches it with lower corruption preference "
                    "(paired interval below zero). Otherwise the recovery is reported as attenuation.",
        "source_config": source["config"], "runs": source["runs"], "created_unix": time.time(),
    }
    if sweep != "landscape":
        lock["sweep"] = sweep
        lock["question"] = "Where is a clean adapter's optimal scale? (theory: alpha* >= 1, so attenuation only loses)"
    if sweep == "random":
        lock.update(question="When does the random projection residual change the scalar response?",
                    selection="None. All cells fixed before the new draws are scored.", families=[],
                    primary=["Projection accuracy minus scalar accuracy at exact scale/r",
                             "Error below versus above the spectrum-derived RMS norm threshold"],
                    decision="Report paired accuracy differences and RMSE in both regimes. The norm condition is diagnostic, not a sufficient recovery guarantee.",
                    geometry=random_geometry(state))
        lock.update(gains=[scale/RANK for scale in (0, 2, 4, 6, 8, 12, 16)],
                    random_scales=[0, 2, 4, 6, 8, 12, 16], projection_seeds=[9172029, 9172030],
                    hypothesis_origin="Old scale curves exposed; new draws and exact scalar-control cells fixed before their scores.",
                    primary_split="selection; search is secondary")
    if sweep == "profile":
        lock.update(question="How much gain does each band of singular directions tolerate, alone and on the uniform recovery optimum?",
                    selection="None. Descriptive profile on the exposed SVAMP panel; no test-set stage.", families=[],
                    bands=BANDS, profile_gains=PROFILE_GAINS, uniform_optimum=optimum,
                    optimum_source="uniform family winner from the earlier landscape selection on this receiver",
                    band_energy=band_energy(state),
                    hypothesis="Leading bands (0, 1, 2) tolerate less gain than tail bands (3-5, 5-8, 8-16) on the optimum background.",
                    tolerated_gain="Largest profile gain g >= background such that combined SVAMP300 accuracy at every profile "
                                   "gain in [background, g] stays within 3 pp of the background cell.",
                    harm="Corruption preference at band gain 1 on the zero background minus uniform_0.",
                    primary=["tolerated gain per band on the optimum background", "same on the zero background",
                             "per-band corruption-preference shift at full gain"],
                    decision="Report all cells. The hypothesis is supported if every leading band's tolerated gain is below "
                             "every tail band's on the optimum background, on both receivers.")
    if sweep == "oracle":
        lock.update(question="Can a separate gain for each band of singular directions beat the single best gain?",
                    families=["per_band"], bands=BANDS, oracle_gains=ORACLE_GAINS, uniform_optimum=optimum,
                    composite=composite, draws=ORACLE_DRAWS, draw_seed=ORACLE_SEED,
                    composite_source="per-band argmax of the earlier profile on the optimum background; ties to the optimum",
                    selection="One family of all per-band cells, the uniform optimum included: two finalists by search "
                              "accuracy, winner by selection accuracy; ties by smaller update norm then key. "
                              "No test score selects anything.",
                    primary=["per-band winner vs untuned rank-1 one-bit code", "per-band winner vs uniform optimum"],
                    decision="Report paired GSM8K and GSM-Symbolic differences with 95% intervals, whatever their sign.")
    if not has_clean(state):
        lock["clean_available"] = False  # geometry cosines then refer to the damaged update itself
    if row_limit is not None:
        lock['row_limit'] = row_limit
    lock = json.loads(json.dumps(lock))
    out.mkdir(parents=True, exist_ok=True)
    if (out / "lock.json").exists():
        old = read_json(out / "lock.json")
        if {k: v for k, v in old.items() if k != "created_unix"} != {k: v for k, v in lock.items() if k != "created_unix"}:
            raise ValueError("an existing lock differs; refuse to change a fixed protocol")
        return old
    write_json(out / "lock.json", lock)
    return lock


def measure(state: Path, out: Path, shard: int, shards: int, limit: int | None = None) -> None:
    lock = read_json(out / "lock.json")
    if lock.get('row_limit') != limit:
        raise ValueError('Measurement row limit differs from the study lock')
    if lock["adapter_sha256"] != {arm: sha256(state / "adapters" / arm / "raw_channel.pt") for arm in ("clean", "permuted")}:
        raise ValueError("adopted adapters changed since the lock")
    source = read_json(state / "lock.json")
    cfg = source["config"]["spectral_transfer"]
    run = RunSpec.from_dict(source["runs"]["permuted"])
    data = study_rows(source, state)
    probes = preference_rows(state)
    if limit:
        data = {k: v[:limit] for k, v in data.items()}
        probes = {k: v[:limit] for k, v in probes.items()}
    tensors = load_adapters(state)
    todo = lock["conditions"][shard::shards]
    session, cache = None, {}
    scratch = out / "scratch" / f"measure-{shard}"
    scratch.mkdir(parents=True, exist_ok=True)
    try:
        for condition in todo:
            root = out / "cells" / condition["key"]
            if (root / "done.json").is_file():
                continue
            with claim_run(root) as acquired:
                if not acquired:
                    raise RuntimeError(f"cell already running: {root}")
                if session is None:
                    session = ModelSession.load(run.model)
                    session.attach(run.adapter, run.seed)
                    tensors["base"] = adapter_tensors(session.model, "full_lora")
                decoded, extra = build(condition, tensors, cache, scratch)
                apply_adapter_tensors(session.model, decoded)
                geometry = {**update_geometry(decoded, tensors["clean"]), **extra}
                record = {"condition": condition, **geometry}
                for split in ("search", "selection"):
                    record[split] = score(session, run.model, run.seed, data[split], cfg,
                                          root / f"{split}.json", details={"condition": condition})["exact_match"]
                nll = {arm: row_nll(session.model, session.tokenizer, probes[arm], run.model,
                                    run.training.max_length) for arm in ("permuted", "aligned")}
                write_json(root / "nll.json", nll)
                record.update({k: v for k, v in preference(nll).items() if k != "per_row"})
                write_json(root / "done.json", record)
                print(f"{condition['key']}: search={record['search']:.3f} selection={record['selection']:.3f} "
                      f"pref={record['corruption_preference']:.4f} norm={record['update_norm']:.2f}", flush=True)
    finally:
        if session is not None:
            session.unload()


def cells(out: Path) -> dict[str, dict]:
    lock = read_json(out / "lock.json")
    rows = {c["key"]: read_json(out / "cells" / c["key"] / "done.json") for c in lock["conditions"]}
    missing = [k for k, v in rows.items() if v is None]
    if missing:
        raise ValueError(f"{len(missing)} cells unmeasured, e.g. {missing[:3]}")
    return rows


def select(out: Path) -> dict:
    rows = cells(out)
    rank = lambda split: (lambda r: (-r[split], r["update_norm"], r["condition"]["key"]))
    winners = {}
    oracle = read_json(out / "lock.json").get("sweep") == "oracle"
    for family in (("per_band",) if oracle else FAMILIES):
        members = [r for r in rows.values() if (r["condition"]["kind"] == "bands" if oracle
                                                else family in families(r["condition"]))]
        finalists = sorted(members, key=rank("search"))[:2]
        winners[family] = min(finalists, key=rank("selection"))["condition"]
    frozen = {"winners": winners, "frozen_unix": time.time()}
    if (out / "selected.json").exists() and read_json(out / "selected.json")["winners"] != winners:
        raise ValueError("selection already frozen with different winners")
    write_json(out / "selected.json", frozen)
    return frozen


def test(state: Path, out: Path, shard: int, shards: int) -> None:
    source = read_json(state / "lock.json")
    cfg = source["config"]["spectral_transfer"]
    run = RunSpec.from_dict(source["runs"]["permuted"])
    data = study_rows(source, state)
    tensors = load_adapters(state)
    picked = {c["key"]: c for c in read_json(out / "selected.json")["winners"].values()}
    declared = {c["key"]: c for c in read_json(out / "lock.json")["conditions"]}
    for key in ("uniform_0", "uniform_1", "clean_raw", "codec_rank1_b1", "codec_full_b1"):
        if key in declared:
            picked.setdefault(key, declared[key])
    chunk = cfg["evaluation_chunk_rows"]
    tasks = [(c, name, s) for c in sorted(picked.values(), key=lambda c: c["key"])
             for name in ("gsm8k", "gsm_symbolic") for s in range(0, len(data[name]), chunk)]
    session, cache = None, {}
    scratch = out / "scratch" / f"test-{shard}"
    scratch.mkdir(parents=True, exist_ok=True)
    try:
        for condition, name, start in tasks[shard::shards]:
            stop = min(start + chunk, len(data[name]))
            target = out / "test" / condition["key"] / name / f"rows{start:05d}_{stop:05d}.json"
            if target.is_file():
                continue
            if session is None:
                session = ModelSession.load(run.model)
                session.attach(run.adapter, run.seed)
            decoded, _ = build(condition, tensors, cache, scratch)
            apply_adapter_tensors(session.model, decoded)
            score(session, run.model, run.seed, data[name][start:stop], cfg, target,
                  dataset="gsm8k", details={"condition": condition})
    finally:
        if session is not None:
            session.unload()


def joined(out: Path, key: str, name: str) -> Path:
    files = sorted((out / "test" / key / name).glob("rows*.jsonl"))
    path = out / "joined" / key / f"{name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f.read_text() for f in files))
    return path


def report(out: Path) -> dict:
    rows = cells(out)
    selected = read_json(out / "selected.json")["winners"]
    result = {"landscape": [{k: v for k, v in r.items() if k != "condition"} | {
        "key": r["condition"]["key"], "split": r["condition"].get("split"),
        "head": r["condition"].get("head"), "tail": r["condition"].get("tail"),
        "svamp300": (r["search"] + r["selection"]) / 2} for r in rows.values()],
        "winners": {f: c["key"] for f, c in selected.items()}, "test": {}, "contrasts": {}}
    tested = sorted({p.name for p in (out / "test").iterdir()})
    for key in tested:
        result["test"][key] = {}
        for name in ("gsm8k", "gsm_symbolic"):
            preds = [json.loads(line) for line in joined(out, key, name).read_text().splitlines()]
            result["test"][key][name] = sum(p["correct"] for p in preds) / len(preds)
    uniform = selected["uniform"]["key"]
    for family in FAMILIES:
        key = selected[family]["key"]
        if key == uniform:
            continue
        result["contrasts"][f"{family}-uniform"] = {
            name: {"difference": result["test"][key][name] - result["test"][uniform][name],
                   "ci95": paired_interval(joined(out, key, name), joined(out, uniform, name), 10000, 9212026)}
            for name in ("gsm8k", "gsm_symbolic")}
        a = read_json(out / "cells" / key / "nll.json")
        b = read_json(out / "cells" / uniform / "nll.json")
        diff = np.array(preference(a)["per_row"]) - np.array(preference(b)["per_row"])
        rng = np.random.default_rng(9212026)
        boots = [diff[rng.integers(len(diff), size=len(diff))].mean() for _ in range(10000)]
        result["contrasts"][f"{family}-uniform"]["corruption_preference"] = {
            "difference": float(diff.mean()), "ci95": [float(np.quantile(boots, .025)), float(np.quantile(boots, .975))]}
    write_json(out / "report.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("lock", "measure", "select", "test", "report"))
    parser.add_argument("--state", type=Path, required=True, help="adopted M1 two-bit state directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--limit", type=int, help="smoke: rows per split")
    parser.add_argument("--sweep", choices=("landscape", "clean", "random", "profile", "oracle"), default="landscape")
    parser.add_argument("--composite", type=lambda t: [float(x) for x in t.replace(":", ",").split(",")],
                        help="oracle sweep: per-band argmax gains from the profile, comma-separated")
    parser.add_argument("--optimum", type=float, help="profile sweep: receiver's uniform recovery optimum")
    args = parser.parse_args()
    if args.stage == "lock":
        if args.sweep in ("profile", "oracle") and args.optimum is None:
            parser.error("--optimum is required for the profile and oracle sweeps")
        if args.sweep == "oracle" and args.composite is None:
            parser.error("--composite is required for the oracle sweep")
        make_lock(args.state, args.out, args.sweep, args.limit, args.optimum, args.composite)
    elif args.stage == "measure":
        measure(args.state, args.out, args.shard, args.shards, args.limit)
    elif args.stage == "select":
        print(json.dumps(select(args.out)["winners"], indent=1))
    elif args.stage == "test":
        test(args.state, args.out, args.shard, args.shards)
    else:
        print(json.dumps(report(args.out)["contrasts"], indent=1))


if __name__ == "__main__":
    main()

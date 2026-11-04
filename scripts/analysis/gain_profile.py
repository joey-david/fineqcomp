"""Per-band tolerated gain of the damaged update (gain_landscape --sweep profile).

Definitions are those frozen in each lock: SVAMP300 = mean of search and selection
accuracy; tolerated gain = largest profile gain g >= background with every gain in
[background, g] within 3 pp of the background cell (primary, as locked), plus the
one-sided variant (no drop below background - 3 pp) as a stated sensitivity; harm =
corruption preference at band gain 1 on the zero background minus uniform_0.
Paired 95% bootstrap intervals over the 300 questions accompany each cell.
"""
import argparse
import json
from pathlib import Path

import numpy as np

TOL = 0.03
DRAWS = 10_000


def read(path):
    return json.loads(path.read_text())


def key(background, band, gain):
    if gain == background:
        return f"uniform_{background:g}"
    return f"profile_bg{background:g}_b{band[0]}-{band[1]}_g{gain:g}"


def correctness(cell):
    out = {}
    for split in ("search", "selection"):
        for line in (cell / f"{split}.jsonl").read_text().splitlines():
            row = json.loads(line)
            out[f"{split}/{row['example_id']}"] = float(row["correct"])
    return out


def tolerated(curve, background, reference, one_sided):
    best = background
    for point in curve:
        if point["gain"] < background:
            continue
        delta = point["accuracy"] - reference
        if (delta < -TOL) if one_sided else (abs(delta) > TOL):
            break
        best = point["gain"]
    return best


def analyse(root, rng):
    lock = read(root / "lock.json")
    cells = {c["key"]: root / "cells" / c["key"] for c in lock["conditions"]}
    missing = [k for k, d in cells.items() if not (d / "done.json").exists()]
    if missing:
        raise FileNotFoundError(f"{root}: {len(missing)} cells missing, e.g. {missing[:3]}")
    done = {k: read(d / "done.json") for k, d in cells.items()}
    acc = {k: (v["search"] + v["selection"]) / 2 for k, v in done.items()}
    optimum = lock["uniform_optimum"]
    gains = lock["profile_gains"]
    refs = {"zero": "uniform_0", "optimum": f"uniform_{optimum:g}"}
    ref_correct = {bg: correctness(cells[k]) for bg, k in refs.items()}
    ids = sorted(ref_correct["zero"])
    boot = rng.integers(0, len(ids), size=(DRAWS, len(ids)))
    bands = []
    for lo, hi in lock["bands"]:
        band = {"label": f"{lo}" if hi - lo == 1 else f"{lo}-{hi - 1}", "band": [lo, hi],
                "energy": lock["band_energy"][f"{lo}-{hi}"]}
        for bg_name, background in (("zero", 0.0), ("optimum", optimum)):
            ref = ref_correct[bg_name]
            curve = []
            for g in gains:
                k = key(background, (lo, hi), g)
                c = correctness(cells[k])
                diff = np.array([c[i] - ref[i] for i in ids])
                curve.append({"gain": g, "key": k, "accuracy": acc[k],
                              "corruption_preference": done[k]["corruption_preference"],
                              "diff_vs_background_pp": float(diff.mean() * 100),
                              "diff_ci95_pp": [float(x) for x in np.percentile(diff[boot].mean(1) * 100, [2.5, 97.5])],
                              "update_norm": done[k]["update_norm"]})
            band[bg_name] = curve
            band[f"tolerated_{bg_name}"] = tolerated(curve, background, acc[refs[bg_name]], one_sided=False)
            band[f"tolerated_{bg_name}_one_sided"] = tolerated(curve, background, acc[refs[bg_name]], one_sided=True)
        full = next(p for p in band["zero"] if p["gain"] == 1.0)
        band["harm_preference_shift"] = full["corruption_preference"] - done["uniform_0"]["corruption_preference"]
        bands.append(band)
    leading = [b for b in bands if b["band"][1] <= 3]
    tail = [b for b in bands if b["band"][0] >= 3]
    verdict = {
        variant: max(b[f"tolerated_optimum{suffix}"] for b in leading) < min(b[f"tolerated_optimum{suffix}"] for b in tail)
        for variant, suffix in (("locked", ""), ("one_sided", "_one_sided"))}
    damaged_shift = done["uniform_1"]["corruption_preference"] - done["uniform_0"]["corruption_preference"]
    return {"optimum": optimum, "reference": {bg: acc[k] for bg, k in refs.items()},
            "damaged_accuracy": acc["uniform_1"], "damaged_preference_shift": damaged_shift,
            "uniform_curve": [{"gain": g, "accuracy": acc[f"uniform_{g:g}"]} for g in sorted({*gains, optimum})],
            "bands": bands, "leading_below_tail_on_optimum": verdict}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receiver", nargs=2, action="append", metavar=("NAME", "ROOT"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rng = np.random.default_rng(20261109)
    result = {name: analyse(Path(root), rng) for name, root in args.receiver}
    both = {v: all(r["leading_below_tail_on_optimum"][v] for r in result.values()) for v in ("locked", "one_sided")}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "profile.json").write_text(json.dumps({
        "scope": "Descriptive profile on the exposed SVAMP search+selection panel (300 questions); no test-set stage.",
        "hypothesis_supported_on_both_receivers": both, "receivers": result}, indent=2) + "\n")
    for name, r in result.items():
        print(f"{name}: optimum {r['optimum']} acc {r['reference']['optimum']:.3f}; base {r['reference']['zero']:.3f}")
        for b in r["bands"]:
            print(f"  dirs {b['label']:>5} energy {b['energy']:.2f}  tolerated(opt) {b['tolerated_optimum']:<4} "
                  f"one-sided {b['tolerated_optimum_one_sided']:<4} tolerated(zero) {b['tolerated_zero']:<4} "
                  f"harm {b['harm_preference_shift']:+.3f}")
        print("  leading < tail:", r["leading_below_tail_on_optimum"])
    print("both receivers:", both)


if __name__ == "__main__":
    main()

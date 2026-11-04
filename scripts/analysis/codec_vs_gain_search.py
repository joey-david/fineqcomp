"""Untuned rank-1 one-bit code against searched gains and the clean adapter.

Paired cluster bootstrap on the frozen held-out predictions of the gain
landscape tests (Qwen2.5-7B final test, Qwen2.5-3B replication test).
The code cell uses its native scale; every gain cell is a frozen family winner
of the SVAMP search. Also summarises the 12 corrupted adapters of the
gain-predictor panel (best file on the ladder against base and raw).
"""
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "results" / "recovery"
OUT = ROOT / "rebuttal_codec_vs_search" / "summary.json"
DRAWS = 10000
CODE = "codec_rank1_b1"
TESTS = {"Qwen2.5-7B": "rebuttal_landscape/final_test", "Qwen2.5-3B": "rebuttal_landscape/replication_test"}


def load(root, key, dataset):
    rows = {}
    for line in open(ROOT / root / "joined" / key / f"{dataset}.jsonl"):
        r = json.loads(line)
        rows[r["example_id"]] = (r["cluster"], float(r["correct"]))
    return rows


def paired(a, b, rng):
    ids = sorted(set(a) & set(b))
    assert len(ids) == len(a) == len(b)
    clusters = defaultdict(list)
    for i in ids:
        clusters[a[i][0]].append(a[i][1] - b[i][1])
    groups = list(clusters.values())
    n = len(ids)
    mean = sum(sum(g) for g in groups) / n
    draws = []
    for _ in range(DRAWS):
        total = count = 0
        for _ in groups:
            g = groups[rng.randrange(len(groups))]
            total += sum(g)
            count += len(g)
        draws.append(total / count)
    draws.sort()
    return {"difference_pp": 100 * mean, "ci95_pp": [100 * draws[int(0.025 * DRAWS)], 100 * draws[int(0.975 * DRAWS)]],
            "examples": n, "clusters": len(groups)}


def main():
    rng = random.Random(20261110)
    out = {"scope": "Frozen held-out predictions; no new model run. GSM8K was exposed in earlier analyses. "
                    "The code cell is rank 1, one bit, native scale; gain cells are frozen winners of the SVAMP search.",
           "draws": DRAWS, "receivers": {}}
    for name, root in TESTS.items():
        report = json.load(open(ROOT / root / "report.json"))
        others = [k for k in report["test"] if k != CODE]
        rec = {"search_cells": len(report["landscape"]), "accuracy": report["test"], "code_minus": {}}
        for dataset in ("gsm8k", "gsm_symbolic"):
            a = load(root, CODE, dataset)
            for key in others:
                rec["code_minus"].setdefault(key, {})[dataset] = paired(a, load(root, key, dataset), rng)
        out["receivers"][name] = rec
    panel = []
    for r in json.load(open(ROOT / "rebuttal_gain_predictor" / "scores.json"))["rows"]:
        if r["group"] != "corrupted":
            continue
        best = r["codecs"][r["best_codec"]]["accuracy"]
        panel.append({"id": r["id"], "base": r["base"], "raw": r["raw"], "best_file": r["best_codec"], "best": best,
                      "best_minus_base_pp": 100 * (best - r["base"]), "best_minus_raw_pp": 100 * (best - r["raw"])})
    out["corrupted_panel"] = {"note": "Best file on the codec ladder is picked on the GSM8K test set (1,319 questions).",
                              "above_base_and_raw": sum(p["best"] > max(p["base"], p["raw"]) for p in panel),
                              "adapters": panel}
    OUT.write_text(json.dumps(out, indent=1))
    for name, rec in out["receivers"].items():
        for key, v in rec["code_minus"].items():
            print(name, key, {d: (round(x["difference_pp"], 2), [round(c, 2) for c in x["ci95_pp"]], x["clusters"]) for d, x in v.items()})
    for p in panel:
        print(p["id"], round(100*p["base"],1), round(100*p["raw"],1), p["best_file"], round(100*p["best"],1), round(p["best_minus_base_pp"], 1), round(p["best_minus_raw_pp"], 1))
    print(out["corrupted_panel"]["above_base_and_raw"], "of", len(panel))


if __name__ == "__main__":
    main()

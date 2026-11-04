"""Score frozen gain-profile forecasts against stored task outcomes.

Definitions fixed before outcomes were read (results/recovery/rebuttal_gain_predictor/protocol.json):
  benefit  = best task-scored codec beats the raw adapter by >= 2 pp on GSM8K with a paired
             95% bootstrap interval above zero;
  regime   = regret (pp) of the predicted codec vs the best measured codec, compared with
             always choosing `binary` and with a uniformly random codec;
  ranking  = Spearman between predicted improvement and measured (best codec - raw).
Usage: gain_predictor_score.py --out results/recovery/rebuttal_gain_predictor --runs <dir with run_id subdirs>
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

DRAWS = 10_000
MARGIN = 0.02


def read(p):
    return json.loads(Path(p).read_text())


def correct(path):
    rows = [json.loads(l) for l in Path(path).read_text().splitlines()]
    return {r["example_id"]: float(r["correct"]) for r in rows}


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def auroc(score, label):
    pos = [s for s, l in zip(score, label) if l]
    neg = [s for s, l in zip(score, label) if not l]
    if not pos or not neg:
        return None
    return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--runs", type=Path, required=True)
    args = ap.parse_args()
    text = (args.out / "forecasts.json").read_text()
    if hashlib.sha256(text.encode()).hexdigest() != (args.out / "forecasts.sha256").read_text().strip():
        raise ValueError("forecasts changed after freezing")
    forecasts = {f["id"]: f for f in json.loads(text)["forecasts"]}
    manifest = read(args.out / "manifest.json")["adapters"]
    rng = np.random.default_rng(20261109)
    rows = []
    for e in manifest:
        f = forecasts[e["id"]]
        run = args.runs / e["run_id"]
        m = read(run / "metrics.json")
        raw = correct(run / "predictions/raw_task.jsonl")
        ids = sorted(raw)
        boot = rng.integers(0, len(ids), size=(DRAWS, len(ids)))
        codecs = {}
        for c in m["codecs"]:
            if c.get("task") and c["codec_key"] in f["codec_predicted"]:
                cc = correct(run / f"predictions/task_{c['codec_key']}.jsonl")
                d = np.array([cc[i] - raw[i] for i in ids])
                codecs[c["codec_key"]] = {"accuracy": c["task"]["exact_match"], "diff": float(d.mean()),
                                          "ci95": [float(x) for x in np.percentile(d[boot].mean(1), [2.5, 97.5])],
                                          "bits": c["bits"], "blend": c["blend"]}
        best = max(codecs, key=lambda k: codecs[k]["accuracy"])
        benefit = codecs[best]["diff"] >= MARGIN and codecs[best]["ci95"][0] > 0
        acc = {k: v["accuracy"] for k, v in codecs.items()}
        rows.append({
            "id": e["id"], "group": e["group"], "raw": m["raw_task"]["exact_match"],
            "base": m["baseline_screening"]["baseline_score"], "codecs": codecs,
            "best_codec": best, "measured_improvement": codecs[best]["diff"], "benefit": bool(benefit),
            "predict_benefit": f["predict_benefit"], "predicted_improvement": f["predicted_improvement"],
            "predicted_codec": f["predicted_best_codec"],
            "regret_predicted": acc[best] - acc[f["predicted_best_codec"]],
            "regret_binary": acc[best] - acc.get("binary", np.nan),
            "regret_random": acc[best] - float(np.mean(list(acc.values()))),
            "uniform_only": {"predict_benefit": f["uniform_only"]["predict_benefit"],
                             "predicted_improvement": f["uniform_only"]["predicted_improvement"],
                             "regret": acc[best] - acc[f["uniform_only"]["predicted_best_codec"]]},
            "leading_energy": f["weights_only"]["leading_energy"]})
    y = [r["benefit"] for r in rows]
    summary = {
        "adapters": len(rows), "benefit_measured": int(sum(y)),
        "profile": {"benefit_calls_correct": int(sum(r["predict_benefit"] == r["benefit"] for r in rows)),
                    "auroc_predicted_improvement": auroc([r["predicted_improvement"] for r in rows], y),
                    "spearman_improvement": spearman([r["predicted_improvement"] for r in rows],
                                                     [r["measured_improvement"] for r in rows]),
                    "mean_regret_pp": float(np.mean([r["regret_predicted"] for r in rows]) * 100),
                    "mean_regret_on_benefit_pp": float(np.mean([r["regret_predicted"] for r in rows if r["benefit"]] or [np.nan]) * 100)},
        "uniform_only": {"benefit_calls_correct": int(sum(r["uniform_only"]["predict_benefit"] == r["benefit"] for r in rows)),
                         "auroc_predicted_improvement": auroc([r["uniform_only"]["predicted_improvement"] for r in rows], y),
                         "spearman_improvement": spearman([r["uniform_only"]["predicted_improvement"] for r in rows],
                                                          [r["measured_improvement"] for r in rows]),
                         "mean_regret_pp": float(np.mean([r["uniform_only"]["regret"] for r in rows]) * 100)},
        "weights_only_leading_energy": {"auroc": auroc([r["leading_energy"] for r in rows], y),
                                        "spearman_improvement": spearman([r["leading_energy"] for r in rows],
                                                                         [r["measured_improvement"] for r in rows])},
        "always_binary": {"mean_regret_pp": float(np.nanmean([r["regret_binary"] for r in rows]) * 100)},
        "random_codec": {"mean_regret_pp": float(np.mean([r["regret_random"] for r in rows]) * 100)},
    }
    (args.out / "scores.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    for r in rows:
        print(f"{r['id']:<45} {r['group']:<9} raw {r['raw']*100:5.1f} best {r['best_codec']:<11} "
              f"{r['measured_improvement']*100:+6.1f}  benefit {r['benefit']!s:<5} pred {r['predict_benefit']!s:<5} "
              f"pred_codec {r['predicted_codec']:<11} regret {r['regret_predicted']*100:4.1f}")


if __name__ == "__main__":
    main()

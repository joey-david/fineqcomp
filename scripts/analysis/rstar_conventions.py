"""Figure 6 orderings under every R* convention, with training-seed ordering stability.

Reads the 780 measured codec points of the 60-checkpoint receiver panel
(results/rate/rebuttal_rate_audit/retention_curves.csv) and recomputes R* under
the four conventions a reader could mean:

    crossing  in {interpolated (code), first measured file (paper's eq. 2)}
    reference in {raw LoRA gain, max(raw, best decoded gain) (code)}

For each convention it reports the Figure 6 claims (XBRL cheapest corpus per
receiver; Qwen2.5-Math-7B vs Qwen2.5-7B math ratio), Kendall tau between the
receiver x corpus rate matrices of every pair of conventions, and, for every
pairwise ordering claim, the fraction of the 3 x 3 training-seed pairings that
agree with the seed-mean ordering. Seed pairing captures training noise and
evaluation noise together: each seed is an independently trained and
independently evaluated checkpoint.

    python scripts/analysis/rstar_conventions.py results/rate/rebuttal_rate_audit
"""

from __future__ import annotations

import csv
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from fineqcomp.rstar import _crossing  # noqa: E402

TIE = 0.01  # relative; two rates within 1% are the same rung, not an ordering
TAUS = (0.5, 0.75, 0.9, 0.95)
CONVENTIONS = {
    "interp_best": ("interpolated", "best"),   # code / submitted Figure 6
    "interp_raw": ("interpolated", "raw"),
    "file_best": ("first_file", "best"),
    "file_raw": ("first_file", "raw"),         # literal eq. (2) with raw gain
}


def kendall_tau_b(x, y):
    c = d = tx = ty = 0
    for i, j in itertools.combinations(range(len(x)), 2):
        a, b = (x[i] > x[j]) - (x[i] < x[j]), (y[i] > y[j]) - (y[i] < y[j])
        if a and b:
            c, d = c + (a == b), d + (a != b)
        else:
            tx, ty = tx + (a == 0 and b != 0), ty + (b == 0 and a != 0)
    return (c - d) / ((c + d + tx) * (c + d + ty)) ** 0.5


def rate(points, reference, tau, crossing):
    fractions = [(r, g / reference) for r, g in points]
    if crossing == "interpolated":
        return _crossing(fractions, tau)
    feasible = [r for r, v in sorted(fractions) if v >= tau]
    return feasible[0] if feasible else None


def main(root: Path) -> None:
    runs = defaultdict(list)
    meta = {}
    for row in csv.DictReader((root / "retention_curves.csv").open()):
        runs[row["run_id"]].append((float(row["effective_bits_per_value"]), float(row["gain"])))
        meta[row["run_id"]] = (row["model_key"], row["dataset_key"], row["seed"],
                               float(row["raw_gain"]), float(row["reference_gain"]))
    rates = {}  # (conv, tau) -> {(model, data): {seed: rate}}
    unreached = defaultdict(int)
    for conv, (crossing, ref) in CONVENTIONS.items():
        for tau in TAUS:
            table = defaultdict(dict)
            for run, points in runs.items():
                model, data, seed, raw, best = meta[run]
                value = rate(points, raw if ref == "raw" else best, tau, crossing)
                if value is None:
                    unreached[(conv, tau)] += 1
                    # Not reached on the measured ladder: the rate exceeds the top rung.
                    value = float("inf")
                table[(model, data)][seed] = value
            rates[(conv, tau)] = table

    def mean(seeds):
        return sum(seeds.values()) / len(seeds)

    out = {"conventions": {k: list(v) for k, v in CONVENTIONS.items()}, "by_convention": {}}
    for (conv, tau), table in rates.items():
        means = {k: mean(v) for k, v in table.items()}
        models = sorted({m for m, _ in table})
        corpora = sorted({d for _, d in table})
        cheapest = {m: min((d for d in corpora if (m, d) in means), key=lambda d: means[(m, d)]) for m in models}
        ratio = means.get(("qwen25_math_7b_base", "panel_math"), float("nan")) / means.get(("qwen25_7b_base", "panel_math"), float("nan"))
        # every pairwise ordering of cells sharing a receiver or a corpus
        pairs = [(x, y) for x, y in itertools.combinations(sorted(table), 2) if x[0] == y[0] or x[1] == y[1]]
        stable, agreements = 0, []
        for x, y in pairs:
            sign = means[x] < means[y]
            n = len(table[x]) * len(table[y])
            combos = [(a, b) for a in table[x].values() for b in table[y].values()]
            # Same ladder rung: first-file rates of one codec differ only by container bytes.
            tie = lambda a, b: abs(a - b) <= TIE * max(abs(a), abs(b))
            agree = sum(((a < b) if sign else (a > b)) and not tie(a, b) for a, b in combos) / n
            tied = sum(tie(a, b) for a, b in combos) / n
            agreements.append({"a": x, "b": y, "a_cheaper": sign, "seed_pair_agreement": agree,
                               "seed_pair_ties": tied, "seed_pair_reversed": 1 - agree - tied})
            stable += agree == 1.0
        out["by_convention"][f"{conv}@{tau}"] = {
            "unreached_checkpoints": unreached[(conv, tau)],
            "xbrl_cheapest_receivers": sum(c == "xbrl_tags" for c in cheapest.values()),
            "receivers": len(models), "cheapest": cheapest,
            "math_ratio_qwen_math_over_qwen": ratio,
            "ordering_pairs": len(pairs), "orderings_unanimous_over_seed_pairs": stable,
            "orderings_majority_over_seed_pairs": sum(a["seed_pair_agreement"] > 0.5 for a in agreements),
            "orderings_never_reversed": sum(a["seed_pair_reversed"] == 0 for a in agreements),
            "corpus_vs_xbrl": {f"{a['a'][0]}/{a['a'][1]}": {k: a[k] for k in ("a_cheaper", "seed_pair_agreement", "seed_pair_ties", "seed_pair_reversed")}
                               for a in agreements if a["a"][0] == a["b"][0] and a["b"][1] == "xbrl_tags"},
            "least_stable": sorted(agreements, key=lambda a: a["seed_pair_agreement"])[:5],
            "cell_means": {f"{m}/{d}": v for (m, d), v in sorted(means.items())},
        }
    taus = {}
    for tau in TAUS:
        keys = sorted(rates[("interp_best", tau)])
        for c1, c2 in itertools.combinations(CONVENTIONS, 2):
            a = [mean(rates[(c1, tau)][k]) for k in keys]
            b = [mean(rates[(c2, tau)][k]) for k in keys]
            taus[f"{c1}~{c2}@{tau}"] = kendall_tau_b(a, b)
    out["kendall_tau_between_conventions"] = taus
    (root / "conventions.json").write_text(json.dumps(out, indent=1, default=str))
    print(f"{'convention':18s} {'xbrl':>5s} {'ratio':>6s} {'unanim':>7s} {'major':>6s} {'norev':>6s} {'qwen math<xbrl agree/tie':>24s}")
    for key, v in out["by_convention"].items():
        print(f"{key:18s} {v['xbrl_cheapest_receivers']}/{v['receivers']} {v['math_ratio_qwen_math_over_qwen']:6.2f} "
              f"{v['orderings_unanimous_over_seed_pairs']:3d}/{v['ordering_pairs']} {v['orderings_majority_over_seed_pairs']:3d} {v['orderings_never_reversed']:5d}   "
              f"{v['corpus_vs_xbrl']['qwen25_7b_base/panel_math']['seed_pair_agreement']:.2f}/{v['corpus_vs_xbrl']['qwen25_7b_base/panel_math']['seed_pair_ties']:.2f}")
    for key in [k for k in taus if k.endswith("@0.9")]:
        print(f"tau_b {key}: {taus[key]:.3f}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))


"""Do coded and randomly projected updates behave as uniformly attenuated updates?

Every family in the M1 matched-control searches is a damaged Qwen2.5-7B update
transformed and then multiplied by a scalar s. If attenuation is the mechanism,
each family's accuracy curve should collapse onto the scalar-shrinkage curve
once s is multiplied by that family's *predicted* per-direction gain g:

  * random rank-1 projection of the balanced rank-16 factors: E[q_i^2] = 1/16 on
    every singular direction, so g = 1/16 (reference: full-update shrinkage);
  * sign (1-bit) coding of a rank-1 factor pair: g = kappa(u) kappa(v), whose
    Gaussian large-dimension pair gain is (2/pi)^2;
    we use 0.4053 (reference: rank-1 shrinkage);
  * 2-bit least-squares Gaussian quantizer on both factors: g = 0.7764.

No gain is fitted to accuracy. Comparators: no rescaling (g = 1) and matching
the coded update's Frobenius norm (the paper's original control). Errors are
in accuracy points on the 150 SVAMP search questions, over every s >= 0 whose
mapped gain lies inside the reference grid.

    python scripts/analysis/gain_collapse.py results/recovery/rebuttal_collapse
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PREDICTED = {"random": 1 / 16, "codec_1bit": 0.4053, "codec_2bit": 0.7764}


def load(path: Path):
    curves = defaultdict(dict)
    for row in csv.DictReader(path.open()):
        if row["scale"] == "":
            continue
        s = float(row["scale"])
        if s >= 0:
            curves[row["family"]][s] = (float(row["accuracy"]), float(row["update_norm"]))
    return curves


def interp(xs, ys, x):
    if x < xs[0] or x > xs[-1]:
        return None
    for (x0, y0), (x1, y1) in zip(zip(xs, ys), zip(xs[1:], ys[1:])):
        if x0 <= x <= x1:
            return y0 if x1 == x0 else y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return ys[-1]


def errors(family, reference, gain):
    rx = sorted(reference)
    ry = [reference[s][0] for s in rx]
    norm_per_unit = reference[rx[-1]][1] / rx[-1]
    out = {"predicted": [], "unscaled": [], "norm_matched": []}
    for s, (acc, norm) in sorted(family.items()):
        for name, g in (("predicted", gain), ("unscaled", 1.0), ("norm_matched", norm / norm_per_unit / max(s, 1e-12))):
            if s == 0:
                g = 0.0
            pred = interp(rx, ry, g * s)
            if pred is not None:
                out[name].append((s, acc, pred))
    return out


def rmse(points):
    return (sum((a - p) ** 2 for _, a, p in points) / len(points)) ** 0.5 * 100 if points else None


def main(root: Path) -> None:
    report, panels = {}, []
    for label, csvname, codec_gain in (("1-bit study", "search_curves_1bit.csv", PREDICTED["codec_1bit"]),
                                       ("2-bit study", "search_curves_2bit.csv", PREDICTED["codec_2bit"])):
        curves = load(root / csvname)
        comparisons = [("rank1_codec", "shrinkage_rank1", codec_gain)]
        comparisons += [(f, "shrinkage_rank16", PREDICTED["random"]) for f in sorted(curves) if f.startswith("random_rank1")]
        for family, ref, gain in comparisons:
            e = errors(curves[family], curves[ref], gain)
            # Defined after seeing the 2-bit curves (post hoc, reported as such): cells whose
            # predicted gain g*s <= 1 attenuate the trained update; larger ones amplify it.
            att = {k: [p for p in v if p[0] * gain <= 1.0] for k, v in e.items()}
            report[f"{label}/{family}"] = {"reference": ref, "gain": gain,
                                           **{f"rmse_pp_{k}": rmse(v) for k, v in e.items()},
                                           **{f"attenuation_regime_rmse_pp_{k}": rmse(v) for k, v in att.items()},
                                           "attenuation_regime_points": len(att["predicted"]),
                                           "points": {k: len(v) for k, v in e.items()}}
            panels.append((label, family, ref, gain, curves))
    (root / "collapse.json").write_text(json.dumps(report, indent=1))
    for k, v in report.items():
        print(f"{k:32s} g={v['gain']:.4f}  rmse pp: predicted={v['rmse_pp_predicted']:.1f} "
              f"norm={v['rmse_pp_norm_matched']:.1f} unscaled={v['rmse_pp_unscaled']:.1f}  n={v['points']['predicted']} | "
              f"g*s<=1: predicted={v['attenuation_regime_rmse_pp_predicted']:.1f} norm={v['attenuation_regime_rmse_pp_norm_matched']:.1f} n={v['attenuation_regime_points']}")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, label in zip(axes, ("1-bit study", "2-bit study")):
        curves = load(root / ("search_curves_1bit.csv" if label.startswith("1") else "search_curves_2bit.csv"))
        for ref, style in (("shrinkage_rank16", "-"), ("shrinkage_rank1", "--")):
            xs = sorted(curves[ref])
            ax.plot(xs, [100 * curves[ref][s][0] for s in xs], style, color="0.2", lw=1.6,
                    label=f"scalar × full update" if ref.endswith("16") else "scalar × rank-1")
        codec_gain = PREDICTED["codec_1bit"] if label.startswith("1") else PREDICTED["codec_2bit"]
        xs = sorted(curves["rank1_codec"])
        ax.plot([codec_gain * s for s in xs], [100 * curves["rank1_codec"][s][0] for s in xs], "o",
                ms=4, color="#c0392b", label=f"rank-1 coded, s × {codec_gain:.3f}")
        for i, f in enumerate(sorted(f for f in curves if f.startswith("random_rank1"))):
            xs = sorted(curves[f])
            ax.plot([s / 16 for s in xs], [100 * curves[f][s][0] for s in xs], "^", ms=3.5,
                    color="#2471a3", alpha=0.75, label="random rank-1, s / 16" if i == 0 else None)
        ax.set_xscale("symlog", linthresh=0.05)
        ax.set_xlim(0, 2.2)
        ax.set_xlabel("predicted per-direction gain on the damaged update")
        ax.set_title(label, fontsize=10)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("SVAMP accuracy (%), 150 search Qs")
    axes[1].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(root / "gain_collapse.pdf")
    fig.savefig(root / "gain_collapse.png", dpi=160)


def projection_noise(root: Path, moments_path: Path) -> None:
    """Compare analytic norm moments with the exposed projection curves."""
    moments = json.loads(moments_path.read_text())
    curves = load(root / 'search_curves_2bit.csv')
    reference = curves['shrinkage_rank16']
    raw_norm = reference[1.][1]
    rms_slope = moments['global_expected_norm2_ratio'] ** .5
    threshold = 1/rms_slope
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout='constrained')
    scales = [0, 2, 4, 6, 8, 12, 16]
    axes[0].plot(scales, [s/16 for s in scales], ':', color='gray', label='Aligned gain s/16')
    axes[0].plot(scales, [s*rms_slope for s in scales], color='black', label='RMS total norm (theory)')
    for index, family in enumerate(sorted(f for f in curves if f.startswith('random_rank1'))):
        scale = max(curves[family])
        norm_slope = curves[family][scale][1] / scale / raw_norm
        axes[0].plot(scales, [s*norm_slope for s in scales], '--', alpha=.8, label=f'Draw {index} total norm')
        points = errors(curves[family], reference, 1/16)['predicted']
        low = [p for p in points if p[0] <= threshold]
        high = [p for p in points if p[0] > threshold]
        row = {'family': family, 'actual_norm_slope': norm_slope,
               'low_rmse_pp': rmse(low), 'high_rmse_pp': rmse(high),
               'low_points': len(low), 'high_points': len(high)}
        rows.append(row)
        axes[1].bar(index-.18, row['low_rmse_pp'], width=.34, color='#426c95',
                    label='Below RMS norm crossing' if index == 0 else None)
        axes[1].bar(index+.18, row['high_rmse_pp'], width=.34, color='#b56b38',
                    label='Above RMS norm crossing' if index == 0 else None)
        for offset, value in [(-.18, row['low_rmse_pp']), (.18, row['high_rmse_pp'])]:
            axes[1].text(index+offset, value+.4, f'{value:.1f}', ha='center', fontsize=9)
    axes[0].axhline(1, color='black', lw=.7)
    axes[0].axvline(threshold, color='black', lw=.7, ls=':')
    axes[0].set_xlabel('Projection scale s')
    axes[0].set_ylabel('Relative to original update')
    axes[0].set_title('Aligned gain and total norm differ')
    axes[0].legend(fontsize=8)
    axes[1].set_xticks(range(3), [f'Draw {i}' for i in range(3)])
    axes[1].set_ylabel('Scalar-response RMSE (percentage points)')
    axes[1].set_title('Existing SVAMP search panel, 150 questions')
    axes[1].set_ylim(0, max(r['high_rmse_pp'] for r in rows)*1.23)
    axes[1].legend(fontsize=8)
    fig.savefig(root / 'projection_noise.pdf')
    fig.savefig(root / 'projection_noise.png', dpi=160)
    plt.close(fig)
    (root / 'projection_noise.json').write_text(json.dumps({
        'scope': 'Retrospective. Spectrum-derived threshold; no accuracy fit. Confirmation on new draws pending.',
        'rms_norm_crossing': threshold, 'expected_norm_slope': rms_slope, 'rows': rows}, indent=2)+'\n')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--projection-moments', type=Path)
    args = parser.parse_args()
    main(args.root)
    if args.projection_moments:
        projection_noise(args.root, args.projection_moments)

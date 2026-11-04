"""Appendix and follow-up figures in the paper's style (paper/plots/style.py).

Reads only saved result files; writes PDFs (and optional PNG previews).
Run: uv run python paper/plots/appendix_extra_figures.py --out .cache/reproduction/figures
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "paper" / "plots"))
import numpy as np  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from style import (PALETTE, BASE, DAMAGED, COMPRESSED, CLEAN, SHRINK, TEXT_WIDTH,  # noqa: E402
                   apply_style, panel_label, ref_line)

OUT = ROOT / ".cache" / "reproduction" / "figures"
PREVIEW = None
R = ROOT / "results"
ACCENT = PALETTE["violet"]
TAIL = PALETTE["green_3"]


def read(path):
    return json.loads((R / path).read_text())


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    if PREVIEW is not None:
        PREVIEW.mkdir(parents=True, exist_ok=True)
        fig.savefig(PREVIEW / f"{name}.png", dpi=220, bbox_inches="tight", pad_inches=0.02, facecolor="white")
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")


# --------------------------------------------------------------------------- mechanism
def fig_recovery_curves():
    c = read("recovery/rebuttal_landscape/receiver_gain_curves.json")["receivers"]["Qwen2.5-7B"]
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH * .56, 2.3), layout="constrained")
    uni = sorted(c["uniform"], key=lambda r: r["gain"])
    base, damaged = uni[0]["accuracy"] * 100, uni[-1]["accuracy"] * 100
    ax.plot([r["gain"] for r in uni], [r["accuracy"] * 100 for r in uni], "-o", color=SHRINK,
            label="All 16 directions × g")
    for key, color, label in (("head1", COMPRESSED, "Leading direction only × g"),
                              ("head3", ACCENT, "Top-3 directions only × g")):
        rows = sorted(c[key], key=lambda r: r["gain"])
        ax.plot([r["gain"] for r in rows], [r["accuracy"] * 100 for r in rows], "-s", color=color, ms=3, label=label)
    ref_line(ax, base, BASE, f"base {base:.0f}%", va="bottom")
    ax.plot([1], [damaged], "x", color=DAMAGED, ms=6, mew=1.6)
    ax.text(0.95, damaged, f"damaged {damaged:.0f}%", color=DAMAGED, fontsize=6.5, ha="right", va="center")
    ax.set_xlabel("Gain g on the damaged update")
    ax.set_ylabel("SVAMP accuracy (%), 300 q")
    ax.set_title("Qwen2.5-7B", fontsize=8)
    ax.legend(loc="lower left", fontsize=6.3)
    save(fig, "R1_recovery_vs_gain")


def fig_heldout():
    seven = read("recovery/rebuttal_landscape/final_test/report.json")["test"]
    three = read("recovery/rebuttal_landscape/replication_test/report.json")["test"]
    bars = [("Base", "uniform_0", BASE), ("Damaged\n(g=1)", "uniform_1", DAMAGED),
            ("Uniform\noptimum", None, SHRINK), ("Rank-1\n1-bit code", "codec_rank1_b1", COMPRESSED),
            ("Full-rank\n1-bit code", "codec_full_b1", PALETTE["blue_secondary"]),
            ("Clean\nadapter", "clean_raw", CLEAN)]
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.3), layout="constrained", sharey=True)
    for ax, (name, test, opt), letter in zip(axes, (("Qwen2.5-7B", seven, "uniform_0.2"),
                                                  ("Qwen2.5-3B", three, "uniform_0.3")), "ab"):
        x = 0
        ticks = []
        for label, key, color in bars:
            key = key or opt
            if key not in test:
                continue
            for j, (ds, hatch) in enumerate((("gsm8k", None), ("gsm_symbolic", "///"))):
                v = test[key][ds] * 100
                ax.bar(x + (j - .5) * .38, v, .36, color=color, hatch=hatch, edgecolor="white", lw=.4)
                ax.text(x + (j - .5) * .38, v + 1, f"{v:.0f}", ha="center", fontsize=5.6)
            ticks.append((x, label + (f"\n(g={opt.split('_')[1]})" if key == opt else "")))
            x += 1
        ax.set_xticks([t for t, _ in ticks], [l for _, l in ticks], fontsize=6)
        ax.set_title(name, fontsize=8)
        ax.set_ylim(0, 100)
        panel_label(ax, letter, x=-0.1)
    axes[0].set_ylabel("Held-out accuracy (%)")
    from matplotlib.patches import Patch
    axes[1].legend(handles=[Patch(facecolor=BASE, label="GSM8K (1319)"),
                            Patch(facecolor=BASE, hatch="///", edgecolor="white", label="GSM-Symbolic (500)")],
                   loc="upper right", fontsize=6.3)
    save(fig, "R2_heldout_tests")


def fig_matched():
    one = read("recovery/rebuttal_selection/final_test/integrity.json")["primary"]
    two = read("recovery/rebuttal_precision2/final_test/integrity.json")["comparisons"]
    seven = read("recovery/rebuttal_landscape/final_test/report.json")["contrasts"]["two_gain_k3-uniform"]
    rows = []
    for ds, lab in (("gsm8k", "GSM8K"), ("gsm_symbolic", "GSM-Symbolic")):
        a = next(r for r in one if r["dataset"] == ds)
        b = next(r for r in two if r["dataset"] == ds)
        rows += [(f"1-bit code − tuned scalar, {lab}", a["difference_vs_scalar_rank1"],
                  a["paired_ci95_vs_scalar_rank1"], COMPRESSED),
                 (f"2-bit code − tuned scalar, {lab}", b["difference_vs_scalar"], b["paired_ci95"],
                  PALETTE["blue_secondary"]),
                 (f"two gains − one gain, {lab}", seven[ds]["difference"], seven[ds]["ci95"], ACCENT)]
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.0), layout="constrained",
                             gridspec_kw={"width_ratios": [2.3, 1.1]})
    fig.get_layout_engine().set(w_pad=0.12)
    ax = axes[0]
    ys = [6, 5, 4, 2, 1, 0]
    for y, (label, d, ci, color) in zip(ys, rows):
        ax.errorbar(d * 100, y, xerr=[[d * 100 - ci[0] * 100], [ci[1] * 100 - d * 100]], fmt="o",
                    color=color, capsize=2, ms=3.5, elinewidth=1.1)
    ax.set_yticks(ys, [r[0] for r in rows], fontsize=6.5)
    ax.axvline(0, color=BASE, lw=.8, ls="--", zorder=0)
    ax.set_xlabel("held-out accuracy difference (pp)")
    panel_label(ax, "a", x=-0.78)
    ax = axes[1]
    p = seven["corruption_preference"]
    ax.errorbar(p["difference"], 0, xerr=[[p["difference"] - p["ci95"][0]], [p["ci95"][1] - p["difference"]]],
                fmt="o", color=ACCENT, capsize=2, ms=3.5, elinewidth=1.1)
    ax.axvline(0, color=BASE, lw=.8, ls="--", zorder=0)
    ax.set_yticks([0], ["two gains\n− one gain"], fontsize=6.5)
    ax.set_ylim(-1, 1)
    ax.set_xlim(-0.034, 0.006)
    ax.set_xlabel("Δ preference\n(bits/token)")
    ax.set_xticks([-0.03, -0.015, 0], ["−0.03", "−0.015", "0"])
    panel_label(ax, "b", x=-0.62)
    save(fig, "R3_matched_selection")


def fig_collapse():
    rows = defaultdict(dict)
    with open(R / "recovery/rebuttal_collapse/search_curves_1bit.csv") as f:
        for r in csv.DictReader(f):
            if r["scale"]:
                rows[r["family"]][float(r["scale"])] = float(r["accuracy"]) * 100
    collapse = read("recovery/rebuttal_collapse/collapse.json")
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.2), layout="constrained", sharey=True)
    panels = (("shrinkage_rank1", ["rank1_codec"], "Rank-1: 1-bit code vs scalar", 0.4053),
              ("shrinkage_rank16", sorted(k for k in rows if k.startswith("random_rank1")),
               "Random rank-1 rays vs scalar on all 16", 1 / 16))
    colors = [COMPRESSED, ACCENT, PALETTE["teal"], PALETTE["dark"]]
    for ax, (ref, fams, title, gain), letter in zip(axes, panels, "ab"):
        sc = sorted((s, a) for s, a in rows[ref].items() if 0 <= s <= 1.6)
        ax.plot([s for s, _ in sc], [a for _, a in sc], "-", color=SHRINK, lw=2.2, alpha=.8, label="Scalar g (reference)")
        for fam, color in zip(fams, colors):
            pts = sorted((s * gain, a) for s, a in rows[fam].items() if 0 <= s * gain <= 1.6)
            rm = collapse[f"1-bit study/{fam}"]
            ax.plot([s for s, _ in pts], [a for _, a in pts], "o", color=color, ms=3,
                    label=f"{fam.replace('_', ' ')}: RMSE {rm['rmse_pp_predicted']:.1f} pp "
                          f"(norm-matched {rm['rmse_pp_norm_matched']:.1f})")
        ax.set_xlabel("Predicted aligned gain  γ × scale")
        ax.set_title(title, fontsize=8)
        ax.legend(fontsize=5.4, loc="lower left")
        panel_label(ax, letter)
    axes[1].set_xlim(-0.01, 0.42)
    axes[0].set_ylabel("SVAMP search accuracy (%)")
    save(fig, "R4_gain_collapse")


def fig_profile(path=None):
    """One band at a time on top of an otherwise empty update (others at gain 0)."""
    path = path or R / "recovery/rebuttal_gain_profile/profile.json"
    if not Path(path).exists():
        print("skip R6: gain profile not collected yet")
        return
    prof = json.loads(Path(path).read_text())["receivers"]
    n = len(prof)
    colors = [DAMAGED, COMPRESSED, PALETTE["blue_secondary"], SHRINK, CLEAN, BASE]
    fig, axes = plt.subplots(1, n, figsize=(TEXT_WIDTH, 2.0), layout="constrained", squeeze=False)
    for col, (name, p) in enumerate(prof.items()):
        bands = p["bands"]
        assert len(bands) <= len(colors)
        ax = axes[0, col]
        for band, color in zip(bands, colors):
            curve = sorted(band["zero"], key=lambda q: q["gain"])
            lw = 1.5 if color == DAMAGED else 1.0
            ax.plot([q["gain"] for q in curve], [q["accuracy"] * 100 for q in curve], "-o", ms=2.3, lw=lw,
                    color=color, label=f"dir {band['label']}")
        base = p["reference"]["zero"] * 100
        ax.axhline(base, color=BASE, lw=.9, ls="--", zorder=0, label="base model")
        ax.text(0.02, 0.04, name, transform=ax.transAxes, ha="left", va="bottom", fontsize=7)
        ax.set_xlabel("gain on one band (others at 0)")
        if col == 0:
            ax.set_ylabel("SVAMP accuracy (%)")
        panel_label(ax, "abcdef"[col])
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside right center", fontsize=6.3,
               title="singular band", title_fontsize=6.5)
    save(fig, "R6_gain_profile")


# --------------------------------------------------------------------------- rate
def fig_rate_audit():
    means = defaultdict(dict)
    with open(R / "rate/rebuttal_rate_audit/receiver_means.csv") as f:
        for r in csv.DictReader(f):
            if float(r["tau"]) == 0.9:
                means[r["model_key"]][r["dataset_key"]] = (float(r["r_star_mean"]), float(r["r_star_min"]),
                                                           float(r["r_star_max"]))
    order = sorted(means, key=lambda m: means[m].get("xbrl_tags", (0,))[0])
    pretty = {"gemma2_9b_base": "Gemma2-9B", "gemma2_9b_instruct": "Gemma2-9B-IT", "llama31_8b_base": "Llama3.1-8B",
              "mistral_7b_base": "Mistral-7B", "qwen25_7b_base": "Qwen2.5-7B", "qwen25_math_7b_base": "Qwen2.5-Math-7B",
              "qwen3_8b_base": "Qwen3-8B"}
    corp = (("xbrl_tags", "XBRL", PALETTE["teal"]), ("panel_math", "Math", COMPRESSED), ("kind_code", "Code", DAMAGED))
    resolved = read("rate/rebuttal_rate_audit/native_reaudit/resolved_summary.json")["resolved_at_95"]
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.4), layout="constrained", gridspec_kw={"width_ratios": [1.7, 1]})
    ax = axes[0]
    for j, (ds, label, color) in enumerate(corp):
        for i, m in enumerate(order):
            if ds not in means[m]:
                continue
            mu, lo, hi = means[m][ds]
            ax.errorbar(i + (j - 1) * .22, mu, yerr=[[mu - lo], [hi - mu]], fmt="o", color=color, ms=3.2, capsize=1.8,
                        label=label if i == 0 else None)
    ax.set_xticks(range(len(order)), [pretty.get(m, m) for m in order], rotation=30, ha="right", fontsize=6)
    ax.set_ylabel("$R^*_{90}$ (bits/value)\nmean, range over 3 seeds")
    ax.legend(fontsize=6.3, ncol=3, loc="upper left")
    panel_label(ax, "a", x=-0.13)
    ax = axes[1]
    kinds = (("corpus_within_receiver", "Corpus order\nwithin receiver"),
             ("receiver_within_corpus", "Receiver order\nwithin corpus"),
             ("corpus_order_reversal", "Corpus-order\nreversals"))
    convs = (("interpolated|best_decoded", "interp · best"), ("interpolated|raw", "interp · raw"),
             ("first_measured_file|best_decoded", "file · best"), ("first_measured_file|raw", "file · raw"))
    shades = [COMPRESSED, PALETTE["blue_secondary"], PALETTE["teal"], PALETTE["green_3"]]
    for k, (kind, label) in enumerate(kinds):
        for c, ((conv, cl), color) in enumerate(zip(convs, shades)):
            a, n = resolved[f"{kind}|{conv}|0.9"]
            ax.bar(k + (c - 1.5) * .2, a / n * 100, .19, color=color, label=cl if k == 0 else None)
        kinds_n = n
        ax.text(k, 2, f"n={kinds_n}", ha="center", fontsize=5.8, color="white")
    ax.set_xticks(range(3), [l for _, l in kinds], fontsize=5.8)
    ax.set_ylim(0, 128)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Orderings resolved at 95% (%)")
    ax.legend(fontsize=5.3, loc="upper center", ncol=2)
    panel_label(ax, "b", x=-0.25)
    save(fig, "R7_rate_audit")


def fig_budget():
    rows = []
    for path, seed in (("rate/rebuttal_budget/budget_rates.csv", "44"), ("rate/rebuttal_budget/seed45/budget_rates.csv", "45")):
        with open(R / path) as f:
            rows += [{**r, "seed": seed} for r in csv.DictReader(f)
                     if r["carrier"] == "native" and r["reference_mode"] == "raw" and float(r["tau"]) == 0.9]
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.1), layout="constrained", sharey=True)
    for ax, (ds, title), letter in zip(axes, (("kind_code", "Code"), ("panel_math", "Math")), "ab"):
        for model, color, label in (("mistral_7b_base", DAMAGED, "Mistral-7B"), ("qwen25_7b_base", COMPRESSED, "Qwen2.5-7B")):
            for seed, ls in (("44", "-"), ("45", "--")):
                pts = sorted((int(r["step"]), float(r["interpolated"])) for r in rows
                             if r["model"] == model and r["dataset"] == ds and r["seed"] == seed)
                ax.plot([p[0] for p in pts], [p[1] for p in pts], ls, marker="o", ms=3, color=color,
                        label=f"{label}, seed {seed}")
        ax.set_xscale("log", base=2)
        ax.set_xticks([125, 250, 500, 1000], ["125", "250", "500", "1000"])
        ax.set_xlabel("Optimizer updates")
        ax.set_title(title, fontsize=8)
        panel_label(ax, letter)
    axes[0].set_ylabel("$R^*_{90}$ (bits/value)")
    axes[1].legend(fontsize=5.8, loc="center right")
    save(fig, "R8_training_budget")


def fig_codec_task():
    fam = read("rate/rebuttal_prospective/codec_robustness/paired_families.json")["rows"]
    task = read("rate/rebuttal_prospective/first_checkpoint/task_retention/comparison.json")["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.4), layout="constrained")
    ax = axes[0]
    pick = lambda f: {r["run_id"]: r["interpolated"] for r in fam
                      if r["family"] == f and r["reference"] == "raw" and r["tau"] == 0.9}
    a, b = pick("native_uniform"), pick("svd_rank_precision")
    meta = {r["run_id"]: (r["model"], r["dataset"]) for r in fam}
    marker = {"kind_code": "o", "panel_math": "s"}
    color = {"mistral_7b_base": DAMAGED, "qwen25_7b_base": COMPRESSED}
    for run in a:
        m, d = meta[run]
        ax.plot(a[run], b[run], marker[d], color=color[m], ms=4, alpha=.85)
    lim = [0, max(max(a.values()), max(b.values())) * 1.08]
    ax.plot(lim, lim, ":", color=BASE)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("$R^*_{90}$, native uniform codec")
    ax.set_ylabel("$R^*_{90}$, SVD rank+precision codec")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=DAMAGED, marker="o", ls="", label="Mistral"),
                       Line2D([], [], color=COMPRESSED, marker="o", ls="", label="Qwen2.5"),
                       Line2D([], [], color=BASE, marker="o", ls="", label="code"),
                       Line2D([], [], color=BASE, marker="s", ls="", label="math")], fontsize=6, loc="upper left")
    ax.set_title("Same 12 checkpoints, two codec families", fontsize=7.5)
    panel_label(ax, "a")
    ax = axes[1]
    four = read("rate/rebuttal_prospective/task_thresholds/final_results/paired_task_retention.json")["rows"]
    cases = [(r["arm"], {k: (r["retained_task_gain"][k], r["paired_retained_task_gain_ci95"][k])
                         for k in ("loss90", "loss95")}) for r in four]
    xbrl = {r["key"]: (r["retained_task_gain"], r["retained_task_gain_ci95"]) for r in task}
    cases.append(("qwen3b_xbrl", {k: xbrl[k] for k in ("loss90", "loss95")}))
    names = {"qwen_math": "Qwen2.5-3B math", "mistral_default": "Mistral math (default init)",
             "mistral_rotated": "Mistral math (rotated)", "mistral_conditioned": "Mistral math (conditioned)",
             "qwen3b_xbrl": "Qwen2.5-3B XBRL"}
    colors = [COMPRESSED, DAMAGED, PALETTE["red_2"], PALETTE["violet"], PALETTE["teal"]]
    for i, ((arm, vals), color) in enumerate(zip(cases, colors)):
        dx = (i - 2) * .03
        ys = [vals[k][0] * 100 for k in ("loss90", "loss95")]
        for x0, k in ((0, "loss90"), (1, "loss95")):
            v, (lo, hi) = vals[k]
            ax.plot([x0 + dx] * 2, [lo * 100, hi * 100], color=color, lw=.6, alpha=.25, solid_capstyle="butt")
        ax.plot([dx, 1 + dx], ys, "-o", color=color, ms=3.4, lw=1.3, label=names.get(arm, arm))
    ax.axhline(100, color=BASE, lw=.6, ls=":")
    ax.set_xticks([0, 1], ["file at 90%\nloss gain", "file at 95%\nloss gain"], fontsize=6.5)
    ax.set_xlim(-.35, 1.35)
    ax.set_ylabel("Task-accuracy gain retained (%)")
    ax.set_ylim(65, 122)
    ax.legend(fontsize=5.3, loc="upper left", handletextpad=.3)
    ax.set_title("Stricter loss threshold, more task gain kept", fontsize=7.5)
    panel_label(ax, "b")
    save(fig, "R9_codec_and_task")


def fig_prediction():
    cohorts = read("rate/post_training_cohorts/summary.json")["prediction"]["cohorts"]
    pre = read("rate/rebuttal_pretraining/prospective_receivers/prospective_results.json")["metrics"]
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.1), layout="constrained", sharey=True,
                             gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    short = {"New adapters": "New\nadapters", "Other calibration examples": "Other calib.\nexamples",
             "Reparameterizations": "Reparam-\neterized"}
    post = [("Frozen\nforecast", 6, 0.080)] + [(short.get(c["label"], c["label"]), c["cases"], c["interpolated_best"]) for c in cohorts]
    post = [(f"{l}\n(n={n})", v) for l, n, v in post]
    ax.bar(range(len(post)), [v for _, v in post], color=COMPRESSED, width=.6)
    for i, (_, v) in enumerate(post):
        ax.text(i, v + .006, f"{v:.3f}", ha="center", fontsize=6)
    ax.set_xticks(range(len(post)), [l for l, _ in post], fontsize=5.8)
    ax.set_ylabel("RMSE (bits/value)")
    ax.set_title("After fine-tuning: R* ≈ $\\alpha_{90}/\\gamma$", fontsize=8)
    panel_label(ax, "a")
    ax = axes[1]
    names = (("primary", "Frozen rule"), ("text", "Text length"), ("nll", "Base NLL"), ("mean", "Mean"))
    ax.bar(range(4), [pre[k]["rmse"] for k, _ in names], color=[DAMAGED, BASE, BASE, BASE], width=.6)
    for i, (k, _) in enumerate(names):
        ax.text(i, pre[k]["rmse"] + .006, f"{pre[k]['rmse']:.3f}", ha="center", fontsize=6)
    ax.set_xticks(range(4), [l for _, l in names], fontsize=6)
    ax.set_title("Before fine-tuning (6 new targets)", fontsize=8)
    ax.set_ylim(0, 0.45)
    ax.text(1.5, 0.405, "all four underpredict (mean bias ≈ −0.21)", ha="center", fontsize=6.3, color=DAMAGED)
    panel_label(ax, "b")
    save(fig, "R10_prediction")


def fig_no_search():
    d = read("recovery/rebuttal_codec_vs_search/summary.json")
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.2), layout="constrained",
                             gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axes[0]
    rows = [("vs best searched gain (0.2), 7B", "Qwen2.5-7B", "uniform_0.2", SHRINK, 5),
            ("vs clean fine-tune, 7B", "Qwen2.5-7B", "clean_raw", CLEAN, 4),
            ("vs base model, 7B", "Qwen2.5-7B", "uniform_0", BASE, 3),
            ("vs best searched gain (0.3), 3B", "Qwen2.5-3B", "uniform_0.3", SHRINK, 1),
            ("vs base model, 3B", "Qwen2.5-3B", "uniform_0", BASE, 0)]
    for label, rec, key, color, y in rows:
        v = d["receivers"][rec]["code_minus"][key]["gsm8k"]
        m, (lo, hi) = v["difference_pp"], v["ci95_pp"]
        ax.errorbar(m, y, xerr=[[m - lo], [hi - m]], fmt="o", color=color, capsize=2, ms=3.5, elinewidth=1.1)
        ax.text(hi + .6, y, f"{m:+.1f}", va="center", fontsize=6, color=color)
    ax.set_yticks([r[4] for r in rows], [r[0] for r in rows], fontsize=6.5)
    ax.axvline(0, color=BASE, lw=.8, ls="--", zorder=0)
    ax.set_xlim(-4, 16)
    ax.set_xlabel("untuned 1-bit code minus setting (pp)")
    panel_label(ax, "a", x=-0.85)
    ax = axes[1]
    groups = defaultdict(list)
    for a in d["corrupted_panel"]["adapters"]:
        groups[a["id"].split("__")[1]].append(a)
    names = {"qwen25-7b-base": "Qwen2.5\n7B", "mistral-7b-instruct": "Mistral\nInstruct",
             "llama31-8b-base": "Llama\n3.1-8B", "mistral-7b-base": "Mistral\n7B"}
    for x, key in enumerate(names):
        g = groups[key]
        assert len(g) == 3, key
        for j, (field, color) in enumerate((("base", BASE), ("raw", DAMAGED), ("best", COMPRESSED))):
            vals = [100 * a[field] for a in g]
            ax.bar(x + (j - 1) * .27, np.mean(vals), .25, color=color)
            ax.scatter([x + (j - 1) * .27] * len(vals), vals, s=3, color="black", zorder=3, lw=0)
    ax.set_xticks(range(len(names)), list(names.values()), fontsize=6.5)
    ax.set_ylabel("GSM8K accuracy (%)")
    ax.set_ylim(0, 100)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=BASE, label="base"), Patch(facecolor=DAMAGED, label="damaged"),
                       Patch(facecolor=COMPRESSED, label="best coded")], loc="upper right", fontsize=6.3)
    panel_label(ax, "b", x=-0.3)
    save(fig, "R11_no_search")


def fig_retention_curves():
    """All 60 receiver-panel retention curves (Appendix D): corpus rows, receiver columns."""
    curves = defaultdict(list)
    with open(R / "rate/rebuttal_rate_audit/retention_curves.csv") as f:
        for r in csv.DictReader(f):
            curves[(r["model_key"], r["dataset_key"], int(r["seed"]))].append(
                (float(r["effective_bits_per_value"]), float(r["retention_best"])))
    models = (("mistral_7b_base", "Mistral-7B"), ("llama31_8b_base", "Llama-3.1-8B"),
              ("gemma2_9b_base", "Gemma-2-9B"), ("gemma2_9b_instruct", "Gemma-2-9B-it"),
              ("qwen3_8b_base", "Qwen3-8B"), ("qwen25_7b_base", "Qwen2.5-7B"),
              ("qwen25_math_7b_base", "Qwen2.5-Math-7B"))
    corpora = (("kind_code", "Code"), ("panel_math", "Math"), ("xbrl_tags", "XBRL"))
    seeds = ((11, COMPRESSED), (22, PALETTE["teal"]), (33, ACCENT))
    assert {k[0] for k in curves} == {m for m, _ in models}, sorted({k[0] for k in curves})
    fig, axes = plt.subplots(3, 7, figsize=(TEXT_WIDTH, 2.75), sharex=True, sharey=True,
                             layout="constrained")
    fig.get_layout_engine().set(w_pad=0.01, wspace=0.03, hspace=0.04)
    drawn = 0
    for i, (ds, cname) in enumerate(corpora):
        for j, (m, mname) in enumerate(models):
            ax = axes[i, j]
            ax.axhline(0.9, color=BASE, lw=0.7, ls="--", zorder=0)
            for seed, color in seeds:
                pts = sorted(curves.get((m, ds, seed), []))
                if pts:
                    ax.plot(*zip(*pts), "-o", color=color, lw=0.8, ms=1.6, label=f"seed {seed}")
                    drawn += 1
            if not any((m, ds, s) in curves for s, _ in seeds):
                ax.text(0.5, 0.5, "not run", transform=ax.transAxes, ha="center", va="center",
                        fontsize=6, color=BASE)
            ax.set_xlim(0, 2.05)
            ax.set_ylim(-0.05, 1.08)
            ax.set_xticks([0, 1, 2])
            ax.set_yticks([0, 0.5, 1], ["0", ".5", "1"])
            ax.tick_params(labelsize=6, length=2, pad=1.5)
            if i == 0:
                ax.set_title(mname, fontsize=6.3, pad=3)
            if j == 0:
                ax.set_ylabel(f"{cname}\nretained gain", fontsize=7)
    assert drawn == 60, drawn
    fig.supxlabel("File bits per value", fontsize=7.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=3, fontsize=6.5)
    save(fig, "A14_retention_curves")


def fig_budget_panel():
    """Training-budget panel (Appendix E), seed 44: raw gain and two 90% rate targets."""
    with open(R / "rate/rebuttal_budget/budget_rates.csv") as f:
        rows = [r for r in csv.DictReader(f) if float(r["tau"]) == 0.9]
    models = (("mistral_7b_base", "Mistral-7B", DAMAGED), ("qwen25_7b_base", "Qwen2.5-7B", COMPRESSED))
    carriers = (("native", "-", "Native factors"), ("svd", "--", "Balanced SVD factors"))
    fig, axes = plt.subplots(3, 2, figsize=(TEXT_WIDTH * .8, 4.0), sharex=True, sharey="row",
                             layout="constrained")
    for col, (ds, title) in enumerate((("kind_code", "Code"), ("panel_math", "Math"))):
        axes[0, col].set_title(title, fontsize=8)
        for m, _, color in models:
            sel = [r for r in rows if r["model"] == m and r["dataset"] == ds]
            gain = sorted({(int(r["step"]), float(r["raw_gain"])) for r in sel})
            axes[0, col].plot(*zip(*gain), "-o", color=color, ms=3)
            for row, mode in ((1, "raw"), (2, "fixed_max_raw")):
                for carrier, ls, _ in carriers:
                    pts = sorted((int(r["step"]), float(r["interpolated"]) if r["interpolated"] else np.nan)
                                 for r in sel if r["carrier"] == carrier and r["reference_mode"] == mode)
                    assert len(pts) == 4, (m, ds, carrier, mode)
                    axes[row, col].plot(*zip(*pts), ls, marker="o", ms=3, color=color)
        axes[2, col].set_xlabel("Optimizer updates")
    for ax in axes.flat:
        ax.set_xscale("log", base=2)
        ax.set_xticks([125, 250, 500, 1000], ["125", "250", "500", "1000"])
        ax.minorticks_off()
    for row in axes:
        row[0].set_ylim(bottom=0)
    for row, (letter, label) in enumerate((("a", "Raw gain\n(bits/token)"),
                                           ("b", "Bits/value at 90%\nof each raw gain"),
                                           ("c", "Bits/value at 90%\nof max raw gain"))):
        axes[row, 0].set_ylabel(label)
        panel_label(axes[row, 0], letter, x=-0.36, y=1.06)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=c, marker="o", ms=3, label=l) for _, l, c in models]
    handles += [Line2D([], [], color=BASE, ls=ls, label=l) for _, ls, l in carriers]
    fig.legend(handles=handles, loc="outside upper center", ncol=4, fontsize=6.3)
    save(fig, "budget_panel")



def fig_projection_noise():
    """Appendix H: aligned gain vs total norm of random rank-1 projections, and scalar-response error."""
    sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
    from gain_collapse import load, errors, rmse
    moments = read("recovery/rebuttal_mechanism2/random_projection_moments.json")
    curves = load(R / "recovery/rebuttal_collapse/search_curves_2bit.csv")
    reference = curves["shrinkage_rank16"]
    raw_norm = reference[1.][1]
    slope = moments["global_expected_norm2_ratio"] ** .5
    crossing = 1 / slope
    saved = json.loads((R / "recovery/rebuttal_collapse/projection_noise.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH * .9, 2.1), layout="constrained",
                             gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    s = np.linspace(0, 16, 50)
    families = sorted(f for f in curves if f.startswith("random_rank1"))
    rows = []
    for i, family in enumerate(families):
        top = max(curves[family])
        ax.plot(s, s * curves[family][top][1] / top / raw_norm, color=PALETTE["neutral"], lw=2.2,
                label="saved draws" if i == 0 else None, zorder=1)
        pts = errors(curves[family], reference, 1 / 16)["predicted"]
        rows.append((rmse([p for p in pts if p[0] <= crossing]), rmse([p for p in pts if p[0] > crossing])))
    for (lo, hi), old in zip(rows, saved["rows"]):
        assert abs(lo - old["low_rmse_pp"]) < 1e-9 and abs(hi - old["high_rmse_pp"]) < 1e-9
    ax.plot(s, s * slope, color="black", lw=1.1, label="RMS total norm")
    ax.plot(s, s / 16, color=COMPRESSED, lw=1.4, label="aligned gain $s/16$")
    ax.axhline(1, color=BASE, lw=.8, ls="--", zorder=0)
    ax.axvline(crossing, color=BASE, lw=.8, ls=":", zorder=0)
    ax.text(crossing - .3, 1.95, f"norm = 1\nat $s={crossing:.1f}$", fontsize=6.3, color=BASE, va="top", ha="right")
    ax.set_xlabel("projection scale $s$")
    ax.set_ylabel("relative to original update")
    ax.set_xlim(0, 16.3)
    ax.legend(loc="upper left", fontsize=6.3)
    panel_label(ax, "a", x=-0.2)
    ax = axes[1]
    for i, (lo, hi) in enumerate(rows):
        for off, v, color, lab in ((-.18, lo, COMPRESSED, "below crossing"), (.18, hi, DAMAGED, "above crossing")):
            ax.bar(i + off, v, .34, color=color, label=lab if i == 0 else None)
            ax.text(i + off, v + .5, f"{v:.1f}", ha="center", fontsize=6)
    ax.set_xticks(range(len(rows)), [f"draw {i}" for i in range(len(rows))])
    ax.set_ylabel("RMSE vs scalar curve (pp)")
    ax.set_ylim(0, max(h for _, h in rows) * 1.18)
    ax.legend(loc="upper right", fontsize=6.3)
    panel_label(ax, "b", x=-0.22)
    save(fig, "projection_noise")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT, help="output directory for PDFs")
    parser.add_argument("--preview", type=Path, default=None, help="optional directory for PNG previews")
    args = parser.parse_args()
    OUT = args.out
    PREVIEW = args.preview
    apply_style()
    for f in (fig_recovery_curves, fig_heldout, fig_matched, fig_collapse, fig_profile,
              fig_rate_audit, fig_budget, fig_codec_task, fig_prediction, fig_no_search,
              fig_retention_curves, fig_budget_panel, fig_projection_noise):
        f()

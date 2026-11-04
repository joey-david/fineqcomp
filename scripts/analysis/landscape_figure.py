"""Heatmaps of the two-gain landscape (accuracy and corruption preference), k = 1 and 3.

    python scripts/analysis/landscape_figure.py results/recovery/rebuttal_landscape/cells_qwen7b.json

    python scripts/analysis/landscape_figure.py results/recovery/rebuttal_landscape/cells_qwen3b.json \
        --receiver Qwen2.5-3B --output-prefix results/recovery/rebuttal_landscape/landscape_qwen3b
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

G = (0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("cells", type=Path)
parser.add_argument("--receiver", default="Qwen2.5-7B")
parser.add_argument("--output-prefix", type=Path)
args = parser.parse_args()
path = args.cells
output_prefix = args.output_prefix or path.parent / "landscape"
output_prefix.parent.mkdir(parents=True, exist_ok=True)
cells = json.loads(path.read_text())
grid = {}
for r in cells:
    c = r["condition"]
    if c["kind"] != "gains":
        continue
    for k in ([1, 3] if c["split"] is None else [c["split"]]):
        grid[(k, c["head"], c["tail"])] = (100 * (r["search"] + r["selection"]) / 2, r["corruption_preference"])
fig, axes = plt.subplots(2, 2, figsize=(8.4, 7.2))
limits = [(min(58, min(v[0] for v in grid.values())), max(92, max(v[0] for v in grid.values()))),
          (min(-0.8, min(v[1] for v in grid.values())), max(-0.1, max(v[1] for v in grid.values())))]
for col, k in enumerate((1, 3)):
    for row, (idx, label, cmap) in enumerate(((0, "SVAMP accuracy (%), 300 Qs", "RdBu"),
                                               (1, "corruption preference (bits/token)", "Reds"))):
        z = np.array([[grid[(k, a, b)][idx] for b in G] for a in G])
        ax = axes[row, col]
        kw = dict(vmin=limits[idx][0], vmax=limits[idx][1])
        im = ax.imshow(z, origin="lower", cmap=cmap if idx == 0 else cmap, **kw)
        for i in range(len(G)):
            for j in range(len(G)):
                ax.text(j, i, f"{z[i, j]:.0f}" if idx == 0 else f"{z[i, j]:.2f}", ha="center", va="center", fontsize=6.5)
        ax.plot([0, len(G) - 1], [0, len(G) - 1], color="k", lw=0.8, ls=":")
        ax.set_xticks(range(len(G)), [f"{g:g}" for g in G], fontsize=7)
        ax.set_yticks(range(len(G)), [f"{g:g}" for g in G], fontsize=7)
        ax.set_xlabel(f"gain on remaining {16 - k} directions (b)", fontsize=8)
        ax.set_ylabel(f"gain on leading {k} direction{'s' if k > 1 else ''} (a)", fontsize=8)
        ax.set_title(f"k = {k}: {label}", fontsize=9)
        fig.colorbar(im, ax=ax, shrink=0.8)
fig.suptitle(f"Damaged {args.receiver} update a·head + b·tail (dotted: uniform attenuation a = b)", fontsize=10)
fig.tight_layout()
fig.savefig(output_prefix.with_suffix(".pdf"))
fig.savefig(output_prefix.with_suffix(".png"), dpi=150)

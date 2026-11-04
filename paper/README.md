# Paper and figures

[`final.pdf`](../final.pdf) is the accepted ICLR 2027 version of the paper ([arXiv:2611.06598](https://arxiv.org/abs/2611.06598)).

## Reproduce figures and saved scores

From the repo root:

```bash
uv run scripts/reproduce.py
```

This rebuilds the main and appendix figures, the breadth table, and four rate-prediction score reports into `.cache/reproduction/`, and checks each score report against the saved results. `assets/F4_layer_location.pdf` and `assets/information_intro.tex` are preserved assets copied without rebuilding.

## Rebuild a subset of main figures

```bash
uv run python paper/plots/make_figures.py --out .cache/reproduction --preview .cache/reproduction/previews
```

Pass function names to rebuild only specific plots (for example `f5_families f11_rate_rule direction_windows`). All plots read tracked summary files under `results/` and `paper/data/`.

| `final.pdf` | Plot function / asset | Measured input |
|---|---|---|
| Figure 1 | `assets/information_intro.tex` | Diagram |
| Figure 2 | `f2_frontier`, `f3_weight_error` | `results/rate/adapter_bits_track_unique_data/`, `what_sets_the_adapter_bit_budget/`, `codec_comparison/` |
| Figure 3 | `f5_families` | `paper/data/recovery_families.json` |
| Figure 4 | `f4_rank_vs_bits` | `paper/data/matched_budget/` |
| Figure 5 | `direction_windows` | `results/recovery/R6*_every_window*.csv` |
| Figure 6 | `f9_breadth` | `results/recovery/breadth_panel_summary.json` |
| Figure 7 | `f10_predictor` | `results/rate/transposed_receiver_panel/`, `correction_spectral_rate/` |
| Figure 8 | `f11_rate_rule` | `results/rate/adapter_spectrum/attenuation_predictor/` |
| Figure 9 | `a2_negative_battery` | `results/rate/what_sets_the_adapter_bit_budget/` |
| Figure 10 | `a3_rate_law_audit` | `results/rate/rate_law_audit/` |
| Figure 11 | `assets/F4_layer_location.pdf` | `results/rate/budget_matched_rank/` (preserved PDF) |
| Figure 12 | `fig_retention_curves` (`appendix_extra_figures.py`) | `results/rate/rebuttal_rate_audit/retention_curves.csv` |
| Figure 13 | `fig_budget_panel` (`appendix_extra_figures.py`) | `results/rate/rebuttal_budget/budget_rates.csv` |
| Figure 14 | `fig_codec_task` (`appendix_extra_figures.py`) | `results/rate/rebuttal_prospective/` |
| Figure 15 | `f6_shrinkage` | `results/recovery/denoise_vs_shrinkage/`, `paper/data/matched_budget/` |
| Figure 16 | `fig_matched` (`appendix_extra_figures.py`) | `results/recovery/rebuttal_selection/`, `rebuttal_precision2/`, `rebuttal_landscape/` |
| Figure 17 | `fig_profile` (`appendix_extra_figures.py`) | `results/recovery/rebuttal_gain_profile/profile.json` |
| Figure 18 | `fig_no_search` (`appendix_extra_figures.py`) | `results/recovery/rebuttal_codec_vs_search/summary.json` |
| Figure 19 | `direction_windows` | `results/recovery/R6e_every_window_mistral_instruct.csv` |
| Figure 20 | `fig_projection_noise` (`appendix_extra_figures.py`) | `results/recovery/rebuttal_mechanism2/`, `rebuttal_collapse/` |
| Table 4 | `a11_table` | `results/recovery/breadth_panel.csv` |

`appendix_extra_figures.py` also includes helper plots (`fig_recovery_curves`, `fig_heldout`, `fig_collapse`, `fig_rate_audit`, `fig_budget`, `fig_prediction`) built from the same saved summaries.

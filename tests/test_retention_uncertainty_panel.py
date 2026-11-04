import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/analysis"))
from retention_uncertainty_panel import panel_report


def test_panel_reversal_counts_invalid_draws_and_keeps_reference_axes(tmp_path):
    runs = []
    for model, dataset, rate in [("a", "math", 1.), ("a", "code", 2.),
                                 ("b", "math", 3.), ("b", "code", 1.)]:
        rid = model + dataset
        row = {"run_id":rid,"model":model,"dataset":dataset,"seed":11}
        runs.append(row)
        case = tmp_path / "cases" / rid
        case.mkdir(parents=True)
        (case / "summary.json").write_text(json.dumps({"run":row,"cohort_signature":dataset,
            "strict_reproduction_passed":False,"drift_over_tolerance":{"binary":.000125},
            "archival_points":{"0.9":{mode:{axis:rate for axis in ["interpolated","first_measured_file"]}
                                       for mode in ["raw","best_decoded"]}}}))
        values = np.full(10, rate)
        if rid == "amath":
            values[0] = np.nan
        np.savez(case / "replicates.npz", **{f"0.9:{mode}:{axis}":values for mode in
                    ["raw","best_decoded"] for axis in ["interpolated","first_measured_file"]})
    panel_report({"runs":runs,"thresholds":[.9]}, tmp_path)
    report = json.loads((tmp_path / "panel_report.json").read_text())
    reversals = [r for r in report["comparisons"] if r["comparison"]=="corpus_order_reversal"]
    assert len(reversals)==4
    assert all(r["probability_reversal_conditional_valid"]==1. for r in reversals)
    assert all(r["valid_draws"]==9 and r["invalid_draws"]==1 for r in reversals)
    assert report["strict_reproduction_passed"] is False
    assert len(report["reproduction_failures"]) == 4

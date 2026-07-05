from __future__ import annotations

"""Exp12: installed residue penalty vs explicit mask/gate comparison.

The experiment tests the v5 diagnosis: installed residue does not add much over
convex aggregation, while explicit zero-bridge gating approaches oracle masking.
"""

import json
from typing import Any

from .config import RESULTS_DIR
from .exp10_zero_evidence_gating import main as exp10_main
from .metrics import average_precision, brier_score, expected_calibration_error, mean, roc_auc


def _metric(rows: list[dict[str, Any]], name: str) -> dict[str, Any]:
    y = [1 if r["target_supported"] else 0 for r in rows]
    s = [float(r[name]) for r in rows]
    mc = mean([v for yy, v in zip(y, s) if yy == 1]) or 0.0
    mu = mean([v for yy, v in zip(y, s) if yy == 0]) or 0.0
    return {"roc_auc": roc_auc(y, s), "average_precision": average_precision(y, s), "brier": brier_score(y, s), "ece": expected_calibration_error(y, s).get("ece"), "mean_clean": mc, "mean_unsupported": mu, "separation": mc - mu}


def main(profile: str = "standard", seed: int = 42) -> dict[str, Any]:
    # Reuse Exp10 rows but add comparison-oriented deltas.
    base = exp10_main(profile=profile, seed=seed)
    rows = base.get("rows", [])
    names = ["convex_no_gate", "gate_soft_min025", "gate_soft_affine", "gate_hard_zero025", "gate_hard_zero012", "oracle_zero_mask", "mean_evidence", "depth_decay_090"]
    metrics = {n: _metric(rows, n) for n in names}
    convex = metrics.get("convex_no_gate", {})
    oracle = metrics.get("oracle_zero_mask", {})
    comparisons = []
    for n in names:
        m = metrics[n]
        comparisons.append({
            "score": n,
            "auc_gain_vs_convex": (m.get("roc_auc") or 0) - (convex.get("roc_auc") or 0),
            "brier_gain_vs_convex": (convex.get("brier") or 0) - (m.get("brier") or 0),
            "oracle_auc_gap": (oracle.get("roc_auc") or 0) - (m.get("roc_auc") or 0),
            "oracle_brier_gap": (m.get("brier") or 0) - (oracle.get("brier") or 0),
            **m,
        })
    comparisons.sort(key=lambda r: ((r.get("roc_auc") or 0), -(r.get("brier") or 9)), reverse=True)
    summary = {"n_rows": len(rows), "score_metrics": metrics, "comparisons": comparisons, "main_question": "Does explicit zero-evidence gating close the gap between convex ECP and oracle masking?"}
    out = {"rows": rows, "summary": summary}
    path = RESULTS_DIR / "exp12_residue_vs_mask.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[exp12] saved -> {path}")
    return out

if __name__ == "__main__":
    main()

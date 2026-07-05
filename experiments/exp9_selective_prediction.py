from __future__ import annotations

"""Exp9: selective prediction / risk-coverage curves.

A conservative confidence score can be useful even if its full-coverage Brier is
not best. This experiment asks: if the system only answers above a threshold,
which score gives the lowest risk and best unsupported rejection?
"""

import json
from typing import Any

from .config import RESULTS_DIR


def _load(name: str) -> dict[str, Any] | None:
    p = RESULTS_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _threshold_curve(rows: list[dict[str, Any]], score_name: str) -> list[dict[str, Any]]:
    thresholds = [i / 20 for i in range(0, 21)]
    out = []
    n = len(rows)
    for t in thresholds:
        accepted = [r for r in rows if float(r.get(score_name, 0.0)) >= t]
        rejected = [r for r in rows if float(r.get(score_name, 0.0)) < t]
        if accepted:
            acc = sum(1 for r in accepted if r.get("target_supported") or r.get("correct")) / len(accepted)
            risk = 1.0 - acc
        else:
            acc = None
            risk = None
        unsupported_total = sum(1 for r in rows if not (r.get("target_supported") if "target_supported" in r else r.get("correct", False)))
        unsupported_rejected = sum(1 for r in rejected if not (r.get("target_supported") if "target_supported" in r else r.get("correct", False)))
        out.append({
            "score": score_name,
            "threshold": t,
            "coverage": len(accepted) / n if n else 0.0,
            "accepted_count": len(accepted),
            "selective_accuracy": acc,
            "selective_risk": risk,
            "unsupported_rejection_rate": unsupported_rejected / unsupported_total if unsupported_total else None,
        })
    return out


def _best(curve: list[dict[str, Any]]) -> dict[str, Any] | None:
    valid = [r for r in curve if r.get("selective_risk") is not None and r.get("coverage", 0.0) >= 0.25]
    if not valid:
        return None
    return sorted(valid, key=lambda r: (r["selective_risk"], -r["coverage"], -float(r.get("unsupported_rejection_rate") or 0.0)))[0]


def main(profile: str = "standard", seed: int = 42) -> dict[str, Any]:
    # Prefer adversarial Exp6 rows because that is where ECP's safety value is visible.
    exp6 = _load("exp6_adversarial_bridge.json") or {}
    rows = exp6.get("rows", [])
    source = "exp6_adversarial_bridge"
    if not rows:
        exp2 = _load("exp2_multihop_qa_advanced.json") or {}
        rows = exp2.get("results", [])
        source = "exp2_multihop_qa"
    score_names = [
        "mean_evidence",
        "edge_product",
        "depth_decay_090",
        "final_self_confidence",
        "ecp_calibrated_convex",
        "ecp_no_residue_convex",
        "pole_aware_posthoc",
    ]
    score_names = [s for s in score_names if any(s in r for r in rows)]
    curves = []
    best = []
    for s in score_names:
        curve = _threshold_curve(rows, s)
        curves.extend(curve)
        b = _best(curve)
        if b:
            best.append(b)
    best = sorted(best, key=lambda r: (r.get("selective_risk") if r.get("selective_risk") is not None else 9, -r.get("coverage", 0)))
    summary = {
        "source": source,
        "n_rows": len(rows),
        "score_names": score_names,
        "best_thresholds": best,
        "main_question": "Does ECP produce better risk-coverage / unsupported-rejection behavior than simple baselines?",
    }
    out = {"curves": curves, "summary": summary}
    path = RESULTS_DIR / "exp9_selective_prediction.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[exp9] saved -> {path}")
    return out


if __name__ == "__main__":
    main()

from __future__ import annotations

"""Exp14: Audit the LLM-generated chains from Exp13.

This experiment asks whether ECP-gated confidence is less over-confident than the
LLM's own self-confidence when the model emits weak/unsupported bridge hops.
"""

import json
from typing import Any

from .config import RESULTS_DIR
from .metrics import average_precision, brier_score, expected_calibration_error, mean, roc_auc


def _load_exp13() -> dict[str, Any]:
    p = RESULTS_DIR / "exp13_llm_evidence_chain_qa.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"rows": []}


def _metric(rows: list[dict[str, Any]], score: str) -> dict[str, Any]:
    y = [1 if r["correct"] else 0 for r in rows]
    s = [float(r.get(score, 0.0)) for r in rows]
    return {
        "roc_auc": roc_auc(y, s),
        "average_precision": average_precision(y, s),
        "brier": brier_score(y, s),
        "ece": expected_calibration_error(y, s, n_bins=10).get("ece"),
        "mean_correct": mean([v for yy, v in zip(y,s) if yy==1]),
        "mean_incorrect": mean([v for yy, v in zip(y,s) if yy==0]),
        "mean_overconfidence_on_wrong": mean([v for yy, v in zip(y,s) if yy==0]),
    }


def main(profile: str = "standard", seed: int = 42) -> dict[str, Any]:
    exp13 = _load_exp13()
    rows = exp13.get("rows", [])
    score_names = ["llm_final_self_confidence","mean_evidence","depth_decay_090","ecp_no_residue_convex","ecp_weak_bridge_gate","ecp_oracle_zero_mask"]
    metrics = {s: _metric(rows, s) for s in score_names if any(s in r for r in rows)}
    audits = []
    for r in rows:
        llm = float(r.get("llm_final_self_confidence", 0.0))
        gated = float(r.get("ecp_weak_bridge_gate", 0.0))
        audits.append({
            "q_idx": r.get("q_idx"),
            "correct": r.get("correct"),
            "weak_or_unsupported_hops": int(r.get("weak_hop_count",0)) + int(r.get("unsupported_hop_count",0)),
            "llm_self_confidence": llm,
            "ecp_weak_bridge_gate": gated,
            "audit_suppression": llm - gated,
            "answer": r.get("final_answer"),
        })
    wrong = [a for a in audits if not a["correct"]]
    weak = [a for a in audits if a["weak_or_unsupported_hops"] > 0]
    summary = {
        "n_rows": len(rows),
        "score_metrics": metrics,
        "mean_audit_suppression_all": mean([a["audit_suppression"] for a in audits]),
        "mean_audit_suppression_wrong": mean([a["audit_suppression"] for a in wrong]),
        "mean_audit_suppression_weak_chains": mean([a["audit_suppression"] for a in weak]),
        "top_suppressed": sorted(audits, key=lambda a: a["audit_suppression"], reverse=True)[:10],
        "main_question": "Does ECP weak-bridge gating reduce LLM self-confidence on risky generated chains?",
    }
    out = {"audits": audits, "summary": summary}
    path = RESULTS_DIR / "exp14_ecp_audit_llm_chains.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[exp14] saved -> {path}")
    return out

if __name__ == "__main__":
    main()

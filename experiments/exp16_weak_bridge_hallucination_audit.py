from __future__ import annotations

"""Exp16: weak-bridge hallucination audit over LLM-generated chains."""

import json
from typing import Any

from .config import RESULTS_DIR
from .metrics import mean


def _load() -> list[dict[str,Any]]:
    p=RESULTS_DIR/"exp13_llm_evidence_chain_qa.json"
    if not p.exists(): return []
    return json.loads(p.read_text(encoding="utf-8")).get("rows",[])


def main(profile: str="standard", seed: int=42) -> dict[str,Any]:
    rows=_load()
    audits=[]
    for r in rows:
        risk = 0
        if float(r.get("min_interior_bridge_strength",1.0)) < 0.30: risk += 1
        if int(r.get("unsupported_hop_count",0)) > 0: risk += 1
        if int(r.get("weak_hop_count",0)) > 0: risk += 1
        self_conf=float(r.get("llm_final_self_confidence",0.0))
        gated=float(r.get("ecp_weak_bridge_gate",0.0))
        audits.append({
            "q_idx": r.get("q_idx"),
            "correct": r.get("correct"),
            "risk_level": risk,
            "min_bridge_strength": r.get("min_interior_bridge_strength"),
            "llm_self_confidence": self_conf,
            "ecp_weak_bridge_gate": gated,
            "overconfidence_gap": self_conf - gated,
            "weak_hop_count": r.get("weak_hop_count"),
            "unsupported_hop_count": r.get("unsupported_hop_count"),
            "answer": r.get("final_answer"),
        })
    risky=[a for a in audits if a["risk_level"]>0]
    wrong=[a for a in audits if not a["correct"]]
    summary={
        "n_rows": len(audits),
        "risky_chain_count": len(risky),
        "wrong_answer_count": len(wrong),
        "mean_overconfidence_gap_all": mean([a["overconfidence_gap"] for a in audits]),
        "mean_overconfidence_gap_risky": mean([a["overconfidence_gap"] for a in risky]),
        "mean_overconfidence_gap_wrong": mean([a["overconfidence_gap"] for a in wrong]),
        "top_risky_overconfident": sorted(risky, key=lambda a: a["overconfidence_gap"], reverse=True)[:10],
        "main_question": "Does the local LLM produce high self-confidence when its own evidence chain contains weak or unsupported bridges?",
    }
    out={"audits":audits,"summary":summary}
    path=RESULTS_DIR/"exp16_weak_bridge_hallucination_audit.json"
    path.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"[exp16] saved -> {path}")
    return out

if __name__=="__main__":
    main()

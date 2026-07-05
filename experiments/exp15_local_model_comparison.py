from __future__ import annotations

"""Exp15: Local model comparison wrapper.

Runs the Exp13 evidence-chain QA protocol for one or more local Ollama models.
Use ECP_MODEL_LIST='modelA,modelB' to compare installed local models. To keep
local runs practical, the default compares only OLLAMA_MODEL.
"""

import json, os
from typing import Any

from .config import RESULTS_DIR
from .llm_client import LLMClient
from .questions import QUESTIONS
from .exp13_llm_evidence_chain_qa import _get_chain, build_chain, score_chain
from .metrics import exact_or_alias_match, mean, safe_float, token_f1, brier_score, roc_auc, average_precision


def _models() -> list[str]:
    raw = os.environ.get("ECP_MODEL_LIST") or os.environ.get("OLLAMA_MODEL", "qwen25-coder-14b-local:latest")
    return [m.strip() for m in raw.split(",") if m.strip()]


def _metric(rows: list[dict[str,Any]], score: str) -> dict[str,Any]:
    y=[1 if r["correct"] else 0 for r in rows]
    s=[float(r.get(score,0.0)) for r in rows]
    return {"roc_auc": roc_auc(y,s), "average_precision": average_precision(y,s), "brier": brier_score(y,s), "mean_score": mean(s)}


def main(limit: int | None = None) -> dict[str,Any]:
    q_limit = limit or int(os.environ.get("ECP_MODEL_COMPARE_LIMIT", "6"))
    qset = QUESTIONS[:q_limit]
    rows=[]
    for model in _models():
        print(f"[exp15] model={model} questions={len(qset)}")
        client = LLMClient(model=model)
        for i,q in enumerate(qset):
            try:
                data=_get_chain(client, q["question"])
                nodes, edges, audit_hops = build_chain(i, data.get("hops", []))
                final_answer=str(data.get("final_answer","")).strip()
                correct=exact_or_alias_match(final_answer, q["answers"])
                rows.append({
                    "model": model, "q_idx": i, "question": q["question"], "final_answer": final_answer, "correct": correct,
                    "answer_f1": max(token_f1(final_answer,a) for a in q["answers"]),
                    "llm_final_self_confidence": safe_float(data.get("final_self_confidence",0.35),0.35),
                    "unsupported_hop_count": sum(1 for h in audit_hops if h["support_label"]=="unsupported"),
                    "weak_hop_count": sum(1 for h in audit_hops if h["support_label"]=="weak"),
                    **score_chain(nodes, edges),
                })
            except Exception as e:
                print(f"[exp15] {model} q{i} failed: {e}")
    by_model=[]
    for model in sorted(set(r["model"] for r in rows)):
        mr=[r for r in rows if r["model"]==model]
        by_model.append({
            "model": model,
            "n": len(mr),
            "accuracy": sum(1 for r in mr if r["correct"])/len(mr) if mr else None,
            "self_brier": _metric(mr,"llm_final_self_confidence").get("brier"),
            "ecp_gate_brier": _metric(mr,"ecp_weak_bridge_gate").get("brier"),
            "ecp_gate_auc": _metric(mr,"ecp_weak_bridge_gate").get("roc_auc"),
            "mean_weak_or_unsupported_hops": mean([r["weak_hop_count"]+r["unsupported_hop_count"] for r in mr]),
        })
    summary={"n_rows":len(rows), "models": by_model, "model_list": _models(), "question_limit": q_limit}
    out={"rows": rows, "summary": summary}
    path=RESULTS_DIR/"exp15_local_model_comparison.json"
    path.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"[exp15] saved -> {path}")
    return out

if __name__=="__main__":
    main()

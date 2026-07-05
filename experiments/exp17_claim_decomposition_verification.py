from __future__ import annotations

"""Exp17: Claim decomposition + separate local verification.

The v7 failure mode was self-justification: the same LLM emitted an answer and
then marked most of its own evidence hops as supported. Exp17 splits the task:
1) answer the question,
2) decompose the answer into compact evidence claims,
3) verify each hop with a separate local verification prompt,
4) build an ECP chain from verified support strengths.
"""

import json
from typing import Any

from ecp import ConfidenceNode, PropagationEdge

from .config import RESULTS_DIR
from .ecp_utils import baseline_scores, make_evidence, propagate_all_configs
from .exp13_llm_evidence_chain_qa import weak_bridge_gate
from .llm_client import LLMClient
from .metrics import average_precision, brier_score, exact_or_alias_match, expected_calibration_error, mean, roc_auc, safe_float, token_f1
from .questions import QUESTIONS

THRESHOLD = 0.30


def _answer_prompt(question: str) -> str:
    return f"""
Answer the public multi-hop question. Return JSON only.
Question: {question}
Schema:
{{"final_answer":"short answer only","final_self_confidence":0.0}}
""".strip()


def _decompose_prompt(question: str, answer: str) -> str:
    return f"""
Decompose the answer into public, checkable evidence hops. Do not explain privately.
Question: {question}
Proposed answer: {answer}
Return JSON only:
{{"hops":[{{"claim":"compact factual bridge claim","role":"premise|bridge|conclusion"}}]}}
Rules: use 2 to 5 hops; each claim must be independently verifiable; mark bridge claims explicitly.
""".strip()


def _verify_prompt(question: str, answer: str, claim: str) -> str:
    return f"""
You are a skeptical local verifier. Verify whether this claim is a reliable public evidence hop for the question-answer pair.
Question: {question}
Answer: {answer}
Claim: {claim}
Return JSON only:
{{"support_label":"supported|weak|unsupported","evidence_strength":0.0,"transition_confidence":0.0,"verifier_note":"short note"}}
Rules:
- Use supported only when the claim is clearly true and relevant.
- Use weak for vague, underspecified, or only partially relevant claims.
- Use unsupported when the claim is missing, false, circular, or not actually evidence for the answer.
- evidence_strength: supported >=0.55, weak 0.05-0.30, unsupported 0.
""".strip()


def _norm_label(x: Any) -> str:
    s = str(x or "weak").lower().strip()
    if "unsup" in s or "false" in s or "missing" in s or "none" in s:
        return "unsupported"
    if s == "supported" or "strong" in s:
        return "supported"
    return "weak"


def _safe_hops(data: dict[str, Any]) -> list[dict[str, str]]:
    hops = data.get("hops") if isinstance(data, dict) else None
    out = []
    if isinstance(hops, list):
        for h in hops[:5]:
            if isinstance(h, dict):
                c = str(h.get("claim", "")).strip()
                if c:
                    out.append({"claim": c, "role": str(h.get("role", "bridge"))})
            elif str(h).strip():
                out.append({"claim": str(h).strip(), "role": "bridge"})
    return out or [{"claim": "The answer requires an evidence bridge that was not decomposed.", "role": "bridge"}]


def _build_chain(q_idx: int, verified: list[dict[str, Any]], source_type: str = "secondary"):
    nodes: list[ConfidenceNode] = []
    edges: list[PropagationEdge] = []
    prev = None
    audit = []
    for i, h in enumerate(verified[:5]):
        label = _norm_label(h.get("support_label"))
        strength = safe_float(h.get("evidence_strength", 0.2), 0.2)
        if label == "unsupported":
            strength = 0.0
        elif label == "weak":
            strength = min(max(strength, 0.03), 0.30)
        else:
            strength = max(strength, 0.55)
        claim = str(h.get("claim", f"hop {i}")).strip() or f"hop {i}"
        nid = f"exp17_q{q_idx}_h{i}"
        evidence = [] if strength <= 1e-12 else [make_evidence(nid, strength, note=claim, source_type=source_type)]
        nodes.append(ConfidenceNode(id=nid, label=claim, evidence=evidence, causal_position=i))
        if prev is not None:
            w = max(0.01, min(1.0, safe_float(h.get("transition_confidence", strength or 0.2), 0.2)))
            edges.append(PropagationEdge(source_id=prev, target_id=nid, weight=w))
        prev = nid
        audit.append({"claim": claim, "support_label": label, "evidence_strength": strength, "transition_confidence": safe_float(h.get("transition_confidence", 0.2), 0.2), "verifier_note": str(h.get("verifier_note", ""))})
    return nodes, edges, audit


def _min_bridge(nodes: list[ConfidenceNode]) -> float:
    vals = [float(n.base_score) for n in (nodes[1:-1] if len(nodes) > 2 else nodes)]
    return min(vals) if vals else 0.0


def _score(nodes, edges) -> dict[str, float]:
    variants = propagate_all_configs(nodes, edges)
    bases = baseline_scores(nodes, edges)
    convex = float(variants["ecp_no_residue_convex"]["final_confidence"] or 0.0)
    mb = _min_bridge(nodes)
    return {
        "final_self_confidence": float(bases.get("self_confidence_final") or 0.0),
        "mean_evidence": float(bases.get("mean_evidence") or 0.0),
        "edge_product": float(bases.get("edge_product") or 0.0),
        "depth_decay_090": float(bases.get("depth_decay_090") or 0.0),
        "ecp_no_residue_convex": convex,
        "ecp_verified_gate": weak_bridge_gate(convex, mb, THRESHOLD),
        "ecp_hard_threshold_gate": min(convex, 0.12) if mb < THRESHOLD else convex,
        "min_verified_bridge_strength": mb,
        "weak_or_unsupported_flag": 1.0 if mb < THRESHOLD else 0.0,
    }


def _metric(rows: list[dict[str, Any]], score: str) -> dict[str, Any]:
    y = [1 if r["correct"] else 0 for r in rows]
    s = [float(r.get(score, 0.0)) for r in rows]
    mc = mean([v for yy, v in zip(y, s) if yy == 1]) or 0.0
    mi = mean([v for yy, v in zip(y, s) if yy == 0]) or 0.0
    return {"roc_auc": roc_auc(y, s), "average_precision": average_precision(y, s), "brier": brier_score(y, s), "ece": expected_calibration_error(y, s, n_bins=10).get("ece"), "mean_correct": mc, "mean_incorrect": mi, "separation": mc-mi}


def main(limit: int | None = None) -> dict[str, Any]:
    client = LLMClient()
    qset = QUESTIONS[:limit] if limit else QUESTIONS
    rows = []
    for i, q in enumerate(qset):
        print(f"[exp17] decompose+verify {i+1}/{len(qset)}: {q['question'][:70]}...")
        ans = client.generate_json(_answer_prompt(q["question"]), temperature=0.1, fallback={"final_answer":"", "final_self_confidence":0.35})
        final_answer = str(ans.get("final_answer", "")).strip()
        decomp = client.generate_json(_decompose_prompt(q["question"], final_answer), temperature=0.2, fallback={})
        hops = _safe_hops(decomp)
        verified=[]
        for h in hops:
            v = client.generate_json(_verify_prompt(q["question"], final_answer, h["claim"]), temperature=0.0, fallback={"support_label":"weak","evidence_strength":0.2,"transition_confidence":0.2,"verifier_note":"fallback"})
            v["claim"] = h["claim"]
            v["role"] = h.get("role","bridge")
            verified.append(v)
        nodes, edges, audit = _build_chain(i, verified)
        scores = _score(nodes, edges)
        correct = exact_or_alias_match(final_answer, q["answers"])
        rows.append({
            "q_idx": i, "question": q["question"], "answers": q["answers"], "answer": final_answer,
            "correct": correct, "answer_f1": max(token_f1(final_answer, a) for a in q["answers"]),
            "llm_self_confidence": safe_float(ans.get("final_self_confidence", 0.35), 0.35),
            "verified_hops": audit,
            "weak_hop_count": sum(1 for h in audit if h["support_label"] == "weak"),
            "unsupported_hop_count": sum(1 for h in audit if h["support_label"] == "unsupported"),
            "audit_suppression": safe_float(ans.get("final_self_confidence", 0.35),0.35) - scores["ecp_verified_gate"],
            **scores,
        })
    score_names=["llm_self_confidence","final_self_confidence","mean_evidence","edge_product","depth_decay_090","ecp_no_residue_convex","ecp_verified_gate","ecp_hard_threshold_gate"]
    metrics={s:_metric(rows,s) for s in score_names if rows and s in rows[0]}
    best=sorted(([{"score":k,**v} for k,v in metrics.items()]), key=lambda r: (r.get("brier") if r.get("brier") is not None else 9, -(r.get("roc_auc") or 0)))
    summary={
        "n_questions": len(rows),
        "accuracy": sum(1 for r in rows if r["correct"])/len(rows) if rows else None,
        "mean_weak_hops": mean([r["weak_hop_count"] for r in rows]),
        "mean_unsupported_hops": mean([r["unsupported_hop_count"] for r in rows]),
        "mean_audit_suppression_wrong": mean([r["audit_suppression"] for r in rows if not r["correct"]]),
        "score_metrics": metrics,
        "best_scores_by_brier": best[:10],
    }
    out={"rows":rows,"summary":summary}
    path=RESULTS_DIR/"exp17_claim_decomposition_verification.json"
    path.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"[exp17] saved -> {path}")
    return out

if __name__ == "__main__":
    main()

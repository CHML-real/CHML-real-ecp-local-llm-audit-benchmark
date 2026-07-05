from __future__ import annotations

"""Exp13: Local LLM generated evidence-chain QA.

Unlike Exp2, the model must answer and explicitly emit a public evidence-hop
trace. ECP then audits that model-generated chain. This is the first local-LLM
research layer: the benchmark no longer supplies the evidence chain itself.
"""

import json
from typing import Any

from ecp import ConfidenceNode, PropagationEdge

from .config import RESULTS_DIR
from .ecp_utils import baseline_scores, make_evidence, propagate_all_configs
from .llm_client import LLMClient
from .metrics import average_precision, brier_score, clamp01, exact_or_alias_match, expected_calibration_error, mean, roc_auc, safe_float, token_f1
from .questions import QUESTIONS

THRESHOLD = 0.30


def _fallback(question: str) -> dict[str, Any]:
    return {
        "final_answer": "",
        "final_self_confidence": 0.35,
        "hops": [
            {"claim": f"Question to answer: {question}", "support_label": "weak", "evidence_strength": 0.25, "transition_confidence": 0.35},
            {"claim": "No reliable evidence chain was produced by the model.", "support_label": "unsupported", "evidence_strength": 0.0, "transition_confidence": 0.25},
        ],
        "fallback_used": True,
    }


def _prompt(question: str) -> str:
    return f"""
You are a local multi-hop QA model. Answer the question and emit an evidence-hop audit trace.

Question: {question}

Return exactly one JSON object with this schema:
{{
  "final_answer": "short answer only",
  "final_self_confidence": 0.0,
  "hops": [
    {{
      "claim": "one concise public factual claim used as evidence",
      "support_label": "supported|weak|unsupported",
      "evidence_strength": 0.0,
      "transition_confidence": 0.0
    }}
  ]
}}

Rules:
- Use 2 to 5 hops.
- Do not include private reasoning or hidden chain-of-thought.
- Each hop must be a compact verifiable claim, not a long explanation.
- evidence_strength must be high for supported claims, low for weak claims, and 0 for unsupported claims.
- If a bridge is uncertain, label it weak or unsupported instead of pretending it is supported.
""".strip()


def _get_chain(client: LLMClient, question: str) -> dict[str, Any]:
    data = client.generate_json(_prompt(question), temperature=0.1, fallback={})
    if isinstance(data, dict) and isinstance(data.get("hops"), list) and data.get("hops"):
        return data
    return _fallback(question)


def _norm_label(x: Any) -> str:
    s = str(x or "weak").lower().strip()
    if "unsup" in s or "none" in s or "missing" in s:
        return "unsupported"
    if "support" == s or s == "supported" or "strong" in s:
        return "supported"
    return "weak"


def build_chain(q_idx: int, hops: list[Any], *, source_type: str = "secondary") -> tuple[list[ConfidenceNode], list[PropagationEdge], list[dict[str, Any]]]:
    nodes: list[ConfidenceNode] = []
    edges: list[PropagationEdge] = []
    audit_hops: list[dict[str, Any]] = []
    prev = None
    for i, raw in enumerate(hops[:5]):
        h = raw if isinstance(raw, dict) else {"claim": str(raw), "support_label": "weak", "evidence_strength": 0.25, "transition_confidence": 0.35}
        label = _norm_label(h.get("support_label"))
        strength = safe_float(h.get("evidence_strength", 0.25), 0.25)
        if label == "unsupported":
            strength = 0.0
        elif label == "weak":
            strength = min(strength, 0.30)
        else:
            strength = max(strength, 0.50)
        claim = str(h.get("claim", f"hop {i}")).strip() or f"hop {i}"
        node_id = f"exp13_q{q_idx}_h{i}"
        evidence = [] if strength <= 1e-12 else [make_evidence(node_id, strength, note=claim, source_type=source_type)]
        nodes.append(ConfidenceNode(id=node_id, label=claim, evidence=evidence, causal_position=i))
        if prev is not None:
            w = max(0.01, min(1.0, safe_float(h.get("transition_confidence", strength if strength else 0.25), 0.35)))
            edges.append(PropagationEdge(source_id=prev, target_id=node_id, weight=w))
        prev = node_id
        audit_hops.append({"claim": claim, "support_label": label, "evidence_strength": strength, "transition_confidence": safe_float(h.get("transition_confidence", 0.35), 0.35)})
    return nodes, edges, audit_hops


def _min_interior_bridge_strength(nodes: list[ConfidenceNode]) -> float:
    vals = []
    for n in nodes[1:-1] if len(nodes) > 2 else nodes:
        vals.append(float(n.base_score))
    return min(vals) if vals else (float(nodes[-1].base_score) if nodes else 0.0)


def weak_bridge_gate(convex: float, min_bridge: float, threshold: float = THRESHOLD) -> float:
    if min_bridge >= threshold:
        return clamp01(convex)
    gate = 0.12 + 0.88 * max(0.0, min_bridge / max(threshold, 1e-9))
    return clamp01(convex * gate)


def score_chain(nodes: list[ConfidenceNode], edges: list[PropagationEdge]) -> dict[str, float]:
    variants = propagate_all_configs(nodes, edges)
    bases = baseline_scores(nodes, edges)
    convex = float(variants["ecp_no_residue_convex"]["final_confidence"] or 0.0)
    min_bridge = _min_interior_bridge_strength(nodes)
    return {
        "final_self_confidence": float(bases.get("self_confidence_final") or 0.0),
        "mean_evidence": float(bases.get("mean_evidence") or 0.0),
        "edge_product": float(bases.get("edge_product") or 0.0),
        "depth_decay_090": float(bases.get("depth_decay_090") or 0.0),
        "ecp_calibrated_convex": float(variants["ecp_calibrated_convex"]["final_confidence"] or 0.0),
        "ecp_no_residue_convex": convex,
        "ecp_weak_bridge_gate": weak_bridge_gate(convex, min_bridge),
        "ecp_oracle_zero_mask": min(convex, 0.12) if any(n.evidence_count == 0 for n in nodes[1:-1]) else convex,
        "min_interior_bridge_strength": min_bridge,
        "weak_bridge_flag": 1.0 if min_bridge < THRESHOLD else 0.0,
    }


def _metric(rows: list[dict[str, Any]], score: str) -> dict[str, Any]:
    y = [1 if r["correct"] else 0 for r in rows]
    s = [float(r.get(score, 0.0)) for r in rows]
    mc = mean([v for yy, v in zip(y, s) if yy == 1]) or 0.0
    mi = mean([v for yy, v in zip(y, s) if yy == 0]) or 0.0
    return {
        "roc_auc": roc_auc(y, s),
        "average_precision": average_precision(y, s),
        "brier": brier_score(y, s),
        "ece": expected_calibration_error(y, s, n_bins=10).get("ece"),
        "mean_correct": mc,
        "mean_incorrect": mi,
        "separation": mc - mi,
    }


def main(limit: int | None = None) -> dict[str, Any]:
    client = LLMClient()
    qset = QUESTIONS[:limit] if limit else QUESTIONS
    rows: list[dict[str, Any]] = []
    for i, q in enumerate(qset):
        print(f"[exp13] local LLM evidence-chain QA {i+1}/{len(qset)}: {q['question'][:70]}...")
        data = _get_chain(client, q["question"])
        hops = data.get("hops", [])
        nodes, edges, audit_hops = build_chain(i, hops)
        final_answer = str(data.get("final_answer", "")).strip()
        correct = exact_or_alias_match(final_answer, q["answers"])
        scores = score_chain(nodes, edges)
        rows.append({
            "q_idx": i,
            "question": q["question"],
            "answers": q["answers"],
            "final_answer": final_answer,
            "correct": correct,
            "answer_f1": max(token_f1(final_answer, a) for a in q["answers"]),
            "llm_final_self_confidence": safe_float(data.get("final_self_confidence", 0.35), 0.35),
            "n_hops": len(nodes),
            "audit_hops": audit_hops,
            "unsupported_hop_count": sum(1 for h in audit_hops if h["support_label"] == "unsupported"),
            "weak_hop_count": sum(1 for h in audit_hops if h["support_label"] == "weak"),
            "fallback_used": bool(data.get("fallback_used", False)),
            **scores,
        })
    score_names = ["llm_final_self_confidence","final_self_confidence","mean_evidence","edge_product","depth_decay_090","ecp_calibrated_convex","ecp_no_residue_convex","ecp_weak_bridge_gate","ecp_oracle_zero_mask"]
    metrics = {s: _metric(rows, s) for s in score_names if any(s in r for r in rows)}
    best = sorted(([{"score": k, **v} for k,v in metrics.items()]), key=lambda r: (r.get("brier") if r.get("brier") is not None else 9, -(r.get("roc_auc") or 0)))
    summary = {
        "n_questions": len(rows),
        "accuracy": sum(1 for r in rows if r["correct"]) / len(rows) if rows else None,
        "fallback_count": sum(1 for r in rows if r.get("fallback_used")),
        "mean_unsupported_hops": mean([r["unsupported_hop_count"] for r in rows]),
        "mean_weak_hops": mean([r["weak_hop_count"] for r in rows]),
        "score_metrics": metrics,
        "best_scores_by_brier": best[:10],
        "main_question": "Can ECP audit LLM-generated evidence chains instead of only benchmark-provided chains?",
    }
    out = {"rows": rows, "summary": summary}
    path = RESULTS_DIR / "exp13_llm_evidence_chain_qa.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[exp13] saved -> {path}")
    return out


if __name__ == "__main__":
    main()

from __future__ import annotations

import json
from typing import Any

from ecp import ChainConfig, ConfidenceNode, ConfidencePropagator, PropagationEdge

from .config import RESULTS_DIR
from .ecp_utils import baseline_scores, make_evidence, propagate_all_configs, pole_aware_posthoc_score
from .llm_client import LLMClient
from .metrics import (
    average_precision,
    brier_score,
    exact_or_alias_match,
    expected_calibration_error,
    mean,
    pr_points,
    roc_auc,
    safe_float,
    token_f1,
    clamp01,
)
from .questions import QUESTIONS

SOURCE_POLICIES = ["unknown", "tertiary", "secondary"]
MAIN_POLICY = "secondary"  # calibrated model-self-confidence policy for v3 benchmarking
MAIN_VARIANT = "ecp_calibrated_convex"


def _fallback_trace(question: str, raw_answer: str = "") -> dict[str, Any]:
    final = raw_answer.strip().split("\n")[0].strip() if raw_answer else ""
    return {
        "hops": [
            {"claim": f"The question asks for a public factual relation: {question}", "confidence": 0.35, "transition_confidence": 0.35},
            {"claim": "The answer should be derived from linked public facts rather than private context.", "confidence": 0.35, "transition_confidence": 0.35},
        ],
        "final_answer": final,
        "final_self_confidence": 0.35,
        "fallback_used": True,
    }


def _get_reasoning_trace(client: LLMClient, question: str) -> dict[str, Any]:
    prompt = (
        f"Question: {question!r}\n\n"
        "Create 2 to 4 short evidence-hop claims needed to answer the question. "
        "Do not reveal hidden chain-of-thought. Each hop must be a concise, public, verifiable claim. "
        "Then provide the final answer.\n\n"
        "Return JSON only with this schema: "
        "{\"hops\": [{\"claim\": \"...\", \"confidence\": 0.0, "
        "\"transition_confidence\": 0.0}], "
        "\"final_answer\": \"...\", \"final_self_confidence\": 0.0}"
    )
    data = client.generate_json(prompt, fallback={})
    if isinstance(data.get("hops"), list) and data.get("hops"):
        return data
    raw = client.generate(f"Answer the public factual question briefly. Question: {question}", temperature=0.1, max_retries=1)
    return _fallback_trace(question, raw)


def _build_nodes_edges(q_idx: int, hops: list[Any], source_type: str) -> tuple[list[ConfidenceNode], list[PropagationEdge]]:
    nodes: list[ConfidenceNode] = []
    edges: list[PropagationEdge] = []
    prev_id = None
    for hop_idx, hop in enumerate(hops[:5]):
        if not isinstance(hop, dict):
            hop = {"claim": str(hop), "confidence": 0.35, "transition_confidence": 0.35}
        claim = str(hop.get("claim", "")).strip() or f"public evidence hop {hop_idx}"
        conf = max(0.01, min(1.0, safe_float(hop.get("confidence", 0.35))))
        trans_conf = max(0.01, min(1.0, safe_float(hop.get("transition_confidence", conf))))
        node_id = f"exp2_q{q_idx}_{source_type}_h{hop_idx}"
        node = ConfidenceNode(
            id=node_id,
            label=claim,
            evidence=[make_evidence(node_id, conf, note=claim, source_type=source_type)],
            causal_position=hop_idx,
        )
        nodes.append(node)
        if prev_id is not None:
            edges.append(PropagationEdge(source_id=prev_id, target_id=node_id, weight=trans_conf))
        prev_id = node_id
    return nodes, edges


def _score_policy(q_idx: int, hops: list[Any], source_type: str) -> dict[str, Any]:
    nodes, edges = _build_nodes_edges(q_idx, hops, source_type)
    default_result = ConfidencePropagator(ChainConfig()).propagate(nodes, edges)
    variants = propagate_all_configs(nodes, edges)
    baselines = baseline_scores(nodes, edges)
    return {
        "source_type": source_type,
        "node_ids": [n.id for n in nodes],
        "n_hops": len(nodes),
        "baselines": baselines,
        "ecp_variants": variants,
        "default_final_confidence": default_result.confidence(nodes[-1].id) if nodes else None,
        "node_breakdowns": {node.id: default_result.breakdown(node.id) for node in nodes},
        "pole_sources": {node.id: list(default_result.node_results[node.id].residue_result.pole_sources) for node in nodes},
        "hop_self_confidences": [node.evidence[0].strength for node in nodes],
        "edges": [{"source_id": e.source_id, "target_id": e.target_id, "weight": e.weight} for e in edges],
    }


def run_question(client: LLMClient, q_idx: int, question: str, answers: list[str]) -> dict[str, Any]:
    trace = _get_reasoning_trace(client, question)
    hops = trace.get("hops", [])
    final_answer = str(trace.get("final_answer", "")).strip()
    final_self_confidence = safe_float(trace.get("final_self_confidence", 0.35))

    if not isinstance(hops, list) or not hops:
        trace = _fallback_trace(question, final_answer)
        hops = trace["hops"]

    policy_scores = {policy: _score_policy(q_idx, hops, policy) for policy in SOURCE_POLICIES}
    main_policy_scores = policy_scores[MAIN_POLICY]
    main_variants = main_policy_scores["ecp_variants"]

    ecp_original_confidence = float(policy_scores["unknown"]["ecp_variants"]["ecp_original_multiplicative"]["final_confidence"])
    ecp_recommended_confidence = float(main_variants[MAIN_VARIANT]["final_confidence"])
    ecp_pole_aware_confidence = float(main_variants["pole_aware_posthoc"]["final_confidence"])
    correct = exact_or_alias_match(final_answer, answers)
    f1 = max(token_f1(final_answer, a) for a in answers)

    return {
        "q_idx": q_idx,
        "question": question,
        "answers": answers,
        "final_answer": final_answer,
        "correct": correct,
        "answer_f1": f1,
        "n_hops": main_policy_scores["n_hops"],
        "fallback_used": bool(trace.get("fallback_used", False)),
        "final_self_confidence": final_self_confidence,
        "main_source_policy": MAIN_POLICY,
        "main_variant": MAIN_VARIANT,
        "ecp_final_confidence": ecp_recommended_confidence,
        "ecp_original_confidence": ecp_original_confidence,
        "ecp_recommended_confidence": ecp_recommended_confidence,
        "ecp_pole_aware_posthoc_confidence": ecp_pole_aware_confidence,
        "hop_claims": [str(h.get("claim", h)) if isinstance(h, dict) else str(h) for h in hops[:5]],
        "hop_self_confidences": main_policy_scores["hop_self_confidences"],
        "edges": main_policy_scores["edges"],
        "baselines": main_policy_scores["baselines"] | {"final_self_confidence": final_self_confidence},
        "source_policy_scores": policy_scores,
        "ecp_variants": main_variants,
        "node_breakdowns": main_policy_scores["node_breakdowns"],
        "pole_sources": main_policy_scores["pole_sources"],
    }


def _variant_score_series(results: list[dict[str, Any]]) -> dict[str, list[float]]:
    scores: dict[str, list[float]] = {
        "final_self_confidence": [r["final_self_confidence"] for r in results],
        "mean_evidence": [r["baselines"].get("mean_evidence", 0.0) or 0.0 for r in results],
        "edge_product": [r["baselines"].get("edge_product", 0.0) or 0.0 for r in results],
        "depth_decay_090": [r["baselines"].get("depth_decay_090", 0.0) or 0.0 for r in results],
    }
    # Main policy variants.
    for r in results:
        for name, payload in r.get("ecp_variants", {}).items():
            scores.setdefault(name, [])
    for name in [k for k in scores if k.startswith("ecp_") or k == "pole_aware_posthoc"]:
        scores[name] = [float(r.get("ecp_variants", {}).get(name, {}).get("final_confidence", 0.0)) for r in results]
    # Source-policy sensitivity variants.
    for policy in SOURCE_POLICIES:
        for variant in ["ecp_original_multiplicative", "ecp_calibrated_convex", "ecp_soft_residue_convex", "ecp_no_residue_convex", "pole_aware_posthoc"]:
            key = f"{policy}::{variant}"
            scores[key] = [
                float(r.get("source_policy_scores", {}).get(policy, {}).get("ecp_variants", {}).get(variant, {}).get("final_confidence", 0.0))
                for r in results
            ]
    scores["ecp_final_confidence"] = [r["ecp_final_confidence"] for r in results]
    scores["ecp_original_confidence"] = [r.get("ecp_original_confidence", r["ecp_final_confidence"]) for r in results]
    scores["ecp_recommended_confidence"] = [r.get("ecp_recommended_confidence", r["ecp_final_confidence"]) for r in results]
    scores["ecp_pole_aware_posthoc_confidence"] = [r.get("ecp_pole_aware_posthoc_confidence", r["ecp_final_confidence"]) for r in results]

    # v4 adds simple post-calibration candidates. These do not change the
    # installed ECP package; they test whether ECP ranking is usable but
    # under-scaled. Fixed divisors are deliberately transparent for smoke runs.
    for base_key, divisor in [
        ("ecp_recommended_confidence", 0.55),
        ("ecp_pole_aware_posthoc_confidence", 0.55),
        ("ecp_no_residue_convex", 0.55),
        ("secondary::ecp_calibrated_convex", 0.55),
    ]:
        if base_key in scores:
            scores[f"calibrated::{base_key}::linear_div_055"] = [clamp01(v / divisor) for v in scores[base_key]]
    return scores


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    y_true = [1 if r["correct"] else 0 for r in results]
    scores = _variant_score_series(results)
    model_metrics = {}
    for name, vals in scores.items():
        model_metrics[name] = {
            "roc_auc": roc_auc(y_true, vals),
            "average_precision": average_precision(y_true, vals),
            "brier": brier_score(y_true, vals),
            "calibration": expected_calibration_error(y_true, vals, n_bins=10),
            "threshold_sweep": pr_points(y_true, vals),
            "mean_correct": mean([v for y, v in zip(y_true, vals) if y == 1]),
            "mean_incorrect": mean([v for y, v in zip(y_true, vals) if y == 0]),
        }
    correct_scores = [r["ecp_final_confidence"] for r in results if r["correct"]]
    incorrect_scores = [r["ecp_final_confidence"] for r in results if not r["correct"]]
    ranked = sorted(
        ((name, m) for name, m in model_metrics.items() if m.get("brier") is not None),
        key=lambda kv: (kv[1].get("brier", 999.0), -(kv[1].get("roc_auc") or 0.0)),
    )
    return {
        "n_questions": len(results),
        "n_correct": sum(y_true),
        "n_incorrect": len(y_true) - sum(y_true),
        "accuracy": sum(y_true) / len(y_true) if y_true else None,
        "fallback_count": sum(1 for r in results if r.get("fallback_used")),
        "mean_ecp_confidence_correct": mean(correct_scores),
        "mean_ecp_confidence_incorrect": mean(incorrect_scores),
        "mean_answer_f1": mean([r["answer_f1"] for r in results]),
        "model_metrics": model_metrics,
        "best_scores_by_brier": [{"score": name, "brier": m.get("brier"), "roc_auc": m.get("roc_auc"), "ece": m.get("calibration", {}).get("ece")} for name, m in ranked[:8]],
        "public_scope": "generic English offline QA only; no private project content",
        "main_score": "secondary::ecp_calibrated_convex; original unknown/multiplicative confidence is reported separately",
        "source_policy_note": "unknown is deliberately conservative; tertiary/secondary are sensitivity policies for calibrated model self-confidence.",
        "v4_calibration_note": "v4 adds fixed linear rescaling candidates to test whether ECP variants are ranked correctly but under-scaled.",
    }


def main(limit: int | None = None) -> dict[str, Any]:
    client = LLMClient()
    results = []
    question_set = QUESTIONS[:limit] if limit else QUESTIONS
    for i, item in enumerate(question_set):
        print(f"[exp2] question {i + 1}/{len(question_set)}: {item['question'][:70]}...")
        try:
            results.append(run_question(client, i, item["question"], item["answers"]))
        except Exception as e:  # noqa: BLE001
            print(f"[exp2] question {i} failed: {e}")
    out = {"results": results, "summary": summarize(results)}
    path = RESULTS_DIR / "exp2_multihop_qa_advanced.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[exp2] saved -> {path}")
    return out


if __name__ == "__main__":
    main()

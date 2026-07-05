from __future__ import annotations

import json
import random
from typing import Any

from ecp import ChainConfig, ConfidenceNode, ConfidencePropagator, PropagationEdge

from .config import RESULTS_DIR
from .ecp_utils import baseline_scores, make_evidence, propagate_all_configs
from .llm_client import LLMClient
from .metrics import safe_float

# Public-facing generic topics only. Keep this file free of private projects,
# company domains, unpublished methods, and personal research identifiers.
TOPICS = [
    "evidence retrieval quality in open-domain multi-hop question answering",
    "confidence propagation across a citation chain",
    "unsupported intermediate claims in stepwise reasoning",
    "calibration drift in long reasoning chains",
    "source reliability in public fact verification",
    "causal evidence flow in a directed acyclic graph",
    "multi-hop reasoning over encyclopedic facts",
    "confidence decay under missing evidence",
]
HOP_COUNTS = [3, 4, 5, 6, 7, 8]
DROPPED_EVIDENCE_PROB = 0.25
USE_LLM_SYNTHETIC = __import__("os").environ.get("ECP_USE_LLM_SYNTHETIC", "0") == "1"

DETERMINISTIC_TEMPLATES = [
    "A multi-hop answer begins with a retrieved public evidence item about {topic}.",
    "The next hop depends on whether the previous evidence item directly supports the intermediate claim.",
    "A missing or weak citation lowers the reliability of downstream reasoning steps.",
    "Confidence should decay when the chain grows longer or when an unsupported hop appears.",
    "A calibrated system should assign lower confidence to answers that depend on fragile intermediate evidence.",
    "The final confidence should reflect both direct evidence quality and upstream propagation reliability.",
]


def _deterministic_statement(topic: str, hop_idx: int) -> str:
    template = DETERMINISTIC_TEMPLATES[hop_idx % len(DETERMINISTIC_TEMPLATES)]
    return template.format(topic=topic)


def _deterministic_edge_weight(source_stmt: str, target_stmt: str, hop_idx: int) -> float:
    text = (source_stmt + " " + target_stmt).lower()
    w = 0.72 - 0.035 * max(0, hop_idx - 1)
    if any(t in text for t in ["missing", "weak", "unsupported", "fragile"]):
        w -= 0.08
    return max(0.35, min(0.92, w))


def _fallback_strength(statement: str) -> dict[str, Any]:
    # Deterministic conservative fallback when a local model refuses JSON.
    length = len(statement.split())
    strength = 0.55 if length >= 8 else 0.45
    if any(token in statement.lower() for token in ["may", "might", "could", "possibly", "uncertain"]):
        strength -= 0.10
    return {"strength": max(0.05, min(0.95, strength)), "source_type": "secondary", "rationale_label": "deterministic_public"}


def _judge_evidence(client: LLMClient, statement: str) -> dict[str, Any]:
    if not USE_LLM_SYNTHETIC:
        return _fallback_strength(statement)
    prompt = (
        "Evaluate the evidential strength of the following public claim.\n"
        f"Claim: {statement!r}\n\n"
        "Return this JSON schema only: "
        "{\"strength\": number from 0.0 to 1.0, "
        "\"source_type\": \"primary\"|\"secondary\"|\"tertiary\"|\"unknown\", "
        "\"rationale_label\": \"short label\"}"
    )
    data = client.generate_json(prompt, fallback=_fallback_strength(statement))
    if not data:
        data = _fallback_strength(statement)
    return data


def _next_hop_statement(client: LLMClient, topic: str, prev_statement: str, hop_idx: int) -> str:
    if not USE_LLM_SYNTHETIC:
        return _deterministic_statement(topic, hop_idx)
    if hop_idx == 0:
        prompt = (
            f"Topic: {topic}\n"
            "Write one short, public, verifiable claim that could start a multi-hop evidence chain. "
            "Output only the claim sentence."
        )
    else:
        prompt = (
            f"Previous claim: {prev_statement!r}\n"
            "Write the next public, verifiable claim that logically follows from it. "
            "Do not reveal hidden reasoning. Output only one claim sentence."
        )
    text = client.generate(prompt, temperature=0.35).strip().strip('"')
    if not text:
        if hop_idx == 0:
            return f"A multi-hop answer can depend on the quality of evidence retrieved for {topic}."
        return "A downstream claim becomes less reliable when its upstream support is weak or missing."
    return text.split("\n")[0].strip()


def _edge_weight(client: LLMClient, source_stmt: str, target_stmt: str, hop_idx: int = 1) -> float:
    if not USE_LLM_SYNTHETIC:
        return _deterministic_edge_weight(source_stmt, target_stmt, hop_idx)
    prompt = (
        f"Claim A: {source_stmt!r}\nClaim B: {target_stmt!r}\n"
        "How strongly does A support B? Return JSON only: {\"weight\": number from 0.0 to 1.0}"
    )
    data = client.generate_json(prompt, fallback={"weight": 0.55})
    return max(0.01, min(1.0, safe_float(data.get("weight", 0.55))))


def run_chain(client: LLMClient, topic: str, n_hops: int, chain_idx: int, rng: random.Random) -> dict[str, Any]:
    nodes: list[ConfidenceNode] = []
    edges: list[PropagationEdge] = []
    dropped_positions: list[int] = []
    prev_statement = ""
    prev_node_id = None

    for hop in range(n_hops):
        statement = _next_hop_statement(client, topic, prev_statement, hop)
        drop_evidence = hop > 0 and rng.random() < DROPPED_EVIDENCE_PROB
        evidence = []
        if not drop_evidence:
            judged = _judge_evidence(client, statement)
            evidence = [
                make_evidence(
                    key=f"exp1_c{chain_idx}_h{hop}",
                    strength=safe_float(judged.get("strength", 0.5)),
                    note=statement,
                    source_type=str(judged.get("source_type", "unknown")),
                )
            ]
        else:
            dropped_positions.append(hop)

        node_id = f"exp1_c{chain_idx}_h{hop}"
        node = ConfidenceNode(id=node_id, label=statement, evidence=evidence, causal_position=hop)
        nodes.append(node)
        if prev_node_id is not None:
            weight = _edge_weight(client, prev_statement, statement, hop)
            edges.append(PropagationEdge(source_id=prev_node_id, target_id=node_id, weight=weight))
        prev_statement = statement
        prev_node_id = node_id

    all_configs = propagate_all_configs(nodes, edges)
    default_result = ConfidencePropagator(ChainConfig()).propagate(nodes, edges)
    rec_variant = all_configs.get("ecp_calibrated_convex", {})
    rec_summary = rec_variant.get("summary", {})
    posthoc_summary = all_configs.get("pole_aware_posthoc", {}).get("summary", {})
    hop_records = []
    for hop, node in enumerate(nodes):
        r = default_result.node_results[node.id]
        hop_records.append({
            "hop": hop,
            "node_id": node.id,
            "statement": node.label,
            "evidence_count": node.evidence_count,
            "base_score": node.base_score,
            "confidence": float(rec_summary.get(node.id, default_result.confidence(node.id))),
            "original_confidence": default_result.confidence(node.id),
            "recommended_confidence": float(rec_summary.get(node.id, default_result.confidence(node.id))),
            "pole_aware_posthoc_confidence": float(posthoc_summary.get(node.id, default_result.confidence(node.id))),
            "pole_order": r.residue_result.pole_order,
            "pole_sources": list(r.residue_result.pole_sources),
            "breakdown": default_result.breakdown(node.id),
        })

    return {
        "chain_idx": chain_idx,
        "topic": topic,
        "n_hops": n_hops,
        "dropped_evidence_positions": dropped_positions,
        "edges": [{"source_id": e.source_id, "target_id": e.target_id, "weight": e.weight} for e in edges],
        "hop_records": hop_records,
        "hop_confidences": [h["confidence"] for h in hop_records],
        "baselines": baseline_scores(nodes, edges),
        "ecp_variants": all_configs,
    }


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    by_depth: dict[int, list[float]] = {}
    dropped_deltas: list[float] = []
    for r in results:
        for h in r["hop_records"]:
            by_depth.setdefault(h["hop"], []).append(h["confidence"])
        for pos in r["dropped_evidence_positions"]:
            confs = r["hop_confidences"]
            if 0 < pos < len(confs):
                dropped_deltas.append(confs[pos - 1] - confs[pos])
    return {
        "n_chains": len(results),
        "mean_confidence_by_depth": {str(k): sum(v) / len(v) for k, v in sorted(by_depth.items())},
        "mean_drop_after_missing_evidence": (sum(dropped_deltas) / len(dropped_deltas)) if dropped_deltas else None,
        "public_scope": "generic English topics only; no private project or domain-specific unpublished content",
        "main_score": "ecp_calibrated_convex confidence; original package default is retained as original_confidence",
    }


def main(n_chains: int = 12, seed: int = 42) -> dict[str, Any]:
    client = LLMClient()
    rng = random.Random(seed)
    results = []
    for i in range(n_chains):
        topic = rng.choice(TOPICS)
        n_hops = rng.choice(HOP_COUNTS)
        print(f"[exp1] chain {i + 1}/{n_chains}: topic={topic!r}, hops={n_hops}")
        try:
            results.append(run_chain(client, topic, n_hops, i, rng))
        except Exception as e:  # noqa: BLE001
            print(f"[exp1] chain {i} failed: {e}")
    out = {"results": results, "summary": summarize(results)}
    path = RESULTS_DIR / "exp1_synthetic_chain_advanced.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[exp1] saved -> {path}")
    return out


if __name__ == "__main__":
    main()

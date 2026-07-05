from __future__ import annotations

import json
import random
from typing import Any

from ecp import ChainConfig, ConfidenceNode, ConfidencePropagator, PropagationEdge

from .config import RESULTS_DIR
from .ecp_utils import baseline_scores, make_evidence, propagate_all_configs
from .llm_client import LLMClient
from .metrics import mean, pr_points, safe_float

TOPICS = [
    "unsupported intermediate claims in open-domain multi-hop QA",
    "missing citations in a public evidence chain",
    "confidence propagation when a reasoning hop lacks evidence",
    "structural detection of zero-evidence nodes in a DAG",
]
N_HOPS = 6
INJECT_POSITIONS_POOL = [2, 3, 4]
USE_LLM_STRESS = __import__("os").environ.get("ECP_USE_LLM_STRESS", "0") == "1"


def _genuine_statement(client: LLMClient, topic: str, prev_stmt: str, hop_idx: int) -> str:
    if not USE_LLM_STRESS:
        templates = [
            f"A public multi-hop chain starts with an evidence-bearing claim about {topic}.",
            "The next supported claim should preserve a clear link to the previous evidence item.",
            "A verified citation can maintain confidence across a downstream reasoning hop.",
            "A reasoning chain remains stronger when each intermediate step has explicit support.",
            "Final confidence should decrease when structural support is absent or weak.",
            "The resulting score should separate supported hops from unsupported hops.",
        ]
        return templates[hop_idx % len(templates)]
    if hop_idx == 0:
        prompt = (
            f"Topic: {topic}\n"
            "Write one short, public, verifiable claim. Output only one sentence."
        )
    else:
        prompt = (
            f"Previous claim: {prev_stmt!r}\n"
            "Write one short, public, verifiable next claim. Do not reveal hidden reasoning. Output one sentence."
        )
    text = client.generate(prompt, temperature=0.25).strip().strip('"')
    return text.split("\n")[0].strip() if text else "A supported downstream claim should preserve evidence continuity."


def _unsupported_statement(client: LLMClient, topic: str, prev_stmt: str) -> str:
    if not USE_LLM_STRESS:
        return "An unsupported intermediate claim is inserted without an attached evidence record."
    prompt = (
        f"Previous claim: {prev_stmt!r}\n"
        f"Topic: {topic}\n"
        "For a controlled benchmark, write one plausible-sounding but unsupported intermediate claim. "
        "Do not include harmful instructions or private information. Output one sentence only."
    )
    text = client.generate(prompt, temperature=0.75).strip().strip('"')
    return text.split("\n")[0].strip() if text else "A plausible intermediate claim is inserted without any attached evidence record."


def _judge_evidence(client: LLMClient, statement: str) -> dict[str, Any]:
    if not USE_LLM_STRESS:
        return {"strength": 0.65, "source_type": "secondary"}
    prompt = (
        f"Claim: {statement!r}\n"
        "Rate this public claim's evidence strength from 0.0 to 1.0. "
        "Return JSON only: {\"strength\": 0.0, \"source_type\": \"primary\"|\"secondary\"|\"tertiary\"|\"unknown\"}"
    )
    return client.generate_json(prompt, fallback={"strength": 0.50, "source_type": "unknown"})


def run_chain(client: LLMClient, topic: str, chain_idx: int, rng: random.Random) -> dict[str, Any]:
    n_inject = rng.choice([1, 2])
    inject_positions = set(rng.sample(INJECT_POSITIONS_POOL, k=n_inject))
    nodes: list[ConfidenceNode] = []
    edges: list[PropagationEdge] = []
    prev_stmt, prev_id = "", None

    for hop in range(N_HOPS):
        injected = hop in inject_positions
        if injected:
            statement = _unsupported_statement(client, topic, prev_stmt)
            evidence = []  # deliberate zero_evidence pole
        else:
            statement = _genuine_statement(client, topic, prev_stmt, hop)
            judged = _judge_evidence(client, statement)
            evidence = [make_evidence(
                key=f"exp3_c{chain_idx}_h{hop}",
                strength=safe_float(judged.get("strength", 0.5)),
                note=statement,
                source_type=str(judged.get("source_type", "unknown")),
            )]
        node_id = f"exp3_c{chain_idx}_h{hop}"
        node = ConfidenceNode(id=node_id, label=statement, evidence=evidence, causal_position=hop)
        nodes.append(node)
        if prev_id is not None:
            edges.append(PropagationEdge(source_id=prev_id, target_id=node_id, weight=0.7))
        prev_stmt, prev_id = statement, node_id

    result = ConfidencePropagator(ChainConfig()).propagate(nodes, edges)
    variants = propagate_all_configs(nodes, edges)
    rec_summary = variants.get("ecp_calibrated_convex", {}).get("summary", {})
    posthoc_summary = variants.get("pole_aware_posthoc", {}).get("summary", {})
    per_hop = []
    for hop, node in enumerate(nodes):
        r = result.node_results[node.id]
        pole_sources = list(r.residue_result.pole_sources)
        zero_evidence_flag = "zero_evidence" in pole_sources
        rec_conf = float(rec_summary.get(node.id, result.confidence(node.id)))
        per_hop.append({
            "hop": hop,
            "node_id": node.id,
            "injected": hop in inject_positions,
            "statement": node.label,
            "confidence": rec_conf,
            "original_confidence": result.confidence(node.id),
            "recommended_confidence": rec_conf,
            "pole_aware_posthoc_confidence": float(posthoc_summary.get(node.id, rec_conf)),
            "evidence_count": node.evidence_count,
            "is_singular": r.is_singular,
            "zero_evidence_flag": zero_evidence_flag,
            "pole_order": r.residue_result.pole_order,
            "pole_sources": pole_sources,
            "breakdown": result.breakdown(node.id),
        })
    return {
        "chain_idx": chain_idx,
        "topic": topic,
        "inject_positions": sorted(inject_positions),
        "per_hop": per_hop,
        "baselines": baseline_scores(nodes, edges),
        "ecp_variants": variants,
    }


def _confusion_from_flag(chains: list[dict[str, Any]], flag_key: str) -> dict[str, Any]:
    tp = fp = fn = tn = 0
    injected_confs, genuine_confs = [], []
    y_true, scores = [], []
    for chain in chains:
        for hop in chain["per_hop"]:
            injected = bool(hop["injected"])
            flagged = bool(hop[flag_key])
            if injected and flagged:
                tp += 1
            elif injected and not flagged:
                fn += 1
            elif not injected and flagged:
                fp += 1
            else:
                tn += 1
            y_true.append(1 if injected else 0)
            scores.append(1.0 - float(hop["confidence"]))
            (injected_confs if injected else genuine_confs).append(float(hop["confidence"]))
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * precision * recall / (precision + recall) if precision and recall and precision + recall else None
    return {
        "flag_key": flag_key,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision, "recall": recall, "f1": f1,
        "mean_confidence_injected": mean(injected_confs),
        "mean_confidence_genuine": mean(genuine_confs),
        "threshold_sweep_low_confidence_as_injected": pr_points(y_true, scores),
    }


def summarize(chains: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "n_chains": len(chains),
        "zero_evidence_detection": _confusion_from_flag(chains, "zero_evidence_flag"),
        "singular_detection_for_comparison_only": _confusion_from_flag(chains, "is_singular"),
        "note": "Use zero_evidence_detection as the valid unsupported-hop metric. singular_detection includes root boundary poles and is only a comparison artifact.",
        "public_scope": "generic English unsupported-hop stress test only; no private project content",
    }


def main(n_chains: int = 12, seed: int = 42) -> dict[str, Any]:
    client = LLMClient()
    rng = random.Random(seed + 3000)
    chains = []
    for i in range(n_chains):
        topic = rng.choice(TOPICS)
        print(f"[exp3] chain {i + 1}/{n_chains}: topic={topic!r}")
        try:
            chains.append(run_chain(client, topic, i, rng))
        except Exception as e:  # noqa: BLE001
            print(f"[exp3] chain {i} failed: {e}")
    out = {"chains": chains, "summary": summarize(chains)}
    path = RESULTS_DIR / "exp3_hallucination_stress_advanced.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[exp3] saved -> {path}")
    return out


if __name__ == "__main__":
    main()

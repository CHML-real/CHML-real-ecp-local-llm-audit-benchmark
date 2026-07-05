from __future__ import annotations

from typing import Any

from ecp import ChainConfig, ConfidenceNode, ConfidencePropagator, EvidenceItem, PropagationEdge

from .metrics import clamp01


def make_evidence(key: str, strength: float, note: str = "", source_type: str = "secondary") -> EvidenceItem:
    """Create an EvidenceItem with safe clipping.

    Public deterministic benchmark evidence defaults to secondary. For LLM self-
    confidence, callers should explicitly pass source_type="unknown" so the
    report can distinguish model-internal confidence from external evidence.
    """
    try:
        return EvidenceItem(
            key=key,
            source_type=source_type,
            strength=max(0.01, min(1.0, float(strength))),
            note=note,
        )
    except Exception:
        return EvidenceItem(key=key, source_type="unknown", strength=0.5, note=note)


def ecp_configs() -> dict[str, ChainConfig]:
    """Config set used in every experiment.

    The original package default is deliberately preserved, but the benchmark
    now also includes calibrated convex presets because the default
    multiplicative mode can collapse to epsilon in QA-like settings.
    """
    return {
        "ecp_original_multiplicative": ChainConfig(),
        "ecp_original_convex": ChainConfig(combine_mode="convex", direct_weight=0.65, upstream_weight=0.35),
        "ecp_calibrated_convex": ChainConfig(
            combine_mode="convex",
            direct_weight=0.80,
            upstream_weight=0.20,
            residue_penalty_scale=0.10,
            laurent_correction_scale=0.05,
            damping=0.90,
        ),
        "ecp_soft_residue_convex": ChainConfig(
            combine_mode="convex",
            direct_weight=0.75,
            upstream_weight=0.25,
            residue_penalty_scale=0.25,
            laurent_correction_scale=0.10,
            damping=0.90,
        ),
        "ecp_no_residue_convex": ChainConfig(
            combine_mode="convex",
            direct_weight=0.80,
            upstream_weight=0.20,
            residue_penalty_scale=0.0,
            laurent_correction_scale=0.0,
            damping=0.90,
        ),
    }


def _variant_payload(result, nodes: list[ConfidenceNode]) -> dict[str, Any]:
    return {
        "summary": result.summary(),
        "singular_nodes": result.singular_nodes(),
        "double_pole_nodes": result.double_pole_nodes(),
        "breakdowns": {node.id: result.breakdown(node.id) for node in nodes},
        "pole_sources": {node.id: list(result.node_results[node.id].residue_result.pole_sources) for node in nodes},
        "final_confidence": result.confidence(nodes[-1].id) if nodes else None,
        "floor_fraction": (
            sum(1 for node in nodes if abs(result.confidence(node.id) - result.config.epsilon) < 1e-12) / len(nodes)
            if nodes else None
        ),
    }


def propagate_all_configs(nodes: list[ConfidenceNode], edges: list[PropagationEdge]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, config in ecp_configs().items():
        result = ConfidencePropagator(config).propagate(nodes, edges)
        out[name] = _variant_payload(result, nodes)
    out["pole_aware_posthoc"] = pole_aware_posthoc_score(nodes, edges)
    return out


def pole_aware_posthoc_score(
    nodes: list[ConfidenceNode],
    edges: list[PropagationEdge],
    *,
    direct_weight: float = 0.80,
    upstream_weight: float = 0.20,
    position_penalty: float = 0.03,
    zero_evidence_penalty: float = 0.35,
    damping: float = 0.90,
) -> dict[str, Any]:
    """Experiment-level pole-aware score without modifying the installed package.

    It is intentionally labelled posthoc: it uses the package's ladder/base
    diagnostics, then separates root-boundary penalty from zero-evidence
    penalty. This directly tests the improvement suggested by the code review.
    """
    cfg = ChainConfig(
        combine_mode="convex",
        direct_weight=direct_weight,
        upstream_weight=upstream_weight,
        residue_penalty_scale=0.0,
        laurent_correction_scale=0.0,
        damping=damping,
    )
    result = ConfidencePropagator(cfg).propagate(nodes, edges)
    scores: dict[str, float] = {}
    breakdowns: dict[str, Any] = {}
    for node in nodes:
        rr = result.node_results[node.id]
        base = rr.base_score
        ladder = rr.ladder_result.propagated_confidence
        total = max(direct_weight + upstream_weight, 1e-12)
        structural = (direct_weight * base + upstream_weight * ladder) / total
        pole_sources = list(rr.residue_result.pole_sources)
        penalty = 0.0
        if "position_boundary" in pole_sources:
            penalty += position_penalty
        if "zero_evidence" in pole_sources:
            penalty += zero_evidence_penalty
        score = cfg.clip(structural - penalty)
        scores[node.id] = score
        breakdowns[node.id] = {
            "base_score": base,
            "ladder_propagation": ladder,
            "structural": structural,
            "position_penalty_applied": position_penalty if "position_boundary" in pole_sources else 0.0,
            "zero_evidence_penalty_applied": zero_evidence_penalty if "zero_evidence" in pole_sources else 0.0,
            "confidence": score,
            "pole_sources": pole_sources,
            "evidence_count": node.evidence_count,
        }
    return {
        "summary": scores,
        "breakdowns": breakdowns,
        "final_confidence": scores[nodes[-1].id] if nodes else None,
        "floor_fraction": (sum(1 for v in scores.values() if abs(v - cfg.epsilon) < 1e-12) / len(scores)) if scores else None,
        "note": "Posthoc experiment-level pole-aware score; not part of upstream ecp 0.1.0 API.",
    }


def baseline_scores(nodes: list[ConfidenceNode], edges: list[PropagationEdge]) -> dict[str, float | None]:
    if not nodes:
        return {"self_confidence_final": None, "mean_evidence": None, "edge_product": None, "depth_decay_090": None}
    strengths = [ev.strength for node in nodes for ev in node.evidence]
    edge_product = 1.0
    for edge in edges:
        edge_product *= edge.weight
    depth = max(0, len(nodes) - 1)
    final_strength = nodes[-1].evidence[0].strength if nodes[-1].evidence else 0.0
    return {
        "self_confidence_final": clamp01(final_strength),
        "mean_evidence": clamp01(sum(strengths) / len(strengths)) if strengths else 0.0,
        "edge_product": clamp01(edge_product),
        "depth_decay_090": clamp01(final_strength * (0.90 ** depth)),
    }


def node_diagnostics(node: ConfidenceNode, result_obj) -> dict[str, Any]:
    r = result_obj.node_results[node.id]
    return {
        "node_id": node.id,
        "label": node.label,
        "causal_position": node.causal_position,
        "evidence_count": node.evidence_count,
        "base_score": node.base_score,
        "confidence": r.confidence,
        "is_singular": r.is_singular,
        "is_double_pole": r.is_double_pole,
        "pole_order": r.residue_result.pole_order,
        "pole_sources": list(r.residue_result.pole_sources),
        "breakdown": result_obj.breakdown(node.id),
    }

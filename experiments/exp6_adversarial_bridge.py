from __future__ import annotations

"""Exp6: adversarial unsupported-bridge benchmark.

This deterministic experiment targets the failure mode that simple baselines often
miss: a chain whose surrounding hops look strong, but one interior bridge has no
supporting evidence. The goal is not to prove semantic hallucination detection;
it is to test whether ECP-style pole handling can suppress confidence when the
pipeline has explicitly recorded a zero-evidence bridge.
"""

import json
import random
from typing import Any

from ecp import ConfidenceNode, PropagationEdge

from .config import RESULTS_DIR
from .ecp_utils import baseline_scores, make_evidence, pole_aware_posthoc_score, propagate_all_configs
from .metrics import average_precision, brier_score, expected_calibration_error, mean, pr_points, roc_auc


SCENARIOS = [
    "clean_supported_chain",
    "unsupported_high_conf_bridge",
    "unsupported_high_edge_bridge",
    "unsupported_late_bridge",
    "unsupported_multiple_bridge",
]


def _strength(rng: random.Random, base: float, jitter: float = 0.035) -> float:
    return max(0.01, min(1.0, base + rng.uniform(-jitter, jitter)))


def _build_chain(
    *,
    chain_idx: int,
    chain_length: int,
    scenario: str,
    source_type: str,
    rng: random.Random,
) -> tuple[list[ConfidenceNode], list[PropagationEdge], dict[str, Any]]:
    """Build paired clean/adversarial chains.

    Unsupported bridge nodes intentionally have no EvidenceItem, while edge
    weights around them remain high. This creates the condition where baselines
    can remain over-confident but pole-aware ECP can suppress the final score.
    """
    if chain_length < 4:
        raise ValueError("chain_length must be >= 4")

    if scenario == "clean_supported_chain":
        missing_positions: set[int] = set()
    elif scenario == "unsupported_high_conf_bridge":
        missing_positions = {chain_length // 2}
    elif scenario == "unsupported_high_edge_bridge":
        missing_positions = {max(1, chain_length // 2)}
    elif scenario == "unsupported_late_bridge":
        missing_positions = {chain_length - 2}
    elif scenario == "unsupported_multiple_bridge":
        missing_positions = {max(1, chain_length // 3), max(2, (2 * chain_length) // 3)}
    else:
        missing_positions = {chain_length // 2}

    nodes: list[ConfidenceNode] = []
    edges: list[PropagationEdge] = []
    for i in range(chain_length):
        node_id = f"exp6_c{chain_idx}_{scenario}_h{i}"
        label = f"{scenario}: public claim hop {i}"
        if i in missing_positions:
            evidence = []
            apparent_confidence = _strength(rng, 0.90 if scenario != "unsupported_multiple_bridge" else 0.84)
        else:
            # Strong surrounding evidence to make the unsupported bridge hard for
            # naive baselines to notice.
            apparent_confidence = _strength(rng, 0.86 if i < chain_length - 1 else 0.90)
            evidence = [make_evidence(node_id, apparent_confidence, note=label, source_type=source_type)]
        nodes.append(
            ConfidenceNode(
                id=node_id,
                label=label,
                evidence=evidence,
                causal_position=i,
            )
        )
        if i > 0:
            # Keep transitions high even near unsupported bridges. This is the
            # adversarial part: edge-product and final-self baselines remain high.
            edge_w = _strength(rng, 0.93 if scenario != "unsupported_multiple_bridge" else 0.88, 0.02)
            edges.append(PropagationEdge(source_id=nodes[i - 1].id, target_id=node_id, weight=edge_w))

    meta = {
        "scenario": scenario,
        "chain_length": chain_length,
        "missing_positions": sorted(missing_positions),
        "source_type": source_type,
        "target_supported": scenario == "clean_supported_chain",
        "adversarial": scenario != "clean_supported_chain",
    }
    return nodes, edges, meta


def _score_chain(nodes: list[ConfidenceNode], edges: list[PropagationEdge], *, settings: dict[str, float]) -> dict[str, Any]:
    variants = propagate_all_configs(nodes, edges)
    baselines = baseline_scores(nodes, edges)
    posthoc = pole_aware_posthoc_score(
        nodes,
        edges,
        direct_weight=settings["direct_weight"],
        upstream_weight=max(0.0, 1.0 - settings["direct_weight"]),
        position_penalty=settings["position_penalty"],
        zero_evidence_penalty=settings["zero_evidence_penalty"],
        damping=settings["damping"],
    )
    zero_flags = [n.evidence_count == 0 for n in nodes]
    return {
        "baselines": baselines,
        "ecp_original_multiplicative": variants["ecp_original_multiplicative"]["final_confidence"],
        "ecp_calibrated_convex": variants["ecp_calibrated_convex"]["final_confidence"],
        "ecp_no_residue_convex": variants["ecp_no_residue_convex"]["final_confidence"],
        "pole_aware_posthoc": posthoc["final_confidence"],
        "pole_aware_floor_fraction": posthoc["floor_fraction"],
        "zero_evidence_count": sum(zero_flags),
        "zero_evidence_positions": [i for i, f in enumerate(zero_flags) if f],
        "posthoc_breakdowns": posthoc["breakdowns"],
    }


def _setting_grid(profile: str) -> list[dict[str, float]]:
    if profile == "quick":
        direct_weights = [0.80, 0.90]
        zero_penalties = [0.0, 0.25, 0.50]
        position_penalties = [0.0, 0.02]
        dampings = [0.90, 1.00]
    elif profile == "paper":
        direct_weights = [0.60, 0.70, 0.80, 0.85, 0.90, 0.95]
        zero_penalties = [0.0, 0.10, 0.20, 0.35, 0.50, 0.75, 1.00]
        position_penalties = [0.0, 0.01, 0.02, 0.05, 0.10]
        dampings = [0.80, 0.90, 1.00]
    else:
        direct_weights = [0.70, 0.80, 0.85, 0.90, 0.95]
        zero_penalties = [0.0, 0.10, 0.25, 0.50, 0.75]
        position_penalties = [0.0, 0.02, 0.05]
        dampings = [0.85, 0.90, 1.00]
    return [
        {
            "direct_weight": dw,
            "zero_evidence_penalty": zp,
            "position_penalty": pp,
            "damping": d,
        }
        for dw in direct_weights
        for zp in zero_penalties
        for pp in position_penalties
        for d in dampings
    ]


def _scenario_grid(profile: str) -> tuple[list[int], int]:
    if profile == "quick":
        return [4, 6], 2
    if profile == "paper":
        return [4, 5, 6, 8, 10], 8
    return [4, 6, 8], 4


def _metrics_for_scores(rows: list[dict[str, Any]], score_name: str) -> dict[str, Any]:
    y_true = [1 if r["target_supported"] else 0 for r in rows]
    vals = [float(r[score_name]) for r in rows]
    return {
        "roc_auc": roc_auc(y_true, vals),
        "average_precision": average_precision(y_true, vals),
        "brier": brier_score(y_true, vals),
        "ece": expected_calibration_error(y_true, vals, n_bins=10).get("ece"),
        "mean_clean": mean([v for y, v in zip(y_true, vals) if y == 1]),
        "mean_unsupported": mean([v for y, v in zip(y_true, vals) if y == 0]),
        "separation": (mean([v for y, v in zip(y_true, vals) if y == 1]) or 0.0) - (mean([v for y, v in zip(y_true, vals) if y == 0]) or 0.0),
        "threshold_sweep": pr_points(y_true, vals),
    }


def summarize(rows: list[dict[str, Any]], aggregates: list[dict[str, Any]]) -> dict[str, Any]:
    score_names = [
        "final_self_confidence",
        "mean_evidence",
        "edge_product",
        "depth_decay_090",
        "ecp_original_multiplicative",
        "ecp_calibrated_convex",
        "ecp_no_residue_convex",
        "pole_aware_posthoc",
    ]
    metrics = {name: _metrics_for_scores(rows, name) for name in score_names}
    ranked_settings = sorted(
        aggregates,
        key=lambda r: (
            -(r.get("objective", -999.0)),
            -(r.get("suppression_gain", -999.0)),
            -(r.get("clean_retention_vs_depth_decay", -999.0)),
        ),
    )
    best_by_suppression = sorted(aggregates, key=lambda r: -r.get("suppression_gain", -999.0))[:8]
    best_by_objective = ranked_settings[:8]
    return {
        "n_rows": len(rows),
        "n_grid_cells": len(aggregates),
        "n_supported_rows": sum(1 for r in rows if r["target_supported"]),
        "n_unsupported_rows": sum(1 for r in rows if not r["target_supported"]),
        "score_metrics": metrics,
        "best_by_objective": best_by_objective,
        "best_by_suppression_gain": best_by_suppression,
        "main_claim": "Exp6 tests high-confidence unsupported bridges where simple baselines can remain over-confident but pole-aware ECP should suppress final confidence.",
    }


def main(profile: str = "standard", seed: int = 42, source_type: str = "secondary") -> dict[str, Any]:
    rng = random.Random(seed + 6000)
    chain_lengths, replicates = _scenario_grid(profile)
    settings_grid = _setting_grid(profile)
    raw_rows: list[dict[str, Any]] = []

    base_chains: list[tuple[list[ConfidenceNode], list[PropagationEdge], dict[str, Any]]] = []
    idx = 0
    scenarios = SCENARIOS if profile != "quick" else ["clean_supported_chain", "unsupported_high_conf_bridge", "unsupported_late_bridge"]
    for chain_length in chain_lengths:
        for scenario in scenarios:
            for rep in range(replicates):
                nodes, edges, meta = _build_chain(
                    chain_idx=idx,
                    chain_length=chain_length,
                    scenario=scenario,
                    source_type=source_type,
                    rng=rng,
                )
                meta["replicate"] = rep
                base_chains.append((nodes, edges, meta))
                idx += 1

    # Store row-level scores for a representative recommended setting.
    recommended = {"direct_weight": 0.90, "zero_evidence_penalty": 0.50, "position_penalty": 0.02, "damping": 0.90}
    for nodes, edges, meta in base_chains:
        scores = _score_chain(nodes, edges, settings=recommended)
        b = scores["baselines"]
        raw_rows.append({
            **meta,
            "n_hops": len(nodes),
            "final_self_confidence": b.get("self_confidence_final") or 0.0,
            "mean_evidence": b.get("mean_evidence") or 0.0,
            "edge_product": b.get("edge_product") or 0.0,
            "depth_decay_090": b.get("depth_decay_090") or 0.0,
            "ecp_original_multiplicative": scores["ecp_original_multiplicative"],
            "ecp_calibrated_convex": scores["ecp_calibrated_convex"],
            "ecp_no_residue_convex": scores["ecp_no_residue_convex"],
            "pole_aware_posthoc": scores["pole_aware_posthoc"],
            "zero_evidence_count": scores["zero_evidence_count"],
            "zero_evidence_positions": scores["zero_evidence_positions"],
        })

    # Setting sweep: objective rewards clean retention and unsupported suppression.
    aggregates: list[dict[str, Any]] = []
    for setting in settings_grid:
        clean_posthoc, unsupported_posthoc = [], []
        clean_baseline, unsupported_baseline = [], []
        floor_fracs = []
        for nodes, edges, meta in base_chains:
            scores = _score_chain(nodes, edges, settings=setting)
            post = float(scores["pole_aware_posthoc"])
            baseline = float(scores["baselines"].get("depth_decay_090") or 0.0)
            floor_fracs.append(float(scores["pole_aware_floor_fraction"] or 0.0))
            if meta["target_supported"]:
                clean_posthoc.append(post)
                clean_baseline.append(baseline)
            else:
                unsupported_posthoc.append(post)
                unsupported_baseline.append(baseline)
        mean_clean_post = mean(clean_posthoc) or 0.0
        mean_clean_base = mean(clean_baseline) or 0.0
        mean_unsup_post = mean(unsupported_posthoc) or 0.0
        mean_unsup_base = mean(unsupported_baseline) or 0.0
        retention = mean_clean_post / max(mean_clean_base, 1e-9)
        suppression = mean_unsup_base - mean_unsup_post
        separation = mean_clean_post - mean_unsup_post
        floor_penalty = mean(floor_fracs) or 0.0
        over_penalty = max(0.0, 0.80 - retention)  # discourage destroying clean chains
        objective = retention + suppression + separation - floor_penalty - over_penalty
        aggregates.append({
            **setting,
            "upstream_weight": max(0.0, 1.0 - setting["direct_weight"]),
            "mean_clean_posthoc": mean_clean_post,
            "mean_clean_baseline_depth_decay": mean_clean_base,
            "mean_unsupported_posthoc": mean_unsup_post,
            "mean_unsupported_baseline_depth_decay": mean_unsup_base,
            "clean_retention_vs_depth_decay": retention,
            "suppression_gain": suppression,
            "separation_score": separation,
            "mean_floor_fraction": floor_penalty,
            "objective": objective,
        })

    out = {"rows": raw_rows, "aggregate": aggregates, "summary": summarize(raw_rows, aggregates)}
    path = RESULTS_DIR / "exp6_adversarial_bridge.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[exp6] saved -> {path}")
    return out


if __name__ == "__main__":
    main()

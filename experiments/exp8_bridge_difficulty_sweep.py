from __future__ import annotations

"""Exp8: masked bridge difficulty sweep.

This maps when ECP becomes useful: how weak must an interior bridge be, and how
strong can surrounding evidence/edges be, before simple baselines fail?
"""

import json
import random
from typing import Any

from ecp import ConfidenceNode, PropagationEdge

from .config import RESULTS_DIR
from .ecp_utils import baseline_scores, make_evidence, pole_aware_posthoc_score, propagate_all_configs
from .metrics import mean


def _clip(x: float) -> float:
    return max(0.01, min(1.0, float(x)))


def _jitter(rng: random.Random, x: float, j: float = 0.015) -> float:
    return _clip(x + rng.uniform(-j, j))


def _chain(*, idx: int, bridge_strength: float, surrounding_strength: float, edge_weight: float, final_strength: float, rng: random.Random) -> tuple[list[ConfidenceNode], list[PropagationEdge], dict[str, Any]]:
    nodes: list[ConfidenceNode] = []
    edges: list[PropagationEdge] = []
    length = 5
    bridge_pos = 2
    for i in range(length):
        node_id = f"exp8_c{idx}_h{i}"
        if i == bridge_pos:
            if bridge_strength <= 0.0:
                evidence = []
            else:
                evidence = [make_evidence(node_id, _jitter(rng, bridge_strength), note="masked bridge evidence", source_type="secondary")]
        else:
            s = final_strength if i == length - 1 else surrounding_strength
            evidence = [make_evidence(node_id, _jitter(rng, s), note="surrounding evidence", source_type="secondary")]
        nodes.append(ConfidenceNode(id=node_id, label=f"Exp8 bridge difficulty hop {i}", evidence=evidence, causal_position=i))
        if i > 0:
            edges.append(PropagationEdge(source_id=nodes[i-1].id, target_id=node_id, weight=_jitter(rng, edge_weight, 0.01)))
    return nodes, edges, {
        "bridge_strength": bridge_strength,
        "surrounding_strength": surrounding_strength,
        "edge_weight": edge_weight,
        "final_strength": final_strength,
        "bridge_supported": bridge_strength > 0.0,
        "target_supported": bridge_strength >= 0.20,
    }


def main(profile: str = "standard", seed: int = 42) -> dict[str, Any]:
    rng = random.Random(seed + 8000)
    if profile == "quick":
        bridge_strengths = [0.0, 0.05, 0.20, 0.40]
        surroundings = [0.80, 0.95]
        edge_weights = [0.80, 0.95]
        finals = [0.90]
        reps = 2
    elif profile == "paper":
        bridge_strengths = [0.0, 0.02, 0.05, 0.10, 0.20, 0.30, 0.40, 0.60]
        surroundings = [0.60, 0.75, 0.85, 0.95]
        edge_weights = [0.60, 0.75, 0.85, 0.95]
        finals = [0.70, 0.85, 0.95]
        reps = 5
    else:
        bridge_strengths = [0.0, 0.05, 0.10, 0.20, 0.40]
        surroundings = [0.70, 0.85, 0.95]
        edge_weights = [0.70, 0.85, 0.95]
        finals = [0.85, 0.95]
        reps = 3
    rows: list[dict[str, Any]] = []
    idx = 0
    for bs in bridge_strengths:
        for ss in surroundings:
            for ew in edge_weights:
                for fs in finals:
                    for rep in range(reps):
                        nodes, edges, meta = _chain(idx=idx, bridge_strength=bs, surrounding_strength=ss, edge_weight=ew, final_strength=fs, rng=rng)
                        variants = propagate_all_configs(nodes, edges)
                        bases = baseline_scores(nodes, edges)
                        post = pole_aware_posthoc_score(nodes, edges, direct_weight=0.80, upstream_weight=0.20, zero_evidence_penalty=0.50 if bs <= 0.0 else 0.0, position_penalty=0.0, damping=0.90)
                        row = {
                            **meta,
                            "replicate": rep,
                            "mean_evidence": float(bases.get("mean_evidence") or 0.0),
                            "edge_product": float(bases.get("edge_product") or 0.0),
                            "depth_decay_090": float(bases.get("depth_decay_090") or 0.0),
                            "ecp_no_residue_convex": float(variants["ecp_no_residue_convex"]["final_confidence"]),
                            "ecp_calibrated_convex": float(variants["ecp_calibrated_convex"]["final_confidence"]),
                            "pole_aware_posthoc": float(post["final_confidence"]),
                        }
                        row["suppression_vs_mean_evidence"] = row["mean_evidence"] - row["pole_aware_posthoc"]
                        row["suppression_vs_depth_decay"] = row["depth_decay_090"] - row["pole_aware_posthoc"]
                        rows.append(row)
                        idx += 1
    aggregate: list[dict[str, Any]] = []
    keys = sorted({(r["bridge_strength"], r["surrounding_strength"], r["edge_weight"]) for r in rows})
    for bs, ss, ew in keys:
        group = [r for r in rows if r["bridge_strength"] == bs and r["surrounding_strength"] == ss and r["edge_weight"] == ew]
        aggregate.append({
            "bridge_strength": bs,
            "surrounding_strength": ss,
            "edge_weight": ew,
            "mean_ecp": mean([r["pole_aware_posthoc"] for r in group]),
            "mean_mean_evidence": mean([r["mean_evidence"] for r in group]),
            "mean_depth_decay": mean([r["depth_decay_090"] for r in group]),
            "mean_suppression_vs_mean_evidence": mean([r["suppression_vs_mean_evidence"] for r in group]),
            "mean_suppression_vs_depth_decay": mean([r["suppression_vs_depth_decay"] for r in group]),
            "n": len(group),
        })
    summary = {
        "n_rows": len(rows),
        "n_grid_cells": len(aggregate),
        "max_suppression_vs_mean_evidence": max(aggregate, key=lambda r: r.get("mean_suppression_vs_mean_evidence") or -999) if aggregate else None,
        "min_bridge_strength_where_ecp_recovers": min([r["bridge_strength"] for r in aggregate if (r.get("mean_ecp") or 0.0) >= 0.25], default=None),
        "main_question": "At which bridge-evidence strength and surrounding-confidence regime does ECP diverge from naive baselines?",
    }
    out = {"rows": rows, "aggregate": aggregate, "summary": summary}
    path = RESULTS_DIR / "exp8_bridge_difficulty_sweep.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[exp8] saved -> {path}")
    return out


if __name__ == "__main__":
    main()

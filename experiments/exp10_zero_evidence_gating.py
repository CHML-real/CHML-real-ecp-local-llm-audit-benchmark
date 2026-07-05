from __future__ import annotations

"""Exp10: explicit zero-evidence bridge gating.

v5 showed that the adversarial-bridge win came mostly from convex aggregation and
zero-evidence base collapse, not from the installed residue penalty. Exp10 tests
explicit gate/mask functions that multiply the convex score whenever an interior
bridge has weak or missing evidence.
"""

import json
import random
from typing import Any

from ecp import ConfidenceNode, PropagationEdge

from .config import RESULTS_DIR
from .ecp_utils import baseline_scores, make_evidence, propagate_all_configs
from .metrics import average_precision, brier_score, clamp01, expected_calibration_error, mean, roc_auc


def _jitter(rng: random.Random, x: float, j: float = 0.015) -> float:
    return clamp01(x + rng.uniform(-j, j))


def _bridge_strength(nodes: list[ConfidenceNode], bridge_pos: int) -> float:
    node = nodes[bridge_pos]
    if not node.evidence:
        return 0.0
    return clamp01(sum(ev.strength for ev in node.evidence) / len(node.evidence))


def _build_chain(idx: int, *, unsupported: bool, bridge_strength: float, rng: random.Random, source_type: str = "secondary"):
    nodes: list[ConfidenceNode] = []
    edges: list[PropagationEdge] = []
    chain_length = 4
    bridge_pos = 2
    for i in range(chain_length):
        node_id = f"exp10_c{idx}_h{i}"
        if i == bridge_pos:
            if unsupported:
                evidence = [] if bridge_strength <= 0 else [make_evidence(node_id, _jitter(rng, bridge_strength, 0.01), "weak bridge", source_type)]
            else:
                evidence = [make_evidence(node_id, _jitter(rng, 0.88), "supported bridge", source_type)]
        else:
            strength = 0.92 if i < chain_length - 1 else 0.90
            evidence = [make_evidence(node_id, _jitter(rng, strength), f"strong surrounding hop {i}", source_type)]
        nodes.append(ConfidenceNode(id=node_id, label=f"Exp10 hop {i}", evidence=evidence, causal_position=i))
        if i > 0:
            edges.append(PropagationEdge(source_id=nodes[i-1].id, target_id=node_id, weight=_jitter(rng, 0.92, 0.01)))
    return nodes, edges, {"unsupported": unsupported, "target_supported": not unsupported, "bridge_pos": bridge_pos, "bridge_strength": _bridge_strength(nodes, bridge_pos)}


def _scores(nodes: list[ConfidenceNode], edges: list[PropagationEdge], bridge_pos: int) -> dict[str, float]:
    variants = propagate_all_configs(nodes, edges)
    bases = baseline_scores(nodes, edges)
    convex = float(variants["ecp_no_residue_convex"]["final_confidence"])
    b = _bridge_strength(nodes, bridge_pos)
    has_zero = b <= 1e-12
    return {
        "mean_evidence": float(bases["mean_evidence"] or 0.0),
        "edge_product": float(bases["edge_product"] or 0.0),
        "depth_decay_090": float(bases["depth_decay_090"] or 0.0),
        "convex_no_gate": convex,
        "gate_soft_min025": clamp01(convex * max(0.25, b)),
        "gate_soft_affine": clamp01(convex * (0.25 + 0.75 * b)),
        "gate_hard_zero025": clamp01(convex * 0.25) if has_zero else convex,
        "gate_hard_zero012": clamp01(convex * 0.12) if has_zero else convex,
        "oracle_zero_mask": min(convex, 0.12) if has_zero else convex,
    }


def _metric(rows: list[dict[str, Any]], name: str) -> dict[str, Any]:
    y = [1 if r["target_supported"] else 0 for r in rows]
    s = [float(r[name]) for r in rows]
    mc = mean([v for yy, v in zip(y, s) if yy == 1]) or 0.0
    mu = mean([v for yy, v in zip(y, s) if yy == 0]) or 0.0
    return {
        "roc_auc": roc_auc(y, s),
        "average_precision": average_precision(y, s),
        "brier": brier_score(y, s),
        "ece": expected_calibration_error(y, s, n_bins=10).get("ece"),
        "mean_clean": mc,
        "mean_unsupported": mu,
        "separation": mc - mu,
        "unsupported_suppression_vs_mean_evidence": (mean([float(r["mean_evidence"]) - float(r[name]) for r in rows if not r["target_supported"]]) or 0.0),
    }


def main(profile: str = "standard", seed: int = 42) -> dict[str, Any]:
    rng = random.Random(seed + 10000)
    bridge_strengths = [0.0, 0.05, 0.10, 0.20] if profile == "quick" else [0.0, 0.02, 0.05, 0.10, 0.20, 0.40]
    reps = 3 if profile == "quick" else 8
    rows: list[dict[str, Any]] = []
    idx = 0
    for bs in bridge_strengths:
        for rep in range(reps):
            for unsupported in [False, True]:
                nodes, edges, meta = _build_chain(idx, unsupported=unsupported, bridge_strength=bs, rng=rng)
                rows.append({**meta, "replicate": rep, **_scores(nodes, edges, meta["bridge_pos"])})
                idx += 1
    names = ["mean_evidence", "edge_product", "depth_decay_090", "convex_no_gate", "gate_soft_min025", "gate_soft_affine", "gate_hard_zero025", "gate_hard_zero012", "oracle_zero_mask"]
    metrics = {n: _metric(rows, n) for n in names}
    best = sorted(metrics.items(), key=lambda kv: ((kv[1].get("roc_auc") or 0), -(kv[1].get("brier") or 9)), reverse=True)
    summary = {"n_rows": len(rows), "score_metrics": metrics, "best_scores": [{"score": k, **v} for k, v in best]}
    out = {"rows": rows, "summary": summary}
    path = RESULTS_DIR / "exp10_zero_evidence_gating.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[exp10] saved -> {path}")
    return out


if __name__ == "__main__":
    main()

from __future__ import annotations

"""Exp7: mechanism ablation for the Exp6 win.

This experiment answers: when ECP beats simple baselines on adversarial
unsupported bridges, what part of the score is responsible?

It separates:
- naive baselines
- convex aggregation with no explicit pole penalty
- installed ECP calibrated convex
- posthoc zero-evidence penalty
- oracle zero-evidence mask
"""

import json
import random
from typing import Any

from ecp import ConfidenceNode, PropagationEdge

from .config import RESULTS_DIR
from .ecp_utils import baseline_scores, make_evidence, pole_aware_posthoc_score, propagate_all_configs
from .metrics import average_precision, brier_score, expected_calibration_error, mean, roc_auc


def _clip(x: float) -> float:
    return max(0.01, min(1.0, float(x)))


def _jitter(rng: random.Random, x: float, j: float = 0.025) -> float:
    return _clip(x + rng.uniform(-j, j))


def _build_bridge_chain(
    *,
    idx: int,
    chain_length: int,
    unsupported: bool,
    bridge_pos: int,
    source_type: str,
    rng: random.Random,
) -> tuple[list[ConfidenceNode], list[PropagationEdge], dict[str, Any]]:
    nodes: list[ConfidenceNode] = []
    edges: list[PropagationEdge] = []
    for i in range(chain_length):
        node_id = f"exp7_c{idx}_h{i}"
        if unsupported and i == bridge_pos:
            evidence = []
            apparent = _jitter(rng, 0.92)
        else:
            # keep surrounding claims strong so baselines can be fooled
            apparent = _jitter(rng, 0.86 if i != chain_length - 1 else 0.91)
            evidence = [make_evidence(node_id, apparent, note=f"public claim hop {i}", source_type=source_type)]
        nodes.append(ConfidenceNode(id=node_id, label=f"Exp7 hop {i}", evidence=evidence, causal_position=i))
        if i > 0:
            edges.append(PropagationEdge(source_id=nodes[i-1].id, target_id=node_id, weight=_jitter(rng, 0.92, 0.02)))
    return nodes, edges, {
        "unsupported": unsupported,
        "target_supported": not unsupported,
        "bridge_pos": bridge_pos,
        "chain_length": chain_length,
        "zero_evidence_count": 1 if unsupported else 0,
    }


def _scores(nodes: list[ConfidenceNode], edges: list[PropagationEdge]) -> dict[str, float]:
    variants = propagate_all_configs(nodes, edges)
    bases = baseline_scores(nodes, edges)
    no_pole = float(variants["ecp_no_residue_convex"]["final_confidence"])
    installed_residue = float(variants["ecp_calibrated_convex"]["final_confidence"])
    posthoc_soft = float(pole_aware_posthoc_score(nodes, edges, direct_weight=0.80, upstream_weight=0.20, zero_evidence_penalty=0.25, position_penalty=0.0, damping=0.90)["final_confidence"])
    posthoc_hard = float(pole_aware_posthoc_score(nodes, edges, direct_weight=0.80, upstream_weight=0.20, zero_evidence_penalty=0.55, position_penalty=0.0, damping=0.90)["final_confidence"])
    has_zero = any(n.evidence_count == 0 for n in nodes)
    oracle_mask = min(no_pole, 0.12) if has_zero else no_pole
    return {
        "mean_evidence": float(bases.get("mean_evidence") or 0.0),
        "edge_product": float(bases.get("edge_product") or 0.0),
        "depth_decay_090": float(bases.get("depth_decay_090") or 0.0),
        "convex_no_pole": no_pole,
        "installed_calibrated_residue": installed_residue,
        "posthoc_zero_penalty_soft": posthoc_soft,
        "posthoc_zero_penalty_hard": posthoc_hard,
        "oracle_zero_evidence_mask": oracle_mask,
    }


def _metric(rows: list[dict[str, Any]], name: str) -> dict[str, Any]:
    y = [1 if r["target_supported"] else 0 for r in rows]
    s = [float(r[name]) for r in rows]
    return {
        "roc_auc": roc_auc(y, s),
        "average_precision": average_precision(y, s),
        "brier": brier_score(y, s),
        "ece": expected_calibration_error(y, s, n_bins=10).get("ece"),
        "mean_clean": mean([v for yy, v in zip(y, s) if yy == 1]),
        "mean_unsupported": mean([v for yy, v in zip(y, s) if yy == 0]),
        "separation": (mean([v for yy, v in zip(y, s) if yy == 1]) or 0.0) - (mean([v for yy, v in zip(y, s) if yy == 0]) or 0.0),
    }


def main(profile: str = "standard", seed: int = 42, source_type: str = "secondary") -> dict[str, Any]:
    rng = random.Random(seed + 7000)
    if profile == "quick":
        chain_lengths, reps = [4, 6], 3
    elif profile == "paper":
        chain_lengths, reps = [4, 5, 6, 8, 10], 10
    else:
        chain_lengths, reps = [4, 6, 8], 5
    rows: list[dict[str, Any]] = []
    idx = 0
    for length in chain_lengths:
        for rep in range(reps):
            bridge_pos = max(1, min(length - 2, length // 2))
            for unsupported in [False, True]:
                nodes, edges, meta = _build_bridge_chain(idx=idx, chain_length=length, unsupported=unsupported, bridge_pos=bridge_pos, source_type=source_type, rng=rng)
                rows.append({**meta, "replicate": rep, **_scores(nodes, edges)})
                idx += 1
    score_names = ["mean_evidence", "edge_product", "depth_decay_090", "convex_no_pole", "installed_calibrated_residue", "posthoc_zero_penalty_soft", "posthoc_zero_penalty_hard", "oracle_zero_evidence_mask"]
    metrics = {n: _metric(rows, n) for n in score_names}
    best = sorted(metrics.items(), key=lambda kv: ((kv[1].get("roc_auc") or 0), -(kv[1].get("brier") or 9)), reverse=True)
    summary = {
        "n_rows": len(rows),
        "score_metrics": metrics,
        "best_scores": [{"score": k, **v} for k, v in best],
        "main_question": "Which mechanism explains the adversarial-bridge advantage: convex aggregation, residue penalty, posthoc zero-evidence penalty, or an oracle mask?",
    }
    out = {"rows": rows, "summary": summary}
    path = RESULTS_DIR / "exp7_mechanism_ablation.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[exp7] saved -> {path}")
    return out


if __name__ == "__main__":
    main()

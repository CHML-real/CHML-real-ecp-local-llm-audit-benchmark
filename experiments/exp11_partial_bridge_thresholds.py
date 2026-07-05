from __future__ import annotations

"""Exp11: partial bridge evidence threshold sweep.

This tests when a bridge should be treated as an evidence gap. The main question
is whether explicit gating helps only at zero evidence or also at weak partial
evidence such as 0.05-0.20.
"""

import json
import random
from typing import Any

from ecp import ConfidenceNode, PropagationEdge

from .config import RESULTS_DIR
from .ecp_utils import baseline_scores, make_evidence, propagate_all_configs
from .metrics import average_precision, brier_score, clamp01, expected_calibration_error, mean, roc_auc


def _jitter(rng: random.Random, x: float, j: float = 0.012) -> float:
    return clamp01(x + rng.uniform(-j, j))


def _build(idx: int, *, bridge_strength: float, threshold: float, rng: random.Random):
    unsupported = bridge_strength < threshold
    nodes: list[ConfidenceNode] = []
    edges: list[PropagationEdge] = []
    for i in range(5):
        node_id = f"exp11_c{idx}_h{i}"
        if i == 2:
            evidence = [] if bridge_strength <= 0 else [make_evidence(node_id, _jitter(rng, bridge_strength), "partial bridge evidence", "secondary")]
        else:
            evidence = [make_evidence(node_id, _jitter(rng, 0.92 if i < 4 else 0.90), "strong context", "secondary")]
        nodes.append(ConfidenceNode(id=node_id, label=f"Exp11 hop {i}", evidence=evidence, causal_position=i))
        if i > 0:
            edges.append(PropagationEdge(source_id=nodes[i-1].id, target_id=node_id, weight=_jitter(rng, 0.93)))
    return nodes, edges, {"bridge_strength": bridge_strength, "threshold": threshold, "target_supported": not unsupported, "unsupported": unsupported}


def _score(nodes, edges, bridge_strength: float, threshold: float) -> dict[str, float]:
    variants = propagate_all_configs(nodes, edges)
    bases = baseline_scores(nodes, edges)
    convex = float(variants["ecp_no_residue_convex"]["final_confidence"])
    below = bridge_strength < threshold
    gate = 0.20 if bridge_strength <= 0 else max(0.20, min(1.0, bridge_strength / max(threshold, 1e-6)))
    return {
        "mean_evidence": float(bases["mean_evidence"] or 0.0),
        "depth_decay_090": float(bases["depth_decay_090"] or 0.0),
        "convex_no_gate": convex,
        "threshold_gate": clamp01(convex * gate) if below else convex,
        "smooth_bridge_gate": clamp01(convex * (0.20 + 0.80 * min(1.0, bridge_strength / max(threshold, 1e-6)))),
    }


def _metric(rows: list[dict[str, Any]], name: str) -> dict[str, Any]:
    y = [1 if r["target_supported"] else 0 for r in rows]
    s = [float(r[name]) for r in rows]
    mc = mean([v for yy, v in zip(y, s) if yy == 1]) or 0.0
    mu = mean([v for yy, v in zip(y, s) if yy == 0]) or 0.0
    return {"roc_auc": roc_auc(y, s), "average_precision": average_precision(y, s), "brier": brier_score(y, s), "ece": expected_calibration_error(y, s).get("ece"), "mean_clean": mc, "mean_unsupported": mu, "separation": mc - mu}


def main(profile: str = "standard", seed: int = 42) -> dict[str, Any]:
    rng = random.Random(seed + 11000)
    strengths = [0.0, 0.03, 0.08, 0.15, 0.30, 0.60]
    thresholds = [0.05, 0.10, 0.20, 0.30]
    reps = 2 if profile == "quick" else 6
    rows = []
    idx = 0
    for th in thresholds:
        for bs in strengths:
            for rep in range(reps):
                nodes, edges, meta = _build(idx, bridge_strength=bs, threshold=th, rng=rng)
                rows.append({**meta, "replicate": rep, **_score(nodes, edges, bs, th)})
                idx += 1
    names = ["mean_evidence", "depth_decay_090", "convex_no_gate", "threshold_gate", "smooth_bridge_gate"]
    metrics = {n: _metric(rows, n) for n in names}
    best_thresholds = []
    for th in thresholds:
        sub = [r for r in rows if abs(float(r["threshold"]) - th) < 1e-9]
        mm = {n: _metric(sub, n) for n in names}
        best = sorted(mm.items(), key=lambda kv: ((kv[1].get("roc_auc") or 0), -(kv[1].get("brier") or 9)), reverse=True)[0]
        best_thresholds.append({"threshold": th, "best_score": best[0], **best[1]})
    summary = {"n_rows": len(rows), "score_metrics": metrics, "best_by_threshold": best_thresholds}
    out = {"rows": rows, "summary": summary}
    path = RESULTS_DIR / "exp11_partial_bridge_thresholds.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[exp11] saved -> {path}")
    return out

if __name__ == "__main__":
    main()

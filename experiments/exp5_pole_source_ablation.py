from __future__ import annotations

import json
import random
from typing import Any

from ecp import ConfidenceNode, EvidenceItem, PropagationEdge

from .config import RESULTS_DIR
from .ecp_utils import baseline_scores, pole_aware_posthoc_score

CHAIN_LENGTHS_QUICK = [4, 6, 8]
CHAIN_LENGTHS_ADVANCED = [4, 6, 8, 10, 12]
DROP_RATES_QUICK = [0.0, 0.2, 0.4, 0.6]
DROP_RATES_ADVANCED = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
DIRECT_WEIGHTS = [0.50, 0.65, 0.80, 0.90]
ZERO_EVIDENCE_PENALTIES = [0.0, 0.10, 0.20, 0.35, 0.50]
POSITION_PENALTIES = [0.0, 0.02, 0.05]
DAMPING_VALUES = [0.80, 0.90, 1.0]


def _build_chain(chain_length: int, drop_rate: float, seed: int) -> tuple[list[ConfidenceNode], list[PropagationEdge], list[int]]:
    rng = random.Random(seed)
    nodes: list[ConfidenceNode] = []
    edges: list[PropagationEdge] = []
    dropped: list[int] = []
    for hop in range(chain_length):
        drop = hop > 0 and rng.random() < drop_rate
        evidence = []
        if drop:
            dropped.append(hop)
        else:
            strength = max(0.38, 0.84 - 0.02 * hop - 0.04 * rng.random())
            evidence = [EvidenceItem(
                key=f"ablate_s{seed}_h{hop}",
                source_type="secondary",
                strength=strength,
                note=f"Controlled evidence for ablation hop {hop}.",
            )]
        node = ConfidenceNode(
            id=f"ablate_s{seed}_h{hop}",
            label=f"Ablation public claim depth {hop}",
            evidence=evidence,
            causal_position=hop,
        )
        nodes.append(node)
        if hop > 0:
            edge_weight = max(0.40, 0.88 - 0.02 * hop - 0.02 * rng.random())
            edges.append(PropagationEdge(source_id=nodes[hop - 1].id, target_id=node.id, weight=edge_weight))
    return nodes, edges, dropped


def _run_one(chain_length: int, drop_rate: float, direct_weight: float, zero_penalty: float, position_penalty: float, damping: float, replicate: int, seed: int) -> dict[str, Any]:
    nodes, edges, dropped = _build_chain(chain_length, drop_rate, seed + 100000 * replicate + chain_length * 181 + int(drop_rate * 1000))
    score = pole_aware_posthoc_score(
        nodes,
        edges,
        direct_weight=direct_weight,
        upstream_weight=1.0 - direct_weight,
        position_penalty=position_penalty,
        zero_evidence_penalty=zero_penalty,
        damping=damping,
    )
    confs = list(score["summary"].values())
    baseline = baseline_scores(nodes, edges)
    final = float(score["final_confidence"])
    base_final = float(baseline.get("depth_decay_090") or 0.0)
    supported = len(dropped) == 0
    return {
        "chain_length": chain_length,
        "drop_rate": drop_rate,
        "direct_weight": direct_weight,
        "upstream_weight": 1.0 - direct_weight,
        "zero_evidence_penalty": zero_penalty,
        "position_penalty": position_penalty,
        "damping": damping,
        "replicate": replicate,
        "missing_count": len(dropped),
        "supported": supported,
        "final_confidence": final,
        "mean_confidence": sum(confs) / len(confs),
        "floor_fraction": sum(1 for c in confs if abs(c - 0.01) < 1e-12) / len(confs),
        "baseline_depth_decay_090": base_final,
        "retention_vs_baseline": final / base_final if base_final > 1e-12 else None,
        "penalty_gain_vs_baseline": base_final - final,
    }


def _aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    keys = ["chain_length", "drop_rate", "direct_weight", "zero_evidence_penalty", "position_penalty", "damping"]
    buckets: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        buckets.setdefault(tuple(row[k] for k in keys), []).append(row)
    out: list[dict[str, Any]] = []
    for key, vals in sorted(buckets.items()):
        rec = dict(zip(keys, key))
        for metric in ["final_confidence", "mean_confidence", "floor_fraction", "baseline_depth_decay_090", "retention_vs_baseline", "penalty_gain_vs_baseline", "missing_count"]:
            xs = [float(v[metric]) for v in vals if v.get(metric) is not None]
            rec[f"mean_{metric}"] = sum(xs) / len(xs) if xs else None
        supported_vals = [v for v in vals if v.get("supported")]
        unsupported_vals = [v for v in vals if not v.get("supported")]
        rec["mean_supported_confidence"] = sum(v["final_confidence"] for v in supported_vals) / len(supported_vals) if supported_vals else None
        rec["mean_unsupported_confidence"] = sum(v["final_confidence"] for v in unsupported_vals) / len(unsupported_vals) if unsupported_vals else None
        if rec["mean_supported_confidence"] is not None and rec["mean_unsupported_confidence"] is not None:
            rec["separation_score"] = rec["mean_supported_confidence"] - rec["mean_unsupported_confidence"]
        else:
            rec["separation_score"] = None
        # Balanced objective: retain supported confidence but penalize unsupported chains.
        retention = rec.get("mean_retention_vs_baseline") or 0.0
        separation = rec.get("separation_score") or 0.0
        floor_penalty = rec.get("mean_floor_fraction") or 0.0
        rec["balanced_objective"] = retention + separation - 0.5 * floor_penalty
        rec["n_replicates"] = len(vals)
        out.append(rec)
    return out


def summarize(agg: list[dict[str, Any]]) -> dict[str, Any]:
    def top(metric: str, reverse: bool = True, k: int = 5):
        rows = [r for r in agg if r.get(metric) is not None]
        return sorted(rows, key=lambda r: r[metric], reverse=reverse)[:k]
    return {
        "n_grid_cells": len(agg),
        "best_balanced_settings": top("balanced_objective", True, 8),
        "best_separation_settings": top("separation_score", True, 8),
        "best_retention_settings": top("mean_retention_vs_baseline", True, 8),
        "interpretation": "Exp5 separates position-boundary penalty from zero-evidence penalty and searches for settings that retain clean-chain confidence while lowering unsupported-chain confidence.",
    }


def main(profile: str = "quick", seed: int = 42, replicates: int | None = None) -> dict[str, Any]:
    quick = profile == "quick"
    chain_lengths = CHAIN_LENGTHS_QUICK if quick else CHAIN_LENGTHS_ADVANCED
    drop_rates = DROP_RATES_QUICK if quick else DROP_RATES_ADVANCED
    reps = replicates if replicates is not None else (2 if quick else 4)
    rows: list[dict[str, Any]] = []
    total = len(chain_lengths) * len(drop_rates) * len(DIRECT_WEIGHTS) * len(ZERO_EVIDENCE_PENALTIES) * len(POSITION_PENALTIES) * len(DAMPING_VALUES) * reps
    i = 0
    for chain_length in chain_lengths:
        for drop_rate in drop_rates:
            for direct_weight in DIRECT_WEIGHTS:
                for zero_penalty in ZERO_EVIDENCE_PENALTIES:
                    for position_penalty in POSITION_PENALTIES:
                        for damping in DAMPING_VALUES:
                            for rep in range(reps):
                                i += 1
                                if i == 1 or i % 200 == 0:
                                    print(f"[exp5] ablation {i}/{total}")
                                rows.append(_run_one(chain_length, drop_rate, direct_weight, zero_penalty, position_penalty, damping, rep, seed))
    agg = _aggregate(rows)
    out = {"rows": rows, "aggregate": agg, "summary": summarize(agg)}
    path = RESULTS_DIR / "exp5_pole_source_ablation.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[exp5] saved -> {path}")
    return out


if __name__ == "__main__":
    main()

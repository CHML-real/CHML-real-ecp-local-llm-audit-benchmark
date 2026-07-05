from __future__ import annotations

import json
import random
from typing import Any

from ecp import ChainConfig, ConfidenceNode, ConfidencePropagator, EvidenceItem, PropagationEdge

from .config import RESULTS_DIR
from .ecp_utils import baseline_scores, pole_aware_posthoc_score


CHAIN_LENGTHS_QUICK = [3, 4, 6, 8]
CHAIN_LENGTHS_ADVANCED = [3, 4, 5, 6, 7, 8, 10, 12]
DROP_RATES_QUICK = [0.0, 0.15, 0.30, 0.50]
DROP_RATES_ADVANCED = [0.0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.65]
PENALTY_SCALES = [0.0, 0.10, 0.25, 0.50, 1.0]
DAMPING_VALUES = [0.70, 0.80, 0.90, 1.0]
COMBINE_MODES = ["multiplicative", "convex"]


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
            # Controlled public simulated evidence. Strong enough to reveal whether
            # ECP collapses because of configuration rather than lack of evidence.
            strength = max(0.35, 0.82 - 0.025 * hop - 0.03 * rng.random())
            evidence = [EvidenceItem(
                key=f"sweep_s{seed}_h{hop}",
                source_type="secondary",
                strength=strength,
                note=f"Controlled public evidence item at hop {hop}.",
            )]
        node = ConfidenceNode(
            id=f"sweep_s{seed}_h{hop}",
            label=f"Controlled public multi-hop claim at depth {hop}",
            evidence=evidence,
            causal_position=hop,
        )
        nodes.append(node)
        if hop > 0:
            edge_weight = max(0.35, 0.86 - 0.025 * hop - 0.02 * rng.random())
            edges.append(PropagationEdge(source_id=nodes[hop-1].id, target_id=node.id, weight=edge_weight))
    return nodes, edges, dropped


def _run_one(
    chain_length: int,
    drop_rate: float,
    residue_penalty_scale: float,
    damping: float,
    combine_mode: str,
    replicate: int,
    seed: int,
) -> dict[str, Any]:
    nodes, edges, dropped = _build_chain(chain_length, drop_rate, seed + 100000 * replicate + chain_length * 97)
    if combine_mode == "convex":
        cfg = ChainConfig(
            combine_mode="convex",
            direct_weight=0.80,
            upstream_weight=0.20,
            residue_penalty_scale=residue_penalty_scale,
            laurent_correction_scale=0.05,
            damping=damping,
        )
    else:
        cfg = ChainConfig(
            combine_mode="multiplicative",
            residue_penalty_scale=residue_penalty_scale,
            laurent_correction_scale=0.05,
            damping=damping,
        )
    result = ConfidencePropagator(cfg).propagate(nodes, edges)
    confs = [result.confidence(node.id) for node in nodes]
    baselines = baseline_scores(nodes, edges)
    posthoc = pole_aware_posthoc_score(nodes, edges, damping=damping)
    floor_fraction = sum(1 for c in confs if abs(c - cfg.epsilon) < 1e-12) / len(confs)
    return {
        "chain_length": chain_length,
        "drop_rate": drop_rate,
        "residue_penalty_scale": residue_penalty_scale,
        "damping": damping,
        "combine_mode": combine_mode,
        "replicate": replicate,
        "missing_count": len(dropped),
        "final_confidence": confs[-1],
        "mean_confidence": sum(confs) / len(confs),
        "min_confidence": min(confs),
        "floor_fraction": floor_fraction,
        "baseline_depth_decay_090": baselines.get("depth_decay_090") or 0.0,
        "baseline_edge_product": baselines.get("edge_product") or 0.0,
        "ecp_minus_depth_decay": confs[-1] - float(baselines.get("depth_decay_090") or 0.0),
        "posthoc_final_confidence": posthoc.get("final_confidence"),
        "posthoc_floor_fraction": posthoc.get("floor_fraction"),
    }


def _aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    buckets: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    keys = ["chain_length", "drop_rate", "residue_penalty_scale", "damping", "combine_mode"]
    for row in rows:
        buckets.setdefault(tuple(row[k] for k in keys), []).append(row)
    out = []
    for key, vals in sorted(buckets.items()):
        rec = dict(zip(keys, key))
        for metric in [
            "final_confidence", "mean_confidence", "min_confidence", "floor_fraction",
            "baseline_depth_decay_090", "baseline_edge_product", "ecp_minus_depth_decay",
            "posthoc_final_confidence", "posthoc_floor_fraction",
        ]:
            xs = [float(v[metric]) for v in vals if v.get(metric) is not None]
            rec[f"mean_{metric}"] = sum(xs) / len(xs) if xs else None
        rec["mean_missing_count"] = sum(int(v["missing_count"]) for v in vals) / len(vals)
        rec["n_replicates"] = len(vals)
        out.append(rec)
    return out


def summarize(agg: list[dict[str, Any]]) -> dict[str, Any]:
    def best_for(mode: str, metric: str, reverse: bool = True):
        rows = [r for r in agg if r["combine_mode"] == mode and r.get(metric) is not None]
        if not rows:
            return None
        return sorted(rows, key=lambda r: r[metric], reverse=reverse)[0]
    collapse = [r for r in agg if (r.get("mean_floor_fraction") or 0.0) >= 0.95]
    return {
        "n_grid_cells": len(agg),
        "collapse_cells_floor_fraction_ge_095": len(collapse),
        "best_convex_by_final_confidence": best_for("convex", "mean_final_confidence"),
        "best_multiplicative_by_final_confidence": best_for("multiplicative", "mean_final_confidence"),
        "lowest_floor_fraction_convex": best_for("convex", "mean_floor_fraction", reverse=False),
        "lowest_floor_fraction_multiplicative": best_for("multiplicative", "mean_floor_fraction", reverse=False),
        "interpretation": "Use this sweep to select non-collapsing ECP settings before QA benchmarking. Convex low-residue settings should be preferred if the original default collapses to epsilon.",
    }


def main(profile: str = "quick", seed: int = 42, replicates: int | None = None) -> dict[str, Any]:
    quick = profile == "quick"
    chain_lengths = CHAIN_LENGTHS_QUICK if quick else CHAIN_LENGTHS_ADVANCED
    drop_rates = DROP_RATES_QUICK if quick else DROP_RATES_ADVANCED
    reps = replicates if replicates is not None else (2 if quick else 4)
    rows = []
    total = len(chain_lengths) * len(drop_rates) * len(PENALTY_SCALES) * len(DAMPING_VALUES) * len(COMBINE_MODES) * reps
    i = 0
    for chain_length in chain_lengths:
        for drop_rate in drop_rates:
            for penalty in PENALTY_SCALES:
                for damping in DAMPING_VALUES:
                    for mode in COMBINE_MODES:
                        for rep in range(reps):
                            i += 1
                            if i % 100 == 0 or i == 1:
                                print(f"[exp4] sweep {i}/{total}")
                            rows.append(_run_one(chain_length, drop_rate, penalty, damping, mode, rep, seed))
    agg = _aggregate(rows)
    out = {"rows": rows, "aggregate": agg, "summary": summarize(agg)}
    path = RESULTS_DIR / "exp4_parameter_sweep.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[exp4] saved -> {path}")
    return out


if __name__ == "__main__":
    main()

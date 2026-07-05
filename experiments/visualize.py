from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from .config import FIGURES_DIR, RESULTS_DIR


def _save(fig, name: str) -> str:
    path = FIGURES_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return str(path)


def _load(name: str) -> dict[str, Any] | None:
    path = RESULTS_DIR / name
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def plot_exp1(exp1: dict[str, Any]) -> list[str]:
    figs = []
    results = exp1.get("results", [])
    if not results:
        return figs

    fig, ax = plt.subplots(figsize=(9, 5))
    max_depth = 0
    by_depth: dict[int, list[float]] = {}
    for r in results:
        xs = [h["hop"] for h in r["hop_records"]]
        ys = [h["confidence"] for h in r["hop_records"]]
        max_depth = max(max_depth, max(xs) if xs else 0)
        for x, y in zip(xs, ys):
            by_depth.setdefault(x, []).append(y)
        ax.plot(xs, ys, marker="o", alpha=0.35, linewidth=1)
    depths = sorted(by_depth)
    means = [float(np.mean(by_depth[d])) for d in depths]
    lows = [float(np.percentile(by_depth[d], 10)) for d in depths]
    highs = [float(np.percentile(by_depth[d], 90)) for d in depths]
    ax.plot(depths, means, marker="o", linewidth=3, label="mean")
    ax.fill_between(depths, lows, highs, alpha=0.2, label="10-90 percentile")
    ax.set_xlabel("Hop depth")
    ax.set_ylabel("ECP confidence")
    ax.set_title("Exp1 confidence decay across synthetic multi-hop chains")
    ax.set_ylim(0, 1.02)
    ax.legend()
    figs.append(_save(fig, "exp1_confidence_decay_spaghetti.png"))

    matrix = np.full((len(results), max_depth + 1), np.nan)
    for i, r in enumerate(results):
        for h in r["hop_records"]:
            matrix[i, h["hop"]] = h["confidence"]
    fig, ax = plt.subplots(figsize=(9, max(4, len(results) * 0.22)))
    im = ax.imshow(matrix, aspect="auto", vmin=0, vmax=1)
    ax.set_xlabel("Hop depth")
    ax.set_ylabel("Chain index")
    ax.set_title("Exp1 confidence heatmap")
    fig.colorbar(im, ax=ax, label="confidence")
    figs.append(_save(fig, "exp1_confidence_heatmap.png"))

    components = ["base_score", "ladder_propagation", "residue_penalty", "laurent_correction", "raw_confidence", "confidence"]
    comp_by_depth = {c: [] for c in components}
    for d in depths:
        rows = [h["breakdown"] for r in results for h in r["hop_records"] if h["hop"] == d]
        for c in components:
            comp_by_depth[c].append(float(np.mean([row.get(c, 0.0) for row in rows])) if rows else np.nan)
    fig, ax = plt.subplots(figsize=(9, 5))
    for c in components:
        ax.plot(depths, comp_by_depth[c], marker="o", label=c)
    ax.set_xlabel("Hop depth")
    ax.set_ylabel("Mean value")
    ax.set_title("Exp1 ECP breakdown by depth")
    ax.legend(fontsize=8, ncol=2)
    figs.append(_save(fig, "exp1_breakdown_by_depth.png"))

    return figs


def plot_exp2(exp2: dict[str, Any]) -> list[str]:
    figs = []
    results = exp2.get("results", [])
    if not results:
        return figs
    correct = [r["ecp_final_confidence"] for r in results if r["correct"]]
    incorrect = [r["ecp_final_confidence"] for r in results if not r["correct"]]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.boxplot([correct or [0], incorrect or [0]], tick_labels=["Correct", "Incorrect"])
    ax.set_ylabel("ECP final confidence")
    ax.set_title("Exp2 ECP confidence vs answer correctness")
    figs.append(_save(fig, "exp2_boxplot_correctness.png"))

    y_true = [1 if r["correct"] else 0 for r in results]
    scores = [r["ecp_final_confidence"] for r in results]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist([s for y, s in zip(y_true, scores) if y == 1], bins=10, alpha=0.7, label="correct")
    ax.hist([s for y, s in zip(y_true, scores) if y == 0], bins=10, alpha=0.7, label="incorrect")
    ax.set_xlabel("ECP final confidence")
    ax.set_ylabel("Count")
    ax.set_title("Exp2 confidence histogram")
    ax.legend()
    figs.append(_save(fig, "exp2_confidence_histogram.png"))

    metrics = exp2.get("summary", {}).get("model_metrics", {}).get("ecp_final_confidence", {})
    bins = metrics.get("calibration", {}).get("bins", [])
    xs, accs, confs = [], [], []
    for b in bins:
        if b.get("n", 0) > 0:
            xs.append((b["lo"] + b["hi"]) / 2)
            accs.append(b["accuracy"])
            confs.append(b["confidence"])
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], linestyle="--", label="perfect calibration")
    if xs:
        ax.plot(confs, accs, marker="o", label="observed")
    ax.set_xlabel("Mean confidence")
    ax.set_ylabel("Empirical accuracy")
    ax.set_title("Exp2 reliability diagram")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend()
    figs.append(_save(fig, "exp2_reliability_diagram.png"))

    sweep = metrics.get("threshold_sweep", [])
    if sweep:
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot([p["recall"] for p in sweep], [p["precision"] for p in sweep], marker="o")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title("Exp2 precision-recall threshold sweep")
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
        figs.append(_save(fig, "exp2_precision_recall.png"))

    baseline_names = ["ecp_final_confidence", "final_self_confidence", "mean_evidence", "edge_product", "depth_decay_090"]
    aucs = []
    labels = []
    for name in baseline_names:
        m = exp2.get("summary", {}).get("model_metrics", {}).get(name, {})
        if m.get("roc_auc") is not None:
            labels.append(name)
            aucs.append(m["roc_auc"])
    if labels:
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.bar(range(len(labels)), aucs)
        ax.set_xticks(range(len(labels)), labels, rotation=25, ha="right")
        ax.set_ylim(0, 1)
        ax.set_ylabel("ROC-AUC")
        ax.set_title("Exp2 baseline comparison")
        figs.append(_save(fig, "exp2_baseline_auc_comparison.png"))
    return figs


def plot_exp3(exp3: dict[str, Any]) -> list[str]:
    figs = []
    chains = exp3.get("chains", [])
    if not chains:
        return figs
    injected, genuine = [], []
    matrix = []
    inject_mask = []
    max_hop = 0
    for c in chains:
        row = []
        mask = []
        for h in c["per_hop"]:
            max_hop = max(max_hop, h["hop"])
            row.append(h["confidence"])
            mask.append(1 if h["injected"] else 0)
            (injected if h["injected"] else genuine).append(h["confidence"])
        matrix.append(row)
        inject_mask.append(mask)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.boxplot([genuine or [0], injected or [0]], tick_labels=["Genuine", "Injected zero-evidence"])
    ax.set_ylabel("ECP confidence")
    ax.set_title("Exp3 confidence gap")
    figs.append(_save(fig, "exp3_confidence_gap_boxplot.png"))

    mat = np.full((len(matrix), max_hop + 1), np.nan)
    for i, row in enumerate(matrix):
        mat[i, :len(row)] = row
    fig, ax = plt.subplots(figsize=(9, max(4, len(matrix) * 0.22)))
    im = ax.imshow(mat, aspect="auto", vmin=0, vmax=1)
    ax.set_xlabel("Hop depth")
    ax.set_ylabel("Chain index")
    ax.set_title("Exp3 confidence heatmap")
    fig.colorbar(im, ax=ax, label="confidence")
    figs.append(_save(fig, "exp3_confidence_heatmap.png"))

    metrics = exp3.get("summary", {}).get("zero_evidence_detection", {})
    sweep = metrics.get("threshold_sweep_low_confidence_as_injected", [])
    if sweep:
        fig, ax = plt.subplots(figsize=(8, 5))
        thresholds = [p["threshold"] for p in sweep]
        ax.plot(thresholds, [p["precision"] for p in sweep], marker="o", label="precision")
        ax.plot(thresholds, [p["recall"] for p in sweep], marker="o", label="recall")
        ax.plot(thresholds, [p["f1"] for p in sweep], marker="o", label="f1")
        ax.set_xlabel("Low-confidence threshold: 1 - confidence")
        ax.set_ylabel("Metric")
        ax.set_title("Exp3 threshold sweep")
        ax.set_ylim(0, 1.02)
        ax.legend()
        figs.append(_save(fig, "exp3_threshold_sweep.png"))

    labels = ["TP", "FP", "FN", "TN"]
    vals = [metrics.get("tp", 0), metrics.get("fp", 0), metrics.get("fn", 0), metrics.get("tn", 0)]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.bar(labels, vals)
    ax.set_ylabel("Count")
    ax.set_title("Exp3 zero-evidence detection confusion counts")
    figs.append(_save(fig, "exp3_zero_evidence_confusion_counts.png"))
    return figs


def generate_all() -> list[str]:
    figures = []
    exp1 = _load("exp1_synthetic_chain_advanced.json")
    exp2 = _load("exp2_multihop_qa_advanced.json")
    exp3 = _load("exp3_hallucination_stress_advanced.json")
    if exp1:
        figures += plot_exp1(exp1)
    if exp2:
        figures += plot_exp2(exp2)
    if exp3:
        figures += plot_exp3(exp3)
    manifest = RESULTS_DIR / "figure_manifest.json"
    manifest.write_text(json.dumps(figures, ensure_ascii=False, indent=2), encoding="utf-8")
    return figures


if __name__ == "__main__":
    for fig in generate_all():
        print(fig)

# --- v3 additions: Exp4 / Exp5 diagnostic figures ---
def plot_exp4(exp4: dict[str, Any]) -> list[str]:
    figs = []
    agg = exp4.get("aggregate", [])
    if not agg:
        return figs
    rows = [r for r in agg if r.get("combine_mode") == "convex" and abs(float(r.get("damping", 0))-0.9) < 1e-9 and abs(float(r.get("residue_penalty_scale", 0))-0.1) < 1e-9]
    if rows:
        xs = sorted({float(r["drop_rate"]) for r in rows})
        ys = sorted({int(r["chain_length"]) for r in rows})
        mat = np.full((len(ys), len(xs)), np.nan)
        for r in rows:
            mat[ys.index(int(r["chain_length"])), xs.index(float(r["drop_rate"]))] = float(r.get("mean_final_confidence") or 0.0)
        fig, ax = plt.subplots(figsize=(8, 5))
        im = ax.imshow(mat, aspect="auto", vmin=0, vmax=1)
        ax.set_xticks(range(len(xs)), [str(x) for x in xs])
        ax.set_yticks(range(len(ys)), [str(y) for y in ys])
        ax.set_xlabel("Evidence drop rate")
        ax.set_ylabel("Chain length")
        ax.set_title("Exp4 calibrated convex confidence landscape")
        fig.colorbar(im, ax=ax, label="mean final confidence")
        figs.append(_save(fig, "exp4_calibrated_confidence_heatmap.png"))
    best = exp4.get("summary", {}).get("best_convex_by_final_confidence")
    if best:
        labels = ["ECP convex", "Depth decay", "Edge product"]
        vals = [best.get("mean_final_confidence") or 0, best.get("mean_baseline_depth_decay_090") or 0, best.get("mean_baseline_edge_product") or 0]
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.bar(labels, vals)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Confidence")
        ax.set_title("Exp4 best convex setting vs baselines")
        figs.append(_save(fig, "exp4_best_convex_vs_baselines.png"))
    return figs


def plot_exp5(exp5: dict[str, Any]) -> list[str]:
    figs = []
    agg = exp5.get("aggregate", [])
    if not agg:
        return figs
    # Balanced objective surface at representative slice.
    rows = [r for r in agg if int(r.get("chain_length", 0)) == 8 and abs(float(r.get("drop_rate", 0))-0.4) < 1e-9 and abs(float(r.get("position_penalty", 0))-0.02) < 1e-9 and abs(float(r.get("damping", 0))-0.9) < 1e-9]
    if rows:
        xs = sorted({float(r["direct_weight"]) for r in rows})
        ys = sorted({float(r["zero_evidence_penalty"]) for r in rows})
        mat = np.full((len(ys), len(xs)), np.nan)
        for r in rows:
            mat[ys.index(float(r["zero_evidence_penalty"])), xs.index(float(r["direct_weight"]))] = float(r.get("balanced_objective") or 0.0)
        fig, ax = plt.subplots(figsize=(8, 5))
        im = ax.imshow(mat, aspect="auto")
        ax.set_xticks(range(len(xs)), [str(x) for x in xs])
        ax.set_yticks(range(len(ys)), [str(y) for y in ys])
        ax.set_xlabel("Direct evidence weight")
        ax.set_ylabel("Zero-evidence penalty")
        ax.set_title("Exp5 balanced objective surface")
        fig.colorbar(im, ax=ax, label="retention + separation - floor penalty")
        figs.append(_save(fig, "exp5_balanced_objective_heatmap.png"))
    best = exp5.get("summary", {}).get("best_balanced_settings", [])[:6]
    if best:
        labels = [f"dw={b['direct_weight']}\nzp={b['zero_evidence_penalty']}\npp={b['position_penalty']}" for b in best]
        vals = [b.get("balanced_objective") or 0 for b in best]
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(range(len(labels)), vals)
        ax.set_xticks(range(len(labels)), labels, rotation=0, fontsize=8)
        ax.set_ylabel("Balanced objective")
        ax.set_title("Exp5 top pole-source settings")
        figs.append(_save(fig, "exp5_top_balanced_settings.png"))
    return figs


# Override generate_all with v3-aware version.
def generate_all() -> list[str]:
    figures = []
    exp1 = _load("exp1_synthetic_chain_advanced.json")
    exp2 = _load("exp2_multihop_qa_advanced.json")
    exp3 = _load("exp3_hallucination_stress_advanced.json")
    exp4 = _load("exp4_parameter_sweep.json")
    exp5 = _load("exp5_pole_source_ablation.json")
    if exp1:
        figures += plot_exp1(exp1)
    if exp2:
        figures += plot_exp2(exp2)
    if exp3:
        figures += plot_exp3(exp3)
    if exp4:
        figures += plot_exp4(exp4)
    if exp5:
        figures += plot_exp5(exp5)
    manifest = RESULTS_DIR / "figure_manifest.json"
    manifest.write_text(json.dumps(figures, ensure_ascii=False, indent=2), encoding="utf-8")
    return figures

# --- v4 addition: Exp6 adversarial unsupported bridge figures ---
def plot_exp6(exp6: dict[str, Any]) -> list[str]:
    figs = []
    rows = exp6.get("rows", [])
    agg = exp6.get("aggregate", [])
    if rows:
        score_names = ["final_self_confidence", "mean_evidence", "depth_decay_090", "ecp_calibrated_convex", "pole_aware_posthoc"]
        clean = [r for r in rows if r.get("target_supported")]
        unsup = [r for r in rows if not r.get("target_supported")]
        labels, clean_vals, unsup_vals = [], [], []
        for name in score_names:
            labels.append(name)
            clean_vals.append(float(np.mean([r.get(name, 0.0) for r in clean])) if clean else 0.0)
            unsup_vals.append(float(np.mean([r.get(name, 0.0) for r in unsup])) if unsup else 0.0)
        x = np.arange(len(labels))
        width = 0.38
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(x - width/2, clean_vals, width, label="clean supported")
        ax.bar(x + width/2, unsup_vals, width, label="unsupported bridge")
        ax.set_xticks(x, labels, rotation=25, ha="right")
        ax.set_ylim(0, 1)
        ax.set_ylabel("Mean confidence")
        ax.set_title("Exp6 clean retention vs unsupported suppression")
        ax.legend()
        figs.append(_save(fig, "exp6_clean_vs_unsupported_scores.png"))

        scenarios = sorted({r.get("scenario") for r in rows})
        vals = []
        for sc in scenarios:
            vals.append(float(np.mean([r.get("pole_aware_posthoc", 0.0) for r in rows if r.get("scenario") == sc])))
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(range(len(scenarios)), vals)
        ax.set_xticks(range(len(scenarios)), scenarios, rotation=25, ha="right")
        ax.set_ylim(0, 1)
        ax.set_ylabel("Pole-aware confidence")
        ax.set_title("Exp6 pole-aware confidence by scenario")
        figs.append(_save(fig, "exp6_pole_aware_by_scenario.png"))

    if agg:
        # Objective surface at representative position penalty/damping.
        rows2 = [r for r in agg if abs(float(r.get("position_penalty", 0))-0.02) < 1e-9 and abs(float(r.get("damping", 0))-0.9) < 1e-9]
        if rows2:
            xs = sorted({float(r["direct_weight"]) for r in rows2})
            ys = sorted({float(r["zero_evidence_penalty"]) for r in rows2})
            mat = np.full((len(ys), len(xs)), np.nan)
            for r in rows2:
                mat[ys.index(float(r["zero_evidence_penalty"])), xs.index(float(r["direct_weight"]))] = float(r.get("objective") or 0.0)
            fig, ax = plt.subplots(figsize=(8, 5))
            im = ax.imshow(mat, aspect="auto")
            ax.set_xticks(range(len(xs)), [str(x) for x in xs])
            ax.set_yticks(range(len(ys)), [str(y) for y in ys])
            ax.set_xlabel("Direct evidence weight")
            ax.set_ylabel("Zero-evidence penalty")
            ax.set_title("Exp6 adversarial objective surface")
            fig.colorbar(im, ax=ax, label="objective")
            figs.append(_save(fig, "exp6_objective_heatmap.png"))

        best = exp6.get("summary", {}).get("best_by_objective", [])[:6]
        if best:
            labels = [f"dw={b['direct_weight']}\nzp={b['zero_evidence_penalty']}\npp={b['position_penalty']}" for b in best]
            vals = [b.get("objective") or 0.0 for b in best]
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.bar(range(len(labels)), vals)
            ax.set_xticks(range(len(labels)), labels, fontsize=8)
            ax.set_ylabel("Objective")
            ax.set_title("Exp6 top adversarial-bridge settings")
            figs.append(_save(fig, "exp6_top_adversarial_settings.png"))
    return figs


# Override generate_all with v4-aware version.
def generate_all() -> list[str]:
    figures = []
    exp1 = _load("exp1_synthetic_chain_advanced.json")
    exp2 = _load("exp2_multihop_qa_advanced.json")
    exp3 = _load("exp3_hallucination_stress_advanced.json")
    exp4 = _load("exp4_parameter_sweep.json")
    exp5 = _load("exp5_pole_source_ablation.json")
    exp6 = _load("exp6_adversarial_bridge.json")
    if exp1:
        figures += plot_exp1(exp1)
    if exp2:
        figures += plot_exp2(exp2)
    if exp3:
        figures += plot_exp3(exp3)
    if exp4:
        figures += plot_exp4(exp4)
    if exp5:
        figures += plot_exp5(exp5)
    if exp6:
        figures += plot_exp6(exp6)
    manifest = RESULTS_DIR / "figure_manifest.json"
    manifest.write_text(json.dumps(figures, ensure_ascii=False, indent=2), encoding="utf-8")
    return figures

# --- v5 additions: Exp7/8/9 figures ---
def plot_exp7(exp7: dict[str, Any]) -> list[str]:
    figs = []
    metrics = exp7.get("summary", {}).get("score_metrics", {})
    if metrics:
        names = list(metrics.keys())
        aucs = [metrics[n].get("roc_auc") or 0 for n in names]
        seps = [metrics[n].get("separation") or 0 for n in names]
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.bar(range(len(names)), aucs)
        ax.set_xticks(range(len(names)), names, rotation=25, ha="right")
        ax.set_ylim(0, 1)
        ax.set_ylabel("ROC-AUC")
        ax.set_title("Exp7 mechanism ablation ROC-AUC")
        figs.append(_save(fig, "exp7_mechanism_auc.png"))
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.bar(range(len(names)), seps)
        ax.set_xticks(range(len(names)), names, rotation=25, ha="right")
        ax.set_ylabel("Clean - unsupported confidence")
        ax.set_title("Exp7 mechanism separation")
        figs.append(_save(fig, "exp7_mechanism_separation.png"))
    return figs


def plot_exp8(exp8: dict[str, Any]) -> list[str]:
    figs = []
    agg = exp8.get("aggregate", [])
    if not agg:
        return figs
    # representative edge and surrounding slices
    edge_values = sorted({float(r["edge_weight"]) for r in agg})
    surround_values = sorted({float(r["surrounding_strength"]) for r in agg})
    edge = edge_values[-1]
    surround = surround_values[-1]
    rows = [r for r in agg if abs(float(r["edge_weight"]) - edge) < 1e-9 and abs(float(r["surrounding_strength"]) - surround) < 1e-9]
    if rows:
        rows = sorted(rows, key=lambda r: float(r["bridge_strength"]))
        xs = [r["bridge_strength"] for r in rows]
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(xs, [r.get("mean_ecp") or 0 for r in rows], marker="o", label="pole-aware ECP")
        ax.plot(xs, [r.get("mean_mean_evidence") or 0 for r in rows], marker="o", label="mean evidence")
        ax.plot(xs, [r.get("mean_depth_decay") or 0 for r in rows], marker="o", label="depth decay")
        ax.set_xlabel("Bridge evidence strength")
        ax.set_ylabel("Mean confidence")
        ax.set_ylim(0, 1)
        ax.set_title("Exp8 bridge difficulty sweep")
        ax.legend()
        figs.append(_save(fig, "exp8_bridge_difficulty_curve.png"))
    # heatmap bridge x surrounding at max edge
    rows2 = [r for r in agg if abs(float(r["edge_weight"]) - edge) < 1e-9]
    if rows2:
        xs = sorted({float(r["bridge_strength"]) for r in rows2})
        ys = sorted({float(r["surrounding_strength"]) for r in rows2})
        mat = np.full((len(ys), len(xs)), np.nan)
        for r in rows2:
            mat[ys.index(float(r["surrounding_strength"])), xs.index(float(r["bridge_strength"]))] = float(r.get("mean_suppression_vs_mean_evidence") or 0.0)
        fig, ax = plt.subplots(figsize=(8, 5))
        im = ax.imshow(mat, aspect="auto")
        ax.set_xticks(range(len(xs)), [str(x) for x in xs])
        ax.set_yticks(range(len(ys)), [str(y) for y in ys])
        ax.set_xlabel("Bridge evidence strength")
        ax.set_ylabel("Surrounding evidence strength")
        ax.set_title("Exp8 ECP suppression vs mean-evidence baseline")
        fig.colorbar(im, ax=ax, label="baseline - ECP")
        figs.append(_save(fig, "exp8_suppression_heatmap.png"))
    return figs


def plot_exp9(exp9: dict[str, Any]) -> list[str]:
    figs = []
    curves = exp9.get("curves", [])
    if not curves:
        return figs
    names = sorted({r["score"] for r in curves})
    fig, ax = plt.subplots(figsize=(8, 6))
    for name in names:
        rows = sorted([r for r in curves if r["score"] == name and r.get("selective_risk") is not None], key=lambda r: r["coverage"])
        if rows:
            ax.plot([r["coverage"] for r in rows], [r["selective_risk"] for r in rows], marker="o", label=name)
    ax.set_xlabel("Coverage")
    ax.set_ylabel("Selective risk")
    ax.set_title("Exp9 risk-coverage curves")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8)
    figs.append(_save(fig, "exp9_risk_coverage.png"))

    fig, ax = plt.subplots(figsize=(8, 6))
    for name in names:
        rows = sorted([r for r in curves if r["score"] == name and r.get("unsupported_rejection_rate") is not None], key=lambda r: r["threshold"])
        if rows:
            ax.plot([r["threshold"] for r in rows], [r["unsupported_rejection_rate"] for r in rows], marker="o", label=name)
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Unsupported rejection rate")
    ax.set_title("Exp9 unsupported rejection by threshold")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8)
    figs.append(_save(fig, "exp9_unsupported_rejection.png"))
    return figs


# Override generate_all with v5-aware version.
def generate_all() -> list[str]:
    figures = []
    exp1 = _load("exp1_synthetic_chain_advanced.json")
    exp2 = _load("exp2_multihop_qa_advanced.json")
    exp3 = _load("exp3_hallucination_stress_advanced.json")
    exp4 = _load("exp4_parameter_sweep.json")
    exp5 = _load("exp5_pole_source_ablation.json")
    exp6 = _load("exp6_adversarial_bridge.json")
    exp7 = _load("exp7_mechanism_ablation.json")
    exp8 = _load("exp8_bridge_difficulty_sweep.json")
    exp9 = _load("exp9_selective_prediction.json")
    if exp1:
        figures += plot_exp1(exp1)
    if exp2:
        figures += plot_exp2(exp2)
    if exp3:
        figures += plot_exp3(exp3)
    if exp4:
        figures += plot_exp4(exp4)
    if exp5:
        figures += plot_exp5(exp5)
    if exp6:
        figures += plot_exp6(exp6)
    if exp7:
        figures += plot_exp7(exp7)
    if exp8:
        figures += plot_exp8(exp8)
    if exp9:
        figures += plot_exp9(exp9)
    manifest = RESULTS_DIR / "figure_manifest.json"
    manifest.write_text(json.dumps(figures, ensure_ascii=False, indent=2), encoding="utf-8")
    return figures

# --- v6 additions: explicit zero-evidence bridge gating figures ---
def _metric_bar(data: dict[str, Any], metric: str, title: str, filename: str) -> list[str]:
    metrics = data.get("summary", {}).get("score_metrics", {})
    if not metrics:
        return []
    labels, vals = [], []
    for name, m in metrics.items():
        if m.get(metric) is not None:
            labels.append(name)
            vals.append(float(m[metric]))
    if not labels:
        return []
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(range(len(labels)), vals)
    ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    ax.set_ylim(0, max(1.0, max(vals) * 1.1))
    ax.set_ylabel(metric)
    ax.set_title(title)
    return [_save(fig, filename)]


def plot_exp10(exp10: dict[str, Any]) -> list[str]:
    figs = []
    figs += _metric_bar(exp10, "roc_auc", "Exp10 gate scores by ROC-AUC", "exp10_gate_auc.png")
    rows = exp10.get("rows", [])
    if rows:
        fig, ax = plt.subplots(figsize=(8, 5))
        scores = ["convex_no_gate", "gate_soft_min025", "gate_hard_zero025", "oracle_zero_mask"]
        xs = sorted({float(r["bridge_strength"]) for r in rows})
        for score in scores:
            ys = []
            for x in xs:
                vals = [float(r[score]) for r in rows if not r["target_supported"] and abs(float(r["bridge_strength"])-x)<1e-9]
                ys.append(float(np.mean(vals)) if vals else np.nan)
            ax.plot(xs, ys, marker="o", label=score)
        ax.set_xlabel("Bridge evidence strength")
        ax.set_ylabel("Unsupported-chain confidence")
        ax.set_title("Exp10 explicit gate effect on unsupported bridge")
        ax.set_ylim(0, 1)
        ax.legend(fontsize=8)
        figs.append(_save(fig, "exp10_gate_effect_curve.png"))
    return figs


def plot_exp11(exp11: dict[str, Any]) -> list[str]:
    figs = []
    figs += _metric_bar(exp11, "roc_auc", "Exp11 partial bridge threshold scores", "exp11_threshold_auc.png")
    rows = exp11.get("rows", [])
    if rows:
        thresholds = sorted({float(r["threshold"]) for r in rows})
        scores = ["convex_no_gate", "threshold_gate", "smooth_bridge_gate"]
        fig, ax = plt.subplots(figsize=(8, 5))
        for score in scores:
            vals = []
            for th in thresholds:
                sub = [float(r[score]) for r in rows if not r["target_supported"] and abs(float(r["threshold"])-th)<1e-9]
                vals.append(float(np.mean(sub)) if sub else np.nan)
            ax.plot(thresholds, vals, marker="o", label=score)
        ax.set_xlabel("Weak-bridge threshold")
        ax.set_ylabel("Mean unsupported confidence")
        ax.set_title("Exp11 threshold gate sensitivity")
        ax.set_ylim(0, 1)
        ax.legend()
        figs.append(_save(fig, "exp11_threshold_gate_sensitivity.png"))
    return figs


def plot_exp12(exp12: dict[str, Any]) -> list[str]:
    figs = []
    figs += _metric_bar(exp12, "roc_auc", "Exp12 residue vs mask ROC-AUC", "exp12_mask_auc.png")
    comps = exp12.get("summary", {}).get("comparisons", [])
    if comps:
        labels = [c["score"] for c in comps]
        gains = [float(c.get("brier_gain_vs_convex") or 0.0) for c in comps]
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(range(len(labels)), gains)
        ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
        ax.set_ylabel("Brier gain vs convex no-gate")
        ax.set_title("Exp12 mask/gate gain over convex no-gate")
        figs.append(_save(fig, "exp12_brier_gain_vs_convex.png"))
    return figs


_old_generate_all = generate_all

def generate_all() -> list[str]:
    figures = _old_generate_all()
    exp10 = _load("exp10_zero_evidence_gating.json")
    exp11 = _load("exp11_partial_bridge_thresholds.json")
    exp12 = _load("exp12_residue_vs_mask.json")
    if exp10:
        figures += plot_exp10(exp10)
    if exp11:
        figures += plot_exp11(exp11)
    if exp12:
        figures += plot_exp12(exp12)
    manifest = RESULTS_DIR / "figure_manifest.json"
    manifest.write_text(json.dumps(figures, ensure_ascii=False, indent=2), encoding="utf-8")
    return figures

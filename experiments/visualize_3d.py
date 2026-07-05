from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .config import FIGURES_DIR, RESULTS_DIR


def _load(name: str) -> dict[str, Any] | None:
    path = RESULTS_DIR / name
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_plotly():
    try:
        import plotly.graph_objects as go  # type: ignore
        return go
    except Exception as exc:  # noqa: BLE001
        print(f"[viz3d] plotly unavailable; skipping 3D HTML figures: {exc}")
        return None


def _write(fig: Any, name: str) -> str:
    path = FIGURES_DIR / name
    fig.write_html(
        str(path),
        include_plotlyjs="cdn",
        full_html=True,
        config={
            "displaylogo": False,
            "responsive": True,
            "toImageButtonOptions": {"format": "png", "filename": name.replace(".html", "")},
        },
    )
    return str(path)


def _layout(fig: Any, title: str, x: str, y: str, z: str) -> None:
    fig.update_layout(
        title=title,
        template="plotly_white",
        margin=dict(l=0, r=0, b=0, t=48),
        scene=dict(
            xaxis_title=x,
            yaxis_title=y,
            zaxis_title=z,
            zaxis=dict(range=[0, 1]),
            camera=dict(eye=dict(x=1.55, y=1.65, z=1.15)),
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )


def plot_exp1_3d(exp1: dict[str, Any]) -> list[str]:
    go = _safe_plotly()
    if go is None:
        return []
    results = exp1.get("results", [])
    if not results:
        return []

    figs: list[str] = []

    # 1) 3D trajectory: each chain is a confidence path through hop depth.
    fig = go.Figure()
    xs_all, ys_all, zs_all, texts_all, sizes_all, colors_all = [], [], [], [], [], []
    for r in results:
        chain_idx = int(r.get("chain_idx", 0))
        xs = [h["hop"] for h in r.get("hop_records", [])]
        ys = [chain_idx for _ in xs]
        zs = [float(h["confidence"]) for h in r.get("hop_records", [])]
        text = [
            "<br>".join([
                f"chain={chain_idx}",
                f"topic={r.get('topic', '')}",
                f"hop={h.get('hop')}",
                f"confidence={float(h.get('confidence', 0.0)):.4f}",
                f"evidence_count={h.get('evidence_count')}",
                f"pole_order={h.get('pole_order')}",
                f"pole_sources={','.join(h.get('pole_sources', [])) or 'none'}",
            ])
            for h in r.get("hop_records", [])
        ]
        fig.add_trace(go.Scatter3d(
            x=xs, y=ys, z=zs,
            mode="lines+markers",
            name=f"chain {chain_idx}",
            line=dict(width=4),
            marker=dict(size=4),
            text=text,
            hoverinfo="text",
            showlegend=(chain_idx < 12),
        ))
        for h in r.get("hop_records", []):
            xs_all.append(h["hop"])
            ys_all.append(chain_idx)
            zs_all.append(float(h["confidence"]))
            sizes_all.append(5 + 2 * int(h.get("evidence_count", 0)))
            colors_all.append(int(h.get("pole_order", 0)))
            texts_all.append(text[len(xs_all) - 1] if len(text) > (len(xs_all)-1) else "")
    _layout(fig, "Exp1 3D confidence trajectories", "Hop depth", "Chain index", "ECP confidence")
    figs.append(_write(fig, "exp1_3d_confidence_trajectories.html"))

    # 2) 3D surface: confidence landscape over chain x hop.
    max_depth = max((max([h["hop"] for h in r.get("hop_records", [])]) for r in results if r.get("hop_records")), default=0)
    chain_ids = [int(r.get("chain_idx", i)) for i, r in enumerate(results)]
    z = np.full((len(results), max_depth + 1), np.nan)
    for i, r in enumerate(results):
        for h in r.get("hop_records", []):
            z[i, int(h["hop"])] = float(h["confidence"])
    # Fill missing tail cells with nearest previous confidence so surface remains readable.
    for i in range(z.shape[0]):
        last = np.nan
        for j in range(z.shape[1]):
            if np.isnan(z[i, j]) and not np.isnan(last):
                z[i, j] = last
            elif not np.isnan(z[i, j]):
                last = z[i, j]
        z[i, np.isnan(z[i])] = 0.0
    fig = go.Figure(data=[go.Surface(
        x=list(range(max_depth + 1)),
        y=chain_ids,
        z=z,
        colorscale="Viridis",
        colorbar=dict(title="Confidence"),
        hovertemplate="hop=%{x}<br>chain=%{y}<br>confidence=%{z:.4f}<extra></extra>",
    )])
    _layout(fig, "Exp1 3D confidence surface", "Hop depth", "Chain index", "ECP confidence")
    figs.append(_write(fig, "exp1_3d_confidence_surface.html"))

    # 3) Component landscape: how base/ladder/residue/correction/raw/final move by depth.
    components = ["base_score", "ladder_propagation", "residue_penalty", "laurent_correction", "raw_confidence", "confidence"]
    depth_values = sorted({int(h["hop"]) for r in results for h in r.get("hop_records", [])})
    zc = []
    for comp in components:
        row = []
        for d in depth_values:
            vals = [float(h.get("breakdown", {}).get(comp, h.get(comp, 0.0))) for r in results for h in r.get("hop_records", []) if int(h["hop"]) == d]
            row.append(float(np.mean(vals)) if vals else 0.0)
        zc.append(row)
    fig = go.Figure(data=[go.Surface(
        x=depth_values,
        y=components,
        z=zc,
        colorscale="Cividis",
        colorbar=dict(title="Mean value"),
        hovertemplate="hop=%{x}<br>component=%{y}<br>value=%{z:.4f}<extra></extra>",
    )])
    fig.update_layout(
        title="Exp1 3D ECP component surface",
        template="plotly_white",
        margin=dict(l=0, r=0, b=0, t=48),
        scene=dict(
            xaxis_title="Hop depth",
            yaxis_title="ECP component",
            zaxis_title="Mean value",
            camera=dict(eye=dict(x=1.65, y=1.45, z=1.25)),
        ),
    )
    figs.append(_write(fig, "exp1_3d_component_surface.html"))
    return figs


def plot_exp3_3d(exp3: dict[str, Any]) -> list[str]:
    go = _safe_plotly()
    if go is None:
        return []
    chains = exp3.get("chains", [])
    if not chains:
        return []
    figs: list[str] = []

    fig = go.Figure()
    for injected_state, name in [(False, "supported hop"), (True, "injected zero-evidence hop")]:
        xs, ys, zs, texts, sizes = [], [], [], [], []
        for c in chains:
            chain_idx = int(c.get("chain_idx", 0))
            for h in c.get("per_hop", []):
                if bool(h.get("injected")) != injected_state:
                    continue
                xs.append(int(h["hop"]))
                ys.append(chain_idx)
                zs.append(float(h["confidence"]))
                sizes.append(8 if injected_state else 5)
                texts.append("<br>".join([
                    f"chain={chain_idx}",
                    f"hop={h.get('hop')}",
                    f"injected={h.get('injected')}",
                    f"confidence={float(h.get('confidence', 0.0)):.4f}",
                    f"zero_evidence_flag={h.get('zero_evidence_flag')}",
                    f"pole_sources={','.join(h.get('pole_sources', [])) or 'none'}",
                    f"statement={h.get('statement', '')}",
                ]))
        fig.add_trace(go.Scatter3d(
            x=xs, y=ys, z=zs,
            mode="markers",
            name=name,
            marker=dict(size=sizes, opacity=0.82),
            text=texts,
            hoverinfo="text",
        ))
    _layout(fig, "Exp3 3D unsupported-hop separation", "Hop depth", "Chain index", "ECP confidence")
    figs.append(_write(fig, "exp3_3d_unsupported_hop_separation.html"))

    # Confidence valley surface for stress chains.
    max_hop = max((max([h["hop"] for h in c.get("per_hop", [])]) for c in chains if c.get("per_hop")), default=0)
    chain_ids = [int(c.get("chain_idx", i)) for i, c in enumerate(chains)]
    z = np.full((len(chains), max_hop + 1), np.nan)
    injected_mask = np.full((len(chains), max_hop + 1), 0.0)
    for i, c in enumerate(chains):
        for h in c.get("per_hop", []):
            hop = int(h["hop"])
            z[i, hop] = float(h["confidence"])
            injected_mask[i, hop] = 1.0 if h.get("injected") else 0.0
    z[np.isnan(z)] = 0.0
    fig = go.Figure()
    fig.add_trace(go.Surface(
        x=list(range(max_hop + 1)),
        y=chain_ids,
        z=z,
        colorscale="Viridis",
        opacity=0.86,
        colorbar=dict(title="Confidence"),
        hovertemplate="hop=%{x}<br>chain=%{y}<br>confidence=%{z:.4f}<extra></extra>",
        name="confidence surface",
    ))
    ix, iy, iz = [], [], []
    for i in range(injected_mask.shape[0]):
        for j in range(injected_mask.shape[1]):
            if injected_mask[i, j] > 0:
                ix.append(j)
                iy.append(chain_ids[i])
                iz.append(float(z[i, j]) + 0.035)
    fig.add_trace(go.Scatter3d(
        x=ix, y=iy, z=iz,
        mode="markers",
        name="injected positions",
        marker=dict(size=7, symbol="diamond", opacity=0.95),
        hovertemplate="injected hop=%{x}<br>chain=%{y}<br>confidence≈%{z:.4f}<extra></extra>",
    ))
    _layout(fig, "Exp3 3D confidence valleys with injected positions", "Hop depth", "Chain index", "ECP confidence")
    figs.append(_write(fig, "exp3_3d_confidence_valleys.html"))
    return figs



def plot_exp4_3d(exp4: dict[str, Any]) -> list[str]:
    go = _safe_plotly()
    if go is None:
        return []
    agg = exp4.get("aggregate", [])
    if not agg:
        return []
    figs: list[str] = []

    def surface_for(rows, title, metric, filename, ztitle):
        xs = sorted({float(r["drop_rate"]) for r in rows})
        ys = sorted({int(r["chain_length"]) for r in rows})
        z = np.full((len(ys), len(xs)), np.nan)
        for r in rows:
            y_i = ys.index(int(r["chain_length"]))
            x_i = xs.index(float(r["drop_rate"]))
            z[y_i, x_i] = float(r.get(metric) or 0.0)
        z[np.isnan(z)] = 0.0
        fig = go.Figure(data=[go.Surface(
            x=xs, y=ys, z=z,
            colorscale="Viridis",
            colorbar=dict(title=ztitle),
            hovertemplate="drop rate=%{x}<br>chain length=%{y}<br>value=%{z:.4f}<extra></extra>",
        )])
        fig.update_layout(
            title=title,
            template="plotly_white",
            margin=dict(l=0, r=0, b=0, t=48),
            scene=dict(
                xaxis_title="Evidence drop rate",
                yaxis_title="Chain length",
                zaxis_title=ztitle,
                zaxis=dict(range=[0, 1] if "confidence" in metric or "fraction" in metric else None),
                camera=dict(eye=dict(x=1.55, y=1.65, z=1.15)),
            ),
        )
        return _write(fig, filename)

    # Recommended presentation slice: calibrated convex, moderate damping, soft penalty.
    slice_rows = [
        r for r in agg
        if r.get("combine_mode") == "convex"
        and abs(float(r.get("damping", 0.0)) - 0.90) < 1e-9
        and abs(float(r.get("residue_penalty_scale", 0.0)) - 0.10) < 1e-9
    ]
    if slice_rows:
        figs.append(surface_for(
            slice_rows,
            "Exp4 3D calibrated confidence landscape",
            "mean_final_confidence",
            "exp4_3d_calibrated_confidence_landscape.html",
            "Final confidence",
        ))
        figs.append(surface_for(
            slice_rows,
            "Exp4 3D floor-collapse landscape",
            "mean_floor_fraction",
            "exp4_3d_floor_collapse_landscape.html",
            "Floor fraction",
        ))
        figs.append(surface_for(
            slice_rows,
            "Exp4 3D ECP minus depth-decay baseline",
            "mean_ecp_minus_depth_decay",
            "exp4_3d_ecp_minus_baseline_landscape.html",
            "ECP - baseline",
        ))

    # Penalty sweep at fixed damping and chain length to show why default can collapse.
    penalty_rows = [
        r for r in agg
        if r.get("combine_mode") == "convex"
        and int(r.get("chain_length", 0)) == 8
        and abs(float(r.get("damping", 0.0)) - 0.90) < 1e-9
    ]
    if penalty_rows:
        xs = sorted({float(r["drop_rate"]) for r in penalty_rows})
        ys = sorted({float(r["residue_penalty_scale"]) for r in penalty_rows})
        z = np.full((len(ys), len(xs)), np.nan)
        for r in penalty_rows:
            y_i = ys.index(float(r["residue_penalty_scale"]))
            x_i = xs.index(float(r["drop_rate"]))
            z[y_i, x_i] = float(r.get("mean_final_confidence") or 0.0)
        z[np.isnan(z)] = 0.0
        fig = go.Figure(data=[go.Surface(
            x=xs, y=ys, z=z,
            colorscale="Cividis",
            colorbar=dict(title="Confidence"),
            hovertemplate="drop rate=%{x}<br>penalty scale=%{y}<br>confidence=%{z:.4f}<extra></extra>",
        )])
        fig.update_layout(
            title="Exp4 3D residue-penalty sensitivity at chain length 8",
            template="plotly_white",
            margin=dict(l=0, r=0, b=0, t=48),
            scene=dict(
                xaxis_title="Evidence drop rate",
                yaxis_title="Residue penalty scale",
                zaxis_title="Final confidence",
                zaxis=dict(range=[0, 1]),
                camera=dict(eye=dict(x=1.55, y=1.65, z=1.15)),
            ),
        )
        figs.append(_write(fig, "exp4_3d_penalty_sensitivity.html"))

    return figs


def generate_3d() -> list[str]:
    figures: list[str] = []
    exp1 = _load("exp1_synthetic_chain_advanced.json")
    exp3 = _load("exp3_hallucination_stress_advanced.json")
    exp4 = _load("exp4_parameter_sweep.json")
    if exp1:
        figures += plot_exp1_3d(exp1)
    if exp3:
        figures += plot_exp3_3d(exp3)
    if exp4:
        figures += plot_exp4_3d(exp4)
    manifest = RESULTS_DIR / "figure_3d_manifest.json"
    manifest.write_text(json.dumps(figures, ensure_ascii=False, indent=2), encoding="utf-8")
    return figures


if __name__ == "__main__":
    for fig in generate_3d():
        print(fig)

# --- v3 addition: Exp5 3D pole-source ablation landscape ---
def plot_exp5_3d(exp5: dict[str, Any]) -> list[str]:
    go = _safe_plotly()
    if go is None:
        return []
    agg = exp5.get("aggregate", [])
    if not agg:
        return []
    figs: list[str] = []
    rows = [
        r for r in agg
        if int(r.get("chain_length", 0)) == 8
        and abs(float(r.get("drop_rate", 0)) - 0.4) < 1e-9
        and abs(float(r.get("position_penalty", 0)) - 0.02) < 1e-9
        and abs(float(r.get("damping", 0)) - 0.9) < 1e-9
    ]
    if not rows:
        rows = agg
    xs = sorted({float(r["direct_weight"]) for r in rows})
    ys = sorted({float(r["zero_evidence_penalty"]) for r in rows})
    z = np.full((len(ys), len(xs)), np.nan)
    for r in rows:
        x_i = xs.index(float(r["direct_weight"]))
        y_i = ys.index(float(r["zero_evidence_penalty"]))
        z[y_i, x_i] = float(r.get("balanced_objective") or 0.0)
    z[np.isnan(z)] = 0.0
    fig = go.Figure(data=[go.Surface(
        x=xs,
        y=ys,
        z=z,
        colorscale="Viridis",
        colorbar=dict(title="Objective"),
        hovertemplate="direct weight=%{x}<br>zero penalty=%{y}<br>objective=%{z:.4f}<extra></extra>",
    )])
    fig.update_layout(
        title="Exp5 3D pole-source ablation balanced objective",
        template="plotly_white",
        margin=dict(l=0, r=0, b=0, t=48),
        scene=dict(
            xaxis_title="Direct evidence weight",
            yaxis_title="Zero-evidence penalty",
            zaxis_title="Balanced objective",
            camera=dict(eye=dict(x=1.55, y=1.65, z=1.15)),
        ),
    )
    figs.append(_write(fig, "exp5_3d_pole_source_ablation.html"))
    return figs


# Override generate_3d with v3-aware version.
def generate_3d() -> list[str]:
    figures: list[str] = []
    exp1 = _load("exp1_synthetic_chain_advanced.json")
    exp3 = _load("exp3_hallucination_stress_advanced.json")
    exp4 = _load("exp4_parameter_sweep.json")
    exp5 = _load("exp5_pole_source_ablation.json")
    if exp1:
        figures += plot_exp1_3d(exp1)
    if exp3:
        figures += plot_exp3_3d(exp3)
    if exp4:
        figures += plot_exp4_3d(exp4)
    if exp5:
        figures += plot_exp5_3d(exp5)
    manifest = RESULTS_DIR / "figure_3d_manifest.json"
    manifest.write_text(json.dumps(figures, ensure_ascii=False, indent=2), encoding="utf-8")
    return figures

# --- v4 addition: Exp6 3D adversarial bridge landscape ---
def plot_exp6_3d(exp6: dict[str, Any]) -> list[str]:
    go = _safe_plotly()
    if go is None:
        return []
    agg = exp6.get("aggregate", [])
    rows = exp6.get("rows", [])
    figs: list[str] = []
    if agg:
        slice_rows = [
            r for r in agg
            if abs(float(r.get("position_penalty", 0)) - 0.02) < 1e-9
            and abs(float(r.get("damping", 0)) - 0.9) < 1e-9
        ] or agg
        xs = sorted({float(r["direct_weight"]) for r in slice_rows})
        ys = sorted({float(r["zero_evidence_penalty"]) for r in slice_rows})
        for metric, title, fname, ztitle in [
            ("objective", "Exp6 3D adversarial objective", "exp6_3d_adversarial_objective.html", "Objective"),
            ("suppression_gain", "Exp6 3D unsupported suppression gain", "exp6_3d_suppression_gain.html", "Suppression gain"),
            ("clean_retention_vs_depth_decay", "Exp6 3D clean-chain retention", "exp6_3d_clean_retention.html", "Clean retention"),
        ]:
            z = np.full((len(ys), len(xs)), np.nan)
            for r in slice_rows:
                x_i = xs.index(float(r["direct_weight"]))
                y_i = ys.index(float(r["zero_evidence_penalty"]))
                z[y_i, x_i] = float(r.get(metric) or 0.0)
            z[np.isnan(z)] = 0.0
            fig = go.Figure(data=[go.Surface(
                x=xs, y=ys, z=z,
                colorscale="Viridis",
                colorbar=dict(title=ztitle),
                hovertemplate="direct weight=%{x}<br>zero penalty=%{y}<br>value=%{z:.4f}<extra></extra>",
            )])
            fig.update_layout(
                title=title,
                template="plotly_white",
                margin=dict(l=0, r=0, b=0, t=48),
                scene=dict(
                    xaxis_title="Direct evidence weight",
                    yaxis_title="Zero-evidence penalty",
                    zaxis_title=ztitle,
                    camera=dict(eye=dict(x=1.55, y=1.65, z=1.15)),
                ),
            )
            figs.append(_write(fig, fname))
    if rows:
        scenario_to_y = {name: i for i, name in enumerate(sorted({r.get("scenario", "") for r in rows}))}
        fig = go.Figure()
        for score_name in ["depth_decay_090", "ecp_calibrated_convex", "pole_aware_posthoc"]:
            xs = [int(r.get("n_hops", 0)) for r in rows]
            ys = [scenario_to_y.get(r.get("scenario", ""), 0) for r in rows]
            zs = [float(r.get(score_name, 0.0)) for r in rows]
            texts = [f"scenario={r.get('scenario')}<br>score={score_name}<br>value={float(r.get(score_name,0.0)):.4f}<br>missing={r.get('zero_evidence_positions')}" for r in rows]
            fig.add_trace(go.Scatter3d(x=xs, y=ys, z=zs, mode="markers", name=score_name, text=texts, hoverinfo="text"))
        fig.update_layout(
            title="Exp6 3D score separation by scenario",
            template="plotly_white",
            margin=dict(l=0, r=0, b=0, t=48),
            scene=dict(
                xaxis_title="Chain length",
                yaxis_title="Scenario index",
                zaxis_title="Confidence",
                zaxis=dict(range=[0,1]),
                camera=dict(eye=dict(x=1.55, y=1.65, z=1.15)),
            ),
        )
        figs.append(_write(fig, "exp6_3d_score_separation.html"))
    return figs


# Override generate_3d with v4-aware version.
def generate_3d() -> list[str]:
    figures: list[str] = []
    exp1 = _load("exp1_synthetic_chain_advanced.json")
    exp3 = _load("exp3_hallucination_stress_advanced.json")
    exp4 = _load("exp4_parameter_sweep.json")
    exp5 = _load("exp5_pole_source_ablation.json")
    exp6 = _load("exp6_adversarial_bridge.json")
    if exp1:
        figures += plot_exp1_3d(exp1)
    if exp3:
        figures += plot_exp3_3d(exp3)
    if exp4:
        figures += plot_exp4_3d(exp4)
    if exp5:
        figures += plot_exp5_3d(exp5)
    if exp6:
        figures += plot_exp6_3d(exp6)
    manifest = RESULTS_DIR / "figure_3d_manifest.json"
    manifest.write_text(json.dumps(figures, ensure_ascii=False, indent=2), encoding="utf-8")
    return figures

# --- v5 additions: Exp8 bridge difficulty 3D ---
def plot_exp8_3d(exp8: dict[str, Any]) -> list[str]:
    go = _safe_plotly()
    if go is None:
        return []
    agg = exp8.get("aggregate", [])
    if not agg:
        return []
    figs: list[str] = []
    # representative max edge slice, surface over bridge and surrounding strength
    edge = max(float(r["edge_weight"]) for r in agg)
    rows = [r for r in agg if abs(float(r["edge_weight"]) - edge) < 1e-9]
    xs = sorted({float(r["bridge_strength"]) for r in rows})
    ys = sorted({float(r["surrounding_strength"]) for r in rows})
    for metric, title, fname, ztitle in [
        ("mean_ecp", "Exp8 3D ECP confidence over bridge difficulty", "exp8_3d_ecp_bridge_difficulty.html", "ECP confidence"),
        ("mean_suppression_vs_mean_evidence", "Exp8 3D suppression vs mean-evidence baseline", "exp8_3d_suppression_landscape.html", "Baseline - ECP"),
    ]:
        z = np.full((len(ys), len(xs)), np.nan)
        for r in rows:
            z[ys.index(float(r["surrounding_strength"])), xs.index(float(r["bridge_strength"]))] = float(r.get(metric) or 0.0)
        z[np.isnan(z)] = 0.0
        fig = go.Figure(data=[go.Surface(x=xs, y=ys, z=z, colorscale="Viridis", colorbar=dict(title=ztitle))])
        fig.update_layout(
            title=title,
            template="plotly_white",
            margin=dict(l=0, r=0, b=0, t=48),
            scene=dict(
                xaxis_title="Bridge evidence strength",
                yaxis_title="Surrounding evidence strength",
                zaxis_title=ztitle,
                camera=dict(eye=dict(x=1.55, y=1.65, z=1.15)),
            ),
        )
        figs.append(_write(fig, fname))
    return figs


# Override generate_3d with v5-aware version.
def generate_3d() -> list[str]:
    figures: list[str] = []
    exp1 = _load("exp1_synthetic_chain_advanced.json")
    exp3 = _load("exp3_hallucination_stress_advanced.json")
    exp4 = _load("exp4_parameter_sweep.json")
    exp5 = _load("exp5_pole_source_ablation.json")
    exp6 = _load("exp6_adversarial_bridge.json")
    exp8 = _load("exp8_bridge_difficulty_sweep.json")
    if exp1:
        figures += plot_exp1_3d(exp1)
    if exp3:
        figures += plot_exp3_3d(exp3)
    if exp4:
        figures += plot_exp4_3d(exp4)
    if exp5:
        figures += plot_exp5_3d(exp5)
    if exp6:
        figures += plot_exp6_3d(exp6)
    if exp8:
        figures += plot_exp8_3d(exp8)
    manifest = RESULTS_DIR / "figure_3d_manifest.json"
    manifest.write_text(json.dumps(figures, ensure_ascii=False, indent=2), encoding="utf-8")
    return figures

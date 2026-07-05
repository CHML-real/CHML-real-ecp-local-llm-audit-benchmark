from __future__ import annotations

import argparse
import json
import os
import platform
from datetime import datetime

from experiments.config import ExperimentConfig, RESULTS_DIR, seed_everything
from experiments.llm_client import LLMClient, check_connection
from experiments import (
    exp1_synthetic_chain,
    exp2_multihop_qa,
    exp3_hallucination_stress,
    exp4_parameter_sweep,
    exp5_pole_source_ablation,
    exp6_adversarial_bridge,
    exp7_mechanism_ablation,
    exp8_bridge_difficulty_sweep,
    exp9_selective_prediction,
    exp10_zero_evidence_gating,
    exp11_partial_bridge_thresholds,
    exp12_residue_vs_mask,
    exp13_llm_evidence_chain_qa,
    exp14_ecp_audit_llm_chains,
    exp15_local_model_comparison,
    exp16_weak_bridge_hallucination_audit,
    exp17_claim_decomposition_verification,
    exp18_self_consistency_bridge_audit,
    exp19_counterfactual_bridge_challenge,
    exp20_external_free_verifier_mode,
)
from experiments.visualize import generate_all
from experiments.visualize_3d import generate_3d
from experiments.report import generate_report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ECP multi-hop validation suite v8")
    p.add_argument("--profile", choices=["quick", "standard", "advanced", "paper"], default=os.environ.get("ECP_PROFILE", "standard"))
    p.add_argument("--seed", type=int, default=int(os.environ.get("ECP_SEED", "42")))
    p.add_argument("--exp1-chains", type=int, default=None)
    p.add_argument("--exp3-chains", type=int, default=None)
    p.add_argument("--exp2-limit", type=int, default=None)
    p.add_argument("--exp4-replicates", type=int, default=None)
    p.add_argument("--exp5-replicates", type=int, default=None)
    p.add_argument("--skip-exp6", action="store_true")
    p.add_argument("--skip-exp7", action="store_true")
    p.add_argument("--skip-exp8", action="store_true")
    p.add_argument("--skip-exp9", action="store_true")
    p.add_argument("--skip-exp10", action="store_true")
    p.add_argument("--skip-exp11", action="store_true")
    p.add_argument("--skip-exp12", action="store_true")
    p.add_argument("--skip-exp13", action="store_true")
    p.add_argument("--skip-exp14", action="store_true")
    p.add_argument("--skip-exp15", action="store_true")
    p.add_argument("--skip-exp16", action="store_true")
    p.add_argument("--skip-exp17", action="store_true")
    p.add_argument("--skip-exp18", action="store_true")
    p.add_argument("--skip-exp19", action="store_true")
    p.add_argument("--skip-exp20", action="store_true")
    p.add_argument("--exp13-limit", type=int, default=None)
    p.add_argument("--exp15-limit", type=int, default=None)
    p.add_argument("--exp17-limit", type=int, default=None)
    p.add_argument("--exp18-limit", type=int, default=None)
    p.add_argument("--exp18-samples", type=int, default=int(os.environ.get("ECP_CONSISTENCY_SAMPLES", "3")))
    p.add_argument("--exp19-limit", type=int, default=None)
    p.add_argument("--exp20-limit", type=int, default=None)
    p.add_argument("--skip-exp1", action="store_true")
    p.add_argument("--skip-exp2", action="store_true")
    p.add_argument("--skip-exp3", action="store_true")
    p.add_argument("--skip-exp4", action="store_true")
    p.add_argument("--skip-exp5", action="store_true")
    p.add_argument("--skip-viz", action="store_true")
    p.add_argument("--skip-3d", action="store_true", help="Skip interactive Plotly 3D HTML figures")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = ExperimentConfig(seed=args.seed, profile=args.profile).apply_profile()
    if args.exp1_chains is not None:
        cfg.n_exp1_chains = args.exp1_chains
    if args.exp3_chains is not None:
        cfg.n_exp3_chains = args.exp3_chains
    seed_everything(cfg.seed)

    client = LLMClient(model=cfg.ollama_model, url=cfg.ollama_url)
    print("=" * 72)
    print("ECP Multi-hop Validation v8")
    print(f"profile={cfg.profile} seed={cfg.seed} model={cfg.ollama_model} url={cfg.ollama_url}")
    print("=" * 72)
    if not (args.skip_exp2 and args.skip_exp13 and args.skip_exp15 and args.skip_exp17 and args.skip_exp18 and args.skip_exp19 and args.skip_exp20):
        # Only Exp2 needs Ollama. Exp1/3/4 can run fully deterministic.
        if not check_connection(client):
            raise SystemExit("Ollama connection failed. Use --skip-exp2 --skip-exp13 --skip-exp15 --skip-exp17 --skip-exp18 --skip-exp19 --skip-exp20 for deterministic-only runs.")
    else:
        print("[run_all] Skipping Ollama connection check because --skip-exp2 is set.")

    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "profile": cfg.profile,
        "seed": cfg.seed,
        "ollama_model": cfg.ollama_model,
        "ollama_url": cfg.ollama_url,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "experiments": {},
        "main_change_from_v6": "v8 adds adversarial local LLM audit: decomposition, separate hop verification, self-consistency, counterfactual bridge challenge, and answerer/verifier role split.",
    }

    if not args.skip_exp1:
        print("=" * 72)
        print("1/20 Exp1 controlled synthetic chain")
        exp1 = exp1_synthetic_chain.main(n_chains=cfg.n_exp1_chains, seed=cfg.seed)
        manifest["experiments"]["exp1"] = exp1.get("summary", {})

    if not args.skip_exp2:
        print("=" * 72)
        print("2/20 Exp2 multi-hop QA")
        exp2_limit = args.exp2_limit
        if exp2_limit is None and cfg.profile == "quick":
            exp2_limit = 4
        exp2 = exp2_multihop_qa.main(limit=exp2_limit)
        manifest["experiments"]["exp2"] = exp2.get("summary", {})

    if not args.skip_exp3:
        print("=" * 72)
        print("3/20 Exp3 unsupported-hop stress")
        exp3 = exp3_hallucination_stress.main(n_chains=cfg.n_exp3_chains, seed=cfg.seed)
        manifest["experiments"]["exp3"] = exp3.get("summary", {})

    if not args.skip_exp4:
        print("=" * 72)
        print("4/20 Exp4 parameter-sweep confidence landscape")
        exp4 = exp4_parameter_sweep.main(profile=cfg.profile, seed=cfg.seed, replicates=args.exp4_replicates)
        manifest["experiments"]["exp4"] = exp4.get("summary", {})


    if not args.skip_exp5:
        print("=" * 72)
        print("5/20 Exp5 pole-source ablation")
        exp5 = exp5_pole_source_ablation.main(profile=cfg.profile, seed=cfg.seed, replicates=args.exp5_replicates)
        manifest["experiments"]["exp5"] = exp5.get("summary", {})


    if not args.skip_exp6:
        print("=" * 72)
        print("6/20 Exp6 adversarial unsupported bridge")
        exp6 = exp6_adversarial_bridge.main(profile=cfg.profile, seed=cfg.seed)
        manifest["experiments"]["exp6"] = exp6.get("summary", {})

    if not args.skip_exp7:
        print("=" * 72)
        print("7/20 Exp7 mechanism ablation")
        exp7 = exp7_mechanism_ablation.main(profile=cfg.profile, seed=cfg.seed)
        manifest["experiments"]["exp7"] = exp7.get("summary", {})

    if not args.skip_exp8:
        print("=" * 72)
        print("8/20 Exp8 bridge-difficulty sweep")
        exp8 = exp8_bridge_difficulty_sweep.main(profile=cfg.profile, seed=cfg.seed)
        manifest["experiments"]["exp8"] = exp8.get("summary", {})

    if not args.skip_exp9:
        print("=" * 72)
        print("9/20 Exp9 selective prediction / risk-coverage")
        exp9 = exp9_selective_prediction.main(profile=cfg.profile, seed=cfg.seed)
        manifest["experiments"]["exp9"] = exp9.get("summary", {})

    if not args.skip_exp10:
        print("=" * 72)
        print("10/20 Exp10 explicit zero-evidence bridge gating")
        exp10 = exp10_zero_evidence_gating.main(profile=cfg.profile, seed=cfg.seed)
        manifest["experiments"]["exp10"] = exp10.get("summary", {})

    if not args.skip_exp11:
        print("=" * 72)
        print("11/20 Exp11 partial bridge evidence threshold sweep")
        exp11 = exp11_partial_bridge_thresholds.main(profile=cfg.profile, seed=cfg.seed)
        manifest["experiments"]["exp11"] = exp11.get("summary", {})

    if not args.skip_exp12:
        print("=" * 72)
        print("12/20 Exp12 residue-vs-mask comparison")
        exp12 = exp12_residue_vs_mask.main(profile=cfg.profile, seed=cfg.seed)
        manifest["experiments"]["exp12"] = exp12.get("summary", {})

    if not args.skip_exp13:
        print("=" * 72)
        print("13/20 Exp13 local LLM evidence-chain QA")
        exp13_limit = args.exp13_limit
        if exp13_limit is None and cfg.profile == "quick":
            exp13_limit = 4
        elif exp13_limit is None and cfg.profile == "standard":
            exp13_limit = 12
        exp13 = exp13_llm_evidence_chain_qa.main(limit=exp13_limit)
        manifest["experiments"]["exp13"] = exp13.get("summary", {})

    if not args.skip_exp14:
        print("=" * 72)
        print("14/20 Exp14 ECP audit of LLM-generated chains")
        exp14 = exp14_ecp_audit_llm_chains.main(profile=cfg.profile, seed=cfg.seed)
        manifest["experiments"]["exp14"] = exp14.get("summary", {})

    if not args.skip_exp15:
        print("=" * 72)
        print("15/20 Exp15 local model comparison")
        exp15_limit = args.exp15_limit
        if exp15_limit is None and cfg.profile == "quick":
            exp15_limit = 3
        exp15 = exp15_local_model_comparison.main(limit=exp15_limit)
        manifest["experiments"]["exp15"] = exp15.get("summary", {})

    if not args.skip_exp16:
        print("=" * 72)
        print("16/20 Exp16 weak-bridge hallucination audit")
        exp16 = exp16_weak_bridge_hallucination_audit.main(profile=cfg.profile, seed=cfg.seed)
        manifest["experiments"]["exp16"] = exp16.get("summary", {})


    if not args.skip_exp17:
        print("=" * 72)
        print("17/20 Exp17 claim decomposition + separate verification")
        exp17_limit = args.exp17_limit
        if exp17_limit is None and cfg.profile == "quick":
            exp17_limit = 4
        elif exp17_limit is None and cfg.profile == "standard":
            exp17_limit = 10
        exp17 = exp17_claim_decomposition_verification.main(limit=exp17_limit)
        manifest["experiments"]["exp17"] = exp17.get("summary", {})

    if not args.skip_exp18:
        print("=" * 72)
        print("18/20 Exp18 self-consistency bridge audit")
        exp18_limit = args.exp18_limit
        if exp18_limit is None and cfg.profile == "quick":
            exp18_limit = 3
        elif exp18_limit is None and cfg.profile == "standard":
            exp18_limit = 6
        exp18 = exp18_self_consistency_bridge_audit.main(limit=exp18_limit, samples=args.exp18_samples)
        manifest["experiments"]["exp18"] = exp18.get("summary", {})

    if not args.skip_exp19:
        print("=" * 72)
        print("19/20 Exp19 counterfactual bridge challenge")
        exp19_limit = args.exp19_limit
        if exp19_limit is None and cfg.profile == "quick":
            exp19_limit = 4
        elif exp19_limit is None and cfg.profile == "standard":
            exp19_limit = 8
        exp19 = exp19_counterfactual_bridge_challenge.main(limit=exp19_limit)
        manifest["experiments"]["exp19"] = exp19.get("summary", {})

    if not args.skip_exp20:
        print("=" * 72)
        print("20/20 Exp20 external-free verifier mode")
        exp20_limit = args.exp20_limit
        if exp20_limit is None and cfg.profile == "quick":
            exp20_limit = 3
        elif exp20_limit is None and cfg.profile == "standard":
            exp20_limit = 6
        exp20 = exp20_external_free_verifier_mode.main(limit=exp20_limit)
        manifest["experiments"]["exp20"] = exp20.get("summary", {})

    if not args.skip_viz:
        print("=" * 72)
        print("Generating figures and HTML report")
        figs = generate_all()
        figs3d = [] if args.skip_3d else generate_3d()
        report = generate_report()
        manifest["figures"] = figs
        manifest["figures_3d"] = figs3d
        manifest["report"] = str(report)

    path = RESULTS_DIR / "run_manifest.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=" * 72)
    print(f"Done. Manifest: {path}")
    print(f"Report: {RESULTS_DIR / 'advanced_report.html'}")


if __name__ == "__main__":
    main()

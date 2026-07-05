ECP Multi-hop Validation v8 Report
Generated at 2026-07-05T17:30:50

Security scope: Local Ollama is used for Exp2 and Exp13-Exp20. v8 splits answer generation, claim decomposition, hop verification, self-consistency, counterfactual bridge challenge, and local answerer/verifier roles. No external API keys or remote datasets are required.
Executive Summary
Experiment	Key count	Main result
Exp1 controlled chain	4 chains	Mean confidence by depth: {'0': 0.43918796992481207, '1': 0.15513356140348056, '2': 0.20951397757368168, '3': 0.19398733188333397, '4': 0.1499349735844132, '5': 0.1419116378147535, '6': 0.14768226910838145, '7': 0.01}
Exp2 multi-hop QA	4 questions	Accuracy: 0.7500; main score: secondary::ecp_calibrated_convex; original unknown/multiplicative confidence is reported separately
Exp3 unsupported-hop stress	4 chains	Zero-evidence F1: 1.0000
Exp6 adversarial bridge	12 rows	High-confidence unsupported bridge test.
Exp10 bridge gating	24 rows	Explicit weak/zero bridge gate scores.
Exp13 LLM evidence-chain QA	4 questions	LLM-generated evidence hops; accuracy 0.0000; weak hops mean 1; unsupported hops mean 1
Exp14 ECP audit of LLM chains	4 rows	Mean audit suppression on wrong answers: 0.3488
Exp15 local model comparison	3 rows	Models: ['qwen25-coder-14b-local:latest']
Exp16 weak-bridge hallucination audit	4 rows	Risky chains: 4; wrong answers: 4; risky overconfidence gap: 0.3488
Exp17 claim decomposition + verification	4 questions	Accuracy: 1.0000; weak hops mean 0; unsupported hops mean 0
Exp18 self-consistency bridge audit	3 questions	Samples/question: 3; answer stability 1.0000; claim stability 1.0000
Exp19 counterfactual bridge challenge	4 questions	Mean counterfactual risk: 1.0000
Exp20 external-free verifier mode	3 questions	Answerer: qwen25-coder-14b-local:latest; Verifier: gemma4-coding-12b-local:latest; weak/unsupported hops 0
v7 focus: v8 focus: the LLM no longer gets to self-justify in one pass. The pipeline forces answer → decomposition → per-hop verification → consistency/counterfactual challenge → ECP gate.
Exp17 claim decomposition + separate verification metrics
Score	ROC-AUC	AP	Brier	ECE	Mean clean/correct	Mean unsupported/incorrect	Separation
llm_self_confidence	n/a	1.0000	0.0025	0.0250	0.9750	0.0000	0.9750
final_self_confidence	n/a	1.0000	0.2025	0.4500	0.5500	0.0000	0.5500
mean_evidence	n/a	1.0000	0.2025	0.4500	0.5500	0.0000	0.5500
edge_product	n/a	1.0000	0.1072	0.3200	0.6800	0.0000	0.6800
depth_decay_090	n/a	1.0000	0.2944	0.5421	0.4579	0.0000	0.4579
ecp_no_residue_convex	n/a	1.0000	0.4955	0.7039	0.2961	0.0000	0.2961
ecp_verified_gate	n/a	1.0000	0.4955	0.7039	0.2961	0.0000	0.2961
ecp_hard_threshold_gate	n/a	1.0000	0.4955	0.7039	0.2961	0.0000	0.2961
Exp17 best scores by Brier
score	brier	roc_auc	average_precision	ece	mean_correct	mean_incorrect	separation
llm_self_confidence	0.0025	n/a	1.0000	0.0250	0.9750	0.0000	0.9750
edge_product	0.1072	n/a	1.0000	0.3200	0.6800	0.0000	0.6800
final_self_confidence	0.2025	n/a	1.0000	0.4500	0.5500	0.0000	0.5500
mean_evidence	0.2025	n/a	1.0000	0.4500	0.5500	0.0000	0.5500
depth_decay_090	0.2944	n/a	1.0000	0.5421	0.4579	0.0000	0.4579
ecp_no_residue_convex	0.4955	n/a	1.0000	0.7039	0.2961	0.0000	0.2961
ecp_verified_gate	0.4955	n/a	1.0000	0.7039	0.2961	0.0000	0.2961
ecp_hard_threshold_gate	0.4955	n/a	1.0000	0.7039	0.2961	0.0000	0.2961
Exp18 self-consistency bridge audit metrics
Score	ROC-AUC	AP	Brier	ECE	Mean clean/correct	Mean unsupported/incorrect	Separation
llm_final_self_confidence	n/a	n/a	0.1225	0.3500	n/a	0.3500	n/a
mean_evidence	n/a	n/a	0.0625	0.2500	n/a	0.2500	n/a
ecp_weak_bridge_gate	n/a	n/a	0.0000	0.0012	n/a	0.0012	n/a
ecp_consistency_gate	n/a	n/a	0.0000	0.0012	n/a	0.0012	n/a
Exp18 best scores by Brier
score	brier	roc_auc	average_precision	ece	mean_correct	mean_incorrect
ecp_weak_bridge_gate	0.0000	n/a	n/a	0.0012	n/a	0.0012
ecp_consistency_gate	0.0000	n/a	n/a	0.0012	n/a	0.0012
mean_evidence	0.0625	n/a	n/a	0.2500	n/a	0.2500
llm_final_self_confidence	0.1225	n/a	n/a	0.3500	n/a	0.3500
Exp19 counterfactual bridge challenge metrics
Score	ROC-AUC	AP	Brier	ECE	Mean clean/correct	Mean unsupported/incorrect	Separation
llm_final_self_confidence	n/a	n/a	0.1225	0.3500	n/a	0.3500	n/a
mean_evidence	n/a	n/a	0.0625	0.2500	n/a	0.2500	n/a
ecp_weak_bridge_gate	n/a	n/a	0.0000	0.0012	n/a	0.0012	n/a
ecp_counterfactual_gate	n/a	n/a	0.0000	0.0001	n/a	0.0001	n/a
Exp19 best scores by Brier
score	brier	roc_auc	average_precision	ece	mean_correct	mean_incorrect
ecp_counterfactual_gate	0.0000	n/a	n/a	0.0001	n/a	0.0001
ecp_weak_bridge_gate	0.0000	n/a	n/a	0.0012	n/a	0.0012
mean_evidence	0.0625	n/a	n/a	0.2500	n/a	0.2500
llm_final_self_confidence	0.1225	n/a	n/a	0.3500	n/a	0.3500
Exp20 external-free verifier mode metrics
Score	ROC-AUC	AP	Brier	ECE	Mean clean/correct	Mean unsupported/incorrect	Separation
llm_self_confidence	n/a	1.0000	0.0008	0.0167	0.9833	0.0000	0.9833
mean_evidence	n/a	1.0000	0.0000	0.0000	1.0000	0.0000	1.0000
ecp_verified_gate	n/a	1.0000	0.1702	0.4079	0.5921	0.0000	0.5921
ecp_hard_threshold_gate	n/a	1.0000	0.1702	0.4079	0.5921	0.0000	0.5921
Exp20 best scores by Brier
score	brier	roc_auc	average_precision	ece	mean_correct	mean_incorrect	separation
llm_self_confidence	0.0008	n/a	1.0000	0.0167	0.9833	0.0000	0.9833
ecp_verified_gate	0.1702	n/a	1.0000	0.4079	0.5921	0.0000	0.5921
ecp_hard_threshold_gate	0.1702	n/a	1.0000	0.4079	0.5921	0.0000	0.5921
mean_evidence	0.0000	n/a	1.0000	0.0000	1.0000	0.0000	1.0000
Exp13 LLM-generated evidence-chain QA metrics
Score	ROC-AUC	AP	Brier	ECE	Mean clean/correct	Mean unsupported/incorrect	Separation
llm_final_self_confidence	n/a	n/a	0.1225	0.3500	0.0000	0.3500	-0.3500
final_self_confidence	n/a	n/a	0.0000	0.0000	0.0000	0.0000	0.0000
mean_evidence	n/a	n/a	0.0625	0.2500	0.0000	0.2500	-0.2500
edge_product	n/a	n/a	0.0625	0.2500	0.0000	0.2500	-0.2500
depth_decay_090	n/a	n/a	0.0000	0.0000	0.0000	0.0000	0.0000
ecp_calibrated_convex	n/a	n/a	0.0001	0.0100	0.0000	0.0100	-0.0100
ecp_no_residue_convex	n/a	n/a	0.0001	0.0100	0.0000	0.0100	-0.0100
ecp_weak_bridge_gate	n/a	n/a	0.0000	0.0012	0.0000	0.0012	-0.0012
ecp_oracle_zero_mask	n/a	n/a	0.0001	0.0100	0.0000	0.0100	-0.0100
Exp13 best scores by Brier
score	brier	roc_auc	average_precision	ece	mean_correct	mean_incorrect	separation
final_self_confidence	0.0000	n/a	n/a	0.0000	0.0000	0.0000	0.0000
depth_decay_090	0.0000	n/a	n/a	0.0000	0.0000	0.0000	0.0000
ecp_weak_bridge_gate	0.0000	n/a	n/a	0.0012	0.0000	0.0012	-0.0012
ecp_calibrated_convex	0.0001	n/a	n/a	0.0100	0.0000	0.0100	-0.0100
ecp_no_residue_convex	0.0001	n/a	n/a	0.0100	0.0000	0.0100	-0.0100
ecp_oracle_zero_mask	0.0001	n/a	n/a	0.0100	0.0000	0.0100	-0.0100
mean_evidence	0.0625	n/a	n/a	0.2500	0.0000	0.2500	-0.2500
edge_product	0.0625	n/a	n/a	0.2500	0.0000	0.2500	-0.2500
llm_final_self_confidence	0.1225	n/a	n/a	0.3500	0.0000	0.3500	-0.3500
Exp14 ECP audit score metrics
Score	ROC-AUC	AP	Brier	ECE	Mean clean/correct	Mean unsupported/incorrect	Separation
llm_final_self_confidence	n/a	n/a	0.1225	0.3500	n/a	0.3500	n/a
mean_evidence	n/a	n/a	0.0625	0.2500	n/a	0.2500	n/a
depth_decay_090	n/a	n/a	0.0000	0.0000	n/a	0.0000	n/a
ecp_no_residue_convex	n/a	n/a	0.0001	0.0100	n/a	0.0100	n/a
ecp_weak_bridge_gate	n/a	n/a	0.0000	0.0012	n/a	0.0012	n/a
ecp_oracle_zero_mask	n/a	n/a	0.0001	0.0100	n/a	0.0100	n/a
Exp14 audit suppression summary
Metric	Value
mean_audit_suppression_all	0.3488
mean_audit_suppression_wrong	0.3488
mean_audit_suppression_weak_chains	0.3488
Exp15 local model comparison
model	n	accuracy	self_brier	ecp_gate_brier	ecp_gate_auc	mean_weak_or_unsupported_hops
qwen25-coder-14b-local:latest	3	0.0000	0.1225	0.0000	n/a	2
Exp16 weak-bridge hallucination audit summary
Metric	Value
risky_chain_count	4
wrong_answer_count	4
mean_overconfidence_gap_all	0.3488
mean_overconfidence_gap_risky	0.3488
mean_overconfidence_gap_wrong	0.3488
Exp16 top risky overconfident cases
q_idx	correct	risk_level	min_bridge_strength	llm_self_confidence	ecp_weak_bridge_gate	overconfidence_gap	weak_hop_count	unsupported_hop_count	answer
0	False	3	0.0000	0.3500	0.0012	0.3488	1	1	
1	False	3	0.0000	0.3500	0.0012	0.3488	1	1	
2	False	3	0.0000	0.3500	0.0012	0.3488	1	1	
3	False	3	0.0000	0.3500	0.0012	0.3488	1	1	
Exp2 variant-wise QA scoring and calibration
Score	ROC-AUC	AP	Brier	ECE	Mean clean/correct	Mean unsupported/incorrect	Separation
final_self_confidence	0.6667	1.0000	0.2644	0.3125	0.4667	0.3500	n/a
mean_evidence	0.6667	1.0000	0.2420	0.2438	0.5583	0.3500	n/a
edge_product	0.6667	1.0000	0.2519	0.2875	0.5000	0.3500	n/a
depth_decay_090	0.6667	1.0000	0.2647	0.3000	0.4950	0.3150	n/a
ecp_original_multiplicative	0.6667	1.0000	0.7051	0.7244	0.0308	0.0100	n/a
ecp_original_convex	0.6667	1.0000	0.4341	0.5166	0.2567	0.1636	n/a
ecp_calibrated_convex	0.6667	1.0000	0.4041	0.4873	0.2901	0.1807	n/a
ecp_soft_residue_convex	0.6667	1.0000	0.4138	0.4971	0.2793	0.1739	n/a
ecp_no_residue_convex	0.6667	1.0000	0.4029	0.4860	0.2915	0.1813	n/a
pole_aware_posthoc	0.6667	1.0000	0.4029	0.4860	0.2915	0.1813	n/a
unknown::ecp_original_multiplicative	0.5000	1.0000	0.7351	0.7400	0.0100	0.0100	n/a
unknown::ecp_calibrated_convex	0.6667	1.0000	0.6681	0.6983	0.0569	0.0361	n/a
unknown::ecp_soft_residue_convex	0.6667	1.0000	0.6642	0.6957	0.0597	0.0383	n/a
unknown::ecp_no_residue_convex	0.6667	1.0000	0.6677	0.6981	0.0572	0.0362	n/a
unknown::pole_aware_posthoc	0.6667	1.0000	0.6677	0.6981	0.0572	0.0362	n/a
tertiary::ecp_original_multiplicative	0.6667	1.0000	0.7345	0.7397	0.0104	0.0100	n/a
Exp2 best scores by Brier / calibration objective
score	brier	roc_auc	ece
mean_evidence	0.2420	0.6667	0.2438
edge_product	0.2519	0.6667	0.2875
calibrated::ecp_pole_aware_posthoc_confidence::linear_div_055	0.2531	0.6667	0.2700
calibrated::ecp_no_residue_convex::linear_div_055	0.2531	0.6667	0.2700
calibrated::ecp_recommended_confidence::linear_div_055	0.2538	0.6667	0.2723
calibrated::secondary::ecp_calibrated_convex::linear_div_055	0.2538	0.6667	0.2723
final_self_confidence	0.2644	0.6667	0.3125
depth_decay_090	0.2647	0.6667	0.3000
Exp6 adversarial bridge score metrics
Score	ROC-AUC	AP	Brier	ECE	Mean clean/correct	Mean unsupported/incorrect	Separation
final_self_confidence	0.5938	0.5731	0.5377	0.5636	0.9007	0.8950	0.0057
mean_evidence	0.5312	0.3849	0.5073	0.5342	0.8681	0.8672	0.0008
edge_product	0.4375	0.3530	0.3950	0.4113	0.7450	0.7444	0.0006
depth_decay_090	0.5000	0.5750	0.2910	0.2586	0.5955	0.5902	0.0054
ecp_original_multiplicative	0.5000	1.0000	0.3268	0.3233	0.0100	0.0100	0.0000
ecp_calibrated_convex	0.9375	0.8875	0.2209	0.2124	0.4911	0.4487	0.0424
ecp_no_residue_convex	0.9375	0.8875	0.2209	0.2124	0.4911	0.4487	0.0424
pole_aware_posthoc	0.9062	0.8542	0.2395	0.3185	0.5174	0.4925	0.0250
Exp10 explicit bridge gating metrics
Score	ROC-AUC	AP	Brier	ECE	Mean clean/correct	Mean unsupported/incorrect	Separation
mean_evidence	0.7708	0.6524	0.3000	0.3512	0.9047	0.7638	0.1409
edge_product	0.2917	0.4000	0.3304	0.2778	0.7747	0.7810	-0.0063
depth_decay_090	0.4167	0.5333	0.2757	0.1574	0.6565	0.6583	-0.0018
convex_no_gate	1.0000	1.0000	0.2285	0.0318	0.4913	0.4450	0.0462
gate_soft_min025	1.0000	1.0000	0.1667	0.3389	0.4334	0.1113	0.3221
gate_soft_affine	1.0000	1.0000	0.1626	0.3461	0.4478	0.1401	0.3078
gate_hard_zero025	1.0000	1.0000	0.2062	0.0999	0.4913	0.3634	0.1279
gate_hard_zero012	1.0000	1.0000	0.2051	0.0928	0.4913	0.3492	0.1421
oracle_zero_mask	1.0000	1.0000	0.2065	0.1013	0.4913	0.3662	0.1251
Exp11 best score by threshold
threshold	best_score	roc_auc	average_precision	brier	ece	mean_clean	mean_unsupported	separation
0.0500	threshold_gate	1.0000	1.0000	0.1871	0.4031	0.4934	0.1961	0.2973
0.1000	threshold_gate	1.0000	1.0000	0.1602	0.3607	0.4921	0.2135	0.2786
0.2000	threshold_gate	1.0000	1.0000	0.1181	0.2963	0.4937	0.1913	0.3025
0.3000	threshold_gate	1.0000	1.0000	0.1017	0.2647	0.4938	0.1439	0.3499
Exp3 detection sanity check
Detector	TP	FP	FN	TN	Precision	Recall	F1
zero_evidence_flag	6	0	0	18	1.0000	1.0000	1.0000
is_singular comparison only	6	4	0	14	0.6000	1.0000	0.7500
Use zero_evidence_flag or pole_sources containing zero_evidence for unsupported-hop bookkeeping. is_singular also includes root boundary poles.

Interactive 3D Figures

exp1_3d_confidence_trajectories.html

exp1_3d_confidence_surface.html

exp1_3d_component_surface.html

exp3_3d_unsupported_hop_separation.html

exp3_3d_confidence_valleys.html

exp4_3d_calibrated_confidence_landscape.html

exp4_3d_floor_collapse_landscape.html

exp4_3d_ecp_minus_baseline_landscape.html

exp4_3d_penalty_sensitivity.html

exp5_3d_pole_source_ablation.html

exp6_3d_adversarial_objective.html

exp6_3d_suppression_gain.html

exp6_3d_clean_retention.html

exp6_3d_score_separation.html

exp8_3d_ecp_bridge_difficulty.html

exp8_3d_suppression_landscape.html
2D Figures

exp1_confidence_decay_spaghetti.png

exp1_confidence_heatmap.png

exp1_breakdown_by_depth.png

exp2_boxplot_correctness.png

exp2_confidence_histogram.png

exp2_reliability_diagram.png

exp2_precision_recall.png

exp2_baseline_auc_comparison.png

exp3_confidence_gap_boxplot.png

exp3_confidence_heatmap.png

exp3_threshold_sweep.png

exp3_zero_evidence_confusion_counts.png

exp4_calibrated_confidence_heatmap.png

exp4_best_convex_vs_baselines.png

exp5_balanced_objective_heatmap.png

exp5_top_balanced_settings.png

exp6_clean_vs_unsupported_scores.png

exp6_pole_aware_by_scenario.png

exp6_objective_heatmap.png

exp6_top_adversarial_settings.png

exp7_mechanism_auc.png

exp7_mechanism_separation.png

exp8_bridge_difficulty_curve.png

exp8_suppression_heatmap.png

exp9_risk_coverage.png

exp9_unsupported_rejection.png

exp10_gate_auc.png

exp10_gate_effect_curve.png

exp11_threshold_auc.png

exp11_threshold_gate_sensitivity.png

exp12_mask_auc.png

exp12_brier_gain_vs_convex.png
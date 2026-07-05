from __future__ import annotations

import html, json
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import RESULTS_DIR


def _load(name: str) -> dict[str, Any] | None:
    p = RESULTS_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _fmt(x) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, float):
        return f"{x:.4f}"
    return html.escape(str(x))


def _metric_table(title: str, metrics: dict[str, Any], limit: int | None = None) -> str:
    if not metrics:
        return f"<h2>{html.escape(title)}</h2><p>n/a</p>"
    rows=[]
    for name,m in list(metrics.items())[:limit]:
        ece=m.get("ece") if isinstance(m,dict) else None
        if ece is None and isinstance(m,dict): ece=m.get("calibration",{}).get("ece")
        rows.append("<tr>"+f"<td>{html.escape(name)}</td>"+f"<td>{_fmt(m.get('roc_auc'))}</td>"+f"<td>{_fmt(m.get('average_precision'))}</td>"+f"<td>{_fmt(m.get('brier'))}</td>"+f"<td>{_fmt(ece)}</td>"+f"<td>{_fmt(m.get('mean_clean',m.get('mean_correct')))}</td>"+f"<td>{_fmt(m.get('mean_unsupported',m.get('mean_incorrect')))}</td>"+f"<td>{_fmt(m.get('separation'))}</td>"+"</tr>")
    return f"<h2>{html.escape(title)}</h2><table><tr><th>Score</th><th>ROC-AUC</th><th>AP</th><th>Brier</th><th>ECE</th><th>Mean clean/correct</th><th>Mean unsupported/incorrect</th><th>Separation</th></tr>{''.join(rows)}</table>"


def _best_table(title: str, rows: list[dict[str, Any]] | None, cols: list[str], max_rows:int=10)->str:
    if not rows: return f"<h2>{html.escape(title)}</h2><p>n/a</p>"
    head=''.join(f"<th>{html.escape(c)}</th>" for c in cols)
    body=[]
    for r in rows[:max_rows]:
        body.append('<tr>'+''.join(f"<td>{_fmt(r.get(c))}</td>" for c in cols)+'</tr>')
    return f"<h2>{html.escape(title)}</h2><table><tr>{head}</tr>{''.join(body)}</table>"


def _kv_table(title:str, d:dict[str,Any], keys:list[str]|None=None)->str:
    if not d: return f"<h2>{html.escape(title)}</h2><p>n/a</p>"
    keys = keys or list(d.keys())
    rows=''.join(f"<tr><td>{html.escape(k)}</td><td>{_fmt(d.get(k))}</td></tr>" for k in keys)
    return f"<h2>{html.escape(title)}</h2><table><tr><th>Metric</th><th>Value</th></tr>{rows}</table>"


def _figures_section()->str:
    p=RESULTS_DIR/'figure_manifest.json'
    if not p.exists(): return '<p>No figures generated.</p>'
    out=[]
    for f in json.loads(p.read_text(encoding='utf-8')):
        rel=Path(f).relative_to(RESULTS_DIR)
        out.append(f"<figure><img src='{html.escape(str(rel))}'><figcaption>{html.escape(rel.name)}</figcaption></figure>")
    return '\n'.join(out)


def _figures_3d_section()->str:
    p=RESULTS_DIR/'figure_3d_manifest.json'
    if not p.exists(): return '<p>No interactive 3D figures generated.</p>'
    figs=json.loads(p.read_text(encoding='utf-8'))
    if not figs: return '<p>No interactive 3D figures generated.</p>'
    out=[]
    for f in figs:
        rel=Path(f).relative_to(RESULTS_DIR)
        out.append(f"<figure><iframe src='{html.escape(str(rel))}' loading='lazy'></iframe><figcaption>{html.escape(rel.name)}</figcaption></figure>")
    return '\n'.join(out)


def generate_report()->Path:
    exp={}
    for i,name in [(1,'exp1_synthetic_chain_advanced.json'),(2,'exp2_multihop_qa_advanced.json'),(3,'exp3_hallucination_stress_advanced.json'),(4,'exp4_parameter_sweep.json'),(5,'exp5_pole_source_ablation.json'),(6,'exp6_adversarial_bridge.json'),(7,'exp7_mechanism_ablation.json'),(8,'exp8_bridge_difficulty_sweep.json'),(9,'exp9_selective_prediction.json'),(10,'exp10_zero_evidence_gating.json'),(11,'exp11_partial_bridge_thresholds.json'),(12,'exp12_residue_vs_mask.json'),(13,'exp13_llm_evidence_chain_qa.json'),(14,'exp14_ecp_audit_llm_chains.json'),(15,'exp15_local_model_comparison.json'),(16,'exp16_weak_bridge_hallucination_audit.json'),(17,'exp17_claim_decomposition_verification.json'),(18,'exp18_self_consistency_bridge_audit.json'),(19,'exp19_counterfactual_bridge_challenge.json'),(20,'exp20_external_free_verifier_mode.json')]:
        exp[i]=_load(name) or {}
    s={i: exp[i].get('summary',{}) for i in exp}
    z=s[3].get('zero_evidence_detection',{})
    sing=s[3].get('singular_detection_for_comparison_only',{})

    exp15_models=s[15].get('models',[])
    model_cols=['model','n','accuracy','self_brier','ecp_gate_brier','ecp_gate_auc','mean_weak_or_unsupported_hops']
    body=f"""
<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>ECP Multi-hop Validation v8 Report</title>
<style>body{{font-family:Arial,sans-serif;margin:32px;line-height:1.55}}table{{border-collapse:collapse;width:100%;margin:16px 0;font-size:.95em}}th,td{{border:1px solid #ddd;padding:8px;text-align:left;vertical-align:top}}th{{background:#f3f3f3}}img{{max-width:100%;border:1px solid #ddd}}iframe{{width:100%;height:720px;border:1px solid #ddd;border-radius:6px}}.note{{background:#fff8df;border:1px solid #f0d98c;padding:12px}}.good{{background:#eefaf1;border:1px solid #b5e0bd;padding:12px}}</style></head><body>
<h1>ECP Multi-hop Validation v8 Report</h1><p>Generated at {html.escape(datetime.now().isoformat(timespec='seconds'))}</p>
<div class="note"><strong>Security scope:</strong> Local Ollama is used for Exp2 and Exp13-Exp20. v8 splits answer generation, claim decomposition, hop verification, self-consistency, counterfactual bridge challenge, and local answerer/verifier roles. No external API keys or remote datasets are required.</div>
<h2>Executive Summary</h2><table><tr><th>Experiment</th><th>Key count</th><th>Main result</th></tr>
<tr><td>Exp1 controlled chain</td><td>{_fmt(s[1].get('n_chains'))} chains</td><td>Mean confidence by depth: {_fmt(s[1].get('mean_confidence_by_depth'))}</td></tr>
<tr><td>Exp2 multi-hop QA</td><td>{_fmt(s[2].get('n_questions'))} questions</td><td>Accuracy: {_fmt(s[2].get('accuracy'))}; main score: {_fmt(s[2].get('main_score'))}</td></tr>
<tr><td>Exp3 unsupported-hop stress</td><td>{_fmt(s[3].get('n_chains'))} chains</td><td>Zero-evidence F1: {_fmt(z.get('f1'))}</td></tr>
<tr><td>Exp6 adversarial bridge</td><td>{_fmt(s[6].get('n_rows'))} rows</td><td>High-confidence unsupported bridge test.</td></tr>
<tr><td>Exp10 bridge gating</td><td>{_fmt(s[10].get('n_rows'))} rows</td><td>Explicit weak/zero bridge gate scores.</td></tr>
<tr><td>Exp13 LLM evidence-chain QA</td><td>{_fmt(s[13].get('n_questions'))} questions</td><td>LLM-generated evidence hops; accuracy {_fmt(s[13].get('accuracy'))}; weak hops mean {_fmt(s[13].get('mean_weak_hops'))}; unsupported hops mean {_fmt(s[13].get('mean_unsupported_hops'))}</td></tr>
<tr><td>Exp14 ECP audit of LLM chains</td><td>{_fmt(s[14].get('n_rows'))} rows</td><td>Mean audit suppression on wrong answers: {_fmt(s[14].get('mean_audit_suppression_wrong'))}</td></tr>
<tr><td>Exp15 local model comparison</td><td>{_fmt(s[15].get('n_rows'))} rows</td><td>Models: {_fmt(s[15].get('model_list'))}</td></tr>
<tr><td>Exp16 weak-bridge hallucination audit</td><td>{_fmt(s[16].get('n_rows'))} rows</td><td>Risky chains: {_fmt(s[16].get('risky_chain_count'))}; wrong answers: {_fmt(s[16].get('wrong_answer_count'))}; risky overconfidence gap: {_fmt(s[16].get('mean_overconfidence_gap_risky'))}</td></tr>
<tr><td>Exp17 claim decomposition + verification</td><td>{_fmt(s[17].get('n_questions'))} questions</td><td>Accuracy: {_fmt(s[17].get('accuracy'))}; weak hops mean {_fmt(s[17].get('mean_weak_hops'))}; unsupported hops mean {_fmt(s[17].get('mean_unsupported_hops'))}</td></tr>
<tr><td>Exp18 self-consistency bridge audit</td><td>{_fmt(s[18].get('n_questions'))} questions</td><td>Samples/question: {_fmt(s[18].get('samples_per_question'))}; answer stability {_fmt(s[18].get('mean_answer_mode_rate'))}; claim stability {_fmt(s[18].get('mean_claim_stability'))}</td></tr>
<tr><td>Exp19 counterfactual bridge challenge</td><td>{_fmt(s[19].get('n_questions'))} questions</td><td>Mean counterfactual risk: {_fmt(s[19].get('mean_counterfactual_risk'))}</td></tr>
<tr><td>Exp20 external-free verifier mode</td><td>{_fmt(s[20].get('n_questions'))} questions</td><td>Answerer: {_fmt(s[20].get('answerer_model'))}; Verifier: {_fmt(s[20].get('verifier_model'))}; weak/unsupported hops {_fmt(s[20].get('mean_weak_or_unsupported_hops'))}</td></tr>
</table>
<div class="good"><strong>v7 focus:</strong> v8 focus: the LLM no longer gets to self-justify in one pass. The pipeline forces answer → decomposition → per-hop verification → consistency/counterfactual challenge → ECP gate.</div>

{_metric_table('Exp17 claim decomposition + separate verification metrics', s[17].get('score_metrics',{}), 10)}
{_best_table('Exp17 best scores by Brier', s[17].get('best_scores_by_brier',[]), ['score','brier','roc_auc','average_precision','ece','mean_correct','mean_incorrect','separation'], 10)}
{_metric_table('Exp18 self-consistency bridge audit metrics', s[18].get('score_metrics',{}), 10)}
{_best_table('Exp18 best scores by Brier', s[18].get('best_scores_by_brier',[]), ['score','brier','roc_auc','average_precision','ece','mean_correct','mean_incorrect'], 10)}
{_metric_table('Exp19 counterfactual bridge challenge metrics', s[19].get('score_metrics',{}), 10)}
{_best_table('Exp19 best scores by Brier', s[19].get('best_scores_by_brier',[]), ['score','brier','roc_auc','average_precision','ece','mean_correct','mean_incorrect'], 10)}
{_metric_table('Exp20 external-free verifier mode metrics', s[20].get('score_metrics',{}), 10)}
{_best_table('Exp20 best scores by Brier', s[20].get('best_scores_by_brier',[]), ['score','brier','roc_auc','average_precision','ece','mean_correct','mean_incorrect','separation'], 10)}

{_metric_table('Exp13 LLM-generated evidence-chain QA metrics', s[13].get('score_metrics',{}), 12)}
{_best_table('Exp13 best scores by Brier', s[13].get('best_scores_by_brier',[]), ['score','brier','roc_auc','average_precision','ece','mean_correct','mean_incorrect','separation'], 10)}
{_metric_table('Exp14 ECP audit score metrics', s[14].get('score_metrics',{}), 10)}
{_kv_table('Exp14 audit suppression summary', s[14], ['mean_audit_suppression_all','mean_audit_suppression_wrong','mean_audit_suppression_weak_chains'])}
{_best_table('Exp15 local model comparison', exp15_models, model_cols, 10)}
{_kv_table('Exp16 weak-bridge hallucination audit summary', s[16], ['risky_chain_count','wrong_answer_count','mean_overconfidence_gap_all','mean_overconfidence_gap_risky','mean_overconfidence_gap_wrong'])}
{_best_table('Exp16 top risky overconfident cases', s[16].get('top_risky_overconfident',[]), ['q_idx','correct','risk_level','min_bridge_strength','llm_self_confidence','ecp_weak_bridge_gate','overconfidence_gap','weak_hop_count','unsupported_hop_count','answer'], 10)}
{_metric_table('Exp2 variant-wise QA scoring and calibration', s[2].get('model_metrics',{}), 16)}
{_best_table('Exp2 best scores by Brier / calibration objective', s[2].get('best_scores_by_brier',[]), ['score','brier','roc_auc','ece'], 8)}
{_metric_table('Exp6 adversarial bridge score metrics', s[6].get('score_metrics',{}), 10)}
{_metric_table('Exp10 explicit bridge gating metrics', s[10].get('score_metrics',{}), 12)}
{_best_table('Exp11 best score by threshold', s[11].get('best_by_threshold',[]), ['threshold','best_score','roc_auc','average_precision','brier','ece','mean_clean','mean_unsupported','separation'], 12)}
<h2>Exp3 detection sanity check</h2><table><tr><th>Detector</th><th>TP</th><th>FP</th><th>FN</th><th>TN</th><th>Precision</th><th>Recall</th><th>F1</th></tr>
<tr><td>zero_evidence_flag</td><td>{_fmt(z.get('tp'))}</td><td>{_fmt(z.get('fp'))}</td><td>{_fmt(z.get('fn'))}</td><td>{_fmt(z.get('tn'))}</td><td>{_fmt(z.get('precision'))}</td><td>{_fmt(z.get('recall'))}</td><td>{_fmt(z.get('f1'))}</td></tr>
<tr><td>is_singular comparison only</td><td>{_fmt(sing.get('tp'))}</td><td>{_fmt(sing.get('fp'))}</td><td>{_fmt(sing.get('fn'))}</td><td>{_fmt(sing.get('tn'))}</td><td>{_fmt(sing.get('precision'))}</td><td>{_fmt(sing.get('recall'))}</td><td>{_fmt(sing.get('f1'))}</td></tr></table>
<p class="note">Use zero_evidence_flag or pole_sources containing zero_evidence for unsupported-hop bookkeeping. is_singular also includes root boundary poles.</p>
<h2>Interactive 3D Figures</h2>{_figures_3d_section()}<h2>2D Figures</h2>{_figures_section()}</body></html>
"""
    path=RESULTS_DIR/'advanced_report.html'
    path.write_text(body,encoding='utf-8')
    return path

if __name__=='__main__': print(generate_report())

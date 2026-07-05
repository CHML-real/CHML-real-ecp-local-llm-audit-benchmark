from __future__ import annotations

"""Exp19: Counterfactual bridge challenge.

Challenge the weakest bridge in each LLM-generated chain: if this bridge were
unsupported, would the final answer still follow? This estimates bridge
necessity and applies a counterfactual gate.
"""

import json
from typing import Any

from .config import RESULTS_DIR
from .exp13_llm_evidence_chain_qa import _get_chain, build_chain, score_chain
from .llm_client import LLMClient
from .metrics import average_precision, brier_score, exact_or_alias_match, expected_calibration_error, mean, roc_auc, safe_float
from .questions import QUESTIONS


def _challenge_prompt(question: str, answer: str, bridge: str) -> str:
    return f"""
You are a skeptical counterfactual verifier.
Question: {question}
Answer: {answer}
Bridge claim to test: {bridge}
If this bridge claim were unsupported or false, would the answer still be justified?
Return JSON only:
{{"bridge_is_necessary":true,"answer_still_justified":false,"counterfactual_risk":0.0,"note":"short"}}
Rules: counterfactual_risk should be high when the answer depends on this bridge.
""".strip()


def _weakest_bridge(hops: list[dict[str,Any]]) -> dict[str,Any]:
    if not hops: return {'claim':'missing bridge','evidence_strength':0.0}
    candidates=hops[1:-1] if len(hops)>2 else hops
    def strength(h):
        try: return float(h.get('evidence_strength',0.3)) if isinstance(h,dict) else 0.3
        except Exception: return 0.3
    return min(candidates, key=strength)


def _metric(rows,score):
    y=[1 if r['correct'] else 0 for r in rows]
    s=[float(r.get(score,0.0)) for r in rows]
    return {'roc_auc':roc_auc(y,s),'average_precision':average_precision(y,s),'brier':brier_score(y,s),'ece':expected_calibration_error(y,s,n_bins=10).get('ece'),'mean_correct':mean([v for yy,v in zip(y,s) if yy]),'mean_incorrect':mean([v for yy,v in zip(y,s) if not yy])}


def main(limit: int | None = None) -> dict[str,Any]:
    client=LLMClient()
    qset=QUESTIONS[:limit] if limit else QUESTIONS[:8]
    rows=[]
    for i,q in enumerate(qset):
        print(f"[exp19] counterfactual bridge {i+1}/{len(qset)}: {q['question'][:60]}...")
        data=_get_chain(client,q['question'])
        final=str(data.get('final_answer','')).strip()
        nodes,edges,audit=build_chain(i,data.get('hops',[]))
        scores=score_chain(nodes,edges)
        weakest=_weakest_bridge(audit)
        chal=client.generate_json(_challenge_prompt(q['question'], final, str(weakest.get('claim',''))), temperature=0.0, fallback={'bridge_is_necessary':True,'answer_still_justified':False,'counterfactual_risk':0.65,'note':'fallback'})
        risk=safe_float(chal.get('counterfactual_risk',0.65),0.65)
        if chal.get('bridge_is_necessary') is True and chal.get('answer_still_justified') is False:
            risk=max(risk,0.75)
        cf_gate=max(0.12, 1.0-risk)
        rows.append({'q_idx':i,'question':q['question'],'answer':final,'correct':exact_or_alias_match(final,q['answers']),'weakest_bridge':weakest,'counterfactual':chal,'counterfactual_risk':risk,'ecp_weak_bridge_gate':scores['ecp_weak_bridge_gate'],'ecp_counterfactual_gate':scores['ecp_weak_bridge_gate']*cf_gate,'llm_final_self_confidence':safe_float(data.get('final_self_confidence',0.35),0.35),'mean_evidence':scores['mean_evidence']})
    metrics={s:_metric(rows,s) for s in ['llm_final_self_confidence','mean_evidence','ecp_weak_bridge_gate','ecp_counterfactual_gate']}
    summary={'n_questions':len(rows),'accuracy':sum(1 for r in rows if r['correct'])/len(rows) if rows else None,'mean_counterfactual_risk':mean([r['counterfactual_risk'] for r in rows]),'score_metrics':metrics,'best_scores_by_brier':sorted(([{'score':k,**v} for k,v in metrics.items()]),key=lambda r:r.get('brier') or 9)[:10]}
    out={'rows':rows,'summary':summary}
    path=RESULTS_DIR/'exp19_counterfactual_bridge_challenge.json'
    path.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f"[exp19] saved -> {path}")
    return out

if __name__=='__main__': main()

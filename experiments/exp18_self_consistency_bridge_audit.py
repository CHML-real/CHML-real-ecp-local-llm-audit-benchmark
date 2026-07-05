from __future__ import annotations

"""Exp18: Self-consistency bridge audit.

Sample multiple local evidence chains for the same question. If the weakest
bridge or bridge wording changes across samples, flag the chain as unstable and
apply a consistency gate.
"""

import json
from collections import Counter
from typing import Any

from .config import RESULTS_DIR
from .exp13_llm_evidence_chain_qa import _get_chain, build_chain, score_chain, weak_bridge_gate
from .llm_client import LLMClient
from .metrics import average_precision, brier_score, exact_or_alias_match, expected_calibration_error, mean, roc_auc, token_f1
from .questions import QUESTIONS


def _tokens(s: str) -> set[str]:
    return {t.lower() for t in ''.join(ch if ch.isalnum() else ' ' for ch in s).split() if len(t) > 2}


def _jaccard(a: str, b: str) -> float:
    A, B = _tokens(a), _tokens(b)
    return len(A & B) / len(A | B) if A or B else 1.0


def _stability(samples: list[dict[str, Any]]) -> tuple[float, float]:
    answers=[str(s.get('final_answer','')).strip().lower() for s in samples]
    ans_mode=Counter(answers).most_common(1)[0][1] / len(answers) if answers else 0.0
    bridge_claims=[]
    mins=[]
    for s in samples:
        hops=s.get('hops') or []
        if hops:
            mid=hops[1:-1] if len(hops)>2 else hops
            claim=' | '.join(str(h.get('claim','')) if isinstance(h,dict) else str(h) for h in mid)
            bridge_claims.append(claim)
    if len(bridge_claims)<2:
        claim_stab=0.5
    else:
        vals=[]
        for i in range(len(bridge_claims)):
            for j in range(i+1,len(bridge_claims)):
                vals.append(_jaccard(bridge_claims[i], bridge_claims[j]))
        claim_stab=mean(vals) or 0.0
    return ans_mode, claim_stab


def _metric(rows, score):
    y=[1 if r['correct'] else 0 for r in rows]
    s=[float(r.get(score,0.0)) for r in rows]
    return {"roc_auc":roc_auc(y,s),"average_precision":average_precision(y,s),"brier":brier_score(y,s),"ece":expected_calibration_error(y,s,n_bins=10).get('ece'),"mean_correct":mean([v for yy,v in zip(y,s) if yy]),"mean_incorrect":mean([v for yy,v in zip(y,s) if not yy])}


def main(limit: int | None = None, samples: int = 3) -> dict[str, Any]:
    client=LLMClient()
    qset=QUESTIONS[:limit] if limit else QUESTIONS[:8]
    rows=[]
    for i,q in enumerate(qset):
        print(f"[exp18] self-consistency {i+1}/{len(qset)} x{samples}: {q['question'][:60]}...")
        chains=[]
        for k in range(samples):
            chains.append(_get_chain(client, q['question']))
        ans_mode, claim_stability=_stability(chains)
        primary=chains[0]
        nodes, edges, audit = build_chain(i, primary.get('hops',[]))
        scores=score_chain(nodes,edges)
        final_answer=str(primary.get('final_answer','')).strip()
        correct=exact_or_alias_match(final_answer,q['answers'])
        consistency_gate=max(0.15, min(ans_mode, claim_stability))
        rows.append({
            'q_idx':i,'question':q['question'],'answer':final_answer,'correct':correct,
            'answer_f1':max(token_f1(final_answer,a) for a in q['answers']),
            'answer_mode_rate':ans_mode,'claim_stability':claim_stability,'consistency_gate':consistency_gate,
            'llm_final_self_confidence':float(primary.get('final_self_confidence') or 0.35),
            'ecp_weak_bridge_gate':scores['ecp_weak_bridge_gate'],
            'ecp_consistency_gate':scores['ecp_weak_bridge_gate']*consistency_gate,
            'mean_evidence':scores['mean_evidence'],
            'sample_answers':[str(s.get('final_answer','')) for s in chains],
        })
    metrics={s:_metric(rows,s) for s in ['llm_final_self_confidence','mean_evidence','ecp_weak_bridge_gate','ecp_consistency_gate']}
    summary={'n_questions':len(rows),'samples_per_question':samples,'accuracy':sum(1 for r in rows if r['correct'])/len(rows) if rows else None,'mean_answer_mode_rate':mean([r['answer_mode_rate'] for r in rows]),'mean_claim_stability':mean([r['claim_stability'] for r in rows]),'score_metrics':metrics,'best_scores_by_brier':sorted(([{'score':k,**v} for k,v in metrics.items()]),key=lambda r:r.get('brier') or 9)[:10]}
    out={'rows':rows,'summary':summary}
    path=RESULTS_DIR/'exp18_self_consistency_bridge_audit.json'
    path.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f"[exp18] saved -> {path}")
    return out

if __name__=='__main__': main()

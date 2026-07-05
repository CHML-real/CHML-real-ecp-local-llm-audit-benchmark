from __future__ import annotations

"""Exp20: External-free answerer/decomposer/verifier mode.

All roles are local Ollama. By default the same model is used, but users can set
ECP_ANSWERER_MODEL and ECP_VERIFIER_MODEL to separate local models.
"""

import json, os
from typing import Any

from .config import RESULTS_DIR
from .exp17_claim_decomposition_verification import _answer_prompt, _decompose_prompt, _verify_prompt, _safe_hops, _build_chain, _score, _metric
from .llm_client import LLMClient
from .metrics import exact_or_alias_match, mean, safe_float
from .questions import QUESTIONS


def main(limit: int | None = None) -> dict[str,Any]:
    answerer_model=os.environ.get('ECP_ANSWERER_MODEL') or os.environ.get('OLLAMA_MODEL')
    verifier_model=os.environ.get('ECP_VERIFIER_MODEL') or answerer_model
    answerer=LLMClient(model=answerer_model)
    verifier=LLMClient(model=verifier_model)
    qset=QUESTIONS[:limit] if limit else QUESTIONS[:6]
    rows=[]
    for i,q in enumerate(qset):
        print(f"[exp20] external-free verifier {i+1}/{len(qset)}: {q['question'][:60]}...")
        ans=answerer.generate_json(_answer_prompt(q['question']),temperature=0.1,fallback={'final_answer':'','final_self_confidence':0.35})
        final=str(ans.get('final_answer','')).strip()
        decomp=answerer.generate_json(_decompose_prompt(q['question'],final),temperature=0.2,fallback={})
        hops=_safe_hops(decomp)
        verified=[]
        for h in hops:
            v=verifier.generate_json(_verify_prompt(q['question'],final,h['claim']),temperature=0.0,fallback={'support_label':'weak','evidence_strength':0.2,'transition_confidence':0.2,'verifier_note':'fallback'})
            v['claim']=h['claim']; v['role']=h.get('role','bridge')
            verified.append(v)
        nodes,edges,audit=_build_chain(i,verified)
        scores=_score(nodes,edges)
        rows.append({'q_idx':i,'question':q['question'],'answer':final,'correct':exact_or_alias_match(final,q['answers']),'answerer_model':answerer.model,'verifier_model':verifier.model,'llm_self_confidence':safe_float(ans.get('final_self_confidence',0.35),0.35),'verified_hops':audit,'weak_or_unsupported_hops':sum(1 for h in audit if h['support_label']!='supported'),**scores})
    metrics={s:_metric(rows,s) for s in ['llm_self_confidence','mean_evidence','ecp_verified_gate','ecp_hard_threshold_gate'] if rows and s in rows[0]}
    summary={'n_questions':len(rows),'accuracy':sum(1 for r in rows if r['correct'])/len(rows) if rows else None,'answerer_model':answerer.model,'verifier_model':verifier.model,'mean_weak_or_unsupported_hops':mean([r['weak_or_unsupported_hops'] for r in rows]),'score_metrics':metrics,'best_scores_by_brier':sorted(([{'score':k,**v} for k,v in metrics.items()]),key=lambda r:r.get('brier') or 9)[:10]}
    out={'rows':rows,'summary':summary}
    path=RESULTS_DIR/'exp20_external_free_verifier_mode.json'
    path.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f"[exp20] saved -> {path}")
    return out

if __name__=='__main__': main()

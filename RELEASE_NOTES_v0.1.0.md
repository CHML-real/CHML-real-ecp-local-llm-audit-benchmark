# Release Notes — v0.1.0-local-audit

Initial public benchmark release for ECP local LLM multi-hop audit experiments.

## Included

- Exp1-Exp12 deterministic and calibration experiments.
- Exp13-Exp16 local LLM evidence-chain audit baseline.
- Exp17-Exp20 adversarial local LLM audit pipeline:
  - claim decomposition
  - separate hop verification
  - self-consistency bridge audit
  - counterfactual bridge challenge
  - answerer/verifier role split
- GitHub upload guide.
- Hugging Face release plan.
- Quick v8 report example.

## Main claim

ECP is not claimed as a universal QA confidence replacement. The release focuses on weak-bridge gating as a local LLM audit layer for multi-hop reasoning chains with weak or missing intermediate evidence.

## Known limitations

- Quick reports use small sample sizes.
- Exp17-Exp20 should be treated as pipeline demonstrations until larger runs are completed.
- Local LLM JSON formatting failures can affect Exp13-style single-pass evidence-chain runs.

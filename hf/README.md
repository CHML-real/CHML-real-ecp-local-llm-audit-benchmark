---
title: ECP Local LLM Multi-hop Audit Benchmark
license: cc-by-nc-4.0
tags:
- local-llm
- ollama
- multi-hop-reasoning
- confidence-estimation
- hallucination-audit
- evidence-propagation
- benchmark
---

# ECP Local LLM Multi-hop Audit Benchmark

This dataset-style release contains benchmark reports and selected artifacts for evaluating Evidence Confidence Propagation as a local LLM multi-hop evidence-chain audit layer.

The benchmark is local-first and does not require external API keys or remote datasets. LLM runs are performed through local Ollama models.

## Intended use

- Reproduce local LLM evidence-chain audit experiments.
- Compare self-confidence, mean-evidence baselines, and ECP weak-bridge gated confidence.
- Inspect adversarial multi-hop bridge failure modes.

## Not intended use

- Universal hallucination detection claims.
- Production factuality verification without retrieval or external evidence.
- Uploading private prompt logs or personal data.

## GitHub

https://github.com/CHML-real/ecp-local-llm-audit-benchmark

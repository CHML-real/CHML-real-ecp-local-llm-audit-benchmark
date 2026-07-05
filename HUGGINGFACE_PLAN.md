# Hugging Face Release Plan

Do GitHub first. Hugging Face should be added after the GitHub benchmark stabilizes.

## Recommended HF target

Use a Dataset repo first:

```text
CHML-real/ecp-local-llm-audit-benchmark
```

Potential later Space:

```text
CHML-real/ecp-local-llm-audit-demo
```

## What to upload to HF Dataset

Recommended contents:

```text
README.md                     # dataset card
reports/v8_quick_report_2026-07-05.md
sample_results/*.json          # only curated, non-sensitive summaries
figures/*.png                  # selected static figures only
```

Do not upload raw prompt logs unless intentionally enabled and reviewed.

## Suggested dataset card title

```text
ECP Local LLM Multi-hop Audit Benchmark
```

## Suggested license split

- Code on GitHub: MIT or repo-specific code license.
- Benchmark/report artifacts: CC-BY-NC-4.0 if you want non-commercial reuse only.

## Later HF Space

Only create a Space if an interactive demo becomes necessary. For now, GitHub + reports are enough.

A future Space can expose:

1. question input
2. local/example evidence hops
3. ECP confidence trace
4. weak-bridge gate visualization
5. final audit summary

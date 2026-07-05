# GitHub Upload Guide

Target namespace: `CHML-real`

Recommended repository name:

```text
ecp-local-llm-audit-benchmark
```

This follows the previous CHML-real upload pattern: keep the project self-contained, avoid global install/config changes, use a local venv, push to `main`, and resolve remote conflicts with `git pull --rebase origin main` before pushing.

## 1. Prepare local folder

```bash
cd ~/Desktop/CHMLabs
rm -rf ecp-local-llm-audit-benchmark
unzip ecp_local_llm_audit_benchmark_github_ready.zip
cd ecp-local-llm-audit-benchmark
```

## 2. Local smoke test

```bash
source ../venv/bin/activate
pip install -r requirements.txt

python run_all.py --profile quick \
  --skip-exp2 --skip-exp13 --skip-exp15 \
  --skip-exp17 --skip-exp18 --skip-exp19 --skip-exp20 \
  --skip-3d
```

## 3. Create GitHub repo

Create an empty repository on GitHub:

```text
https://github.com/CHML-real/ecp-local-llm-audit-benchmark
```

Recommended visibility:

```text
Public, after checking that no private prompts, secrets, or raw personal data are included.
```

The suite is designed to avoid API keys and remote datasets. The included report is a quick smoke-test style report.

## 4. First push

```bash
git init
git branch -M main
git add .
git commit -m "Add local LLM multi-hop ECP audit benchmark"
git remote add origin https://github.com/CHML-real/ecp-local-llm-audit-benchmark.git
git push -u origin main
```

## 5. If GitHub says remote has changes

Use the earlier preferred conflict-safe pattern:

```bash
git pull --rebase origin main
git push -u origin main
```

If there is a README conflict, keep the local benchmark README unless the remote README contains something intentional.

## 6. Tag first release

```bash
git tag -a v0.1.0-local-audit -m "Initial local LLM ECP audit benchmark"
git push origin v0.1.0-local-audit
```

Then create a GitHub Release from the tag and attach:

```text
ecp_local_llm_audit_benchmark_github_ready.zip
```

## 7. Suggested GitHub description

```text
Local Ollama benchmark for Evidence Confidence Propagation as a multi-hop LLM evidence-chain audit layer.
```

## 8. Suggested GitHub topics

```text
local-llm, ollama, multi-hop-reasoning, confidence-estimation, hallucination-audit, evidence-propagation, benchmark, python
```

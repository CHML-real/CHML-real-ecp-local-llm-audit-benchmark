#!/usr/bin/env bash
set -euo pipefail

REPO_URL="${1:-https://github.com/CHML-real/ecp-local-llm-audit-benchmark.git}"

git init
git branch -M main
git add .
git commit -m "Add local LLM multi-hop ECP audit benchmark"
git remote add origin "$REPO_URL"
git push -u origin main

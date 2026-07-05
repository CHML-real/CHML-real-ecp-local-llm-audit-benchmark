# RUNBOOK — ECP Multi-hop Validation v8

## 1. Install

```bash
cd ~/Desktop/CHMLabs
rm -rf ecp_multihop_validation_v8
unzip ecp_multihop_validation_v8.zip
cd ecp_multihop_validation_v8
source ../venv/bin/activate
pip install -r requirements.txt
```

## 2. Check Ollama

```bash
ollama list
curl http://localhost:11434/api/tags
```

Recommended local model:

```bash
export OLLAMA_MODEL="qwen25-coder-14b-local:latest"
export ECP_OLLAMA_TIMEOUT=75
export ECP_NUM_PREDICT=160
export ECP_NUM_CTX=2048
```

## 3. Fast v8 local LLM audit run

```bash
python run_all.py \
  --profile quick \
  --exp2-limit 4 \
  --exp13-limit 4 \
  --exp17-limit 4 \
  --exp18-limit 3 \
  --exp18-samples 3 \
  --exp19-limit 4 \
  --exp20-limit 3
```

## 4. Standard run

```bash
python run_all.py \
  --profile standard \
  --exp2-limit 12 \
  --exp13-limit 12 \
  --exp17-limit 10 \
  --exp18-limit 6 \
  --exp18-samples 3 \
  --exp19-limit 8 \
  --exp20-limit 6
```

## 5. Multi-model verifier mode

```bash
export ECP_ANSWERER_MODEL="qwen25-coder-14b-local:latest"
export ECP_VERIFIER_MODEL="gemma4-coding-12b-local:latest"
python run_all.py --profile quick --exp17-limit 4 --exp20-limit 3
```

## 6. Debug slow model

```bash
export ECP_OLLAMA_TIMEOUT=120
export ECP_NUM_PREDICT=96
python run_all.py --profile quick --exp17-limit 2 --exp18-limit 2 --exp19-limit 2 --exp20-limit 2 --skip-3d
```

## 7. Open report

```bash
google-chrome \
  --ignore-gpu-blocklist \
  --use-gl=swiftshader \
  --enable-webgl \
  --enable-unsafe-swiftshader \
  results/advanced_report.html
```

## 8. Research interpretation

v8 is successful if:

1. Exp17 finds more weak/unsupported hops than Exp13.
2. Exp17 ECP verified gate lowers confidence more on wrong answers.
3. Exp18 consistency gate identifies unstable evidence chains.
4. Exp19 counterfactual bridge challenge increases suppression for bridge-dependent answers.
5. Exp20 answerer/verifier split improves audit quality compared with same-model self-justification.

#!/usr/bin/env bash
set -euo pipefail

# One-command RunPod Track B Proof-of-Concept (~100 min, ~$4.65 on RTX PRO 6000 WK 96GB)
export HF_HOME="/workspace/hf_cache"
export HF_XET_HIGH_PERFORMANCE=1
export TRANSFORMERS_DISABLE_DEEPGEMM_LINEAR=1
export TOKENIZERS_PARALLELISM=false

cd /workspace
if [ ! -d "/workspace/Looped-LLM" ]; then
  git clone https://github.com/iamlegendok/Looped-LLM.git
else
  git -C /workspace/Looped-LLM pull --ff-only
fi

cd /workspace/Looped-LLM
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
free -h | head -n 2

echo "=== Installing Track B dependencies ==="
pip install -q --upgrade -r requirements-colab.txt

echo "=== Running 11 unit & invariant tests ==="
python -m unittest discover -s tests -v

echo "=== Launching Track B Qwen4-35B-A3B-FP8 Proof-of-Concept ==="
python -u scripts/runpod_poc.py \
  --out_dir /workspace/poc_results \
  --probe_samples 12 \
  --train_steps 100 \
  --grad_accum 4 \
  --max_seq_len 1024 \
  --gate_lr 5e-3 \
  --eval_count 40 \
  --eval_max_tokens 1536 \
  --reasoning_effort low \
  2>&1 | tee /workspace/poc_results.log

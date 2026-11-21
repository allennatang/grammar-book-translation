#!/usr/bin/env bash
set -eo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
source /cvmfs/ai.mila.quebec/apps/x86_64/debian/anaconda/3/etc/profile.d/conda.sh
conda activate grammar
export HF_HOME=/home/mila/t/tanga/.cache/huggingface

run_one() {
  local config="$1"
  local output_dir="$2"
  mkdir -p "$output_dir"
  echo "===== START $config =====" | tee "$output_dir/status.txt"
  if python scripts/finetune.py "$config" 2>&1 | tee "$output_dir/train.log"; then
    echo "completed" > "$output_dir/status.txt"
    echo "===== COMPLETE $config ====="
  else
    local code=$?
    echo "failed (exit $code); see train.log" > "$output_dir/status.txt"
    echo "===== FAILED $config (exit $code); continuing ====="
  fi
}

run_one configs/finetune/llama31_8b_ek_xlr_test_pseudo.yaml results/finetune/llama31-8b-ek-xlr-test-pseudo
run_one configs/finetune/llama31_8b_ek_flores_dev_pseudo.yaml results/finetune/llama31-8b-ek-flores-dev-pseudo
run_one configs/finetune/llama31_8b_instruct_ek_xlr_test_pseudo.yaml results/finetune/llama31-8b-instruct-ek-xlr-test-pseudo
run_one configs/finetune/llama31_8b_instruct_ek_flores_dev_pseudo.yaml results/finetune/llama31-8b-instruct-ek-flores-dev-pseudo
run_one configs/finetune/qwen38_27b_ek_xlr_test_pseudo.yaml results/finetune/qwen38-27b-ek-xlr-test-pseudo
run_one configs/finetune/qwen38_27b_ek_flores_dev_pseudo.yaml results/finetune/qwen38-27b-ek-flores-dev-pseudo

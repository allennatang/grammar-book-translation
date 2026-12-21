#!/usr/bin/env bash
set -eo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

source /cvmfs/ai.mila.quebec/apps/x86_64/debian/anaconda/3/etc/profile.d/conda.sh
conda activate grammar
export HF_HOME=/home/mila/t/tanga/.cache/huggingface
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

run_one() {
  local config="$1"
  local output_dir="$2"
  local attempt=1
  mkdir -p "$output_dir"

  while (( attempt <= 3 )); do
    echo "===== START $config (attempt $attempt/3) ====="
    if python scripts/finetune.py "$config" 2>&1 \
        | tee "$output_dir/train-attempt-${attempt}.log"; then
      echo "completed on attempt $attempt" > "$output_dir/train_status.txt"
      echo "===== COMPLETE $config ====="
      return 0
    else
      local code=$?
      echo "attempt $attempt failed (exit $code); retry will resume from the latest saved checkpoint" \
        | tee "$output_dir/retry_status.txt"
      attempt=$((attempt + 1))
    fi
  done

  echo "failed after 3 attempts" > "$output_dir/train_status.txt"
  echo "===== FAILED $config after 3 attempts ====="
  return 1
}

failed=0
if ! run_one configs/finetune/qwen38_27b_ek_mtob_only_a100.yaml \
    results/finetune/qwen38-27b-ek-mtob-only-a100; then
  failed=1
fi
if ! run_one configs/finetune/qwen38_27b_ek_half_mtob_half_flores_a100.yaml \
    results/finetune/qwen38-27b-ek-half-mtob-half-flores-dev-a100; then
  failed=1
fi

if (( failed )); then
  exit 1
fi
echo "Both Qwen conditions completed."

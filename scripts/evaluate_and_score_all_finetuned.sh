#!/usr/bin/env bash
# Evaluate every finalized adapter under results/finetune and score its predictions.
set -o pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

source /cvmfs/ai.mila.quebec/apps/x86_64/debian/anaconda/3/etc/profile.d/conda.sh
conda activate grammar
export HF_HOME=/home/mila/t/tanga/.cache/huggingface
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Keep this list explicit and ordered: the Qwen models run first.
output_dirs=(
  results/finetune/qwen38-27b-ek-flores-dev-a100
  results/finetune/qwen38-27b-ek-mtob-only-a100
  results/finetune/qwen38-27b-ek-half-mtob-half-flores-dev-a100
  results/finetune/llama31-8b-ek-flores-dev
  results/finetune/llama31-8b-ek-half-mtob-half-flores-dev
  results/finetune/llama31-8b-ek-mtob-only
  results/finetune/llama31-8b-instruct-ek-flores-dev
  results/finetune/llama31-8b-instruct-ek-half-mtob-half-flores-dev
  results/finetune/llama31-8b-instruct-ek-mtob-only
)

failed=0
for output_dir in "${output_dirs[@]}"; do
  config="$output_dir/run_config.json"
  if [[ ! -f "$config" ]]; then
    echo "Skipping $output_dir: missing run_config.json"
    echo "failed: missing run_config.json" > "$output_dir/evaluation_status.txt"
    failed=1
    continue
  fi

  echo "===== Evaluating $output_dir ====="
  if [[ -s "$output_dir/predictions.json" ]]; then
    echo "Using existing predictions: $output_dir/predictions.json"
    prediction_ok=1
  elif python scripts/evaluate_finetuned.py "$config" \
      --adapter-dir "$output_dir" \
      --output "$output_dir/predictions.json" \
      > "$output_dir/evaluation.log" 2>&1; then
    prediction_ok=1
  else
    prediction_ok=0
  fi

  if (( prediction_ok )); then
    if python -m scripts.score_chrfpp "$output_dir/predictions.json" \
        --output "$output_dir/chrfpp_metrics.json" \
        >> "$output_dir/evaluation.log" 2>&1; then
      echo "completed" > "$output_dir/evaluation_status.txt"
      echo "Completed: $output_dir"
    else
      echo "failed: chrF++ scoring" > "$output_dir/evaluation_status.txt"
      echo "Scoring failed: $output_dir (see evaluation.log)"
      failed=1
    fi
  else
    echo "failed: prediction generation" > "$output_dir/evaluation_status.txt"
    echo "Prediction generation failed: $output_dir (see evaluation.log)"
    failed=1
  fi
done

python scripts/compile_finetune_evaluation_report.py
exit "$failed"

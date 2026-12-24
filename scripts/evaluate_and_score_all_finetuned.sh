#!/usr/bin/env bash
# Evaluate the twelve new adapters and score their predictions.
set -o pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

source /cvmfs/ai.mila.quebec/apps/x86_64/debian/anaconda/3/etc/profile.d/conda.sh
conda activate grammar
export HF_HOME="${HF_HOME:-$HOME/scratch/huggingface}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

output_dirs=(
  results/finetune/qwen3-8b-ek-mtob_human_cfg
  results/finetune/llama31-8b-ek-human-mtob-cfg
  results/finetune/nllb200-1.3b-ek-human-mtob-cfg
  results/finetune/qwen3-8b-ek-mtob_human_cfg_flores
  results/finetune/llama31-8b-ek-human-mtob-cfg-flores
  results/finetune/nllb200-1.3b-ek-human-mtob-cfg-flores
  results/finetune/gpt-oss-20b-ek-mtob-half-human-half-translated
  results/finetune/gpt-oss-20b-ek-human-mtob-only
  results/finetune/gpt-oss-20b-ek-human-mtob-cfg
  results/finetune/gpt-oss-20b-ek-human-mtob-cfg-flores
  results/finetune/gpt-oss-20b-ek-human-mtob-flores
  results/finetune/gpt-oss-20b-ek-translated-mtob-only
)

# Explicit adapter directories override the default list for a subset run.
if (( $# )); then
  output_dirs=("$@")
fi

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

if [[ "${output_dirs[0]}" != results/finetune/zhuang_cv/* ]]; then
  python scripts/compile_finetune_evaluation_report.py
fi
exit "$failed"

#!/usr/bin/env bash
set -eo pipefail

config="$1"
output_dir="$2"
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

source /cvmfs/ai.mila.quebec/apps/x86_64/debian/anaconda/3/etc/profile.d/conda.sh
conda activate grammar
export HF_HOME=/home/mila/t/tanga/.cache/huggingface

mkdir -p "$output_dir"
echo "Starting training: $config"
if python scripts/finetune.py "$config" 2>&1 | tee "$output_dir/train.log"; then
  echo completed > "$output_dir/train_status.txt"
else
  code=$?
  echo "failed (exit $code); see train.log" > "$output_dir/train_status.txt"
  echo "Training failed for $config; leaving this tmux window open."
  exec bash
fi

echo "Generating predictions on the untouched MTOB English-to-Kalamang test set."
if python scripts/evaluate_finetuned.py "$config" \
    --test-file data/splits/test_examples_ek.json \
    --output "$output_dir/predictions.json" \
    > "$output_dir/prediction_generation.log" 2>&1; then
  echo completed > "$output_dir/prediction_status.txt"
else
  code=$?
  echo "failed (exit $code); see prediction_generation.log" > "$output_dir/prediction_status.txt"
  echo "Prediction generation failed for $config."
  exec bash
fi

if python scripts/score_chrfpp.py "$output_dir/predictions.json" \
    > "$output_dir/metrics.log" 2>&1; then
  echo completed > "$output_dir/metrics_status.txt"
else
  code=$?
  echo "failed (exit $code); see metrics.log" > "$output_dir/metrics_status.txt"
  echo "Metric calculation failed for $config."
fi
echo "Finished: $config"
exec bash

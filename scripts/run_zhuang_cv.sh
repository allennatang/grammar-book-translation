#!/bin/bash
#SBATCH --job-name=za-cv
#SBATCH --partition=long
#SBATCH --array=0-1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=results/finetune/zhuang_cv/logs/%A_%a.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PATH=/cvmfs/ai.mila.quebec/apps/x86_64/debian/anaconda/3/bin:$PATH
export HF_HOME="$HOME/scratch/huggingface" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
root=results/finetune/zhuang_cv
failed=0
nvidia-smi --query-gpu=name,memory.total --format=csv
# Alternate model pairs between workers across folds to balance the longer runs.
for fold in {1..5}; do
  if (( (SLURM_ARRAY_TASK_ID + fold) % 2 )); then
    models=(gpt_oss_20b nllb200_1.3b)
  else
    models=(llama31_8b qwen3_8b)
  fi
  for model in "${models[@]}"; do
    dirs=()
    for condition in human mixed translated human_flores; do
      name="${model}_zh2za_${condition}"
      cfg="configs/finetune/zhuang_cv/fold_$fold/$name.yaml"
      dir="$root/fold_$fold/$name"
      mkdir -p "$dir"
      date
      echo "Training $cfg"
      if [[ ! -s "$dir/adapter_model.safetensors" || ! -s "$dir/run_config.json" ]]; then
        if ! bash scripts/run_finetune_configs.sh "$cfg" >> "$dir/training.log" 2>&1; then
          echo "Retrying training $dir"
          if ! bash scripts/run_finetune_configs.sh "$cfg" >> "$dir/training.log" 2>&1; then
            echo "Training failed $dir"
            failed=1
            continue
          fi
        fi
      fi
      dirs+=("$dir")
    done
    if (( ${#dirs[@]} )); then
      bash scripts/evaluate_and_score_all_finetuned.sh "${dirs[@]}" ||
        bash scripts/evaluate_and_score_all_finetuned.sh "${dirs[@]}" || failed=1
    fi
  done
done
exit "$failed"

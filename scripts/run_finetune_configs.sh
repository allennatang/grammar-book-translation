#!/usr/bin/env bash
set -euo pipefail

# Edit this list to choose which configs the script runs by default.
configs=(
  configs/finetune/qwen3_8b_ek_mtob_human_cfg.yaml
  configs/finetune/llama31_8b_ek_mtob_human_cfg.yaml
  configs/finetune/nllb200_1.3b_ek_mtob_human_cfg.yaml
  configs/finetune/qwen3_8b_ek_mtob_human_cfg_flores.yaml
  configs/finetune/llama31_8b_ek_mtob_human_cfg_flores.yaml
  configs/finetune/nllb200_1.3b_ek_mtob_human_cfg_flores.yaml
  configs/finetune/gpt_oss_20b_ek_mtob_half_human_half_translated.yaml
  configs/finetune/gpt_oss_20b_ek_mtob_human.yaml
  configs/finetune/gpt_oss_20b_ek_mtob_human_cfg.yaml
  configs/finetune/gpt_oss_20b_ek_mtob_human_cfg_flores.yaml
  configs/finetune/gpt_oss_20b_ek_mtob_human_flores.yaml
  configs/finetune/gpt_oss_20b_ek_translated_mtob.yaml
)

# Optional arguments replace the list above for one-off runs.
if (($# > 0)); then
  configs=("$@")
fi

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

set +u
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate grammar
set -u

for config in "${configs[@]}"; do
  if [[ ! -f "$config" ]]; then
    echo "Config file not found: $config" >&2
    exit 2
  fi

  echo "===== Starting $config ====="
  if grep -Eq '^[[:space:]]*architecture:[[:space:]]*seq2seq([[:space:]]*(#.*)?)?$' "$config"; then
    python scripts/finetune_nllb.py "$config"
  else
    python scripts/finetune.py "$config"
  fi
  echo "===== Finished $config ====="
done

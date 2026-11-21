#!/usr/bin/env bash
set -eo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

source /cvmfs/ai.mila.quebec/apps/x86_64/debian/anaconda/3/etc/profile.d/conda.sh
conda activate grammar
export HF_HOME=/home/mila/t/tanga/.cache/huggingface
export HF_HUB_OFFLINE=1

output_dir=results/finetune/llama31-8b-ek-xlr-test-llm-complete
mkdir -p "$output_dir"
python scripts/finetune.py configs/finetune/llama31_8b_ek_xlr_test_llm.yaml 2>&1 \
  | tee "$output_dir/train.log"

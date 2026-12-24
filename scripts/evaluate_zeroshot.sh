#!/bin/bash
#SBATCH --job-name=zeroshot-ek
#SBATCH --partition=long
#SBATCH --gres=gpu:a100l:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --chdir=/home/mila/t/tanga/CODE/grammar-book-translation
#SBATCH --output=zeroshot-%j.log

# Submit with sbatch scripts/evaluate_zeroshot.sh
set -eo pipefail
cd /home/mila/t/tanga/CODE/grammar-book-translation
source /cvmfs/ai.mila.quebec/apps/x86_64/debian/anaconda/3/etc/profile.d/conda.sh
conda activate grammar
set -u
export HF_HOME="${HF_HOME:-$HOME/scratch/huggingface}"
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

# Use one config per checkpoint for prompt and decoding settings only.
configs=(
  gpt_oss_20b_ek_mtob_human
)

root="results/finetune/base_models/${SLURM_JOB_ID:-local-$(date +%s)}"
# sbatch scripts/evaluate_zeroshot.sh --with-zhuang
if [[ ${1:-} == --with-zhuang ]]; then
  configs+=(zhuang_cv/fold_1/{qwen3_8b,llama31_8b,nllb200_1.3b,gpt_oss_20b}_zh2za_human)
  mkdir -p "$root/zh2za"
  # Base weights are identical across folds. Evaluate the union once per model.
  python - "$root/zh2za/test.json" <<'PYTEST'
import json
import sys
from pathlib import Path

rows = []
for fold in range(1, 6):
    test = json.loads(Path(f"data/finetune/zhuang_cv/fold_{fold}/test.json").read_text())
    assert len(test) == 35 and all(r["ground_truth"].strip() for r in test)
    rows.extend(dict(r, fold=fold) for r in test)
assert len({r["original"] for r in rows}) == 175
Path(sys.argv[1]).write_text(json.dumps(rows, ensure_ascii=False, indent=2))
PYTEST
fi
failed=0
for name in "${configs[@]}"; do
  test_file=data/splits/test_examples_ek.json
  out="$root/${name%%_ek_*}"
  if [[ "$name" == zhuang_cv/* ]]; then
    model=${name##*/}
    out="$root/zh2za/${model%%_zh2za_*}"
    test_file="$root/zh2za/test.json"
  elif [[ "$name" == llama_7b_ek_mtob_human ]]; then
    out="$root/llama2_7b"
    export HF_HUB_CACHE="$HOME/.cache/huggingface/hub"
  fi
  mkdir -p "$out"
  echo "Evaluating $name in $out"
  if python scripts/evaluate_finetuned.py "configs/finetune/$name.yaml" \
      --base-model --empty-on-missing-final --test-file "$test_file" \
      --output "$out/predictions.json" > "$out/evaluation.log" 2>&1 &&
     python -m scripts.score_chrfpp "$out/predictions.json" \
      --output "$out/chrfpp_metrics.json" 2>&1 | tee -a "$out/evaluation.log"; then
    echo completed > "$out/evaluation_status.txt"
  else
    echo failed > "$out/evaluation_status.txt"
    echo "Failed $name. See $out/evaluation.log" >&2
    failed=1
  fi
done
exit "$failed"

# MTOB: Machine Translation from One Book

This repository contains the MTOB benchmark and code for translating between English and Kalamang using a grammar book, bilingual wordlist, parallel examples, and grammar rules.

The benchmark asks how well a model can learn a low-resource language from human-readable reference materials. See the [paper](https://arxiv.org/abs/2309.16575) and [project website](https://lukemelas.github.io/mtob/) for details.

## Project structure

```text
data/                 Raw and prepared datasets (ignored by Git)
docs/                 Project and data documentation
results/              Generated outputs and figures
scripts/              Translation, evaluation, and data-fetching commands
src/mtob/             Reusable translation and baseline code
tests/                Tests for reusable code
```

Create the retrieval environment with `conda env create -f environment.yml`. The historical baseline has additional pinned dependencies in `requirements-baseline-versioned.txt`; install them with `pip install -r requirements-baseline-versioned.txt`.

## Data

Extract the dataset archive into `data/` (password: `kalamang`):

```bash
unzip dataset-encrypted-with-password-kalamang.zip -d data
```

This places grammar and wordlist resources under `data/resources/` and sentence splits under `data/splits/`. The split files include the BIG-bench canary. See [data documentation](docs/data.md) before sharing data or model outputs.

The ZhuangRules inputs used by the newer pipeline are fetched with `python scripts/fetch_zhang_data.py`.

## Translation

Run the retrieval pipeline on one sentence:

```bash
python scripts/run_translation.py --sentence "What are you doing?" --direction ek --model-name Qwen/Qwen2.5-0.5B
```

Run it on a JSON list of sentences or MTOB example objects:

```bash
python scripts/run_translation.py --input-file data/splits/test_examples_ek.json --direction ek --model-name Qwen/Qwen2.5-0.5B --output results/experiments/test.json
```

Use `--engine baseline` with the baseline's existing underscore-style options to run the historical LangChain implementation through the same translation entry point. For example:

```bash
python scripts/run_translation.py --engine baseline --direction ek --model_type openai --model_name gpt-3.5-turbo --use_reference_sentences
```

The baseline examples are in `scripts/baseline_examples.sh` and `scripts/baseline_examples_long_context.sh`.

## Evaluation

Use `scripts/evaluate.py` to score a saved baseline output file or directory. It supports the original baseline output format and uses ROUGE, BLEU, chrF, and character error rate metrics.

```bash
python scripts/evaluate.py --input_file results/experiments/test.json --direction ek
```

## License and citation

The code is MIT licensed. The grammar book, dataset, and human baseline outputs are licensed under CC BY 4.0. Model outputs may have additional provider terms.

```bibtex
@inproceedings{tanzer2023mtob,
  title={A Benchmark for Learning to Translate a New Language from One Grammar Book},
  author={Garrett Tanzer and Mirac Suzgun and Eline Visser and Dan Jurafsky and Luke Melas-Kyriazi},
  year={2023},
  booktitle={Arxiv}
}
```

## Fine-tuning

The causal-LM fine-tuning path uses the MTOB parallel training split and LoRA adapters. Install the extra dependencies into the `mtob` environment with `pip install -r requirements-finetune.txt`. The six YAML configs under `configs/finetune/` cover the original, LLM-synthetic, and grammar-synthetic conditions in both directions. Synthetic data should be normalized to JSONL records with `source` and `target` fields; the condition configs expect it under `data/finetune/`.

```bash
python scripts/prepare_finetune_data.py generated_pairs.json --direction ek --output data/finetune/llm_synthetic_ek.jsonl
python scripts/finetune.py configs/finetune/qwen_ek_original.yaml
python scripts/evaluate_finetuned.py configs/finetune/qwen_ek_original.yaml
python scripts/evaluate.py --input_file results/finetune/qwen25-05b-ek-original/predictions.json --direction ek
```

For a synthetic condition, run its config after preparing the matching file. The trainer makes a deterministic validation split from the original training corpus, appends synthetic pairs to training only, skips the canary record, and never reads the test split. Checkpoints and predictions are written under `results/finetune/`.

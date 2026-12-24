"""Build the five original Chinese-to-Zhuang folds and their training configs."""
import json
import random
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mtob.finetuning.data import load_parallel_file

MODELS = ("qwen3_8b", "llama31_8b", "gpt_oss_20b", "nllb200_1.3b")
CONDITIONS = ("human", "mixed", "translated", "human_flores")
DATA = Path("data/finetune/zhuang_cv")
CONFIG = Path("configs/finetune/zhuang_cv")
RESULT = Path("results/finetune/zhuang_cv")
FLORES = Path("data/finetune/flores_cmn_Hans_dev_to_za.jsonl")
CV = Path("results/zhuang_cv/zh2za_parabook_w_r")
WARNING = ("Qwen targets were generated with cross-fold retrieval. Held-out references "
           "may have appeared in generation prompts for mixed, translated and human_flores. "
           "Human-only training does not use those targets.")


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def main():
    folds = [json.loads((CV / f"fold_{i}.json").read_text()) for i in range(1, 6)]
    rows = sum(folds, [])
    sources = [r["source"].strip() for r in rows]
    assert len(set(sources)) == len(rows) == 175
    targets = {}
    for name, field in (("human", "ground_truth"), ("translated", "translation")):
        path = DATA.parent / ("zh2za_parabook_w_r_" + ("ground_truth" if name == "human" else "qwen") + ".jsonl")
        pairs = load_parallel_file(path, "zh2za")
        assert len(pairs) == 175
        targets[name] = dict(pairs)
        assert targets[name] == {r["source"].strip(): r[field].strip() for r in rows}
    flores = load_parallel_file(FLORES, "zh2za")
    assert len(flores) == 997 and set(sources).isdisjoint(s for s, _ in flores)
    manifests = []
    for i, fold in enumerate(folds, 1):
        assert len(fold) == 35 and all(r["fold"] == i for r in fold)
        name = f"fold_{i}"
        folder = DATA / name
        test = [{"original": r["source"].strip(), "ground_truth": r["ground_truth"].strip(),
                 "example_id": r["example_id"]} for r in fold]
        write(folder / "test.json", test)
        held = {r["original"] for r in test}
        train = [s for s in sources if s not in held]
        assert len(train) == 140
        shuffled = train.copy()
        random.Random(65).shuffle(shuffled)
        human = set(shuffled[:70])
        for cond in CONDITIONS:
            base = "human" if cond == "human_flores" else cond
            train_file = folder / f"{base}_train.json"
            if cond != "human_flores":
                records = []
                for s in train:
                    target = ("human" if s in human else "translated") if cond == "mixed" else cond
                    records.append({"source": s, "target": targets[target][s]})
                write(train_file, records)
            for model in MODELS:
                cfg = yaml.safe_load(Path(f"configs/finetune/{model}_ek_mtob_human.yaml").read_text())
                cfg.pop("validation_file")
                run = f"{model}_zh2za_{cond}"
                cfg.update(direction="zh2za", validation_fraction=0, train_file=str(train_file),
                           test_file=str(folder / "test.json"), output_dir=str(RESULT / name / run),
                           fold=i, condition=cond)
                if model == "gpt_oss_20b":
                    cfg["gradient_checkpointing"] = True
                if cond == "human_flores":
                    cfg["synthetic_train_file"] = str(FLORES)
                if cfg.get("architecture") == "seq2seq":
                    cfg.update(source_lang="zho_Hans", target_lang="vie_Latn")
                path = CONFIG / name / f"{run}.yaml"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        info = dict(fold=i, test_file=str(CV / f"{name}.json"), test_count=35, train_count=140,
                    validation_count=0, mixed_human_sources=shuffled[:70], mixed_qwen_sources=shuffled[70:])
        write(folder / "manifest.json", info)
        manifests.append(info)
    write(DATA / "manifest.json", dict(direction="zh2za", seed=65, folds=manifests,
          synthetic_provenance=WARNING, flores=str(FLORES), nllb_proxy="vie_Latn"))
    print("Prepared 80 configurations, five held-out folds, no validation.")


if __name__ == "__main__":
    main()

"""Verify five-fold predictions and compute chrF++ using sacrebleu."""
import csv
import json
import re
from statistics import mean, stdev

from sacrebleu import CHRF
from prepare_zhuang_cv import DATA, RESULT, MODELS, CONDITIONS, WARNING, write


def score(rows):
    return CHRF(word_order=2).corpus_score(
        [r["translation"] for r in rows], [[r["ground_truth"] for r in rows]]
    ).score


def main():
    out = RESULT / "aggregated"
    results = []
    lines = ["# Chinese to Zhuang • Five-fold chrF++", "",
             "Each fold has 35 test sentences. SD is the sample standard deviation. "
             "Pooled scores use all 175 predictions. Repeat flags count outputs with "
             "a substring of 1–10 characters repeated at least six times consecutively.", "",
             WARNING, "", "NLLB used the Vietnamese target token. All references are human translations.", "",
             "| Model | Condition | Mean ± SD | Pooled | Empty | Repeat flags | Fold scores |",
             "|---|---|---:|---:|---:|---:|---|"]
    for model in MODELS:
        for condition in CONDITIONS:
            name = f"{model}_zh2za_{condition}"
            rows, scores = [], []
            for i in range(1, 6):
                fold = f"fold_{i}"
                path = RESULT / fold / name
                test = json.loads((DATA / fold / "test.json").read_text())
                pred = json.loads((path / "predictions.json").read_text())
                cfg = json.loads((path / "run_config.json").read_text())
                assert cfg["validation_examples"] == 0 and cfg["train_examples"] == (1137 if condition == "human_flores" else 140)
                assert len(pred) == len(test) == 35
                assert (path / "evaluation_status.txt").read_text().strip() == "completed"
                for p, t in zip(pred, test):
                    assert (p["source"], p["ground_truth"]) == (t["original"], t["ground_truth"])
                    rows.append(dict(p, fold=i, example_id=t["example_id"]))
                scores.append(score(pred))
                assert abs(scores[-1] - json.loads((path / "chrfpp_metrics.json").read_text())["score"]) < 1e-6
            assert len({r["source"] for r in rows}) == 175
            write(out / "predictions" / f"{name}.json", rows)
            empty = sum(not r["translation"].strip() for r in rows)
            repeats = sum(bool(re.search(r"(.{1,10})\1{5,}", r["translation"])) for r in rows)
            pooled = score(rows)
            results.append(dict(model=model, condition=condition, mean=mean(scores), sd=stdev(scores),
                                pooled=pooled, empty=empty, repeat_flags=repeats,
                                **{f"fold_{i}": s for i, s in enumerate(scores, 1)}))
            values = ", ".join(f"{s:.2f}" for s in scores)
            lines.append(f"| {model} | {condition} | {mean(scores):.2f} ± {stdev(scores):.2f} | {pooled:.2f} | {empty} | {repeats} | {values} |")
    write(out / "cross_validation_results.json", results)
    with (out / "cross_validation_results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    (out / "cross_validation_report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

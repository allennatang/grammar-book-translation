import json

path = "/home/mila/t/tanga/CODE/grammar-book-translation/results/Qwen_Qwen3.8-27B/xlr_mtob/test_examples_ek_full/ek_rules_cached_n_words=2_n_sentences=2_max=128.json"

with open(path, encoding="utf-8") as f:
    records = json.load(f)

for record in records[:10]:
    print("Source:", record["source"])
    print("Translation:", record["translation"])
    print()
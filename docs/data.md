# Data and provenance

`data/resources/` contains the Kalamang grammar book and wordlist. `data/splits/` contains the parallel training, test, held-out, and human examples. The encrypted archive in the repository is the distribution mechanism described in the root README.

Dataset inputs are excluded from Git. The sentence splits contain the BIG-bench canary to help protect the benchmark from test-set contamination. Avoid publishing unencrypted test inputs or outputs that reveal them.

The retrieval pipeline also uses the external ZhuangRules project. `scripts/fetch_zhang_data.py` clones its source into `_repos/ZhuangRules` and extracts the required data into `data/resources/zhuangrules/`. This makes the rule data distinct from the primary Kalamang grammar book and wordlist.

Generated model outputs belong under `results/`. Preserve run configuration and model identifiers alongside outputs so results remain traceable.

For a description of how the grammar text was preprocessed and how the splits were prepared, see [resource preparation](resource-preparation.md) and the split notes in `docs/splits.md`.

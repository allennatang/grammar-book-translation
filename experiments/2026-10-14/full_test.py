import json
import argparse
import traceback
import os
from datetime import datetime
from pathlib import Path
from tqdm import tqdm
from main import get_rule_classifier, load_all_resources
from mt_pipeline import run_pipeline_batch, Args as PipelineArgs

def main():
    parser = argparse.ArgumentParser(description="Full test suite for Kalamang translation pipeline")
    parser.add_argument("--input_file", type=str, required=True, help="Path to test sentences (JSON list of dicts or strings)")
    parser.add_argument("--output_dir", type=str, default="results", help="Directory to save results")
    parser.add_argument("--model_name", type=str, required=True, help="Model to use for translation")
    parser.add_argument("--batch_size", type=int, default=4, help="Number of sentences to process per batch")

    # Pipeline hyperparameters to test
    parser.add_argument("--use_rules", action="store_true", default=True)
    parser.add_argument("--use_ref_sentences", action="store_true", default=True)
    parser.add_argument("--include_rule_code", action="store_true", default=False)

    args = parser.parse_args()

    # Ensure output directory exists
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load test sentences
    with open(args.input_file, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    # Handle the case where input is a list of dicts (MTOB format) vs list of strings
    test_sentences = []
    for item in raw_data:
        if isinstance(item, dict):
            sentence = item.get("original") or item.get("translation")
            if sentence:
                test_sentences.append(sentence)
        elif isinstance(item, str):
            test_sentences.append(item)

    # LOAD MODEL AND RESOURCES ONCE HERE
    print(f"Loading model {args.model_name}...")
    model_tokenizer = get_rule_classifier(args.model_name)

    print("Loading resources...")
    pipeline_args = PipelineArgs()
    pipeline_args.model_name = args.model_name
    pipeline_args.use_rules = args.use_rules
    pipeline_args.use_reference_sentences = args.use_ref_sentences
    pipeline_args.include_rule_code = args.include_rule_code
    pipeline_args.use_cached_rules = False ##### NEW EZRA
    resources = load_all_resources(pipeline_args)


    results = []

    print(f"Running tests on {len(test_sentences)} sentences using {args.model_name} with batch size {args.batch_size}...")

    # Process in batches
    # for i in tqdm(range(0, len(test_sentences), args.batch_size), desc="Translating"):
    for i in tqdm(range(0, 4, args.batch_size), desc="Translating"):
        batch = test_sentences[i : i + args.batch_size]

        try:
            batch_res = run_pipeline_batch(batch, pipeline_args, model_tokenizer=model_tokenizer, resources=resources)
            results.extend(batch_res)
        except Exception as e:
            print(f"\nError processing batch starting at index {i}:")
            traceback.print_exc()
            # In case of batch failure, we might want to record failures for each sentence in the batch
            for sentence in batch:
                results.append({
                    "source": sentence,
                    "error": str(e),
                    "translation": None
                })

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    config_str = f"{args.model_name}_batch{args.batch_size}"
    filename = output_path / f"results_{config_str}_{timestamp}.json"

    # Create the directory if it doesn't exist
    os.makedirs(os.path.dirname(filename), exist_ok=True)

    with open(filename, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"Tests complete. Results saved to {filename}")

if __name__ == "__main__":
    main()

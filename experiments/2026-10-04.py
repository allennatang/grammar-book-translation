# run with "python experiments/2026-10-04.py" from the root dir

# new versions of dependencies
"""
langchain==1.4.3
langchain-huggingface==1.2.2
"""

import json
import sys
import time
from pathlib import Path
from typing import Any, Literal

import torch
from langchain_classic.chains.llm import LLMChain
from langchain_core.callbacks.base import BaseCallbackHandler
from langchain_core.language_models.fake import FakeListLLM
from langchain_huggingface import HuggingFacePipeline
from tap import Tap
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TextGenerationPipeline,
    pipeline,
)


# fmt: off
class Args(Tap):
    # Setup
    debug: bool   = True  # use a fake LLM
    verbose: bool = True  # print LLM commands before executing

    # Which direction for translation
    direction: Literal["ke", "ek"] = "ke"  # Kalamang -> English or English -> Kalamang

    # Case
    case: Literal["A", "B", "C", "D"] = 'A'
    # A - wordlist only
    # B -  A + rules selected by LLM scoring (Zhang, 2024)-style
    # C -  A + oracle rules (the rules annotated for that sentence in the grammar book)
    # D -  A + mismatched rules (rules for a different sentence)

    use_reference_wordlist: bool        = True  # whether to retrieve passages from the wordlist (implemented for lcs only)
    # use_reference_sentences: bool       = True  # whether to use few-shot examples
    book_retrieval_type: Literal["lcs"] =  "lcs"  # whether to use longest common subsequence
    book_chunk_size: int                = 512

    # Data
    train_examples_file: str = "splits/train_examples.json"
    test_examples_file: str  = ""
    wordlist_path: str       = "resources/wordlist.json"

    # Retrieval method
    # embedding_model_type: str = "huggingface"
    # embedding_model_name: str =  "all-mpnet-base-v2"  # which embedding model to use for few-shot similarity

    # LLM
    model_type: Literal["openai", "hf", "anthropic"] = "openai"
    model_name: str                                  = "gpt-3.5-turbo"
    temperature: float                               = 0.05  # sampling temperature
    max_tokens: int | None                           = None  # sampling tokens (depends on model)

    # Setting
    num_reference_words        = 2  # number of reference words _per word_ in the input
    num_reference_sentences    = 2  # number of reference passages _per word_ in the input

    def process_args(self) -> None:
        self.test_examples_file = f"splits/test_examples_{self.direction}.json"

# fmt: on


# not sure what this is for
class CustomCallbackHandler(BaseCallbackHandler):
    """Save chain input"""

    def __init__(self) -> None:
        super().__init__()
        self.input_dict = None
        self.input_prompts = None

    def on_chain_start(
        self, serialized: dict[str, Any], inputs: dict[str, Any], **kwargs: Any
    ) -> None:
        """Run when chain starts running."""
        self.input_dict = inputs

    def on_llm_start(
        self, serialized: dict[str, Any], prompts: list[str], **kwargs: Any
    ) -> None:
        """Run when LLM starts running."""
        self.input_prompts = prompts

    @property
    def always_verbose(self) -> bool:
        """Whether to call verbose callbacks even if verbose is False."""
        return True

    ##### Everything below this is default

    def on_llm_new_token(self, token, **kwargs) -> None:
        """Run on new LLM token. Only available when streaming is enabled."""

    def on_llm_end(self, response, **kwargs) -> None:
        """Run when LLM ends running."""

    def on_llm_error(self, error, **kwargs) -> None:
        """Run when LLM errors."""

    def on_chain_end(self, outputs: dict[str, Any], **kwargs) -> None:
        """Run when chain ends running."""

    def on_chain_error(self, error, **kwargs) -> None:
        """Run when chain errors."""

    def on_tool_start(
        self, serialized: dict[str, Any], input_str: str, **kwargs
    ) -> None:
        """Run when tool starts running."""

    def on_tool_end(self, output: str, **kwargs) -> None:
        """Run when tool ends running."""

    def on_tool_error(self, error, **kwargs) -> None:
        """Run when tool errors."""

    def on_text(self, text: str, **kwargs) -> None:
        """Run on arbitrary text."""

    def on_agent_action(self, action, **kwargs) -> None:
        """Run on agent action."""

    def on_agent_finish(self, finish, **kwargs) -> None:
        """Run on agent end."""


# parse args
args: Args = Args().parse_args()

output_dir: Path = Path("outputs") / "2026-10-04" / args.direction
output_file = "results"
output_file += f"_model_{args.model_name}"
output_file += f"_temp_{args.temperature}"
output_file += f"_case_{args.case}"
output_file += ".json"

if args.debug:
    output_path = output_dir / "debug.json"
else:
    output_path = output_dir / output_file
    if output_path.is_file():
        print(f"Output path already exists: {output_path}")
        sys.exit()
    else:
        print(f"Output path does not exist: {output_path}")

# Load wordlist data
with open(args.wordlist_path, "r") as f:
    wordlist_dict = json.load(f)

# Load validation and test data
with (
    open(args.train_examples_file, "r") as f_train,
    open(args.test_examples_file, "r") as f_test,
):
    train_examples: list[dict[str, str]] = json.load(f_train)
    test_examples: list[dict[str, str]] = json.load(f_test)

# %%

custom_callback_handler = CustomCallbackHandler()
# Create the LLM which will ultimately perform the reasoning
if args.debug:
    llm = FakeListLLM(
        responses=["<<TESTING>>"] * 128,
        callbacks=[custom_callback_handler],
    )
elif args.model_type == "hf":
    print("Loading model...")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForCausalLM.from_pretrained(
        pretrained_model_name_or_path=args.model_name,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    pipe: TextGenerationPipeline = pipeline(
        task="text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=128,
    )
    llm = HuggingFacePipeline(
        pipeline=pipe,
        model_kwargs={"temperature": args.temperature},
        callbacks=[custom_callback_handler],
    )
else:
    raise ValueError(args.model_type)


ref_examples_for_langchain = [
    {
        "source": e["original" if args.direction == "ek" else "translation"],
        "translation": e["translation" if args.direction == "ek" else "original"],
    }
    for e in train_examples
    if "big-bench-canary" not in e  # remove canary!
]
test_examples_for_langchain = [
    {
        "source": e["original"],
        "translation": e["translation"],
        "ground_truth": e["ground_truth"],
    }
    for e in test_examples
    if "big-bench-canary" not in e  # remove canary!
]

from prompt_templates import (
    MultipleFewShotPromptTemplate,
    make_prompt_template,
)

# Get all example selectors and templates
(
    few_shot_prompt_template_prefix,
    few_shot_prompt_template_suffix,
    all_example_selectors,
    all_example_prompt_templates,
) = make_prompt_template(
    wordlist_dict=wordlist_dict,
    ref_examples_for_langchain=ref_examples_for_langchain,
    direction=args.direction,
    use_wordlist=True,
    num_reference_words=1,
    use_reference_sentences=False,
)

few_shot_prompt_template = MultipleFewShotPromptTemplate(
    example_selectors=all_example_selectors,
    example_prompts=all_example_prompt_templates,
    prefix=few_shot_prompt_template_prefix,
    suffix=few_shot_prompt_template_suffix,
    input_variables=["source"],
)

# Example chain with few-shot examples
llm_fewshot_chain = LLMChain(
    llm=llm, prompt=few_shot_prompt_template, verbose=args.verbose
)
chain = llm_fewshot_chain

outputs = []
for ex_idx, ex in enumerate(tqdm(test_examples_for_langchain)):
    ex_input = {k: v for k, v in ex.items() if k != "translation"}
    output = chain(ex_input)
    output["input"] = ex
    output["input_dict"] = custom_callback_handler.input_dict
    output["input_prompts"] = custom_callback_handler.input_prompts
    outputs.append(output)
    custom_callback_handler.input_dict = None
    custom_callback_handler.input_prompts = None
    if args.model_type != "hf":
        time.sleep(3)  # import pdb; pdb.set_trace()

# Save
output_path.parent.mkdir(exist_ok=True, parents=True)
with open(output_path, "w") as f:
    json.dump(outputs, f, indent=4)
print(f"Saved outputs to {output_path}")
with open(output_path, 'w') as f:
    json.dump(outputs, f, indent=4)
print(f'Saved outputs to {output_path}')

# %%

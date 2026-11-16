import torch
from .types import Rule
from transformers import AutoModelForCausalLM, AutoTokenizer


def get_rule_classifier(model_name):
    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left", trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )
    return model, tokenizer


def ask_llm_rule_applies(
    sentence: str | list[str],
    rule: Rule | list[Rule],
    model_name: str | None = None,
    model_tokenizer=None,
) -> bool | list[bool]:
    batched = isinstance(sentence, list)
    sentences = sentence if batched else [sentence]
    rules = rule if isinstance(rule, list) else [rule]
    if len(sentences) != len(rules):
        raise ValueError("sentence and rule batches must have the same length")
    model, tokenizer = model_tokenizer or get_rule_classifier(model_name)
    prompts = [
        (
            "Kalamang is a minority language of Indonesia. You are a linguist, and "
            "the following is a grammar rule for the Kalamang language. You are given "
            "an English phrase or sentence to translate into Kalamang; please check "
            "whether this rule applies in the translation process. Your answer should "
            'only contain whether the rule needs to be applied ("yes" or "no"), and '
            "no other additional information.\n\n"
            "## Grammar Rule:\n"
            f"### Description of the Grammar Rule: {item['description']}\n\n"
            f"### Code for the Grammar Rule: {item['code']}\n\n"
            "## Please check the following English phrase or sentence and determine "
            "whether the grammar rule needs to be applied in the translation:\n"
            f"### English phrase or sentence: {text}"
        ) for text, item in zip(sentences, rules)
    ]
    classifier_name = model_name or model.config.name_or_path
    if "qwen" in classifier_name.lower():
        prompts = [tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False,
        ) for prompt in prompts]

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    input_length = inputs["input_ids"].shape[1]
    with torch.inference_mode():
        generated = model.generate(**inputs, max_new_tokens=3, do_sample=False)
    answers = tokenizer.batch_decode(generated[:, input_length:], skip_special_tokens=True)
    answers = [answer.strip().rstrip(".").upper() for answer in answers]
    if any(answer not in {"YES", "NO"} for answer in answers):
        raise ValueError(f"Expected YES or NO from rule classifier, got {answers!r}")
    results = [answer == "YES" for answer in answers]
    return results if batched else results[0]


def retrieve_rules(sentence: str, rules: list[Rule], model_name: str) -> list[Rule]:
    relevant_rules = [
        rule for rule in rules if ask_llm_rule_applies(sentence, rule, model_name)
    ]
    return relevant_rules

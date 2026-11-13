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


def ask_llm_rule_applies(sentence: str, rule: Rule, model_name: str) -> bool:
    prompt = (
        "Kalamang is a minority language of Indonesia. You are a linguist, and "
        "the following is a grammar rule for the Kalamang language. You are given "
        "an English phrase or sentence to translate into Kalamang; please check "
        "whether this rule applies in the translation process. Your answer should "
        'only contain whether the rule needs to be applied ("yes" or "no"), and '
        "no other additional information.\n\n"
        "## Grammar Rule:\n"
        f"### Description of the Grammar Rule: {rule['description']}\n\n"
        f"### Code for the Grammar Rule: {rule['code']}\n\n"
        "## Please check the following English phrase or sentence and determine "
        "whether the grammar rule needs to be applied in the translation:\n"
        f"### English phrase or sentence: {sentence}"
    )
    model, tokenizer = get_rule_classifier(model_name)
    if "qwen" in model_name.lower():
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False # disable thinking?
        )

    print(prompt)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_length = inputs["input_ids"].shape[1]
    generated = model.generate(
        **inputs, max_new_tokens=3, do_sample=False
    )  # switched to 1 to run locally
    answer = tokenizer.decode(generated[0][input_length:], skip_special_tokens=True)
    answer = answer.strip().rstrip(".").upper()
    if answer not in {"YES", "NO"}:
        raise ValueError(f"Expected YES or NO from rule classifier, got {answer!r}")
    return answer == "YES"


def retrieve_rules(sentence: str, rules: list[Rule], model_name: str) -> list[Rule]:
    relevant_rules = [
        rule for rule in rules if ask_llm_rule_applies(sentence, rule, model_name)
    ]
    return relevant_rules



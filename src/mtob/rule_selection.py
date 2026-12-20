import torch
from typing import Literal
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
    direction: Literal["ke", "ek"] = "ek",
    language_name: str = "Kalamang",
    source_language: str | None = None,
    target_language: str | None = None,
) -> bool | list[bool]:
    batched = isinstance(sentence, list)
    sentences = sentence if batched else [sentence]
    rules = rule if isinstance(rule, list) else [rule]
    if len(sentences) != len(rules):
        raise ValueError("sentence and rule batches must have the same length")
    model, tokenizer = model_tokenizer or get_rule_classifier(model_name)
    source, target = (
        ("Kalamang", "English") if direction == "ke" else ("English", "Kalamang")
    )
    source = source_language or source
    target = target_language or target
    use_chinese_prompt = (
        language_name == "Zhuang"
        and {source, target} == {"Chinese", "Zhuang"}
    )
    if use_chinese_prompt:
        source_label = "汉语" if source == "Chinese" else "壮语"
        target_label = "壮语" if target == "Zhuang" else "汉语"
        prompts = [(
            "# 壮语是中国的一门少数民族语言。你是一名语言学家，以下是一条壮语语法规则的相关信息。"
            f"给你一个需要翻译为{target_label}的{source_label}短语或句子，请根据该语法规则的内容，判断翻译过程中是否需要使用该规则。"
            "你的回答中只应包含是否需要使用该规则的判断（“是”或“否”），不包含任何其他额外信息。\n\n"
            "## 语法规则：\n"
            f"### 语法规则描述：{item['description']}\n"
            f"### 检查{source_label}句子是否需要使用该语法规则进行翻译的伪代码如下：{item['code']}\n\n"
            f"## 请检查下面的{source_label}短语或句子，判断是否需要使用该规则进行翻译：\n"
            f"## {source_label}短语或句子：{text}\n\n"
            "请判断是否需要使用该规则，回答只能是“是”或“否”。"
        ) for text, item in zip(sentences, rules)]
    else:
        source_article = "an" if source[0].lower() in "aeiou" else "a"
        prompts = [(
            f"{language_name} is a minority language. You are a linguist, and "
            f"the following is a grammar rule for the {language_name} language. You are given "
            f"{source_article} {source} phrase or sentence to translate into {target}; please check "
            "whether this rule applies in the translation process. Your answer should "
            'only contain whether the rule needs to be applied ("yes" or "no"), and '
            "no other additional information.\n\n"
            "## Grammar Rule:\n"
            f"### Description of the Grammar Rule: {item['description']}\n\n"
            f"### Code for the Grammar Rule: {item['code']}\n\n"
            f"## Please check the following {source} phrase or sentence and determine "
            "whether the grammar rule needs to be applied in the translation:\n"
            f"### {source} phrase or sentence: {text}"
        ) for text, item in zip(sentences, rules)]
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
    answers = [answer.strip().rstrip(".。！!").upper() for answer in answers]
    if use_chinese_prompt:
        if any(answer not in {"是", "否"} for answer in answers):
            raise ValueError(f"Expected 是 or 否 from rule classifier, got {answers!r}")
        results = [answer == "是" for answer in answers]
    else:
        if any(answer not in {"YES", "NO"} for answer in answers):
            raise ValueError(f"Expected YES or NO from rule classifier, got {answers!r}")
        results = [answer == "YES" for answer in answers]
    return results if batched else results[0]


def retrieve_rules(
    sentence: str,
    rules: list[Rule],
    model_name: str,
    direction: Literal["ke", "ek"] = "ek",
) -> list[Rule]:
    relevant_rules = [
        rule for rule in rules
        if ask_llm_rule_applies(sentence, rule, model_name, direction=direction)
    ]
    return relevant_rules

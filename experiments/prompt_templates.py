from textwrap import dedent
from typing import Literal

import numpy as np
import pylcs
from langchain_community.example_selectors.ngram_overlap import (
    BaseExampleSelector,
    BaseModel,
)
from langchain_core.prompts import FewShotPromptTemplate, PromptTemplate
from langchain_core.prompts.string import DEFAULT_FORMATTER_MAPPING
from pydantic import root_validator


class WordByWordLongestCommonSubsequenceExampleSelector(BaseExampleSelector, BaseModel):
    examples: list[dict] # e.g. see /splits/train_examples.json

    key: str = 'kalamang'
    k: int = 1

    def add_example(self, example: dict) -> None:
        """Add new example to list."""
        self.examples.append(example)

    def select_examples(self, input_variables: dict[str, str]) -> list[dict]:
        input_sentences = list(input_variables.values())
        assert len(input_sentences) == 1, input_sentences
        input_words = input_sentences[0].strip().replace(".", "").replace(",", "").split(" ")
        examples_with_space = [f" {ex[self.key]} " for ex in self.examples]

        # Get most similar words from the wordlist using LCS
        examples = []
        for input_word in input_words:
            longest_common_substring_lengths = np.array(pylcs.lcs_string_of_list(f' {input_word} ', examples_with_space))
            indices = np.argpartition(longest_common_substring_lengths, -self.k)[-self.k:]
            for index in indices:
                example = self.examples[index.item()]
                examples.append({"input_word": input_word, **example})
            # print(f'{input_word = } {example = } lcs = {longest_common_substring_lengths[np.argmax(longest_common_substring_lengths).item()]}')

        return examples


class LongestCommonSubsequenceExampleSelector(BaseExampleSelector, BaseModel):
    examples: list[str]
    k: int = 1

    def add_example(self, example: str) -> None:
        """Add new example to list."""
        self.examples.append(example)

    def select_examples(self, input_variables: dict[str, str]) -> list[dict]:
        input_sentences = list(input_variables.values())
        assert len(input_sentences) == 1, input_sentences
        longest_common_substring_lengths = np.array(pylcs.lcs_string_of_list(input_sentences[0], self.examples))
        indices = np.argpartition(longest_common_substring_lengths, -self.k)[-self.k:].tolist()
        examples = [{"input_sentence": input_sentences[0], "english": self.examples[index]} for index in indices]
        return examples


def make_prompt_template(
  wordlist_dict: dict,
  ref_examples_for_langchain: list[dict[str, str]],
  direction: Literal['ke', 'ek']='ke',
  use_wordlist=True,
  num_reference_words=1,
  use_reference_sentences=False,
  num_reference_sentences=1,
  refusal_rerun=False # use more aggresive suffix for when LLM refuses to give answer
):
  all_example_selectors = []
  all_example_prompt_templates = []
  if use_wordlist:
      # Direction
      if direction == 'ke':
          examples = [{"kalamang": k, "pos": p, "english": e} for k, (p, e) in wordlist_dict["ke"].items()]
          example_selector_key = "kalamang"
          input_variables = ["input_word", "kalamang", "pos", "english"]
          template_str = dedent("""
              To help with the translation, here is one of the closest entries to "{input_word}" in the Kalamang-English bilingual dictionary:
              Kalamang word: {kalamang}
              Part of speech: {pos}
              English translation: {english}""")
      else:
          examples = [{"kalamang": k, "english": e} for e, k in wordlist_dict["ek"].items()]
          example_selector_key = "english"
          input_variables = ["input_word", "kalamang", "english"]
          template_str = dedent("""
              To help with the translation, here is one of the closest entries to "{input_word}" in the Kalamang-English bilingual dictionary:
              English word or phrase: {english}
              Kalamang translation: {kalamang}""")

      # Construct
      example_selector = WordByWordLongestCommonSubsequenceExampleSelector(
        examples=examples,
        k=num_reference_words,
        key=example_selector_key
      )
      example_prompt_template = PromptTemplate(input_variables=input_variables, template=template_str)
      all_example_selectors.append(example_selector)
      all_example_prompt_templates.append(example_prompt_template)

  if use_reference_sentences:

      # Direction
      if direction == 'ke':
          examples = [{"kalamang": d['source'], "english": d['translation']} for d in ref_examples_for_langchain]
          example_selector_key = "kalamang"
          input_variables = ["input_word", "kalamang", "english"]
          template_str = dedent("""
              To help with the translation, here is a translated sentence with words similar to "{input_word}" in a list of translated Kalamang-English reference sentences:
              Kalamang sentence: {kalamang}
              English translation: {english}""")
      else:
          examples = [{"english": d['source'], "kalamang": d['translation']} for d in ref_examples_for_langchain]
          example_selector_key = "english"
          input_variables = ["input_word", "kalamang", "english"]
          template_str = dedent("""
              To help with the translation, here is a translated sentence with words similar to "{input_word}" in a list of translated Kalamang-English reference sentences:
              English sentence: {english}
              Kalamang translation: {kalamang}""")

      # Construct
      example_selector = WordByWordLongestCommonSubsequenceExampleSelector(examples=examples, k=num_reference_sentences, key=example_selector_key)
      example_prompt_template = PromptTemplate(input_variables=input_variables, template=template_str)
      all_example_selectors.append(example_selector)
      all_example_prompt_templates.append(example_prompt_template)

  # Direction
  if direction == 'ke':
      few_shot_prompt_template_prefix = """Kalamang is a language spoken on the Karas Islands in West Papua. Translate the following sentence from Kalamang to English: {source}"""
      few_shot_prompt_template_suffix = dedent("""
          Now write the translation.
          Kalamang: {source}
          English translation:""")
  else:
      few_shot_prompt_template_prefix = """Kalamang is a language spoken on the Karas Islands in West Papua. Translate the following sentence from English to Kalamang: {source}"""
      few_shot_prompt_template_suffix = dedent("""
          Now write the translation.
          English: {source}
          Kalamang translation:""")

  # Try to make sure the model gives an answer
  if refusal_rerun:
      few_shot_prompt_template_suffix = few_shot_prompt_template_suffix.replace(
          "Now write the translation.", "Now write the translation. If you are not sure what the translation should be, then give your best guess. Do not say that you do not speak Kalamang. If your translation is wrong, that is fine, but you have to provide a translation."
      )

  return few_shot_prompt_template_prefix, few_shot_prompt_template_suffix, all_example_selectors, all_example_prompt_templates

# basically makes a prompt from multiple "example sources" and "example selectors"
# -> possible example sources: wordlist, parallel book
# -> possible selectors: longest common subsequence, embedding-based
#
class MultipleFewShotPromptTemplate(FewShotPromptTemplate):
    """Prompt template that contains few shot examples."""

    example_selectors: list[BaseExampleSelector]
    example_prompts: list[PromptTemplate]
    # these are paired up, i.e selector[i] is applied to prompt[i]


    example_prompt: PromptTemplate = None  # <-- this should always be None
    # see the prompt templates below

    suffix: str
    # see the prompt templates below, usually somthing like
    """
          Now write the translation.
          English: {source}
          Kalamang translation:
    """

    input_variables: list[str]
    example_separator: str = "\n"
    prefix: str = ""
    template_format: str = "f-string"
    validate_template: bool = True

    @root_validator(pre=True)
    def check_examples_and_selector(cls, values: dict) -> dict:
        return values

    def format(self, **kwargs) -> str:
        kwargs = self._merge_partial_and_user_variables(**kwargs)

        # Get and format all examples
        pieces = [self.prefix]
        for example_selector, example_prompt in zip(
            self.example_selectors, self.example_prompts
        ):
            examples = example_selector.select_examples(kwargs)
            examples = [
                {k: e[k] for k in example_prompt.input_variables} for e in examples
            ]
            example_strings = [example_prompt.format(**example) for example in examples]
            pieces.extend(example_strings)
        pieces.extend([self.suffix])

        # Create the overall template.
        template = self.example_separator.join([piece for piece in pieces if piece])

        # Format the template with the input variables.
        return DEFAULT_FORMATTER_MAPPING[self.template_format](template, **kwargs)

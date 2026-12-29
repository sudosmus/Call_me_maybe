"""Read the vocabulary of the model"""

import json
from llm_sdk import Small_LLM_Model


def load_number_tokens(model: Small_LLM_Model) -> dict[int, str]:
    """Return the tokens that can be part of a number"""
    path = model.get_path_to_vocab_file()
    with open(path, encoding="utf-8") as file:
        vocab = json.load(file)
    number_tokens = {}
    for text, number in vocab.items():
        if all(char in ".-0123456789" for char in text):
            number_tokens[number] = text
    return number_tokens


def load_string_tokens(model: Small_LLM_Model) -> dict[int, str]:
    """Return the tokens that can be part of a string"""
    path = model.get_path_to_vocab_file()
    with open(path, encoding="utf-8") as file:
        vocab = json.load(file)
    string_tokens = {}
    for text, number in vocab.items():
        if text == '"':
            string_tokens[number] = text
        elif '"' not in text and "\\" not in text and "Ċ" not in text:
            string_tokens[number] = text
    return string_tokens
         
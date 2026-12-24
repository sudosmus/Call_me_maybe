"""Choose tokens so that the output is always valid."""

from llm_sdk import Small_LLM_Model
from src.models import FunctionDefinition
from src.prompt import build_prompt

def get_allowed(names: list[list[int]], written: list[int]) -> list[int]:
    """Return the token ids that can come next"""
    allowed = []
    for name in names:
        if name[:len(written)] == written:
            allowed.append(name[len(written)])
    return allowed

def pick_token(logits: list[float], allowed: list[int]) -> int:
    """Return the allowed token with the highest score."""
    masked = [float("-inf")] * len(logits)
    for token in allowed:
        masked[token] = logits[token]
    return masked.index(max(masked))


def can_be_number(text:str) -> bool:
    """Return True if the text is the beginning of a number."""
    if text.startswith("-"):
        text = text[1:]
    if text == "":
        return True
    if text[0] not in "0123456789":
        return False
    if text.count(".") > 1:
        return False
    for char in text:
        if char not in ".0123456789":
            return False
    return True


def choose_function(
    model: Small_LLM_Model,
    functions: list[FunctionDefinition],
    request: str,
) -> str:
    """Return the name of the function that fits the request"""
    text = build_prompt(functions, request)
    names = []
    for function in functions:
        names.append(model.encode(function.name + '"').tolist()[0])
    ids = model.encode(text).tolist()[0]

    written: list[int] = []
    quote = model.encode('"').tolist()[0][0]
    while True:
        logits = model.get_logits_from_input_ids(ids)
        allowed = get_allowed(names, written)
        pick = pick_token(logits, allowed)
        if pick == quote:
            break
        ids.append(pick)
        written.append(pick)

    return model.decode(written)

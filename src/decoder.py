"""Choose tokens so that the output is always valid."""

from llm_sdk import Small_LLM_Model
from src.models import FunctionDefinition
from src.prompt import build_prompt

MAX_STRING_TOKENS = 100
MAX_NUMBER_TOKENS = 30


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


def can_be_number(text: str) -> bool:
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
    if text.startswith("Ġ"):
        text = text[1:]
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


def get_allowed_numbers(
    number_tokens: dict[int, str], written: str
) -> list[int]:
    """Return the token ids that keep the text a valid number"""
    allowed = []
    for number, text in number_tokens.items():
        if can_be_number(written + text):
            allowed.append(number)
    return allowed


def generate_number(
    model: Small_LLM_Model, ids: list[int], number_tokens: dict[int, str]
) -> float:
    """Let the model write a number and return it"""
    stops = [
        model.encode(",").tolist()[0][0],
        model.encode("}").tolist()[0][0],
    ]
    written = ""
    for _ in range(MAX_NUMBER_TOKENS):
        logits = model.get_logits_from_input_ids(ids)
        allowed = get_allowed_numbers(number_tokens, written)
        if written != "" and written[-1] in "0123456789":
            allowed += stops
        pick = pick_token(logits, allowed)
        if pick in stops:
            return float(written.replace("Ġ", ""))
        ids.append(pick)
        written += number_tokens[pick]
    return float(written.replace("Ġ", ""))


def generate_integer(
    model: Small_LLM_Model, ids: list[int], number_tokens: dict[int, str]
) -> int:
    """Let the model write a whole number and return it"""
    integer_tokens = {}
    for number, text in number_tokens.items():
        if "." not in text:
            integer_tokens[number] = text
    return int(generate_number(model, ids, integer_tokens))


def generate_string(
    model: Small_LLM_Model, ids: list[int], string_tokens: dict[int, str]
) -> str:
    """Let the model write a string and return it"""
    quote = model.encode('"').tolist()[0][0]
    written: list[int] = []
    allowed = list(string_tokens)
    first = []
    for number, text in string_tokens.items():
        if not text.startswith("Ġ"):
            first.append(number)
    for _ in range(MAX_STRING_TOKENS):
        logits = model.get_logits_from_input_ids(ids)
        if written == []:
            pick = pick_token(logits, first)
        else:
            pick = pick_token(logits, allowed)
        if string_tokens[pick].startswith('"'):
            break
        if written[-10:] == [pick] * 10:
            del written[-9:]
            break
        ids.append(pick)
        written.append(pick)
    ids.append(quote)
    return model.decode(written).replace("\\\\", "\\")


def generate_boolean(model: Small_LLM_Model, ids: list[int]) -> bool:
    """Let the model choose between true and false"""
    true_ids = model.encode("true").tolist()[0]
    false_ids = model.encode("false").tolist()[0]
    logits = model.get_logits_from_input_ids(ids)
    pick = pick_token(logits, [true_ids[0], false_ids[0]])
    if pick == true_ids[0]:
        ids += true_ids
        return True
    ids += false_ids
    return False


def fill_parameters(
    model: Small_LLM_Model,
    function: FunctionDefinition,
    ids: list[int],
    number_tokens: dict[int, str],
    string_tokens: dict[int, str]
) -> dict[str, float | str | bool | int]:
    """Let the model fill every parameter of the function"""
    parameters: dict[str, float | str | bool | int] = {}
    seperator = "{"
    for name, spec in function.parameters.items():
        start = f'{seperator}"{name}": '
        if spec.type == "number":
            ids += model.encode(start.rstrip()).tolist()[0]
            parameters[name] = generate_number(model, ids, number_tokens)
        elif spec.type == "string":
            ids += model.encode(start + '"').tolist()[0]
            parameters[name] = generate_string(model, ids, string_tokens)
        elif spec.type == "boolean":
            ids += model.encode(start).tolist()[0]
            parameters[name] = generate_boolean(model, ids)
        elif spec.type == "integer":
            ids += model.encode(start).tolist()[0]
            parameters[name] = generate_integer(model, ids, number_tokens)
        else:
            raise ValueError(f"Unsupported parameter type: {spec.type}")
        seperator = ", "
    return parameters

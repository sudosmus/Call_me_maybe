from src.models import FunctionDefinition

def build_prompt(functions: list[FunctionDefinition], request: str) -> str:
    """Return the prompt asking which function fits the request"""
    text = "Functions:\n"
    for function in functions:
        text += f"{function.name}, {function.description}\n"
    text += f'\nRequest: {request}\nFunction: "'
    return text


def build_parameters_prompt(function: FunctionDefinition, request: str) -> str:
    """Return the prompt asking for the parameter values"""
    text = "Extract the parameters from the request.\n\n"
    text += "fn_find_words: Find the words that match a pattern.\n"
    text += "Request: Find words starting with b in 'big red bus'\n"
    text += 'Parameters: {"text": "big red bus", "pattern": "b[a-z]*"}\n\n'
    text += f"{function.name}: {function.description}\n"
    text += f"Request: {request}\nParameters: "
    return text

from src.models import FunctionDefinition

def build_prompt(functions: list[FunctionDefinition], request: str) -> str:
    """Return the prompt asking which function fits the request"""
    text = "Functions:\n"
    for function in functions:
        text += f"{function.name}, {function.description}\n"
    text += f'\nRequest: {request}\nFunction: "'
    return text

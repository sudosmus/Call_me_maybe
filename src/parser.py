"""Load and validate input files"""

from src.models import FunctionDefinition, PromptItem
import json

def load_functions(path: str) -> list[FunctionDefinition]:
    """Read the function definitions from a JSON file."""

    with open(path) as file:
        data = json.load(file)

    functions = []

    for item in data:
        functions.append(FunctionDefinition(**item))
    return functions

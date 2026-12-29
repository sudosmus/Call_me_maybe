"""Load and validate input files"""

from src.models import FunctionDefinition, PromptItem
import json
from pydantic import ValidationError
from typing import Any


def _read_json_list(path: str) -> list[Any]:
    """Read JSON file and return its content as a list"""
    try:
        with open(path, encoding="utf-8") as file:
            data = json.load(file)
            if not isinstance(data, list):
                raise ValueError(f"Expected a JSON list in {path}")
    except FileNotFoundError:
        raise ValueError(f"File not found: {path}")
    except json.JSONDecodeError:
        raise ValueError(f"Invalid JSON file: {path}")
    except OSError:
        raise ValueError(f"Cannot read file: {path}")
    return data


def load_functions(path: str) -> list[FunctionDefinition]:
    """Read the function definitions from a JSON file."""

    data = _read_json_list(path)
    functions = []
    for item in data:
        try:
            functions.append(FunctionDefinition.model_validate(item))
        except ValidationError:
            raise ValueError(f"Data in the wrong format: {path}")
    if functions == []:
        raise ValueError(f"No functions found in: {path}")
    return functions


def load_prompts(path: str) -> list[PromptItem]:
    """Read the prompts from a JSON file."""

    data = _read_json_list(path)
    prompts = []
    for item in data:
        try:
            prompts.append(PromptItem.model_validate(item))
        except ValidationError:
            raise ValueError(f"Data in the wrong format: {path}")
    return prompts

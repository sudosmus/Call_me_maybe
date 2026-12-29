"""Write the results to a JSON file"""

import json
import os

from src.models import FunctionCall


def write_results(path: str, results: list[FunctionCall]) -> None:
    """Write the function calls to a JSON file"""
    data = []
    for result in results:
        data.append(result.model_dump())
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=2, ensure_ascii=False)
    except OSError:
        raise ValueError(f"Cannot create an output file: {path}")

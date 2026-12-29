"""Entry point to the program."""

import argparse
from src.parser import load_functions, load_prompts
import sys
from llm_sdk import Small_LLM_Model
from src.decoder import choose_function, fill_parameters
from src.vocab import load_number_tokens, load_string_tokens
from src.prompt import build_parameters_prompt
from src.models import FunctionCall
from src.writer import write_results


def parse_args() -> argparse.Namespace:
    """Read the command line argument."""

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--functions_definition",
        default="data/input/functions_definition.json",
    )
    parser.add_argument(
        "--input",
        default="data/input/function_calling_tests.json",
    )
    parser.add_argument(
        "--output",
        default="data/output/function_calls.json"
    )

    return parser.parse_args()


def main() -> None:
    """Run the program"""
    args = parse_args()
    try:
        functions = load_functions(args.functions_definition)
        prompts = load_prompts(args.input)
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
    try:
        model = Small_LLM_Model()
        number_tokens = load_number_tokens(model)
        string_tokens = load_string_tokens(model)
    except Exception as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
    results = []
    for item in prompts:
        name = choose_function(model, functions, item.prompt)
        for function in functions:
            if function.name == name:
                text = build_parameters_prompt(function, item.prompt)
                ids = model.encode(text).tolist()[0]
                try:
                    parameters = fill_parameters(
                        model, function, ids, number_tokens, string_tokens
                    )
                except ValueError as error:
                    print(f"Error: {item.prompt}: {error}", file=sys.stderr)
                    continue
                results.append(
                    FunctionCall(
                        prompt=item.prompt,
                        name=function.name,
                        parameters=parameters
                    )
                )
                print(name, parameters, file=sys.stderr)
    try:
        write_results(args.output, results)
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

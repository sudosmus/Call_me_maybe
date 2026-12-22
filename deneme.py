from src.parser import load_functions

functions = load_functions("data/input/functions_definition.json")
for f in functions:
    print(f.name)

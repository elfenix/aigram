import csv
import dataclasses
import importlib.util
import sys


def token_fields(token) -> list[str]:
    if dataclasses.is_dataclass(token):
        return [f.name for f in dataclasses.fields(token)]
    if hasattr(token, "_fields"):  # namedtuple
        return list(token._fields)
    raise TypeError(f"tokenize() must yield a dataclass or NamedTuple, got {type(token)!r}")


def token_row(token) -> dict:
    if dataclasses.is_dataclass(token):
        return dataclasses.asdict(token)
    return token._asdict()


def main() -> int:
    if len(sys.argv) < 4:
        return 4

    module_path, input_path, output_path = sys.argv[1], sys.argv[2], sys.argv[3]

    spec = importlib.util.spec_from_file_location("generated_module", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    with open(input_path) as f:
        source = f.read()

    tokens = list(module.tokenize(source))

    with open(output_path, "w", newline="") as f:
        if not tokens:
            return 0
        fieldnames = token_fields(tokens[0])
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for token in tokens:
            writer.writerow(token_row(token))

    return 0


if __name__ == "__main__":
    sys.exit(main())

import importlib.util
import sys


def main() -> int:
    if len(sys.argv) < 4:
        return 4

    module_path, input_path, output_path = sys.argv[1], sys.argv[2], sys.argv[3]

    spec = importlib.util.spec_from_file_location("generated_module", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    with open(input_path) as f:
        name = f.read().split()[0]

    result = module.Greeting(name)

    with open(output_path, "w") as f:
        f.write(result)

    return 0


if __name__ == "__main__":
    sys.exit(main())

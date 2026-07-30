import argparse

from rich.console import Console
from rich.table import Table

from aigram.config import get_config_path, load_config, save_config

console = Console()


def split_key(key: str) -> tuple[str, str]:
    if "." not in key:
        console.print(f"[red]error:[/red] key must be in the form section.name (got {key!r})")
        raise SystemExit(1)
    section, _, name = key.partition(".")
    return section, name


def cmd_config(args: argparse.Namespace) -> None:
    path = get_config_path()
    parser = load_config(path)

    if args.list:
        table = Table(show_header=True, header_style="bold")
        table.add_column("Key")
        table.add_column("Value")
        for section in parser.sections():
            for name, value in parser.items(section):
                table.add_row(f"{section}.{name}", value)
        console.print(table)
        return

    section, name = split_key(args.key)

    if args.value is None:
        if parser.has_option(section, name):
            print(parser.get(section, name))
        else:
            raise SystemExit(1)
        return

    if not parser.has_section(section):
        parser.add_section(section)
    parser.set(section, name, args.value)
    save_config(parser, path)
    console.print(f"[green]set[/green] {section}.{name}")


def cmd_gen_module(module_name: str, args: argparse.Namespace) -> None:
    from aigram import ai  # deferred: pulls in litellm, which is slow to import

    module = ai.MODULES[module_name]
    ai.gen_module(module, args.language, args.out, args.raw_output)


def build_parser() -> argparse.ArgumentParser:
    from aigram.ai import MODULES  # cheap: does not import litellm itself

    parser = argparse.ArgumentParser(prog="aigram")
    subparsers = parser.add_subparsers(dest="command", required=True)

    config_parser = subparsers.add_parser("config", help="get and set aigram configuration")
    config_parser.add_argument("key", nargs="?", help="config key, e.g. ai.api_key")
    config_parser.add_argument("value", nargs="?", help="value to set")
    config_parser.add_argument("--list", "-l", action="store_true", help="list all configuration")
    config_parser.set_defaults(func=cmd_config)

    for module in MODULES.values():
        gen_parser = subparsers.add_parser(
            f"gen{module.name}", help=f"generate the {module.name} module"
        )
        gen_parser.add_argument(
            "-l", "--language", required=True, help="target programming language"
        )
        gen_parser.add_argument(
            "--out", nargs="+", required=True, metavar="FILE",
            help="output file(s): one file, or two (header, source) for languages that need it",
        )
        gen_parser.add_argument(
            "--raw-output", metavar="FILE",
            help="save the raw LLM response to FILE as it streams in, before parsing",
        )
        gen_parser.set_defaults(func=lambda args, name=module.name: cmd_gen_module(name, args))

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "config" and not args.list and args.key is None:
        parser.error("key is required unless --list is given")
    args.func(args)


if __name__ == "__main__":
    main()

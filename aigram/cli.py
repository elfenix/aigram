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


def cmd_run_mode(mode_name: str, args: argparse.Namespace) -> None:
    from aigram import ai  # deferred: pulls in litellm, which is slow to import

    if (args.self_test or args.report or args.existing) and args.tests is None and args.spec is None:
        console.print(
            "[red]error:[/red] --self-test, --report, and --existing require --tests or --spec"
        )
        raise SystemExit(1)

    mode = ai.MODES[mode_name]
    ai.run_mode(
        mode,
        args.language,
        args.out,
        lang_impl=args.lang_impl,
        raw_output_path=args.raw_output,
        spec_dir=args.spec,
        tests_dir=args.tests,
        outdir=args.outdir,
        actualdir=args.actualdir,
        self_test=args.self_test,
        report=args.report,
        existing=args.existing,
        force=args.force,
        max_iterations=args.iterations,
    )


def build_parser() -> argparse.ArgumentParser:
    from aigram.ai import MODES  # cheap: does not import litellm itself

    parser = argparse.ArgumentParser(prog="aigram")
    subparsers = parser.add_subparsers(dest="command", required=True)

    config_parser = subparsers.add_parser("config", help="get and set aigram configuration")
    config_parser.add_argument("key", nargs="?", help="config key, e.g. ai.api_key")
    config_parser.add_argument("value", nargs="?", help="value to set")
    config_parser.add_argument("--list", "-l", action="store_true", help="list all configuration")
    config_parser.set_defaults(func=cmd_config)

    for mode in MODES.values():
        mode_parser = subparsers.add_parser(mode.name, help=f"generate/test the {mode.name} module")
        mode_parser.add_argument(
            "-l", "--language", required=True, help="target programming language"
        )
        mode_parser.add_argument(
            "--out", nargs="+", required=True, metavar="FILE",
            help="output file(s), in the order the language plugin expects them",
        )
        mode_parser.add_argument(
            "--lang-impl", metavar="MODULE",
            help="dotted path to a language plugin module, overriding the built-in one "
                 "(must define get_mode_implementation)",
        )
        mode_parser.add_argument(
            "--raw-output", metavar="FILE",
            help="save the raw LLM response to FILE as it streams in, before parsing",
        )
        mode_parser.add_argument(
            "--spec", metavar="DIR",
            help="spec directory containing spec.md (prompt context) and a tests/ "
                 "folder of case.in/case.out pairs; sets --tests and --outdir "
                 "defaults to DIR/tests unless overridden",
        )
        mode_parser.add_argument(
            "--tests", metavar="DIR",
            help="test-set directory of case.in/case.out pairs to run after building",
        )
        mode_parser.add_argument(
            "--outdir", metavar="DIR",
            help="directory for .out files, if different from --tests (defaults to --tests)",
        )
        mode_parser.add_argument(
            "--actualdir", metavar="DIR",
            help="directory to save actual test output to (defaults to a tempdir)",
        )
        strategy_group = mode_parser.add_mutually_exclusive_group()
        strategy_group.add_argument(
            "--self-test", action="store_true",
            help="have the model judge its own output instead of comparing to .out files",
        )
        strategy_group.add_argument(
            "--report", action="store_true",
            help="assume pass after build+run and save actual output as the .out file",
        )
        mode_parser.add_argument(
            "--existing", action="store_true",
            help="skip generation; treat the --out files as already generated",
        )
        mode_parser.add_argument(
            "-f", dest="force", action="store_true",
            help="overwrite existing output/.out files instead of erroring",
        )
        mode_parser.add_argument(
            "-i", dest="iterations", type=int, default=1, metavar="COUNT",
            help="max model round trips if the build fails (default: 1, no retry)",
        )
        mode_parser.set_defaults(func=lambda args, name=mode.name: cmd_run_mode(name, args))

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "config" and not args.list and args.key is None:
        parser.error("key is required unless --list is given")
    args.func(args)


if __name__ == "__main__":
    main()

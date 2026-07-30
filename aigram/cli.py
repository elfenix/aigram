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
    from aigram.provider import AGENT_NAME_RE

    if args.continue_run and args.existing:
        console.print("[red]error:[/red] --continue and --existing cannot be combined")
        raise SystemExit(1)

    if not AGENT_NAME_RE.match(args.agent):
        console.print(
            f"[red]error:[/red] invalid --agent {args.agent!r}: must be a simple identifier "
            "(letters, digits, underscore, not starting with a digit)"
        )
        raise SystemExit(1)

    mode = ai.MODES[mode_name]
    ai.run_mode(
        mode,
        args.language,
        args.specdir,
        args.outdir,
        lang_impl=args.lang_impl,
        self_test=args.self_test,
        report=args.report,
        existing=args.existing,
        continue_run=args.continue_run,
        max_iterations=args.iterations,
        agent=args.agent,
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
        mode_parser.add_argument("language", help="target programming language")
        mode_parser.add_argument(
            "specdir", help="spec directory: spec.md (prompt context) plus a tests/ "
                             "folder of case.in/case.out pairs"
        )
        mode_parser.add_argument(
            "outdir", help="directory for generated files and build/test artifacts"
        )
        mode_parser.add_argument(
            "--lang-impl", metavar="MODULE",
            help="dotted path to a language plugin module, overriding the built-in one "
                 "(must define get_mode_implementation)",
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
            help="skip generation; treat the system-expected files in outdir as already generated",
        )
        mode_parser.add_argument(
            "--continue", dest="continue_run", action="store_true",
            help="resume refining from the previous run's saved state in outdir, "
                 "with fresh iteration budgets",
        )
        mode_parser.add_argument(
            "-i", dest="iterations", type=int, default=2, metavar="COUNT",
            help="max model round trips per stage -- build, then tests -- if it "
                 "keeps failing (default: 2)",
        )
        mode_parser.add_argument(
            "--agent", default="ai", metavar="NAME",
            help="named agent config profile to use (default: 'ai'). Configure "
                 "one via 'aigram config ai-<name>.model ...' etc.",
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

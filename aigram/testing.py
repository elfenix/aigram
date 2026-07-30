from dataclasses import dataclass
from pathlib import Path

from rich.console import Console
from rich.table import Table

from aigram import ai
from aigram.lang.base import Preparation, TestExecutionError

console = Console()


@dataclass
class TestCase:
    name: str
    input_path: Path
    expected_path: Path | None


@dataclass
class TestResult:
    name: str
    passed: bool
    detail: str


def rotate_if_exists(path: Path) -> None:
    """Preserve an existing file under a numbered suffix instead of clobbering it."""
    if not path.exists():
        return
    n = 1
    while path.with_name(f"{path.name}.{n}").exists():
        n += 1
    path.rename(path.with_name(f"{path.name}.{n}"))


def discover_test_cases(tests_dir: Path) -> list[TestCase]:
    cases = []
    for in_path in sorted(tests_dir.glob("*.in")):
        expected_path = tests_dir / f"{in_path.stem}.out"
        cases.append(
            TestCase(
                name=in_path.stem,
                input_path=in_path,
                expected_path=expected_path if expected_path.exists() else None,
            )
        )
    if not cases:
        console.print(f"[yellow]warning:[/yellow] no .in test cases found in {tests_dir}")
    return cases


def run_test_case(
    case: TestCase,
    prep: Preparation,
    mode: ai.Mode,
    force_strategy: str | None,
    outdir: Path,
    agent: str = "ai",
) -> TestResult:
    # Named .out (not .actual), so a passing/reviewed run's output can be
    # lifted straight into the spec's tests/ dir as new fixtures with a plain
    # `mv outdir/*.out specdir/tests/` -- no renaming needed.
    out_path = outdir / f"{case.name}.out"
    rotate_if_exists(out_path)
    try:
        prep.run_test(case.input_path, out_path)
    except TestExecutionError as e:
        return TestResult(case.name, False, f"execution failed: {e}")

    actual_text = out_path.read_text()
    strategy = force_strategy or ("verify" if case.expected_path is not None else "self-test")

    if strategy == "report":
        return TestResult(case.name, True, f"saved {out_path}")

    if strategy == "verify":
        if case.expected_path is None:
            return TestResult(case.name, False, "no .out file found for verify mode")
        expected_text = case.expected_path.read_text()
        failures = mode.compare_output(actual_text, expected_text)
        if failures:
            return TestResult(case.name, False, "; ".join(failures))
        return TestResult(case.name, True, "matches expected output")

    if strategy == "self-test":
        passed, detail = ai.run_self_test(mode, case.input_path.read_text(), actual_text, agent)
        return TestResult(case.name, passed, detail)

    raise ValueError(f"unknown test strategy {strategy!r}")


def run_tests(
    tests_dir: Path,
    prep: Preparation,
    mode: ai.Mode,
    force_strategy: str | None,
    outdir: Path,
    agent: str = "ai",
) -> list[TestResult]:
    cases = discover_test_cases(tests_dir)
    results = [run_test_case(case, prep, mode, force_strategy, outdir, agent) for case in cases]

    table = Table(show_header=True, header_style="bold")
    table.add_column("Case")
    table.add_column("Result")
    table.add_column("Detail")
    for r in results:
        status = "[green]PASS[/green]" if r.passed else "[red]FAIL[/red]"
        table.add_row(r.name, status, r.detail)
    console.print(table)

    return results

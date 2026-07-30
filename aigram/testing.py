import tempfile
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


def discover_test_cases(tests_dir: Path, outdir: Path) -> list[TestCase]:
    cases = []
    for in_path in sorted(tests_dir.glob("*.in")):
        expected_path = outdir / f"{in_path.stem}.out"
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
    force: bool,
    outdir: Path,
    actualdir: Path,
) -> TestResult:
    actual_path = actualdir / f"{case.name}.actual"
    try:
        prep.run_test(case.input_path, actual_path)
    except TestExecutionError as e:
        return TestResult(case.name, False, f"execution failed: {e}")

    actual_text = actual_path.read_text()
    strategy = force_strategy or ("verify" if case.expected_path is not None else "self-test")

    if strategy == "report":
        out_path = outdir / f"{case.name}.out"
        if out_path.exists() and not force:
            return TestResult(case.name, False, f"{out_path} already exists (use -f to overwrite)")
        out_path.write_text(actual_text)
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
        passed, detail = ai.run_self_test(mode, case.input_path.read_text(), actual_text)
        return TestResult(case.name, passed, detail)

    raise ValueError(f"unknown test strategy {strategy!r}")


def run_tests(
    tests_dir: Path,
    prep: Preparation,
    mode: ai.Mode,
    force_strategy: str | None,
    force: bool,
    outdir: Path | None = None,
    actualdir: Path | None = None,
) -> list[TestResult]:
    outdir = outdir if outdir is not None else tests_dir
    outdir.mkdir(parents=True, exist_ok=True)

    if actualdir is None:
        actualdir = Path(tempfile.mkdtemp(prefix="aigram-actual-"))
        console.print(f"[dim]actual test output saved to {actualdir}[/dim]")
    else:
        actualdir.mkdir(parents=True, exist_ok=True)

    cases = discover_test_cases(tests_dir, outdir)
    results = [
        run_test_case(case, prep, mode, force_strategy, force, outdir, actualdir)
        for case in cases
    ]

    table = Table(show_header=True, header_style="bold")
    table.add_column("Case")
    table.add_column("Result")
    table.add_column("Detail")
    for r in results:
        status = "[green]PASS[/green]" if r.passed else "[red]FAIL[/red]"
        table.add_row(r.name, status, r.detail)
    console.print(table)

    return results

import subprocess
from pathlib import Path
from typing import NamedTuple, Protocol, runtime_checkable


class FileSpec(NamedTuple):
    suffix: str
    role: str


class UnsupportedModeError(Exception):
    pass


class UnsupportedLanguageError(Exception):
    pass


class TestExecutionError(Exception):
    """The test program itself failed to run (crash, timeout, nonzero exit) --
    distinct from a comparison mismatch, which is a Mode's concern, not the
    language plugin's."""


@runtime_checkable
class Preparation(Protocol):
    success: bool
    diagnostics: str  # build/compile output, fed back to the LLM on failure

    def run_test(self, test_input: Path, output_file: Path, timeout: float = 5.0) -> None:
        """Run one test case, writing its raw output to output_file.
        Raises TestExecutionError if the program itself fails to run."""
        ...


@runtime_checkable
class LanguageModel(Protocol):
    def module_files(self) -> list[FileSpec]: ...
    def lang_rules(self) -> str: ...
    def mode_rules(self) -> str: ...
    def prepare_test(self, outfiles: list[Path]) -> Preparation: ...


def run_process_test(
    argv: list[str], test_input: Path, output_file: Path, timeout: float = 5.0
) -> None:
    """Shared stdin->stdout test runner: feed test_input to argv, write its
    stdout to output_file. Used by language plugins whose modes follow that
    contract. Raises TestExecutionError on crash/timeout/nonzero exit."""
    try:
        with test_input.open("rb") as stdin:
            proc = subprocess.run(argv, stdin=stdin, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise TestExecutionError(f"test timed out after {timeout}s")

    if proc.returncode != 0:
        stderr = proc.stderr.decode(errors="replace")
        raise TestExecutionError(f"process exited with code {proc.returncode}: {stderr}")

    output_file.write_bytes(proc.stdout)

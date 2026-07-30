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


def run_fixture_test(
    argv_prefix: list[str], test_input: Path, output_file: Path, timeout: float = 5.0
) -> None:
    """Shared file-based test runner, common across all languages: invoke
    `argv_prefix... <test_input> <output_file>` and require it to write
    output_file itself. Used by language plugins whose test fixtures follow
    that contract. Raises TestExecutionError on crash/timeout/nonzero exit."""
    argv = [*argv_prefix, str(test_input), str(output_file)]
    try:
        proc = subprocess.run(argv, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise TestExecutionError(f"test timed out after {timeout}s")

    if proc.returncode != 0:
        stderr = proc.stderr.decode(errors="replace")
        raise TestExecutionError(f"process exited with code {proc.returncode}: {stderr}")

    if not output_file.exists():
        raise TestExecutionError("test driver did not produce an output file")

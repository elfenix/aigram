import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from aigram.lang.base import FileSpec, TestExecutionError, UnsupportedModeError, run_process_test

LANG_RULES = (
    "Target Python 3.10+. Use only the standard library unless the module "
    "explicitly requires otherwise. Follow PEP 8."
)

HELLO_MODE_RULES = (
    "In addition to the 'Greeting' function, add an `if __name__ == '__main__':` "
    "block that reads exactly two lines from standard input (the name, then the "
    "language), calls Greeting with them, and prints only the returned string."
)


@dataclass
class PyPreparation:
    success: bool
    diagnostics: str
    script_path: Path | None = None

    def run_test(self, test_input: Path, output_file: Path, timeout: float = 5.0) -> None:
        if not self.success or self.script_path is None:
            raise TestExecutionError("build failed, cannot run tests")
        run_process_test(
            [sys.executable, str(self.script_path)], test_input, output_file, timeout
        )


class HelloModel:
    def module_files(self) -> list[FileSpec]:
        return [FileSpec(".py", "source")]

    def lang_rules(self) -> str:
        return LANG_RULES

    def mode_rules(self) -> str:
        return HELLO_MODE_RULES

    def prepare_test(self, outfiles: list[Path]) -> PyPreparation:
        source = next((p for p in outfiles if p.suffix == ".py"), None)
        if source is None:
            return PyPreparation(success=False, diagnostics="no .py source file was generated")

        result = subprocess.run(
            [sys.executable, "-m", "py_compile", str(source)], capture_output=True, text=True
        )
        if result.returncode != 0:
            return PyPreparation(success=False, diagnostics=result.stderr)

        return PyPreparation(success=True, diagnostics=result.stderr, script_path=source)


MODES = {
    "hello": HelloModel,
}


def get_mode_implementation(mode: str):
    if mode not in MODES:
        raise UnsupportedModeError(f"Python has no {mode!r} implementation")
    return MODES[mode]()

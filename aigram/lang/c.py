import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from aigram.lang.base import FileSpec, TestExecutionError, UnsupportedModeError, run_process_test

LANG_RULES = (
    "Use C99. Prefer the standard library only; do not depend on third-party "
    "headers. Guard header files with include guards."
)

HELLO_MODE_RULES = (
    "In addition to the 'Greeting' function, provide a 'main' entry point: read "
    "exactly two lines from standard input (the name, then the language), call "
    "Greeting with them, and print only the returned string to standard output "
    "followed by a newline. Do not print anything else."
)


@dataclass
class CPreparation:
    success: bool
    diagnostics: str
    binary_path: Path | None = None

    def run_test(self, test_input: Path, output_file: Path, timeout: float = 5.0) -> None:
        if not self.success or self.binary_path is None:
            raise TestExecutionError("build failed, cannot run tests")
        run_process_test([str(self.binary_path)], test_input, output_file, timeout)


class HelloModel:
    def module_files(self) -> list[FileSpec]:
        return [FileSpec(".c", "source"), FileSpec(".h", "header")]

    def lang_rules(self) -> str:
        return LANG_RULES

    def mode_rules(self) -> str:
        return HELLO_MODE_RULES

    def prepare_test(self, outfiles: list[Path]) -> CPreparation:
        source = next((p for p in outfiles if p.suffix == ".c"), None)
        if source is None:
            return CPreparation(success=False, diagnostics="no .c source file was generated")

        cc = shutil.which("cc") or shutil.which("gcc")
        if cc is None:
            return CPreparation(success=False, diagnostics="no C compiler (cc/gcc) found on PATH")

        workdir = Path(tempfile.mkdtemp(prefix="aigram-c-"))
        binary_path = workdir / "module"
        cmd = [cc, "-std=c99", "-Wall", "-I", str(source.parent), str(source), "-o", str(binary_path)]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            return CPreparation(success=False, diagnostics=result.stderr)

        return CPreparation(success=True, diagnostics=result.stderr, binary_path=binary_path)


MODES = {
    "hello": HelloModel,
}


def get_mode_implementation(mode: str):
    if mode not in MODES:
        raise UnsupportedModeError(f"C has no {mode!r} implementation")
    return MODES[mode]()

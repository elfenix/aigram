import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from aigram.lang.base import FileSpec, TestExecutionError, UnsupportedModeError, run_fixture_test

LANG_RULES = (
    "Use C99 (compiled with GNU/POSIX extensions enabled, so common POSIX "
    "functions like strdup are available). Prefer the standard library only; "
    "do not depend on third-party headers. Guard header files with include guards."
)

SUPPORT_DIR = Path(__file__).parent / "c_support"

HELLO_FIXTURE = SUPPORT_DIR / "fixture-hello.c"
HELLO_MODE_RULES = (
    'Include the header "hello_result.h" (already provided; do not define your '
    "own header or redeclare the prototype). Implement exactly:\n"
    "    char *Greeting(const char *name);\n"
    "Allocate the returned string with malloc; the caller is responsible for "
    "freeing it. Do not define a main function -- the module is compiled "
    "together with a fixed external test driver that provides one."
)


@dataclass
class CPreparation:
    success: bool
    diagnostics: str
    binary_path: Path | None = None

    def run_test(self, test_input: Path, output_file: Path, timeout: float = 5.0) -> None:
        if not self.success or self.binary_path is None:
            raise TestExecutionError("build failed, cannot run tests")
        run_fixture_test([str(self.binary_path)], test_input, output_file, timeout)


class HelloModel:
    def module_files(self) -> list[FileSpec]:
        return [FileSpec(".c", "source")]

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
        cmd = [
            cc, "-std=gnu99", "-Wall",
            "-I", str(SUPPORT_DIR),
            str(HELLO_FIXTURE), str(source),
            "-o", str(binary_path),
        ]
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

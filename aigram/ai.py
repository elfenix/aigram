import re
from dataclasses import dataclass
from pathlib import Path

from rich.console import Console

from aigram.config import get_config_path, load_config
from aigram.lang.base import LanguageModel

console = Console()

CORE_GROUND_RULES = (
    "Create a standalone module for {language} that can be copied directly into an "
    "existing code base."
)

FILE_PROTOCOL = (
    "You must output exactly {count} file(s), in this order: {filenames}.\n"
    "For each file, output a line of the exact form:\n"
    "===FILE: <filename>===\n"
    "followed immediately by the complete, final contents of that file, and nothing "
    "else. Do not use markdown code fences. Do not add commentary, explanations, or "
    "text outside of these file sections."
)

# Wrappers some models use to set off a hidden reasoning/thinking preamble
# before their real answer. Stripped before parsing, since it's free-form text
# that can otherwise be mistaken for file content or even echo the protocol's
# own "===FILE:" placeholder text.
REASONING_PATTERNS = [
    re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE),
    re.compile(r"<thinking>.*?</thinking>", re.DOTALL | re.IGNORECASE),
    re.compile(r"<\|channel\|?>.*?<channel\|>", re.DOTALL | re.IGNORECASE),
]


def strip_reasoning(text: str) -> str:
    for pattern in REASONING_PATTERNS:
        text = pattern.sub("", text)
    return text


@dataclass
class Mode:
    name: str
    prompt: str

    def compare_output(self, actual: str, expected: str) -> list[str]:
        """Standard verify-mode comparison. Modes with a richer output format
        (e.g. a token stream) should override this."""
        actual = actual.strip()
        expected = expected.strip()
        if not actual:
            return ["produced no output"]
        if expected and expected not in actual:
            return [f"expected output to contain {expected!r}, got {actual!r}"]
        return []

    def self_test_prompt(self, test_input: str, actual_output: str) -> str:
        """Prompt used to ask the model to judge its own output, for cases with
        no known-good .out file to verify against."""
        return (
            f"You generated a '{self.name}' module ({self.prompt})\n\n"
            "Given the following test input and the program's actual output, judge "
            "whether the output is correct and reasonable for this input.\n\n"
            f"--- INPUT ---\n{test_input}\n\n--- ACTUAL OUTPUT ---\n{actual_output}\n\n"
            "Respond with PASS or FAIL on the first line, followed by a brief explanation."
        )


MODES = {
    "hello": Mode(
        name="hello",
        prompt=(
            "Generate a function 'Greeting' that accepts a single 'name' parameter "
            "and returns a greeting string for that name."
        ),
    ),
}


def build_messages(
    mode: Mode,
    language: str,
    filenames: list[str],
    lang_model: LanguageModel,
    spec_text: str | None = None,
) -> list[dict]:
    parts = [CORE_GROUND_RULES.format(language=language), mode.prompt]
    if spec_text:
        parts.append(f"Specification:\n{spec_text}")
    parts += [
        lang_model.lang_rules(),
        lang_model.mode_rules(),
        FILE_PROTOCOL.format(count=len(filenames), filenames=", ".join(filenames)),
    ]
    system_prompt = "\n\n".join(parts)
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Generate the {mode.name} module for {language}."},
    ]


FENCE_RE = re.compile(r"```[a-zA-Z0-9_+-]*\n(.*?)```", re.DOTALL)


def parse_fenced_code_blocks(text: str, filenames: list[str]) -> dict[str, str] | None:
    blocks = [m.group(1).rstrip("\n") for m in FENCE_RE.finditer(text)]
    if len(blocks) != len(filenames):
        return None
    return dict(zip(filenames, blocks))


def parse_generated_files(text: str, filenames: list[str]) -> dict[str, str]:
    text = strip_reasoning(text)

    # Only split on markers naming one of the requested files. Matching any
    # "===FILE: ...===" text is too loose: some models echo the instructions
    # (including the literal "===FILE: filename===" placeholder) as part of
    # their reasoning/preamble, which would otherwise be mistaken for a marker.
    # Markers also aren't always on their own line, so don't anchor to line start.
    alternation = "|".join(re.escape(name) for name in filenames)
    parts = re.split(rf"===FILE:\s*({alternation})\s*===\n?", text)
    results: dict[str, str] = {}
    it = iter(parts[1:])
    for name, content in zip(it, it):
        content = re.sub(r"\n?===END===\s*$", "", content.strip("\n"))
        results[name.strip()] = content

    if set(results) == set(filenames):
        return results

    # Fallback: some models ignore the "no markdown fences" instruction and
    # wrap each file in a fenced code block instead of using ===FILE=== markers.
    fenced = parse_fenced_code_blocks(text, filenames)
    if fenced is not None:
        console.print("[yellow]warning:[/yellow] no ===FILE=== markers found, falling back to fenced code blocks")
        return fenced

    console.print("[red]error:[/red] could not parse generated output into the expected files")
    raise SystemExit(1)


def get_ai_config() -> tuple[str, str | None, str | None]:
    parser = load_config(get_config_path())
    if not parser.has_option("ai", "model"):
        console.print(
            "[red]error:[/red] no model configured. Set one with "
            "[bold]aigram config ai.model <model>[/bold]"
        )
        raise SystemExit(1)
    model = parser.get("ai", "model")
    api_key = parser.get("ai", "api_key", fallback=None)
    api_base = parser.get("ai", "api_base", fallback=None)
    return model, api_key, api_base


def fetch_raw_output(
    model: str,
    messages: list[dict],
    api_key: str | None,
    api_base: str | None,
    raw_output_path: Path,
) -> str:
    import litellm  # deferred: litellm is slow to import, so only pay for it here

    # Stream to disk, flushing every chunk, so nothing is lost if generation
    # is interrupted or the response later fails to parse.
    chunks: list[str] = []
    with raw_output_path.open("w") as f:
        stream = litellm.completion(
            model=model,
            messages=messages,
            api_key=api_key,
            api_base=api_base,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                f.write(delta)
                f.flush()
                chunks.append(delta)

    return "".join(chunks)


def rotate(path: Path, round_num: int) -> None:
    """Preserve the file currently at `path` (the output of round `round_num`)
    under a numbered suffix, so nothing generated is ever silently lost."""
    if path.exists():
        path.rename(path.with_name(f"{path.name}.{round_num}"))


def run_self_test(mode: Mode, test_input: str, actual_output: str) -> tuple[bool, str]:
    import litellm  # deferred: litellm is slow to import, so only pay for it here

    model, api_key, api_base = get_ai_config()
    prompt = mode.self_test_prompt(test_input, actual_output)
    response = litellm.completion(
        model=model,
        api_key=api_key,
        api_base=api_base,
        messages=[{"role": "user", "content": prompt}],
    )
    text = strip_reasoning(response.choices[0].message.content).strip()
    passed = text.upper().startswith("PASS")
    return passed, text


def generate_with_retries(
    mode: Mode,
    language: str,
    out_paths: list[Path],
    outdir: Path,
    lang_model: LanguageModel,
    max_iterations: int,
    spec_text: str | None = None,
):
    filenames = [p.name for p in out_paths]
    raw_path = outdir / f"{mode.name}.raw"
    model, api_key, api_base = get_ai_config()
    messages = build_messages(mode, language, filenames, lang_model, spec_text)

    attempt = 0
    while True:
        attempt += 1
        with console.status(
            f"[bold]generating {mode.name} module for {language} "
            f"(attempt {attempt}/{max_iterations})..."
        ):
            rotate(raw_path, attempt - 1)
            text = fetch_raw_output(model, messages, api_key, api_base, raw_path)

        files = parse_generated_files(text, filenames)
        for out_path, filename in zip(out_paths, filenames):
            rotate(out_path, attempt - 1)
            out_path.write_text(files[filename])
            console.print(f"[green]wrote[/green] {out_path}")

        prep = lang_model.prepare_test(out_paths)
        if prep.success or attempt >= max_iterations:
            return prep

        console.print(
            f"[yellow]build failed (attempt {attempt}/{max_iterations}), "
            f"asking model to fix:[/yellow]\n{prep.diagnostics}"
        )
        messages.append({"role": "assistant", "content": text})
        messages.append(
            {
                "role": "user",
                "content": (
                    "The build failed with the following error. Fix it and resend ALL "
                    f"files using the same ===FILE=== format.\n\n{prep.diagnostics}"
                ),
            }
        )


def run_mode(
    mode: Mode,
    language: str,
    spec_dir: str,
    outdir: str,
    lang_impl: str | None = None,
    self_test: bool = False,
    report: bool = False,
    existing: bool = False,
    max_iterations: int = 1,
) -> None:
    from aigram.lang import load_language_model
    from aigram.lang.base import UnsupportedLanguageError, UnsupportedModeError

    spec_path = Path(spec_dir)
    spec_md = spec_path / "spec.md"
    if not spec_md.exists():
        console.print(f"[red]error:[/red] {spec_md} does not exist")
        raise SystemExit(1)
    spec_text = spec_md.read_text()
    tests_dir = spec_path / "tests"

    out_path = Path(outdir)
    out_path.mkdir(parents=True, exist_ok=True)

    try:
        lang_model = load_language_model(language, mode.name, lang_impl)
    except (UnsupportedLanguageError, UnsupportedModeError) as e:
        console.print(f"[red]error:[/red] {e}")
        raise SystemExit(1)

    out_paths = [out_path / f"{mode.name}{fs.suffix}" for fs in lang_model.module_files()]

    if existing:
        missing = [p for p in out_paths if not p.exists()]
        if missing:
            console.print(
                f"[red]error:[/red] --existing given but missing: "
                f"{', '.join(str(p) for p in missing)}"
            )
            raise SystemExit(1)
        prep = lang_model.prepare_test(out_paths)
    else:
        prep = generate_with_retries(
            mode, language, out_paths, out_path, lang_model, max_iterations, spec_text
        )

    if not prep.success:
        console.print(f"[red]build failed:[/red]\n{prep.diagnostics}")
        raise SystemExit(1)
    console.print("[green]build OK[/green]")

    if tests_dir.exists():
        from aigram.testing import run_tests

        force_strategy = "report" if report else ("self-test" if self_test else None)
        run_tests(tests_dir, prep, mode, force_strategy, out_path)

import re
from dataclasses import dataclass
from pathlib import Path

from rich.console import Console

from aigram.config import get_config_path, load_config

console = Console()

# Languages whose idiomatic single-module layout is a header + source pair.
HEADER_LANGUAGES = {"c", "cpp", "c++"}

GROUND_RULES = (
    "Create a standalone module for {language} that can be copied directly into an "
    "existing code base. The module should be a single file for the majority of "
    "languages, or a header/source pair if the language conventionally requires one "
    "(e.g. C, C++)."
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
class Module:
    name: str
    prompt: str


MODULES = {
    "hello": Module(
        name="hello",
        prompt=(
            "Generate a function 'Greeting' that accepts a 'name' parameter and a "
            "'language' parameter (a human language, e.g. 'english', 'spanish'), and "
            "returns a string with a unique greeting for that user in that language."
        ),
    ),
}


def file_count_for_language(language: str) -> int:
    return 2 if language.lower() in HEADER_LANGUAGES else 1


def build_messages(module: Module, language: str, filenames: list[str]) -> list[dict]:
    system_prompt = "\n\n".join(
        [
            GROUND_RULES.format(language=language),
            module.prompt,
            FILE_PROTOCOL.format(count=len(filenames), filenames=", ".join(filenames)),
        ]
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Generate the {module.name} module for {language}."},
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
    raw_output_path: str | None,
) -> str:
    import litellm  # deferred: litellm is slow to import, so only pay for it here

    if raw_output_path is None:
        response = litellm.completion(
            model=model, messages=messages, api_key=api_key, api_base=api_base
        )
        return response.choices[0].message.content

    # Stream to disk, flushing every chunk, so nothing is lost if generation
    # is interrupted or the response later fails to parse.
    chunks: list[str] = []
    with open(raw_output_path, "w") as f:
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


def generate_module(
    module: Module,
    language: str,
    filenames: list[str],
    raw_output_path: str | None = None,
) -> dict[str, str]:
    model, api_key, api_base = get_ai_config()
    messages = build_messages(module, language, filenames)

    with console.status(f"[bold]generating {module.name} module for {language}..."):
        text = fetch_raw_output(model, messages, api_key, api_base, raw_output_path)

    if raw_output_path is not None:
        console.print(f"[dim]raw output saved to {raw_output_path}[/dim]")

    return parse_generated_files(text, filenames)


def gen_module(
    module: Module, language: str, out: list[str], raw_output_path: str | None = None
) -> None:
    expected = file_count_for_language(language)
    if len(out) != expected:
        console.print(
            f"[red]error:[/red] {language} expects {expected} output file(s), got {len(out)}"
        )
        raise SystemExit(1)

    filenames = [Path(p).name for p in out]
    files = generate_module(module, language, filenames, raw_output_path)

    for out_path, filename in zip(out, filenames):
        Path(out_path).write_text(files[filename])
        console.print(f"[green]wrote[/green] {out_path}")

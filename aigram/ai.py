import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from rich.console import Console

from aigram.context import Conversation, phase_line
from aigram.lang.base import LanguageModel
from aigram.provider import ProviderError, load_provider
from aigram.state import RunState, load_state, save_state, state_path

console = Console()

# Fully static -- identical on every single call, regardless of mode, language,
# or spec. These are exactly the instructions worth pinning as a persistent
# system prompt on an agent platform (see README.md) instead of resending every
# request; when `lean_prompt` is on for the configured agent profile, they're
# omitted here on the assumption they're already configured externally.
PERSONA_PREAMBLE = (
    "You are a code-generation engine, not a conversational assistant. Output "
    "only what the format below asks for: no explanations, no commentary, no "
    "follow-up questions, no markdown prose anywhere in your response."
)

STRICT_OUTPUT_RULES = (
    "Strict output rules:\n"
    "- Do not use markdown code fences (no ``` anywhere in your response).\n"
    "- Do not add any commentary, explanations, questions, or text of any kind "
    "outside the summary and file sections above.\n"
    "- Match every function/type name and signature given in these instructions "
    "exactly as written -- do not rename or restyle them.\n"
    "- Your entire response must consist of only the summary section followed by "
    "the file section(s). Nothing before, nothing after."
)

FINAL_REMINDER = (
    "Reminder: your entire response must be ONLY the ===SUMMARY=== and "
    "===FILE=== sections in the exact format described above, ending with "
    "===END=== -- no prose before or after, no markdown fences, no questions."
)

# Always sent -- {language} varies per call.
CORE_GROUND_RULES = (
    "Create a standalone module for {language} that can be copied directly into an "
    "existing code base."
)

# Always sent -- {count}/{filenames} vary per mode+language combination, so this
# can't be pinned externally the way the rules above can.
FILE_FORMAT = (
    "First, output a summary section of the exact form:\n"
    "===SUMMARY===\n"
    "<one to three sentences describing this version -- if this is a revision, say "
    "what changed from the previous attempt and why>\n"
    "===END SUMMARY===\n\n"
    "Then output exactly {count} file(s), in this order: {filenames}.\n"
    "For each file, output a line of the exact form:\n"
    "===FILE: <filename>===\n"
    "followed immediately by the complete, final contents of that file, and nothing "
    "else.\n\n"
    "After the LAST file's complete contents, output a final line containing "
    "exactly:\n"
    "===END===\n"
    "This must be the very last thing in your response -- it tells the harness "
    "your response is complete and was not cut off."
)

SUMMARY_RE = re.compile(r"===SUMMARY===\s*\n(.*?)\n===END SUMMARY===", re.DOTALL)
END_MARKER_RE = re.compile(r"===END===\s*$")

# Hard safety cap on continuation requests for a single truncated response,
# independent of -i (which governs generate/build/test refinement rounds, a
# different concern from "this one response got cut off mid-file").
MAX_CONTINUATIONS = 5

# How many lines from the start of a continuation response to search for the
# echoed anchor line. Kept small and close to the top deliberately: the model
# is instructed to echo the anchor immediately, so a match found deep in the
# response is more likely a coincidental repeat of a common line (a lone "}",
# a blank line) than genuine compliance -- better to fall back than splice on
# a false match.
ANCHOR_SEARCH_LINES = 5

# Anchor lines shorter than this (after stripping) are too generic to trust
# as a splice point ("}", "{", "") -- multiple such lines can plausibly occur
# within the search window, so skip anchor matching entirely for these and
# fall back to the legacy blind-append reconstruction instead.
MIN_ANCHOR_LEN = 6

# Used when the previous response was cut off mid-line and the discarded
# line is substantial enough to serve as a reliable splice point. The model
# is sent its own output UNTRIMMED (including the partial line) so it has
# full context to resume from and so the resent prompt stays byte-identical
# to what the server already generated -- maximizing KV/prefix cache reuse on
# backends that cache across calls. It's asked to echo the last complete line
# verbatim before continuing so the harness can locate the exact splice point
# in the reply, rather than trusting a blind concatenation.
CONTINUE_REQUEST_ANCHOR = (
    "Your previous response was cut off before the required ===END=== marker "
    "-- it hit an output length limit partway through a line. To resynchronize: "
    "first, repeat this exact line verbatim (it is the last COMPLETE line you "
    "wrote):\n\n{anchor}\n\n"
    "Then continue by finishing the line that was cut off after it, and carry "
    "on normally from there. Do not repeat any other earlier lines, do not "
    "restart the summary or any file from the top, and do not add any "
    "commentary about the cutoff -- the repeated line must be the first thing "
    "in your reply. Finish with ===END=== once the last file is complete."
)

# Fallback used when there's no usable anchor (e.g. the cutoff landed right
# after a trivial or blank line) or when a prior anchor-based continuation
# didn't come back with a matching echo. Same discard-and-rewrite strategy as
# before: trims the discarded partial line out of context entirely rather
# than risking a bad splice against an unverifiable resumption point.
CONTINUE_REQUEST_LEGACY = (
    "Your previous response was cut off before the required ===END=== marker "
    "-- it hit an output length limit partway through a line. The assistant "
    "turn above has been trimmed back to the end of the last complete line; "
    "whatever partial line you were writing when cut off has been discarded "
    "entirely, so it is not part of what you already wrote. Continue with a "
    "full line: rewrite that discarded line from its start, then carry on "
    "normally. Do not repeat any earlier (complete) lines, do not restart the "
    "summary or any file from the top, and do not add any commentary about "
    "the cutoff. Finish with ===END=== once the last file is complete."
)


def split_trailing_partial_line(text: str) -> tuple[str, str, str]:
    """Split text into (trimmed_prefix, last_complete_line, partial_tail).

    trimmed_prefix is `text` with any trailing incomplete line removed (the
    same reconstruction target as the old trim-and-discard behavior).
    last_complete_line is the line immediately before the cut, used as the
    anchor to ask the model to echo. partial_tail is the incomplete line
    itself (empty if `text` ends cleanly on a newline)."""
    if text.endswith("\n"):
        parts = text.split("\n")
        last_complete_line = parts[-2] if len(parts) >= 2 else ""
        return text, last_complete_line, ""

    last_newline = text.rfind("\n")
    if last_newline == -1:
        return "", "", text
    trimmed_prefix = text[: last_newline + 1]
    prior_newline = text.rfind("\n", 0, last_newline)
    last_complete_line = text[prior_newline + 1 : last_newline]
    partial_tail = text[last_newline + 1 :]
    return trimmed_prefix, last_complete_line, partial_tail


def find_anchor_split(continuation_text: str, anchor_line: str) -> str | None:
    """Search the first ANCHOR_SEARCH_LINES lines of a continuation response
    for a line matching `anchor_line` (compared with trailing whitespace
    ignored, to tolerate harmless respacing). Returns everything after the
    matched line if found, else None."""
    lines = strip_reasoning(continuation_text).split("\n")
    target = anchor_line.rstrip()
    for i, line in enumerate(lines[:ANCHOR_SEARCH_LINES]):
        if line.rstrip() == target:
            return "\n".join(lines[i + 1 :])
    return None


def has_end_marker(text: str) -> bool:
    return bool(END_MARKER_RE.search(strip_reasoning(text).rstrip()))


def parse_summary(text: str) -> str:
    m = SUMMARY_RE.search(text)
    return m.group(1).strip() if m else ""


LOG_SEPARATOR = "=" * 80


def log_interaction(log_path: Path, label: str, messages: list[dict], response_text: str) -> None:
    """Append the full outgoing prompt and incoming response to a persistent,
    human-readable transcript -- distinct from the rotated per-round .raw
    files, which only keep the latest response's own text."""
    with log_path.open("a") as f:
        f.write(f"\n{LOG_SEPARATOR}\n{label} - {datetime.now(timezone.utc).isoformat()}\n{LOG_SEPARATOR}\n")
        f.write("\n--- SENT ---\n")
        for m in messages:
            f.write(f"\n[{m['role']}]\n{m['content']}\n")
        f.write("\n--- RECEIVED ---\n")
        f.write(response_text + "\n")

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
class ParseFailure:
    """Stands in for a Preparation when the response couldn't even be parsed
    into files -- so a parse failure feeds into the same failure/feedback/
    budget handling as a build failure, instead of needing its own path."""

    diagnostics: str
    success: bool = False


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


@dataclass
class LexerMode(Mode):
    """Compares token-stream output by diffing it against the known-good CSV,
    rather than the generic substring check -- a lexer's output is line-
    structured (one token per row), so a line-level diff gives a much more
    useful failure report than "expected X to appear in Y"."""

    def compare_output(self, actual: str, expected: str) -> list[str]:
        import difflib
        import shutil
        import subprocess
        import tempfile

        if actual.strip() == expected.strip():
            return []

        diff_bin = shutil.which("diff")
        if diff_bin:
            with tempfile.TemporaryDirectory() as td:
                expected_path = Path(td) / "expected.csv"
                actual_path = Path(td) / "actual.csv"
                expected_path.write_text(expected)
                actual_path.write_text(actual)
                result = subprocess.run(
                    [diff_bin, "-u", str(expected_path), str(actual_path)],
                    capture_output=True, text=True,
                )
                diff_lines = result.stdout.splitlines()
        else:
            diff_lines = list(difflib.unified_diff(
                expected.splitlines(), actual.splitlines(), "expected", "actual", lineterm=""
            ))

        changed = sum(
            1 for l in diff_lines if l.startswith(("+", "-")) and not l.startswith(("+++", "---"))
        )
        preview = "\n".join(diff_lines[:15])
        return [f"{changed} token line(s) differ from expected:\n{preview}"]

    def self_test_prompt(self, test_input: str, actual_output: str) -> str:
        return (
            f"You generated a '{self.name}' module ({self.prompt})\n\n"
            "When a known-good reference is available, output is verified by a "
            "line-by-line diff of the CSV token stream against it: every extra, "
            "missing, reordered, or differently-valued token line counts as a "
            "mismatch, with no tolerance for stray tokens the specification didn't "
            "ask for. Judge this output the same way: check it against the "
            "specification's field layout and lexical rules line by line, as if "
            "diffing it against a correct reference.\n\n"
            "Given the following test input and the program's actual output, judge "
            "whether the output is correct.\n\n"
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
    "lexer": LexerMode(
        name="lexer",
        prompt=(
            "Generate a lexer/tokenizer for the language described in the "
            "specification below. Scan source text into a stream of tokens "
            "matching the field layout, token types, and lexical rules given "
            "there."
        ),
    ),
}


def build_system_prompt(
    mode: Mode,
    language: str,
    filenames: list[str],
    lang_model: LanguageModel,
    spec_text: str | None = None,
    lean: bool = False,
) -> str:
    """lean=True omits the fully-static boilerplate (persona/strict-output-
    rules/final-reminder) on the assumption it's already configured as a
    persistent system prompt on the agent platform -- see README.md."""
    parts = []
    if not lean:
        parts.append(PERSONA_PREAMBLE)
    parts.append(CORE_GROUND_RULES.format(language=language))
    parts.append(mode.prompt)
    if spec_text:
        parts.append(f"Specification:\n{spec_text}")
    parts += [
        lang_model.lang_rules(),
        lang_model.mode_rules(),
        FILE_FORMAT.format(count=len(filenames), filenames=", ".join(filenames)),
    ]
    if not lean:
        parts.append(STRICT_OUTPUT_RULES)
        parts.append(FINAL_REMINDER)
    return "\n\n".join(parts)


FENCE_RE = re.compile(r"```[a-zA-Z0-9_+-]*\n(.*?)```", re.DOTALL)


def parse_fenced_code_blocks(text: str, filenames: list[str]) -> dict[str, str] | None:
    blocks = [m.group(1).rstrip("\n") for m in FENCE_RE.finditer(text)]
    if len(blocks) != len(filenames):
        return None
    return dict(zip(filenames, blocks))


class ParseError(Exception):
    pass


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

    raise ParseError(
        f"could not parse the response into the expected files ({', '.join(filenames)}); "
        "no ===FILE=== markers or matching fenced code blocks were found"
    )


def rotate(path: Path, round_num: int) -> None:
    """Preserve the file currently at `path` (the output of round `round_num`)
    under a numbered suffix, so nothing generated is ever silently lost."""
    if path.exists():
        path.rename(path.with_name(f"{path.name}.{round_num}"))


def run_self_test(mode: Mode, test_input: str, actual_output: str, agent: str = "ai") -> tuple[bool, str]:
    prompt = mode.self_test_prompt(test_input, actual_output)
    try:
        provider, _max_tokens = load_provider(agent)
        response = provider.complete([{"role": "user", "content": prompt}])
    except ProviderError as e:
        return False, f"self-test judge call failed: {e}"
    text = strip_reasoning(response.text).strip()
    passed = text.upper().startswith("PASS")
    return passed, text


def fetch_with_continuation(
    provider, messages: list[dict], raw_path: Path, log_path: Path, label: str
):
    """Fetch a completion, automatically requesting continuations if the
    response is missing the required ===END=== terminator -- the provider-
    agnostic signal that it was cut off by an output-length limit partway
    through a large file, rather than truncating silently. Sums usage/
    duration across sub-calls; the first sub-call streams to raw_path as
    usual, later ones are appended. Every sub-call (including continuations)
    is logged individually, so a splice-boundary issue in the reconstructed
    result can be traced back to exactly where it was joined.

    A truncated response is, by construction, cut off at an arbitrary
    mid-line (often mid-token) position. Rather than discarding that partial
    line before asking for more (which would mean resending a prompt that no
    longer matches what the server already generated, defeating any
    prefix/KV cache reuse the backend might do across calls), the model is
    sent its own output untouched and asked to echo the last COMPLETE line
    verbatim before continuing. That echo gives the harness a verifiable
    splice point -- find that line in the reply and keep everything after it
    -- instead of trusting a blind concatenation to land in the right place.
    If the echo doesn't show up within ANCHOR_SEARCH_LINES lines (or there's
    no line substantial enough to anchor on in the first place), this falls
    back to the older discard-and-rewrite strategy for that round."""
    from aigram.provider import LLMResponse

    full_text = ""
    total_prompt = total_completion = total_total = 0
    total_duration = 0.0
    any_usage = False
    round_messages = list(messages)
    pending_prefix = ""  # reconstruction base for the response about to arrive
    pending_anchor: str | None = None  # anchor line requested for that response, if any

    for i in range(MAX_CONTINUATIONS + 1):
        part_label = label if i == 0 else f"{label} [continuation {i}/{MAX_CONTINUATIONS}]"
        response = provider.complete(round_messages, raw_path if i == 0 else None)
        if i > 0 and raw_path is not None:
            with raw_path.open("a") as f:
                f.write(response.text)
        log_interaction(log_path, part_label, round_messages, response.text)

        total_duration += response.duration
        if response.usage:
            any_usage = True
            total_prompt += response.usage.get("prompt_tokens", 0)
            total_completion += response.usage.get("completion_tokens", 0)
            total_total += response.usage.get("total_tokens", 0)

        if i == 0:
            full_text = response.text
        elif pending_anchor is not None:
            remainder = find_anchor_split(response.text, pending_anchor)
            if remainder is None:
                console.print(
                    "[yellow]warning:[/yellow] continuation did not echo the expected "
                    f"anchor line within the first {ANCHOR_SEARCH_LINES} lines; "
                    "falling back to a blind append"
                )
                remainder = strip_reasoning(response.text)
            full_text = pending_prefix + remainder
        else:
            full_text = pending_prefix + strip_reasoning(response.text)

        if has_end_marker(full_text) or i >= MAX_CONTINUATIONS:
            break

        console.print(
            f"[yellow]response appears truncated (no ===END=== marker), "
            f"requesting continuation ({i + 1}/{MAX_CONTINUATIONS})...[/yellow]"
        )

        trimmed_prefix, anchor_line, _partial_tail = split_trailing_partial_line(full_text)
        pending_prefix = trimmed_prefix
        if len(anchor_line.strip()) >= MIN_ANCHOR_LEN:
            pending_anchor = anchor_line
            # Send the untrimmed text -- keeps the resent prompt identical to
            # what the server already generated, for cache reuse, and gives
            # the model the actual cut-off line to finish rather than a gap.
            assistant_content = full_text
            continue_prompt = CONTINUE_REQUEST_ANCHOR.format(anchor=anchor_line)
        else:
            pending_anchor = None
            assistant_content = trimmed_prefix
            continue_prompt = CONTINUE_REQUEST_LEGACY

        round_messages = round_messages + [
            {"role": "assistant", "content": assistant_content},
            {"role": "user", "content": continue_prompt},
        ]

    if not has_end_marker(full_text):
        console.print(
            f"[yellow]warning:[/yellow] gave up after {MAX_CONTINUATIONS} continuation(s) "
            "without seeing ===END===; the response may still be incomplete"
        )

    usage = None
    if any_usage:
        usage = {
            "prompt_tokens": total_prompt,
            "completion_tokens": total_completion,
            "total_tokens": total_total,
        }
    return LLMResponse(full_text, usage, total_duration)


def run_refine_loop(
    mode: Mode,
    language: str,
    out_paths: list[Path],
    outdir: Path,
    lang_model: LanguageModel,
    max_iterations: int,
    spec_text: str | None,
    tests_dir: Path | None,
    force_strategy: str | None,
    resume_state: RunState | None = None,
    agent: str = "ai",
):
    """Generate, build, and (if a test set exists) test the module, feeding
    build errors or test failures back to the model. Each stage -- "get it to
    build" and "get tests to pass" -- gets its own budget of max_iterations
    rounds; the round that first achieves a successful build doesn't consume
    the test-fix budget, even though it also runs tests. Returns the final
    Preparation, the last test results, and the Conversation (for saving
    state so --continue can resume)."""
    from aigram.testing import run_tests

    filenames = [p.name for p in out_paths]
    raw_path = outdir / f"{mode.name}.raw"
    log_path = outdir / f"{mode.name}.log"
    try:
        provider, max_tokens = load_provider(agent)
    except ProviderError as e:
        console.print(f"[red]error:[/red] {e}")
        raise SystemExit(1)

    lean = getattr(provider, "lean_prompt", False)

    if resume_state is not None:
        convo = Conversation(provider.label, resume_state.system_prompt, resume_state.request, max_tokens)
        convo.set_generation(resume_state.generation)
        convo.set_feedback(resume_state.feedback)
        ever_built = resume_state.build_success
        history = list(resume_state.history)
    else:
        system_prompt = build_system_prompt(mode, language, filenames, lang_model, spec_text, lean)
        request = f"Generate the {mode.name} module for {language}."
        if not lean:
            request += (
                " Respond with ONLY the ===SUMMARY=== and ===FILE=== sections described "
                "in your instructions -- no other text, no markdown fences, no questions."
            )
        convo = Conversation(provider.label, system_prompt, request, max_tokens)
        ever_built = False
        history = []
        if log_path.exists():
            log_path.unlink()  # fresh transcript for a fresh run; --continue keeps appending

    def with_history(feedback: str) -> str:
        if not history:
            return feedback
        prior = "\n".join(f"{i}. {h}" for i, h in enumerate(history, 1))
        return (
            f"Summary of prior attempts (do not repeat a rejected approach unless "
            f"you have a new justification for it):\n{prior}\n\n{feedback}"
        )

    attempt = 0
    build_rounds_used = 0
    test_rounds_used = 0
    results = []
    while True:
        attempt += 1
        if not ever_built:
            build_rounds_used += 1
            stage_label = f"build attempt {build_rounds_used}/{max_iterations}"
        else:
            test_rounds_used += 1
            stage_label = f"test-fix attempt {test_rounds_used}/{max_iterations}"

        sent_messages = convo.as_messages()
        with console.status(f"[bold]generating {mode.name} module for {language} ({stage_label})..."):
            rotate(raw_path, attempt - 1)
            try:
                response = fetch_with_continuation(
                    provider, sent_messages, raw_path, log_path, f"round {attempt} ({stage_label})"
                )
            except ProviderError as e:
                console.print(f"[red]error:[/red] {e}")
                raise SystemExit(1)
        text = response.text
        convo.set_generation(text)
        console.print(convo.stats_line(f"generate ({stage_label})", response.duration, response.usage))

        round_summary = parse_summary(strip_reasoning(text)) or "(no summary provided)"
        console.print(f"[cyan]summary:[/cyan] {round_summary}")

        try:
            files = parse_generated_files(text, filenames)
        except ParseError as e:
            console.print(f"[red]parse ({stage_label}): FAILED[/red] -- {e}")
            prep = ParseFailure(
                f"Your response could not be parsed: {e}. Resend using exactly the "
                "===SUMMARY=== / ===FILE=== format described in your instructions, "
                "with no other text."
            )
        else:
            for out_path, filename in zip(out_paths, filenames):
                rotate(out_path, attempt - 1)
                out_path.write_text(files[filename])
                console.print(f"[green]wrote[/green] {out_path}")

            build_start = time.perf_counter()
            prep = lang_model.prepare_test(out_paths)
            console.print(
                phase_line(f"build ({stage_label})", time.perf_counter() - build_start)
                + (" [green]OK[/green]" if prep.success else " [red]FAILED[/red]")
            )

        if not prep.success:
            first_line = prep.diagnostics.splitlines()[0] if prep.diagnostics else "unknown error"
            history.append(f"Round {attempt} ({stage_label}): {round_summary} -> build FAILED: {first_line}")
            convo.set_feedback(with_history(
                "The build failed with the following error. Fix it and resend ALL "
                f"files using the same ===FILE=== format.\n\n{prep.diagnostics}"
                + ("" if lean else f"\n\n{FINAL_REMINDER}")
            ))
            budget_used = test_rounds_used if ever_built else build_rounds_used
            if budget_used >= max_iterations:
                return prep, results, convo, history  # feedback left in place, for --continue
            continue

        ever_built = True
        if tests_dir is None:
            history.append(f"Round {attempt} ({stage_label}): {round_summary} -> build succeeded")
            convo.set_feedback("")  # nothing left to fix
            return prep, results, convo, history

        test_start = time.perf_counter()
        results = run_tests(tests_dir, prep, mode, force_strategy, outdir, agent)
        failed = [r for r in results if not r.passed]
        console.print(
            phase_line(f"tests ({stage_label})", time.perf_counter() - test_start)
            + f" {len(results) - len(failed)}/{len(results)} passed"
        )

        if not failed:
            history.append(f"Round {attempt} ({stage_label}): {round_summary} -> all tests passed")
            convo.set_feedback("")  # nothing left to fix
            return prep, results, convo, history

        failure_summary = "\n".join(f"- {r.name}: {r.detail}" for r in failed)
        history.append(
            f"Round {attempt} ({stage_label}): {round_summary} -> "
            f"{len(results) - len(failed)}/{len(results)} tests passed; "
            f"failing: {', '.join(r.name for r in failed)}"
        )
        convo.set_feedback(with_history(
            f"The build succeeded, but {len(failed)}/{len(results)} test case(s) failed:\n"
            f"{failure_summary}\n\nFix the module to satisfy the specification and resend ALL "
            "files using the same ===FILE=== format."
            + ("" if lean else f"\n\n{FINAL_REMINDER}")
        ))
        if test_rounds_used >= max_iterations:
            return prep, results, convo, history  # feedback left in place, for --continue


def run_mode(
    mode: Mode,
    language: str,
    spec_dir: str,
    outdir: str,
    lang_impl: str | None = None,
    self_test: bool = False,
    report: bool = False,
    existing: bool = False,
    continue_run: bool = False,
    max_iterations: int = 2,
    agent: str = "ai",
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
    state_file = state_path(out_path, mode.name)

    resume_state = None
    if continue_run:
        if not state_file.exists():
            console.print(f"[red]error:[/red] no previous run found at {state_file}")
            raise SystemExit(1)
        resume_state = load_state(state_file)
        console.print(f"[dim]continuing from {state_file}[/dim]")

    try:
        lang_model = load_language_model(language, mode.name, lang_impl)
    except (UnsupportedLanguageError, UnsupportedModeError) as e:
        console.print(f"[red]error:[/red] {e}")
        raise SystemExit(1)

    out_paths = [out_path / f"{mode.name}{fs.suffix}" for fs in lang_model.module_files()]
    force_strategy = "report" if report else ("self-test" if self_test else None)
    tests_dir = tests_dir if tests_dir.exists() else None

    if existing:
        missing = [p for p in out_paths if not p.exists()]
        if missing:
            console.print(
                f"[red]error:[/red] --existing given but missing: "
                f"{', '.join(str(p) for p in missing)}"
            )
            raise SystemExit(1)
        prep = lang_model.prepare_test(out_paths)
        if not prep.success:
            console.print(f"[red]build failed:[/red]\n{prep.diagnostics}")
            raise SystemExit(1)
        console.print("[green]build OK[/green]")
        if tests_dir is not None:
            from aigram.testing import run_tests

            run_tests(tests_dir, prep, mode, force_strategy, out_path, agent)
        return

    if resume_state is not None and not resume_state.feedback:
        console.print("[green]previous run already succeeded; nothing to refine[/green]")
        return

    started_at = resume_state.started_at if resume_state else datetime.now(timezone.utc).isoformat()
    prep, results, convo, history = run_refine_loop(
        mode, language, out_paths, out_path, lang_model, max_iterations, spec_text,
        tests_dir, force_strategy, resume_state, agent,
    )

    prompt_tokens, completion_tokens, duration, any_actual = convo.usage_totals()
    save_state(state_file, RunState(
        mode=mode.name,
        language=language,
        spec_dir=spec_dir,
        outdir=outdir,
        system_prompt=convo.system_prompt,
        request=convo.request,
        generation=convo.generation.content,
        feedback=convo.feedback.content,
        build_success=prep.success,
        build_diagnostics=prep.diagnostics,
        test_results=[{"name": r.name, "passed": r.passed, "detail": r.detail} for r in results],
        history=history,
        total_prompt_tokens=prompt_tokens,
        total_completion_tokens=completion_tokens,
        total_duration=duration,
        token_source="actual" if any_actual else "estimated",
        started_at=started_at,
        updated_at=datetime.now(timezone.utc).isoformat(),
    ))

    if not prep.success:
        console.print(f"[red]build failed:[/red]\n{prep.diagnostics}")
        raise SystemExit(1)
    console.print("[green]build OK[/green]")

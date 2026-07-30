# aigram

## From the Meatsack
** This is a slop project ; done purely as an experiment! **

I was curious how well a test fixture could do for replacing PEG parser
generator for my language experiments. I got this through the stage of
generating some pretty darn good tokenizers using self-hosted and
mistral models. 

Big challenge - automatic "convergence" seems to take a LOT of
rounds and is fairly non-deterministic. I got good results here, but
as a general purpose replacement for old grammar/parser generators,
it's probably not viable.

## From the Clanker (everything past here)
An LLM-driven grammar/tooling generator: point it at a spec (a natural-language
description of what to build) and a target language, and it drives an LLM
through a generate -> build -> test -> refine loop until the output is a
working, tested module. Started with a `hello` smoke-test mode; `lexer`
(Python only so far) is the first real step toward the actual goal --
generating tokenizers/parsers for arbitrary grammars.

## Usage

```
aigram <mode> <language> <specdir> <outdir> [options]
```

- `specdir` contains `spec.md` (the natural-language spec, becomes part of the
  prompt) and a `tests/` folder of `case.in` / `case.out` pairs.
- `outdir` is where the generated module, build/test artifacts, and the run's
  saved state land.

See `aigram <mode> --help` for the full option list (`--self-test`, `--report`,
`--existing`, `--continue`, `-i`, `--agent`, ...).

## Configuring a model or agent

Configuration is a simple `git config`-style key/value store
(`~/.config/aigram/config` on Linux, `0600`), read via `aigram config
<section>.<key> [value]`.

### Default profile (litellm)

Works with any OpenAI-compatible endpoint -- OpenAI, a hosted provider via
litellm, or a local server (LM Studio, llama.cpp, vLLM, ...):

```
aigram config ai.model openai/gpt-4o-mini
aigram config ai.api_key <key>
aigram config ai.api_base http://localhost:1234/v1   # only for local/self-hosted endpoints
```

### Mistral Agents (Conversations API)

litellm doesn't support Mistral's `agent_id`-based Conversations API, so
aigram calls it directly:

```
aigram config ai.provider mistral
aigram config ai.agent_id ag_...
aigram config ai.api_key <key>
aigram config ai.agent_version 0   # optional, defaults to 0
```

### Named agent profiles (`--agent`)

Configure more than one model/agent and switch between them per invocation.
The default profile is `ai`; any other name `<name>` (a simple identifier --
letters, digits, underscore) is configured under `ai-<name>`:

```
aigram config ai-fast.model gpt-4o-mini
aigram config ai-fast.api_key <key>

aigram lexer python demos/pemdas out --agent fast
```

### Other settings (any profile)

```
aigram config ai.max_tokens 80000   # soft context budget for the refine loop
aigram config ai.timeout 300        # request timeout, in seconds (default; raise further if a
                                     # model's "thinking" path routinely runs long)
```

## Tuning the system prompt (`lean_prompt`)

Every request's system prompt is built from a few pieces:

1. **Fully static instructions** -- identical on every single call, regardless
   of mode, language, or spec: "you're a code-generation engine, not a
   conversational assistant," the strict output-format rules, and a closing
   reminder. These exist because some models/agents (especially general-purpose
   chat agents) default to conversational padding -- markdown fences,
   docstrings, "would you like me to add anything?" -- unless told firmly not
   to.
2. **Per-request content** that necessarily varies: the target language, the
   mode's task description, the spec text, the language plugin's rules, and
   the exact file list/count for this generation.

If your provider supports a **persistent system prompt or agent instructions**
configured once outside of aigram (e.g. a Mistral agent's own instructions
field, or a local proxy's default system prompt), you can move the static part
there and stop resending it on every call. Paste the block below into that
config, then set:

```
aigram config <section>.lean_prompt true
```

(`<section>` is `ai`, or `ai-<name>` for a named `--agent` profile.) With
`lean_prompt` on, aigram omits this text from every request's system prompt,
initial request, and build/test-failure feedback turns -- it still sends
everything that varies per call (spec, file list, language rules, etc.).

### Recommended persistent system prompt

```
You are a code-generation engine, not a conversational assistant. Output only what the format below asks for: no explanations, no commentary, no follow-up questions, no markdown prose anywhere in your response.

Strict output rules:
- Do not use markdown code fences (no ``` anywhere in your response).
- Do not add any commentary, explanations, questions, or text of any kind outside the summary and file sections above.
- Match every function/type name and signature given in these instructions exactly as written -- do not rename or restyle them.
- Your entire response must consist of only the summary section followed by the file section(s). Nothing before, nothing after.

Reminder: your entire response must be ONLY the ===SUMMARY=== and ===FILE=== sections in the exact format described above, ending with ===END=== -- no prose before or after, no markdown fences, no questions.
```

If you're not using an agent/proxy with a persistent system prompt, leave
`lean_prompt` off (the default) -- stateless calls (plain litellm to a local
model, for instance) have nowhere else to put this, and skipping it there
would just make the model less likely to follow the output format.

## Handling output-length limits (large generated files)

Some providers cap completion length hard, regardless of what you request
(e.g. Mistral's Agents API appears capped around 4k output tokens even on
paid plans). A large generated lexer/parser can exceed that in a single
response.

To handle this, the required response format ends with a literal `===END===`
marker after the last file's content. If a response is missing it, aigram
treats that as truncation (not a parse failure) and automatically requests a
continuation -- up to 5 attempts per generation round. This is
provider-agnostic by design: it doesn't depend on any particular API's
truncation metadata (field names for that differ or aren't documented across
providers), just on aigram's own response format being self-terminating.

A truncated response is cut off at an arbitrary point -- often mid-line or
mid-token -- and asking a model to resume character-exact from there is
fragile (a slightly-off resume point produces a corrupted splice, e.g. a
duplicated or malformed line). So before asking for a continuation, aigram
trims its own accumulated text back to the end of the last *complete* line,
discards whatever partial line was cut off, and asks the model to rewrite
that line fresh rather than glue onto it byte-for-byte. This is the "resume
from an EOL boundary" idea, just applied on aigram's side of the splice
(the model can't choose where the provider cuts it off, but aigram can
choose where to resume from).

You'll see a `response appears truncated... requesting continuation` message
when this kicks in, and every sub-call -- including continuations -- gets
its own labeled entry in `<mode>.log` (`round N (stage) [continuation i/5]`),
so a bad splice can be traced back to exactly where the two chunks were
joined. If it still gives up after 5 attempts, that's a sign the model
itself is struggling to produce the file at all (not just running out of
room), and it'll show up as a normal build failure in the refine loop.

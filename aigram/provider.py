"""Minimal LLM-calling abstraction: send messages, get text back, with
whatever token/timing info is cheaply available. Deliberately basic -- no
tool calling, no multi-turn session state, no retries beyond what the
backend itself does. Two backends: litellm (any OpenAI-compatible endpoint,
local or hosted) and a direct call to Mistral's Agents (Conversations) API,
which litellm does not support.
"""
import itertools
import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from aigram.context import DEFAULT_MAX_TOKENS

# Mistral occasionally routes a request through a slower "thinking" path
# that runs well past a typical request timeout before the first token
# lands; 60s was tuned for plain completions and kept firing false timeouts
# on those.
DEFAULT_TIMEOUT = 300.0
DEFAULT_AGENT = "ai"
AGENT_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def agent_section(agent: str) -> str:
    """Config section name for a named agent profile: 'ai' itself for the
    default, 'ai-<name>' for any other -- so 'aigram config ai-fast.model x'
    configures the profile selected by --agent fast."""
    return DEFAULT_AGENT if agent == DEFAULT_AGENT else f"{DEFAULT_AGENT}-{agent}"


class ProviderError(Exception):
    pass


@dataclass
class LLMResponse:
    text: str
    usage: dict | None  # {"prompt_tokens", "completion_tokens", "total_tokens"} or None
    duration: float


class LiteLLMProvider:
    def __init__(
        self, model: str, api_key: str | None, api_base: str | None,
        timeout: float = DEFAULT_TIMEOUT, lean_prompt: bool = False,
    ):
        self.label = model
        self.model = model
        self.api_key = api_key
        self.api_base = api_base
        self.timeout = timeout
        self.lean_prompt = lean_prompt

    def complete(self, messages: list[dict], raw_output_path: Path | None = None) -> LLMResponse:
        import litellm  # deferred: litellm is slow to import, so only pay for it here

        start = time.perf_counter()

        if raw_output_path is None:
            try:
                response = litellm.completion(
                    model=self.model, messages=messages, api_key=self.api_key,
                    api_base=self.api_base, timeout=self.timeout,
                )
            except Exception as e:
                raise ProviderError(f"litellm request failed: {e}")
            text = response.choices[0].message.content
            usage = _usage_dict(getattr(response, "usage", None))
            return LLMResponse(text, usage, time.perf_counter() - start)

        # Stream to disk, flushing every chunk, so nothing is lost if
        # generation is interrupted or the response later fails to parse.
        def open_stream(with_usage: bool):
            kwargs = {"stream_options": {"include_usage": True}} if with_usage else {}
            return litellm.completion(
                model=self.model, messages=messages, api_key=self.api_key,
                api_base=self.api_base, timeout=self.timeout, stream=True, **kwargs,
            )

        try:
            try:
                stream = open_stream(True)
                chunk_iter = itertools.chain([next(stream)], stream)
            except StopIteration:
                chunk_iter = iter(())
            except Exception:
                chunk_iter = open_stream(False)
        except Exception as e:
            raise ProviderError(f"litellm request failed: {e}")

        chunks: list[str] = []
        usage: dict | None = None
        try:
            with raw_output_path.open("w") as f:
                for chunk in chunk_iter:
                    chunk_usage = getattr(chunk, "usage", None)
                    if chunk_usage:
                        usage = _usage_dict(chunk_usage)
                    delta = chunk.choices[0].delta.content if chunk.choices else None
                    if delta:
                        f.write(delta)
                        f.flush()
                        chunks.append(delta)
        except Exception as e:
            # Whatever streamed in before the failure is already flushed to
            # raw_output_path -- only the exception itself needs converting
            # to a clean, catchable error.
            raise ProviderError(f"litellm stream failed partway through: {e}")

        return LLMResponse("".join(chunks), usage, time.perf_counter() - start)


class MistralAgentProvider:
    """Calls Mistral's Agents (Conversations) API directly -- an agent_id
    references a pre-configured agent on Mistral's platform, which litellm's
    standard chat-completions wrapper has no equivalent for."""

    ENDPOINT = "https://api.mistral.ai/v1/conversations"

    def __init__(
        self, agent_id: str, api_key: str, agent_version: int = 0,
        timeout: float = DEFAULT_TIMEOUT, lean_prompt: bool = False,
    ):
        self.label = f"mistral-agent:{agent_id}"
        self.agent_id = agent_id
        self.api_key = api_key
        self.agent_version = agent_version
        self.timeout = timeout
        self.lean_prompt = lean_prompt

    def complete(self, messages: list[dict], raw_output_path: Path | None = None) -> LLMResponse:
        # aigram's system message carries the per-request generation protocol
        # (function contract, file markers, spec text) -- it changes every
        # call and can't be baked into the agent's static server-side config,
        # so it must be sent through, not dropped. But Mistral's Conversations
        # API rejects role "system" outright (only 'user'/'assistant' are
        # valid in `inputs`), so it's sent as a user turn instead.
        inputs = [
            {"role": "user" if m["role"] == "system" else m["role"], "content": m["content"]}
            for m in messages
        ]
        body = json.dumps({
            "agent_id": self.agent_id,
            "agent_version": self.agent_version,
            "inputs": inputs,
        }).encode()

        req = urllib.request.Request(
            self.ENDPOINT, data=body, method="POST",
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
        )

        start = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as e:
            raise ProviderError(f"Mistral API returned HTTP {e.code}: {e.read().decode(errors='replace')[:500]}")
        except urllib.error.URLError as e:
            raise ProviderError(f"could not reach Mistral API: {e.reason}")
        except ProviderError:
            raise
        except Exception as e:
            raise ProviderError(f"Mistral API request failed: {type(e).__name__}: {e}")
        duration = time.perf_counter() - start

        try:
            data = json.loads(raw)
        except json.JSONDecodeError as e:
            raise ProviderError(
                f"Mistral API returned a non-JSON response: {e}\n"
                f"raw response (first 500 bytes): {raw[:500]!r}"
            )

        try:
            text = _extract_mistral_text(data)
            usage = _extract_mistral_usage(data)
        except ProviderError:
            raise
        except Exception as e:
            raise ProviderError(
                f"could not parse Mistral API response: {type(e).__name__}: {e}\n"
                f"response: {data!r}"[:1000]
            )

        if raw_output_path is not None:
            raw_output_path.write_text(text)

        return LLMResponse(text, usage, duration)


def _usage_dict(usage) -> dict | None:
    if not usage:
        return None
    return {
        "prompt_tokens": getattr(usage, "prompt_tokens", 0),
        "completion_tokens": getattr(usage, "completion_tokens", 0),
        "total_tokens": getattr(usage, "total_tokens", 0),
    }


def _extract_mistral_text(data: dict) -> str:
    # Best-effort across a couple of plausible response shapes -- not
    # verified against a live call, so this is the first thing to fix if the
    # response comes back with clearly wrong content.
    outputs = data.get("outputs")
    if isinstance(outputs, list):
        texts = []
        for item in outputs:
            content = item.get("content")
            if isinstance(content, str):
                texts.append(content)
            elif isinstance(content, list):
                for chunk in content:
                    if isinstance(chunk, dict) and "text" in chunk:
                        texts.append(chunk["text"])
        if texts:
            return "\n".join(texts)

    choices = data.get("choices")
    if choices:
        return choices[0]["message"]["content"]

    raise ProviderError(f"could not find response text in Mistral API response: {data!r}"[:500])


def _extract_mistral_usage(data: dict) -> dict | None:
    usage = data.get("usage")
    if not usage:
        return None
    prompt_t = usage.get("prompt_tokens", 0)
    completion_t = usage.get("completion_tokens", 0)
    return {
        "prompt_tokens": prompt_t,
        "completion_tokens": completion_t,
        "total_tokens": usage.get("total_tokens", prompt_t + completion_t),
    }


def load_provider(agent: str = DEFAULT_AGENT):
    """Read the config section for the given agent profile and construct the
    configured provider. Returns (provider, max_tokens). Raises ProviderError
    if misconfigured."""
    from aigram.config import get_config_path, load_config

    if not AGENT_NAME_RE.match(agent):
        raise ProviderError(
            f"invalid --agent {agent!r}: must be a simple identifier "
            "(letters, digits, underscore, not starting with a digit)"
        )
    section = agent_section(agent)

    parser = load_config(get_config_path())
    max_tokens = parser.getint(section, "max_tokens", fallback=DEFAULT_MAX_TOKENS)
    timeout = parser.getfloat(section, "timeout", fallback=DEFAULT_TIMEOUT)
    lean_prompt = parser.getboolean(section, "lean_prompt", fallback=False)
    provider_name = parser.get(section, "provider", fallback="litellm")

    if provider_name == "mistral":
        agent_id = parser.get(section, "agent_id", fallback=None)
        api_key = parser.get(section, "api_key", fallback=None)
        if not agent_id or not api_key:
            raise ProviderError(
                f"mistral provider requires {section}.agent_id and {section}.api_key. "
                f"Set them with 'aigram config {section}.agent_id <id>' and "
                f"'aigram config {section}.api_key <key>'"
            )
        agent_version = parser.getint(section, "agent_version", fallback=0)
        return MistralAgentProvider(agent_id, api_key, agent_version, timeout, lean_prompt), max_tokens

    if provider_name != "litellm":
        raise ProviderError(f"unknown {section}.provider {provider_name!r} (expected 'litellm' or 'mistral')")

    model = parser.get(section, "model", fallback=None)
    if not model:
        raise ProviderError(
            f"no model configured for agent {agent!r}. Set one with "
            f"[bold]aigram config {section}.model <model>[/bold]"
        )
    api_key = parser.get(section, "api_key", fallback=None)
    api_base = parser.get(section, "api_base", fallback=None)
    return LiteLLMProvider(model, api_key, api_base, timeout, lean_prompt), max_tokens

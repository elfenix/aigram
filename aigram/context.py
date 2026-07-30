from dataclasses import dataclass, field

DEFAULT_MAX_TOKENS = 80_000


def count_tokens(model: str, text: str) -> int:
    if not text:
        return 0
    try:
        import litellm  # deferred: litellm is slow to import

        return litellm.token_counter(model=model, text=text)
    except Exception:
        return max(1, len(text) // 4)  # rough fallback if the model's tokenizer is unknown


@dataclass
class Slot:
    role: str
    content: str = ""


@dataclass
class RoundStats:
    label: str
    duration: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    source: str  # "actual" (from the API's own usage report) or "estimated"


@dataclass
class Conversation:
    """Bounded-context message manager for the generate/build/test refine
    loop. A naive loop that appends a new assistant+user exchange every round
    grows without bound -- a single generated file can already be a few
    thousand tokens, so a handful of rounds blows past any reasonable budget.
    Instead, the latest generation and latest feedback each live in a single
    slot that gets *replaced*, not appended to, each round -- so the message
    list stays roughly constant-sized regardless of how many rounds run."""

    model: str
    system_prompt: str
    request: str
    max_tokens: int = DEFAULT_MAX_TOKENS
    generation: Slot = field(default_factory=lambda: Slot("assistant"))
    feedback: Slot = field(default_factory=lambda: Slot("user"))
    rounds: list[RoundStats] = field(default_factory=list)

    def set_generation(self, content: str) -> None:
        self.generation.content = content

    def set_feedback(self, content: str) -> None:
        self.feedback.content = content

    def as_messages(self) -> list[dict]:
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": self.request},
        ]
        if self.generation.content:
            messages.append({"role": self.generation.role, "content": self.generation.content})
        if self.feedback.content:
            messages.append({"role": self.feedback.role, "content": self.feedback.content})
        return messages

    def total_tokens(self) -> int:
        return sum(count_tokens(self.model, m["content"]) for m in self.as_messages())

    def record_round(
        self, label: str, duration: float = 0.0, usage: dict | None = None
    ) -> RoundStats:
        """Record one generation call's cost. Prefers the API's own reported
        usage (free -- it comes back with the response we already paid for)
        over a locally-estimated token count."""
        if usage:
            prompt_t = usage.get("prompt_tokens", 0)
            completion_t = usage.get("completion_tokens", 0)
            total_t = usage.get("total_tokens", prompt_t + completion_t)
            source = "actual"
        else:
            prompt_t = self.total_tokens()
            completion_t = count_tokens(self.model, self.generation.content)
            total_t = prompt_t
            source = "estimated"
        rs = RoundStats(label, duration, prompt_t, completion_t, total_t, source)
        self.rounds.append(rs)
        return rs

    def stats_line(self, label: str, duration: float = 0.0, usage: dict | None = None) -> str:
        rs = self.record_round(label, duration, usage)
        total = self.total_tokens()
        pct = total / self.max_tokens if self.max_tokens else 0
        warning = " [red]over budget![/red]" if total > self.max_tokens else ""
        time_part = f"{rs.duration:.1f}s, " if rs.duration else ""
        usage_part = f"{rs.prompt_tokens}+{rs.completion_tokens} tok ({rs.source})"
        return (
            f"[dim][stats][/dim] {label}: {time_part}{usage_part}, "
            f"context {total}/{self.max_tokens} ({pct:.0%}){warning}"
        )

    def usage_totals(self) -> tuple[int, int, float, bool]:
        """(total_prompt_tokens, total_completion_tokens, total_duration, any_actual)"""
        prompt = sum(r.prompt_tokens for r in self.rounds)
        completion = sum(r.completion_tokens for r in self.rounds)
        duration = sum(r.duration for r in self.rounds)
        any_actual = any(r.source == "actual" for r in self.rounds)
        return prompt, completion, duration, any_actual


def phase_line(label: str, duration: float) -> str:
    """Status line for a non-LLM phase (build/test) -- just timing, no tokens."""
    return f"[dim][stats][/dim] {label}: {duration:.2f}s"

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class RunState:
    mode: str
    language: str
    spec_dir: str
    outdir: str
    system_prompt: str
    request: str
    generation: str
    feedback: str
    build_success: bool
    build_diagnostics: str
    test_results: list[dict] = field(default_factory=list)
    history: list[str] = field(default_factory=list)
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_duration: float = 0.0
    token_source: str = "estimated"
    started_at: str = ""
    updated_at: str = ""


def state_path(outdir: Path, mode_name: str) -> Path:
    return outdir / f"{mode_name}.state.json"


def save_state(path: Path, state: RunState) -> None:
    path.write_text(json.dumps(asdict(state), indent=2))


def load_state(path: Path) -> RunState:
    data = json.loads(path.read_text())
    return RunState(**data)

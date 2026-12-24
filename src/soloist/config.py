"""Which models exist, how big they are, and where they are served."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

from soloist.llm import CachedChat, ChatModel, OpenAIChat

DEFAULT_CONFIG = Path("soloist.json")


@dataclass(frozen=True)
class ModelSpec:
    name: str
    params_b: float
    base_url: str
    model_id: str | None = None
    api_key_env: str | None = None

    def connect(self, cache: str | Path | None = None) -> ChatModel:
        key = os.environ.get(self.api_key_env, "") if self.api_key_env else "none"
        if self.api_key_env and not key:
            raise RuntimeError(f"{self.name} needs the {self.api_key_env} environment variable")
        chat = OpenAIChat(
            self.name, self.params_b, self.base_url, model_id=self.model_id, api_key=key
        )
        return CachedChat(chat, cache) if cache else chat


DEFAULT_MODELS = (
    ModelSpec("qwen3.5-0.8b", 0.8, "http://127.0.0.1:8081/v1"),
    ModelSpec("qwen3.5-2b", 2.0, "http://127.0.0.1:8082/v1"),
    ModelSpec("qwen3.5-4b", 4.0, "http://127.0.0.1:8083/v1"),
)


def load_models(path: str | Path | None = None) -> dict[str, ModelSpec]:
    """Read soloist.json when there is one, otherwise use the local defaults."""
    target = Path(path) if path else DEFAULT_CONFIG
    if not target.exists():
        if path:
            raise FileNotFoundError(target)
        return {m.name: m for m in DEFAULT_MODELS}
    entries = json.loads(target.read_text(encoding="utf-8"))["models"]
    return {e["name"]: ModelSpec(**e) for e in entries}


def dump_models(models: dict[str, ModelSpec]) -> str:
    entries = [{k: v for k, v in asdict(m).items() if v is not None} for m in models.values()]
    return json.dumps({"models": entries}, indent=2)

"""Model access.

Setups never talk to a model directly. They go through a Session, which reserves budget
before each call and writes the result to the ledger, so no token can go uncounted.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Protocol

import httpx

from soloist.ledger import Ledger, estimate_prompt_tokens
from soloist.types import Call, Completion

Messages = list[dict[str, str]]


class ChatModel(Protocol):
    name: str
    params_b: float

    def complete(
        self, messages: Messages, *, max_tokens: int, temperature: float, seed: int
    ) -> Completion: ...


class OpenAIChat:
    """Any server that speaks the OpenAI chat API: llama.cpp, vLLM, Ollama, LM Studio, MLX."""

    def __init__(
        self,
        name: str,
        params_b: float,
        base_url: str,
        *,
        model_id: str | None = None,
        api_key: str = "none",
        timeout: float = 3600.0,
        retries: int = 3,
        extra_body: dict | None = None,
        transport: httpx.BaseTransport | None = None,
    ):
        self.name = name
        self.params_b = params_b
        self.model_id = model_id or name
        self.retries = retries
        self.extra_body = (
            {"chat_template_kwargs": {"enable_thinking": False}}
            if extra_body is None
            else extra_body
        )
        self._http = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
            transport=transport,
        )

    def complete(
        self, messages: Messages, *, max_tokens: int, temperature: float = 0.0, seed: int = 0
    ) -> Completion:
        body = {
            "model": self.model_id,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "seed": seed,
            "logprobs": True,
            **self.extra_body,
        }
        started = time.perf_counter()
        data = self._post(body)
        choice = data["choices"][0]
        usage = data["usage"]
        mean_lp, min_lp = _logprob_stats(choice)
        return Completion(
            text=choice["message"].get("content") or "",
            prompt_tokens=usage["prompt_tokens"],
            completion_tokens=usage["completion_tokens"],
            seconds=time.perf_counter() - started,
            finish_reason=choice.get("finish_reason") or "stop",
            mean_logprob=mean_lp,
            min_logprob=min_lp,
        )

    def _post(self, body: dict) -> dict:
        for attempt in range(self.retries + 1):
            try:
                response = self._http.post("/chat/completions", json=body)
                if response.status_code < 500 and response.status_code != 429:
                    response.raise_for_status()
                    return response.json()
                error: Exception = httpx.HTTPStatusError(
                    f"server returned {response.status_code}",
                    request=response.request,
                    response=response,
                )
            except httpx.TransportError as exc:
                error = exc
            if attempt == self.retries:
                raise error
            time.sleep(2**attempt * 0.5)
        raise AssertionError("unreachable")


def _logprob_stats(choice: dict) -> tuple[float | None, float | None]:
    content = (choice.get("logprobs") or {}).get("content") or []
    values = [t["logprob"] for t in content if t.get("logprob") is not None]
    if not values:
        return None, None
    return sum(values) / len(values), min(values)


class CachedChat:
    """Stores completions in SQLite so an interrupted run resumes and a finished one replays.

    A cache hit still reports its original token counts. Caching saves our time; it must not
    make a setup look cheaper than it is.
    """

    def __init__(self, inner: ChatModel, path: str | Path):
        self.inner = inner
        self.name = inner.name
        self.params_b = inner.params_b
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS completions (key TEXT PRIMARY KEY, body TEXT)")
        self._lock = threading.Lock()

    def complete(
        self, messages: Messages, *, max_tokens: int, temperature: float = 0.0, seed: int = 0
    ) -> Completion:
        payload = [self.name, messages, max_tokens, temperature, seed]
        key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        with self._lock:
            row = self._db.execute("SELECT body FROM completions WHERE key = ?", (key,)).fetchone()
        if row:
            return Completion(**{**json.loads(row[0]), "cached": True})
        result = self.inner.complete(
            messages, max_tokens=max_tokens, temperature=temperature, seed=seed
        )
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO completions VALUES (?, ?)", (key, json.dumps(vars(result)))
            )
            self._db.commit()
        return result


class ScriptedChat:
    """A deterministic stand-in for tests: replies come from a list or a function."""

    def __init__(
        self,
        replies: Iterable[str] | Callable[[Messages], str],
        name: str = "scripted",
        params_b: float = 1.0,
    ):
        self.name = name
        self.params_b = params_b
        self.seen: list[Messages] = []
        self._replies = replies if callable(replies) else iter(list(replies))
        self._lock = threading.Lock()

    def complete(
        self, messages: Messages, *, max_tokens: int, temperature: float = 0.0, seed: int = 0
    ) -> Completion:
        with self._lock:
            self.seen.append(messages)
            text = self._replies(messages) if callable(self._replies) else next(self._replies)
        words = text.split(" ")
        clipped = " ".join(words[:max_tokens])
        return Completion(
            text=clipped,
            prompt_tokens=sum(len(m["content"].split()) for m in messages),
            completion_tokens=min(len(words), max_tokens),
            finish_reason="length" if len(words) > max_tokens else "stop",
        )


class Session:
    """One model plus one ledger. The only route from a setup to a model.

    Repeating a greedy call inside a session returns the earlier result without paying again,
    because the answer could not differ. That is how an attempt carries over when one agent
    turns out not to be enough. Benchmark runs each get a fresh session, so there every setup
    pays for all of its own tokens.
    """

    def __init__(self, model: ChatModel, ledger: Ledger | None = None, seed: int = 0):
        self.model = model
        self.ledger = ledger if ledger is not None else Ledger()
        self.seed = seed
        self._greedy: dict[str, Completion] = {}

    def ask(
        self,
        role: str,
        messages: Messages,
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> Completion:
        key = json.dumps([messages, max_tokens])
        if temperature == 0 and key in self._greedy:
            return self._greedy[key]
        held = self.ledger.reserve(
            self.model.params_b, estimate_prompt_tokens(messages), max_tokens
        )
        try:
            result = self.model.complete(
                messages,
                max_tokens=held.max_tokens,
                temperature=temperature,
                seed=self.seed if seed is None else seed,
            )
        except BaseException:
            self.ledger.release(held)
            raise
        self.ledger.settle(
            held,
            Call(
                role=role,
                model=self.model.name,
                params_b=self.model.params_b,
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                seconds=result.seconds,
            ),
        )
        if temperature == 0:
            self._greedy[key] = result
        return result

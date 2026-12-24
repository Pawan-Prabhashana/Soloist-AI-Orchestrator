import httpx
import pytest

from soloist.ledger import BudgetExhausted, Ledger
from soloist.llm import CachedChat, OpenAIChat, ScriptedChat, Session

HELLO = [{"role": "user", "content": "hello there"}]


def _reply(text="4", logprobs=(-0.1, -0.3)):
    return {
        "choices": [
            {
                "message": {"content": text},
                "finish_reason": "stop",
                "logprobs": {"content": [{"logprob": v} for v in logprobs]},
            }
        ],
        "usage": {"prompt_tokens": 12, "completion_tokens": 2},
    }


def _client(handler, **kwargs):
    return OpenAIChat("m", 0.8, "http://test/v1", transport=httpx.MockTransport(handler), **kwargs)


def test_openai_client_reads_usage_and_logprobs():
    out = _client(lambda request: httpx.Response(200, json=_reply())).complete(HELLO, max_tokens=8)
    assert (out.text, out.prompt_tokens, out.completion_tokens) == ("4", 12, 2)
    assert out.mean_logprob == pytest.approx(-0.2)
    assert out.min_logprob == pytest.approx(-0.3)


def test_client_retries_server_errors_but_not_bad_requests(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    codes = iter([503, 200])
    flaky = _client(lambda request: httpx.Response(next(codes), json=_reply()))
    assert flaky.complete(HELLO, max_tokens=8).text == "4"

    hits = []

    def bad(request):
        hits.append(1)
        return httpx.Response(400, json={})

    with pytest.raises(httpx.HTTPStatusError):
        _client(bad).complete(HELLO, max_tokens=8)
    assert len(hits) == 1


def test_cache_hit_still_reports_its_tokens(tmp_path):
    inner = ScriptedChat(["one two three"])
    cached = CachedChat(inner, tmp_path / "c.sqlite")
    first = cached.complete(HELLO, max_tokens=10)
    second = cached.complete(HELLO, max_tokens=10)
    assert len(inner.seen) == 1
    assert second.cached and not first.cached
    assert second.completion_tokens == first.completion_tokens == 3


def test_cache_separates_seeds(tmp_path):
    cached = CachedChat(ScriptedChat(["a", "b"]), tmp_path / "c.sqlite")
    assert cached.complete(HELLO, max_tokens=5, seed=1).text == "a"
    assert cached.complete(HELLO, max_tokens=5, seed=2).text == "b"


def test_session_books_every_call():
    session = Session(ScriptedChat(["a b", "c d e"]))
    session.ask("worker", HELLO, temperature=0.7)
    session.ask("critic", HELLO, temperature=0.7)
    assert [(c.role, c.completion_tokens) for c in session.ledger.calls] == [
        ("worker", 2),
        ("critic", 3),
    ]


def test_session_releases_budget_when_the_model_fails():
    def broken(messages):
        raise RuntimeError("model crashed")

    session = Session(ScriptedChat(broken), Ledger(budget=1.0))
    with pytest.raises(RuntimeError):
        session.ask("solo", HELLO)
    assert session.ledger.remaining == pytest.approx(1.0)


def test_session_refuses_once_the_budget_is_gone():
    session = Session(ScriptedChat(lambda m: "word " * 60), Ledger(budget=0.07))
    session.ask("solo", HELLO, temperature=0.7)
    with pytest.raises(BudgetExhausted):
        session.ask("solo", HELLO, temperature=0.7)
    assert session.ledger.spent <= 0.07


def test_repeating_a_greedy_call_is_free_but_a_new_session_pays_again():
    model = ScriptedChat(["a b", "a b"])
    session = Session(model)
    assert session.ask("solo", HELLO) == session.ask("solo", HELLO)
    assert len(session.ledger.calls) == 1
    other = Session(model)
    other.ask("solo", HELLO)
    assert len(other.ledger.calls) == 1

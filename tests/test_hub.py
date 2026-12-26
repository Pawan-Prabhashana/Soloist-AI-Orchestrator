from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Barrier

import httpx
import pytest

from soloist.tasks import hub


def _serve(monkeypatch, handler):
    client = httpx.Client(transport=httpx.MockTransport(handler))

    @contextmanager
    def stream(method, url, **kwargs):
        with client.stream(method, url) as response:
            yield response

    monkeypatch.setattr(hub.httpx, "stream", stream)
    monkeypatch.setattr(hub.time, "sleep", lambda s: None)


def test_parallel_downloads_of_one_file_all_succeed(tmp_path, monkeypatch):
    together = Barrier(4)

    def handler(request):
        together.wait(timeout=10)
        return httpx.Response(200, content=b"questions" * 1000)

    _serve(monkeypatch, handler)
    with ThreadPoolExecutor(4) as pool:
        paths = list(pool.map(lambda _: hub.fetch("a/b", "f.bin", "rev", tmp_path), range(4)))
    assert {p.read_bytes() for p in paths} == {b"questions" * 1000}
    assert [p.name for p in paths[0].parent.iterdir()] == ["f.bin"]


def test_rate_limits_are_retried_and_missing_files_are_not(tmp_path, monkeypatch):
    codes = iter([429, 503, 200])
    _serve(monkeypatch, lambda request: httpx.Response(next(codes), content=b"ok"))
    assert hub.fetch("a/b", "f.bin", "rev", tmp_path).read_bytes() == b"ok"

    hits = []
    _serve(monkeypatch, lambda request: (hits.append(1), httpx.Response(404))[1])
    with pytest.raises(httpx.HTTPStatusError):
        hub.fetch("a/b", "g.bin", "rev", tmp_path)
    assert len(hits) == 1
    assert not (tmp_path / "a__b" / "rev" / "g.bin").exists()

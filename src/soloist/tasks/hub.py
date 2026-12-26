"""Small Hugging Face downloader. Files are pinned to a revision and cached under data/."""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

import httpx

DATA_DIR = Path(os.environ.get("SOLOIST_DATA", "data"))


def fetch(repo: str, path: str, revision: str = "main", root: Path | None = None) -> Path:
    target = (root or DATA_DIR) / repo.replace("/", "__") / revision[:12] / path
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{path}"
    # a name of its own per download, so parallel runs do not move each other's file away
    handle, name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.")
    os.close(handle)
    partial = Path(name)
    try:
        _download(url, partial)
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    return target


def _download(url: str, into: Path, attempts: int = 5) -> None:
    for attempt in range(1, attempts + 1):
        with httpx.stream("GET", url, follow_redirects=True, timeout=120) as response:
            busy = response.status_code == 429 or response.status_code >= 500
            if busy and attempt < attempts:
                wait = response.headers.get("retry-after", "")
                time.sleep(min(float(wait), 120.0) if wait.isdigit() else 2.0**attempt)
                continue
            response.raise_for_status()
            with into.open("wb") as out:
                for chunk in response.iter_bytes(1 << 20):
                    out.write(chunk)
            return

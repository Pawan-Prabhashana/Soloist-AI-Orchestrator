"""Small Hugging Face downloader. Files are pinned to a revision and cached under data/."""

from __future__ import annotations

import os
from pathlib import Path

import httpx

DATA_DIR = Path(os.environ.get("SOLOIST_DATA", "data"))


def fetch(repo: str, path: str, revision: str = "main", root: Path | None = None) -> Path:
    target = (root or DATA_DIR) / repo.replace("/", "__") / revision[:12] / path
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{path}"
    partial = target.with_suffix(target.suffix + ".part")
    with httpx.stream("GET", url, follow_redirects=True, timeout=120) as response:
        response.raise_for_status()
        with partial.open("wb") as out:
            for chunk in response.iter_bytes(1 << 20):
                out.write(chunk)
    partial.replace(target)
    return target

"""Article text and passage retrieval for FRAMES.

FRAMES lists the Wikipedia articles each question needs. We fetch those articles, split them
into passages and keep the best BM25 matches, so every setup reads the same evidence.
"""

from __future__ import annotations

import hashlib
import math
import re
import time
import urllib.parse
from collections import Counter
from pathlib import Path

import httpx

API = "https://en.wikipedia.org/w/api.php"
AGENT = "soloist-benchmark/0.1 (https://github.com/Pawan-Prabhashana/Soloist-AI-Orchestrator)"
_WORD = re.compile(r"[a-z0-9]+")


def article_title(url: str) -> str:
    tail = urllib.parse.urlsplit(url).path.rsplit("/wiki/", 1)[-1]
    return urllib.parse.unquote(tail).replace("_", " ")


def article_text(title: str, cache: Path) -> str:
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / f"{hashlib.sha1(title.encode()).hexdigest()}.txt"
    if target.exists():
        return target.read_text(encoding="utf-8")
    params = {
        "action": "query",
        "prop": "extracts",
        "explaintext": 1,
        "redirects": 1,
        "format": "json",
        "formatversion": 2,
        "titles": title,
    }
    for attempt in range(6):
        response = httpx.get(API, params=params, headers={"User-Agent": AGENT}, timeout=60)
        if response.status_code != 429:
            break
        time.sleep(float(response.headers.get("retry-after", 2**attempt)))
    response.raise_for_status()
    pages = response.json().get("query", {}).get("pages", [])
    text = pages[0].get("extract", "") if pages else ""
    target.write_text(text, encoding="utf-8")
    return text


def passages(title: str, text: str, size: int = 110) -> list[str]:
    """Split into word windows, each prefixed with its article and section."""
    out: list[str] = []
    section = ""
    for block in text.split("\n"):
        block = block.strip()
        if not block:
            continue
        if block.startswith("==") and block.endswith("=="):
            section = block.strip("= ")
            continue
        words = block.split()
        head = f"{title} ({section})" if section else title
        for i in range(0, len(words), size):
            out.append(f"{head}: {' '.join(words[i : i + size])}")
    return out


def bm25_top(query: str, docs: list[str], k: int, k1: float = 1.5, b: float = 0.75) -> list[int]:
    bags = [Counter(_WORD.findall(d.lower())) for d in docs]
    lengths = [sum(bag.values()) for bag in bags]
    mean = sum(lengths) / max(len(lengths), 1)
    seen_in: Counter[str] = Counter()
    for bag in bags:
        seen_in.update(bag.keys())
    terms = set(_WORD.findall(query.lower()))
    scores = []
    for bag, length in zip(bags, lengths):
        score = 0.0
        for term in terms:
            tf = bag.get(term, 0)
            if tf:
                idf = math.log(1 + (len(docs) - seen_in[term] + 0.5) / (seen_in[term] + 0.5))
                score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / mean))
        scores.append(score)
    return sorted(range(len(docs)), key=lambda i: -scores[i])[:k]

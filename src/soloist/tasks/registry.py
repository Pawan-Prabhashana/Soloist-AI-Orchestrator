"""Benchmark families. Each loader returns the same tasks for the same (n, seed)."""

from __future__ import annotations

import ast
import json
import random
import re

import pandas as pd

from soloist.tasks import hub, wiki
from soloist.tasks.answers import answer_format
from soloist.tasks.linked import build_pairs
from soloist.types import Task

GSM8K = ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866")
MBPP = ("google-research-datasets/mbpp", "4bb6404fdc6cacfda99d4ac4205087b89d32030c")
MUSIQUE = ("bdsaglam/musique", "22873a405dd809893b22ada0b499299fb612d2df")
FRAMES = ("google/frames-benchmark", "01448f9500f3a1d19d442c74b5c0f18b63bc7abc")


def _gsm(split: str) -> list[tuple[str, float]]:
    repo, rev = GSM8K
    frame = pd.read_parquet(hub.fetch(repo, f"main/{split}-00000-of-00001.parquet", rev))
    return [
        (q.strip(), float(a.split("####")[-1].strip().replace(",", "")))
        for q, a in zip(frame["question"], frame["answer"])
    ]


def _sample(items: list, n: int, seed: int) -> list:
    order = list(range(len(items)))
    random.Random(seed).shuffle(order)
    return [items[i] for i in order[:n]]


def gsm8k(n: int, seed: int = 0) -> list[Task]:
    rows = [(i, q, a) for i, (q, a) in enumerate(_gsm("test"))]
    return [Task(f"gsm8k-{i:04d}", "gsm8k", q, a, "number") for i, q, a in _sample(rows, n, seed)]


def bundle(n: int, seed: int = 0) -> list[Task]:
    return [b for b, _ in build_pairs(_gsm("train"), n, seed=seed)]


def chain(n: int, seed: int = 0) -> list[Task]:
    return [c for _, c in build_pairs(_gsm("train"), n, seed=seed)]


def mbpp(n: int, seed: int = 0) -> list[Task]:
    """The prompt shows one test, as MBPP intends. Grading uses all of them."""
    repo, rev = MBPP
    frame = pd.read_parquet(hub.fetch(repo, "sanitized/test-00000-of-00001.parquet", rev))
    tasks = []
    for row in _sample(frame.to_dict("records"), n, seed):
        tests = [str(t) for t in row["test_list"]]
        prompt = f"{row['prompt'].strip()}\n\nYour function must pass this test:\n{tests[0]}"
        meta = {
            "tests": tests,
            "visible_tests": tests[:1],
            "imports": [str(i) for i in row["test_imports"]],
        }
        tasks.append(Task(f"mbpp-{row['task_id']}", "mbpp", prompt, None, "code", meta))
    return tasks


def musique(n: int, seed: int = 0, n_passages: int = 6) -> list[Task]:
    """Multi-hop questions with the supporting passages plus enough distractors to reach six."""
    repo, rev = MUSIQUE
    path = hub.fetch(repo, "musique_ans_v1.0_dev.jsonl", rev)
    with path.open(encoding="utf-8") as lines:
        rows = [json.loads(line) for line in lines]
    tasks = []
    for row in _sample(rows, n, seed):
        rng = random.Random(row["id"])
        support = [p for p in row["paragraphs"] if p["is_supporting"]]
        others = [p for p in row["paragraphs"] if not p["is_supporting"]]
        chosen = support + rng.sample(others, max(0, min(len(others), n_passages - len(support))))
        rng.shuffle(chosen)
        context = "\n\n".join(f"{p['title']}: {p['paragraph_text']}" for p in chosen)
        meta = {
            "context": context,
            "aliases": row["answer_aliases"],
            "hops": int(re.match(r"\d", row["id"]).group()),
        }
        tasks.append(
            Task(f"musique-{row['id']}", "musique", row["question"], row["answer"], "span", meta)
        )
    return tasks


def frames(n: int, seed: int = 0, n_passages: int = 10) -> list[Task]:
    """Questions over 2 to 15 Wikipedia articles, with retrieved passages from those articles."""
    repo, rev = FRAMES
    frame = pd.read_csv(hub.fetch(repo, "test.tsv", rev), sep="\t")
    cache = hub.DATA_DIR / "wikipedia"
    tasks = []
    for row in _sample(frame.to_dict("records"), n, seed):
        titles = [wiki.article_title(u) for u in ast.literal_eval(row["wiki_links"])]
        docs = [p for t in titles for p in wiki.passages(t, wiki.article_text(t, cache))]
        best = sorted(wiki.bm25_top(row["Prompt"], docs, n_passages))
        meta = {
            "context": "\n\n".join(docs[i] for i in best),
            "articles": len(titles),
            "reasoning": row["reasoning_types"],
        }
        tasks.append(
            Task(
                f"frames-{row['Unnamed: 0']:03d}",
                "frames",
                row["Prompt"].strip(),
                str(row["Answer"]),
                "span",
                meta,
            )
        )
    return tasks


FAMILIES = {
    "gsm8k": gsm8k,
    "bundle": bundle,
    "chain": chain,
    "mbpp": mbpp,
    "musique": musique,
    "frames": frames,
}


def load_family(name: str, n: int, seed: int = 0) -> list[Task]:
    if name not in FAMILIES:
        raise KeyError(f"unknown family {name!r}, expected one of {', '.join(FAMILIES)}")
    return FAMILIES[name](n, seed)


def question_text(task: Task, with_context: bool = True) -> str:
    parts = []
    if with_context and task.meta.get("context"):
        parts.append(f"Passages:\n{task.meta['context']}")
    parts.append(task.prompt)
    parts.append(answer_format(task))
    return "\n\n".join(parts)

---
license: cc-by-4.0
task_categories:
  - question-answering
  - text-generation
language:
  - en
tags:
  - llm-agents
  - multi-agent-systems
  - llm-routing
pretty_name: Soloist grid
configs:
  - config_name: questions
    data_files: questions.jsonl.gz
  - config_name: runs
    data_files: runs.jsonl.gz
---

# Soloist grid

Every question answered by every setup, with every token counted and every message kept.

Load it from a clone of the repository:

```python
from soloist.bench.store import load

questions, runs = load()
```

or without installing anything:

```python
import pandas as pd

runs = pd.read_json("results/grid/runs.jsonl.gz", lines=True)
runs.groupby(["model", "family", "setup"])["correct"].mean()
```

## questions.jsonl.gz

| Field | Meaning |
|---|---|
| `id`, `family` | `bundle-0003` and `chain-0003` are the same questions with and without links |
| `prompt` | What every setup was asked, before the answer format is added |
| `gold`, `kind` | The correct answer and how it is graded. Coding tasks have no gold answer, only tests |
| `meta` | Tests, number of parts, the source question indices |

## runs.jsonl.gz

| Field | Meaning |
|---|---|
| `task`, `model`, `params_b`, `setup`, `seed` | What ran |
| `correct`, `partial` | 1 when fully right; share of parts right |
| `prompt_tokens`, `completion_tokens`, `calls`, `seconds` | The full bill, all agents included |
| `stop_reason`, `signals` | Why it ended; first-attempt confidence, number of parts and similar |
| `trace` | Every call in order: role, text, tokens, average and lowest token log-probability. For `tries`, each attempt has its own grade |

`seconds` was measured on two shared CPU cores with many requests in parallel, so it does not say how fast the models are.

## Sources

Built from [GSM8K](https://huggingface.co/datasets/openai/gsm8k) (MIT) and [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp) (CC BY 4.0). Bundles and chains are new combinations of GSM8K training questions. Answers were generated with Qwen3.5 models (Apache 2.0), 8-bit GGUF files, in llama.cpp.

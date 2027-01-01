# Soloist

An AI orchestrator that knows when not to use many agents.

Multi-agent systems are often the default, but every extra agent costs tokens, time and money, and can make the answer worse. Soloist starts with one agent. It looks at how that attempt went, predicts what more tries, a team, a critic or a larger model would add, and pays for one of them only when the gain is worth the compute. Every token counts, including the messages agents send each other.

<!-- headline:start -->
Measured on 160 questions, 928 runs and 1.5 million tokens:

- **On qwen3.5-0.8b, a planner with workers scored 21%. One agent given the same compute scored 32%.** That is 11 points below (95% interval -18 to -5).
- **On qwen3.5-2b, a planner with workers scored 40%. One agent given the same compute scored 53%.** That is 14 points below (95% interval -23 to -5).
- For 71% of questions nothing beat stopping after one small agent: it was already right, or every other setup got it wrong too.
- Choosing between Llama models on 6,637 unseen prompts, the router reached 84.4% with 70% of the compute of always using the 70B model, which scored 84.3%.
<!-- headline:end -->

![A team against one agent given the same compute](docs/img/team.svg)

The results are a pilot on two small models that run on a laptop. They say nothing yet about teams of large models, and the [notebook](notebooks/kaggle_scale_up.ipynb) for scaling up to 9B is included. A first run at that scale exposed a weakness in the prompts, explained in [docs/METHOD.md](docs/METHOD.md#limits), so its team results are held back until it is repeated.

## Try it

You need Python 3.10 or newer and a model server. On a Mac:

```bash
git clone https://github.com/Pawan-Prabhashana/Soloist-AI-Orchestrator.git
cd Soloist-AI-Orchestrator
python3 -m venv .venv && source .venv/bin/activate
pip install -e .

brew install llama.cpp
scripts/serve_local.sh
```

The first start downloads Qwen3.5 0.8B and 2B, about 3 GB. Then, in a second terminal:

```bash
cd Soloist-AI-Orchestrator && source .venv/bin/activate
soloist ask --kind number --budget 3 \
  "A tank holds 90 litres and leaks 6 litres an hour. How many hours until it is empty?"
```

It prints the answer, the setup it chose, and the bill by role. Add `--json` to see the predicted chance and cost of every move it considered.

`--budget` is a hard cap in compute units: a call that could go over is shortened or refused before it is made. One unit is 1,000 tokens written by a one-billion-parameter model, with tokens read counted at a quarter.

Any server that speaks the OpenAI chat API works. Print the default model list with `soloist models`, save it as `soloist.json`, and edit the names, sizes and addresses.

### From Python

```python
from soloist.cli import GATE_FILE
from soloist.config import load_models
from soloist.orchestrator import Soloist
from soloist.router.gate import Gate
from soloist.types import Task

models = {name: spec.connect() for name, spec in load_models().items()}
soloist = Soloist(models, Gate.load(GATE_FILE))

task = Task("q1", "mine", "What is 15% of 80?", gold=None, kind="number")
report = soloist.run(task, budget=3)
print(report.answer, report.decision.move, report.ledger.spent)
```

## How it decides

```mermaid
flowchart LR
    Q[Question] --> S[One agent, small model]
    S --> G{Is anything else<br/>worth its compute?}
    G -- no --> A[Answer]
    G -- yes --> M[More tries, a team,<br/>a critic or a larger model]
    M --> A
    B[(Token ledger<br/>and hard budget)] -.- S
    B -.- G
    B -.- M
```

1. **Solo first.** One agent on the smallest model answers.
2. **The gate.** Small linear models read the question and how sure the first attempt was, then predict each move's chance of being right and its extra cost. A move is taken only if its gain, minus price times cost, clears a margin.
3. **Stopping.** Extra tries end as soon as answers agree or the vote is settled. Code stops at the first version that passes the example test.

The ledger reserves the worst case before each call, so parallel workers cannot overspend together.

## What makes the comparison fair

**Equal compute.** A team spends more than one agent. So for each question, one agent gets as many whole tries as the team's own bill would buy, then votes. Any leftover favours the team.

**Matched pairs.** A *bundle* asks independent questions together. A *chain* asks the same questions, with one number replaced by "the answer to Question 1". Same content, same answers, only the dependency differs.

**A real yardstick.** Soloist is compared with randomly mixing fixed setups at the same average compute, on questions its gate never saw.

Details and limits are in [docs/METHOD.md](docs/METHOD.md).

## Results

### The gate

![Accuracy for the compute spent](docs/img/gate.svg)

<!-- gate:start -->
| Compute units | Soloist (95% CI) | Random mix, same compute | Stays solo |
|---:|---:|---:|---:|
| 0.41 | 32% (23% to 42%) | 32% | 79% |
| 0.54 | 36% (27% to 46%) | 37% | 66% |
| 0.73 | 42% (32% to 53%) | 45% | 45% |
| 0.94 | 44% (33% to 56%) | 49% | 25% |
| 1.30 | 52% (41% to 62%) | 51% | 7% |
| 1.76 | 55% (44% to 65%) | 53% | 0% |
| 2.27 | 54% (43% to 65%) | 55% | 0% |
<!-- gate:end -->

<!-- gatenote:start -->
Across these budgets the gate scores between -5 and +1 points against random mixing, on 96 questions. Every interval still includes the random mix, so this pilot does not show that the gate beats it. It needs more questions to learn from.
<!-- gatenote:end -->

### Choosing a model

The same idea tested at larger scale on [SPROUT](https://huggingface.co/datasets/CARROT-LLM-Routing/SPROUT), where 13 models answered the same prompts. The router picks one of five Llama models, from 1B to 405B, before anything runs.

![Picking a model on SPROUT](docs/img/sprout.svg)

<!-- sprout:start -->
| Budget (share of always using 70B) | TF-IDF router | ModernBERT router |
|---|---:|---:|
| 5% | 57.8% at 5% (+4.0) | 59.8% at 5% (+6.4) |
| 10% | 66.9% at 10% (+0.1) | 68.0% at 10% (+1.2) |
| 20% | 71.6% at 19% (+2.5) | 72.0% at 18% (+3.3) |
| 30% | 74.7% at 28% (+3.6) | 74.9% at 27% (+4.0) |
| 50% | 79.8% at 47% (+5.0) | 79.4% at 45% (+5.0) |
| 75% | 83.8% at 73% (+4.4) | 84.4% at 70% (+5.5) |
<!-- sprout:end -->

Each cell gives accuracy, compute as a share of always using Llama 3.3 70B, and in brackets the gain in points over random mixing.

Every table, including tasks, critics and the price of reading, is in [docs/RESULTS.md](docs/RESULTS.md).

### Look at any question

[docs/index.html](docs/index.html) draws each question as a note on a stave: one agent is a single note, a team is a chord. Move the budget and see which questions Soloist spends it on, then open one to read what every agent wrote. It works straight from disk, or on GitHub Pages from the `docs` folder.

## Open data

[results/grid](results/grid) holds every question, every run and every message, with token counts and grades for each try. [Its card](results/grid/README.md) describes the fields.

## Reproduce it

```bash
soloist bench -n 40        # every question through every setup, safe to stop and restart
soloist pack               # runs/ becomes results/grid/
soloist train-gate         # refit the gate
soloist sprout             # model picker on SPROUT, downloads about 0.6 GB
pip install -e ".[plots]"
soloist report             # rebuild every table, chart and the results page
```

`soloist sprout --router modernbert` fine-tunes [ModernBERT](https://huggingface.co/answerdotai/ModernBERT-base) for the same job and needs `pip install -e ".[train]"` and a GPU. It scores higher than the default TF-IDF router at every budget in the [table above](#choosing-a-model) except 50%, where the two are within half a point. The Kaggle notebook trains it.

MuSiQue and FRAMES loaders are included (`--families musique,frames`) but were not part of the published pilot. FRAMES also fetches Wikipedia articles and has not been run end to end yet.

The benchmark runs code written by a language model. It is limited in time and memory, not isolated: use a container if that worries you.

## Where this sits

- [Towards a Science of Scaling Agent Systems](https://arxiv.org/abs/2512.08296) measured where teams help and where they hurt, and predicted the best setup for 87% of held-out configurations. Soloist asks the same question per task, at equal compute.
- [MeterRouter](https://arxiv.org/abs/2611.34327) builds a team step by step within a budget. Soloist starts from the other end: no team unless it pays.
- [CARROT](https://arxiv.org/abs/2502.03261) introduced SPROUT and routing on predicted cost and accuracy.
- [MAST](https://arxiv.org/abs/2503.13657) catalogued why multi-agent runs fail.
- [Not All LLM Reasoners Are Created Equal](https://arxiv.org/abs/2410.01748) used linked GSM8K pairs to test reasoning. Bundles and chains adapt that idea to compare setups.

## Layout

```
src/soloist/
  ledger.py          compute units, budgets, reservations
  llm.py             model client, replay cache, metered sessions
  setups/            solo, tries, team, critic
  router/            features, gate, SPROUT model pickers
  orchestrator.py    the live path
  tasks/             loaders, bundles and chains, grading, code runner
  bench/             grid, equal-compute analysis, report, results page
docs/                results page, method, tables
results/             open data and summaries
```

## Licence

Code: [MIT](LICENSE). Data in `results/grid`: CC BY 4.0, with sources credited in its card.

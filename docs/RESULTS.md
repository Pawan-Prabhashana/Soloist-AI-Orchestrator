# Results

Every table here is written by `soloist report` from the files in `results/`. How the numbers are defined is in [METHOD.md](METHOD.md).

## Every setup on every task

<!-- setups:start -->
| Task | Model | Setup | Correct | Tokens per question | Compute units |
|---|---|---|---:|---:|---:|
| Bundle (independent parts) | qwen3.5-0.8b | One agent | 20% | 746 | 0.44 |
| Bundle (independent parts) | qwen3.5-0.8b | One agent, several tries | 20% | 2,322 | 1.40 |
| Bundle (independent parts) | qwen3.5-0.8b | Planner and workers | 18% | 2,500 | 1.13 |
| Bundle (independent parts) | qwen3.5-0.8b | Worker and critic | 28% | 3,065 | 1.29 |
| Bundle (independent parts) | qwen3.5-2b | One agent | 46% | 722 | 1.07 |
| Bundle (independent parts) | qwen3.5-2b | One agent, several tries | 46% | 2,240 | 3.36 |
| Bundle (independent parts) | qwen3.5-2b | Planner and workers | 46% | 2,417 | 2.74 |
| Chain (each part needs the last) | qwen3.5-0.8b | One agent | 18% | 854 | 0.53 |
| Chain (each part needs the last) | qwen3.5-0.8b | One agent, several tries | 25% | 2,546 | 1.56 |
| Chain (each part needs the last) | qwen3.5-0.8b | Planner and workers | 12% | 2,960 | 1.39 |
| Chain (each part needs the last) | qwen3.5-0.8b | Worker and critic | 15% | 3,604 | 1.53 |
| Chain (each part needs the last) | qwen3.5-2b | One agent | 42% | 824 | 1.26 |
| Chain (each part needs the last) | qwen3.5-2b | One agent, several tries | 42% | 2,456 | 3.76 |
| Chain (each part needs the last) | qwen3.5-2b | Planner and workers | 25% | 2,710 | 3.18 |
| GSM8K (one maths question) | qwen3.5-0.8b | One agent | 52% | 447 | 0.28 |
| GSM8K (one maths question) | qwen3.5-0.8b | One agent, several tries | 57% | 1,267 | 0.79 |
| GSM8K (one maths question) | qwen3.5-0.8b | Planner and workers | 40% | 1,771 | 0.82 |
| GSM8K (one maths question) | qwen3.5-0.8b | Worker and critic | 50% | 1,719 | 0.75 |
| GSM8K (one maths question) | qwen3.5-2b | One agent | 75% | 457 | 0.73 |
| GSM8K (one maths question) | qwen3.5-2b | One agent, several tries | 88% | 1,283 | 2.00 |
| GSM8K (one maths question) | qwen3.5-2b | Planner and workers | 71% | 1,821 | 2.11 |
| MBPP (coding) | qwen3.5-0.8b | One agent | 32% | 190 | 0.09 |
| MBPP (coding) | qwen3.5-0.8b | One agent, several tries | 35% | 463 | 0.22 |
| MBPP (coding) | qwen3.5-0.8b | Planner and workers | 12% | 1,466 | 0.60 |
| MBPP (coding) | qwen3.5-0.8b | Worker and critic | 32% | 660 | 0.23 |
| MBPP (coding) | qwen3.5-2b | One agent | 33% | 208 | 0.27 |
| MBPP (coding) | qwen3.5-2b | One agent, several tries | 46% | 438 | 0.58 |
| MBPP (coding) | qwen3.5-2b | Planner and workers | 17% | 1,304 | 1.26 |
<!-- setups:end -->

## A team against one agent with the same compute

<!-- team:start -->
| Task | Model | n | Team | One agent, same compute | Difference in points (95% CI) |
|---|---|---:|---:|---:|---:|
| Bundle (independent parts) | qwen3.5-0.8b | 40 | 18% | 20% | -2 (-15 to +10) |
| Bundle (independent parts) | qwen3.5-2b | 24 | 46% | 46% | +0 (-17 to +17) |
| Chain (each part needs the last) | qwen3.5-0.8b | 40 | 12% | 18% | -5 (-18 to +8) |
| Chain (each part needs the last) | qwen3.5-2b | 24 | 25% | 42% | -17 (-38 to +0) |
| GSM8K (one maths question) | qwen3.5-0.8b | 40 | 40% | 55% | -15 (-32 to +2) |
| GSM8K (one maths question) | qwen3.5-2b | 24 | 71% | 79% | -8 (-25 to +8) |
| MBPP (coding) | qwen3.5-0.8b | 40 | 12% | 35% | -22 (-38 to -8) |
| MBPP (coding) | qwen3.5-2b | 24 | 17% | 46% | -29 (-50 to -12) |
| **All tasks** | qwen3.5-0.8b | 160 | 21% | 32% | -11 (-18 to -5) |
| **All tasks** | qwen3.5-2b | 96 | 40% | 53% | -14 (-23 to -5) |
<!-- team:end -->

Partial credit, the share of parts that are right, for the tasks with several parts:

<!-- partial:start -->
| Task | Model | Team | One agent, same compute | Difference in points (95% CI) |
|---|---|---:|---:|---:|
| Bundle (independent parts) | qwen3.5-0.8b | 50% | 47% | +3 (-8 to +14) |
| Chain (each part needs the last) | qwen3.5-0.8b | 29% | 30% | -1 (-15 to +11) |
| Bundle (independent parts) | qwen3.5-2b | 68% | 71% | -3 (-15 to +10) |
| Chain (each part needs the last) | qwen3.5-2b | 43% | 62% | -19 (-37 to -3) |
<!-- partial:end -->

## A critic against one agent with the same compute

<!-- critic:start -->
| Task | Model | n | Critic | One agent, same compute | Difference in points (95% CI) |
|---|---|---:|---:|---:|---:|
| Bundle (independent parts) | qwen3.5-0.8b | 40 | 28% | 20% | +8 (+0 to +18) |
| Chain (each part needs the last) | qwen3.5-0.8b | 40 | 15% | 25% | -10 (-20 to -2) |
| GSM8K (one maths question) | qwen3.5-0.8b | 40 | 50% | 52% | -2 (-12 to +5) |
| MBPP (coding) | qwen3.5-0.8b | 40 | 32% | 35% | -2 (-8 to +0) |
| **All tasks** | qwen3.5-0.8b | 160 | 31% | 33% | -2 (-6 to +2) |
<!-- critic:end -->

## Does structure decide it?

The team's gain on a bundle minus its gain on the chain made of the same questions. Positive means the team does relatively better when parts are independent.

<!-- structure:start -->
| Model | Setup | Scored by | Pairs | Bundle gain minus chain gain (95% CI) |
|---|---|---|---:|---:|
| qwen3.5-0.8b | Planner and workers | all parts right | 40 | +2 (-18 to +22) |
| qwen3.5-0.8b | Planner and workers | share of parts right | 40 | +4 (-12 to +21) |
| qwen3.5-0.8b | Worker and critic | all parts right | 40 | +18 (+8 to +30) |
| qwen3.5-0.8b | Worker and critic | share of parts right | 40 | +8 (-4 to +21) |
| qwen3.5-2b | Planner and workers | all parts right | 24 | +17 (-8 to +42) |
| qwen3.5-2b | Planner and workers | share of parts right | 24 | +17 (-3 to +38) |
<!-- structure:end -->

## Does the price of reading matter?

Teams read a lot, so a rule that makes reading cheap flatters them. The all-task difference between team and single agent under three prices for a token read, relative to a token written:

<!-- reading:start -->
| Price of a token read | Model | Team minus one agent, in points (95% CI) |
|---:|---|---:|
| 0 | qwen3.5-0.8b | -11 (-18 to -5) |
| 0 | qwen3.5-2b | -14 (-23 to -5) |
| 0.25 | qwen3.5-0.8b | -11 (-18 to -5) |
| 0.25 | qwen3.5-2b | -14 (-23 to -5) |
| 1 | qwen3.5-0.8b | -12 (-20 to -5) |
| 1 | qwen3.5-2b | -15 (-24 to -5) |
<!-- reading:end -->

## The gate

Accuracy on questions it had not seen, at several average budgets.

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

What the gate learns from, at the budget closest to always using the largest model once:

<!-- ablation:start -->
| The gate sees | Correct | Compute units | Random mix, same compute |
|---|---:|---:|---:|
| Question and first attempt | 42% | 0.73 | 45% |
| Question only | 44% | 0.94 | 49% |
| Without the count of links between parts | 43% | 0.72 | 45% |
<!-- ablation:end -->

## Picking a model on SPROUT

Each cell gives accuracy, compute as a share of always using Llama 3.3 70B, and in brackets the gain in points over randomly mixing fixed models at the same compute.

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

## Why multi-agent runs fail

Labels from [MAST-Data](https://huggingface.co/datasets/mcemri/MAST-Data), over published multi-agent frameworks. A run can have several.

<!-- mast:start -->
| Failure | Share of 1,638 labelled runs |
|---|---:|
| **Specification** | **58%** |
| **Between agents** | **53%** |
| **Verification** | **55%** |
| Step repetition | 41% |
| Incorrect verification | 40% |
| Reasoning-action mismatch | 37% |
| No or incomplete verification | 37% |
| Disobey task specification | 36% |
| Unaware of termination conditions | 27% |
<!-- mast:end -->

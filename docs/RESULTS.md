# Results

Every table here is written by `soloist report` from the files in `results/`. How the numbers are defined is in [METHOD.md](METHOD.md).

## Every setup on every task

<!-- setups:start -->
<!-- setups:end -->

## A team against one agent with the same compute

<!-- team:start -->
<!-- team:end -->

Partial credit, the share of parts that are right, for the tasks with several parts:

<!-- partial:start -->
<!-- partial:end -->

## A critic against one agent with the same compute

<!-- critic:start -->
<!-- critic:end -->

## Does structure decide it?

The team's gain on a bundle minus its gain on the chain made of the same questions. Positive means the team does relatively better when parts are independent.

<!-- structure:start -->
<!-- structure:end -->

## Does the price of reading matter?

Teams read a lot, so a rule that makes reading cheap flatters them. The all-task difference between team and single agent under three prices for a token read, relative to a token written:

<!-- reading:start -->
<!-- reading:end -->

## The gate

Accuracy on questions it had not seen, at several average budgets.

<!-- gate:start -->
<!-- gate:end -->

What the gate learns from, at the budget closest to always using the largest model once:

<!-- ablation:start -->
<!-- ablation:end -->

## Picking a model on SPROUT

Each cell gives accuracy, compute as a share of always using Llama 3.3 70B, and in brackets the gain in points over randomly mixing fixed models at the same compute.

<!-- sprout:start -->
<!-- sprout:end -->

## Why multi-agent runs fail

Labels from [MAST-Data](https://huggingface.co/datasets/mcemri/MAST-Data), over published multi-agent frameworks. A run can have several.

<!-- mast:start -->
<!-- mast:end -->

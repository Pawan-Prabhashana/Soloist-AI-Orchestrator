# How the comparison works

## Compute units

Every call is charged

    model size in billions x (tokens written + 0.25 x tokens read) / 1000

so one compute unit is the work of writing 1,000 tokens with a one-billion-parameter model. Reading is charged at a quarter of writing, which is close to how hosted models are priced. The verdict on teams is recomputed with reading free and with reading at full price in [RESULTS.md](RESULTS.md#does-the-price-of-reading-matter).

Setups cannot reach a model directly. They go through a `Session`, which reserves budget before the call and books the real usage after it. Workers that run in parallel share one ledger, and because each call reserves its worst case first, they cannot overspend together.

## The setups

| Setup | What happens |
|---|---|
| Solo | One greedy attempt |
| Tries | The solo attempt plus sampled ones, then a majority vote. For code, the first attempt that passes the example test in the prompt wins |
| Team | A planner splits the task, up to four workers solve the parts in parallel, the planner's combiner writes the answer. Workers see only their own part, plus any passages |
| Critic | The solo attempt, one review, and one revision if the reviewer objects |

Solo, tries and critic all open with the same greedy attempt. In the benchmark each of them pays for it in full. In the live orchestrator, moving from solo to tries or critic keeps it, so it is paid for once.

## One agent with the same compute

A team spends more than one agent, so comparing the two directly mostly measures spending. For each question, the benchmark takes what the team spent and gives a single agent that much: it gets as many whole tries as fit, then votes. A try that would go even slightly over is not taken, so any leftover favours the team.

This needs no extra model calls. The grid saves every try with its own grade and token count, and the comparison replays them.

## Bundles and chains

A **bundle** asks two or three unrelated GSM8K questions at once. A **chain** is the same questions, with one number in each later question replaced by "the answer to Question 1" (or 2). Both versions have the same questions, arithmetic and gold answers.

    Bundle  Question 2: Nimal has 12 apples and eats 3. How many are left?
    Chain   Question 2: Nimal has [the answer to Question 1] apples and eats 3. How many are left?

If a team does better on bundles than on chains, relative to one agent, structure is the reason. An answer counts as correct only when every part is right. Partial credit, the share of parts that are right, is reported too, because it is less noisy on small samples.

## The gate

After the first attempt, the gate reads eight facts about the question (such as length, how many questions it holds, and whether one part refers to another) and five about the attempt (such as the model's average token probability and whether an answer could be parsed). For each possible move it predicts the chance of a correct answer with a logistic model and the extra compute with a ridge model, then picks the move with the best

    chance of being right - price x extra compute

Staying solo costs nothing extra, and another move must beat it by a margin.

Test scores come from ten-fold cross-validation, repeated five times. A bundle and its chain always share a fold, because they hold the same questions. The price is set from predicted costs, never from held-out answers.

The yardstick is the **random mix**: the best accuracy reachable at the same average compute by picking between two fixed setups at random. A router that does not beat it has learned nothing about the questions.

## Limits

- The published grid is a pilot: two small models, tens of questions per task type, and one prompt for each role. Read the intervals before the averages.
- The pilot used an earlier wording of the working rule, which let an agent list its steps without doing the sums. On a 600-question run with larger models, the 4B model did that in 43% of its GSM8K answers and got 42% of those right, against 88% when it wrote the sums out. That made the single agent look weaker than it is, so those results are not published. The rule now asks for every calculation in full, for single agents and team workers alike, and the grid needs to be run again with it.
- Larger models plan better. These results say nothing about teams of frontier models.
- Agents have no tools, apart from the example test in coding tasks.
- The bundle/chain wording is regular, so the "refers to another part" feature is easy for the gate to spot. RESULTS.md also reports the gate without it.
- SPROUT answers were graded by another language model, as its authors describe.

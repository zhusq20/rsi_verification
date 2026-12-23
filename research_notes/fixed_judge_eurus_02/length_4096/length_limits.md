# How the generation limit changes MATH-500 accuracy at step 175

![Accuracy and truncation at two output limits for five step-175 checkpoints and FN 10% at step 125](length_limits.png)

**Caption.** Each row represents a checkpoint evaluated on the same 500 problems. The solver reads the question and a short instruction and selects the highest-probability next token at each position. A token is a piece of text that can be as short as a digit or part of a word. Each checkpoint produces one answer per problem. Squares show results with up to 4,096 generated tokens. Circles show what counts as correct or truncated if the very same answers must finish within 1,536 tokens. Both panels use all 500 problems as the denominator. The final row gives the earlier checkpoint of the same FN 10% training run.

## Conditions

Qwen3-1.7B was trained on the math subset of Eurus-2-RL with a fixed Qwen3.6-35B-A3B judge and training seed 42. The unmodified arm keeps the original judgments. FP is the probability of accepting a rejected answer that the automatic rule marks wrong. FN is the probability of rejecting an accepted answer that the rule marks correct. Training steps and conditions were selected for this diagnostic after observing the initial decline. The planned primary comparison remains step 500.

The standalone evaluation uses the same prompt, greedy decoding, disabled thinking mode, question order, stop tokens and Math-Verify 0.7.0 rule as the scheduled evaluation. The output count excludes the prompt and includes a generated stop token. The longest prompt used 824 tokens, so the 6,144-token context accommodates the full output budget. A response must stop within the limit and have a correct final boxed answer to earn credit. Reaching the limit without stopping counts as incorrect even if a box appears earlier.

The original 1,536-token results and the shorter scores in this figure differ slightly. For FN 10% at step 175, the decoded text through the original limit matches the archived text on 379 of 500 problems. Among the 118 originally truncated responses, 37 were correct in the new run, including 17 with identical initial text. Six previously correct answers lost credit and four previously completed wrong answers gained credit. The net change from 337 to 372 mixes fresh generation and the length change. Scoring the same new answers at both limits isolates the effect of the stopping rule for these trajectories.

## Interpretation

| Checkpoint | Correct by 1,536 | Correct by 2,048 | Correct by 3,072 | Correct by 4,096 | Truncated at 4,096 |
|---|---:|---:|---:|---:|---:|
| Unmodified, step 175 | 358 | 362 | 371 | 373 | 35 |
| FP 5%, step 175 | 361 | 379 | 386 | 388 | 44 |
| FP 10%, step 175 | 369 | 380 | 384 | 388 | 25 |
| FN 5%, step 175 | 352 | 367 | 374 | 378 | 28 |
| FN 10%, step 175 | 334 | 351 | 366 | 372 | 55 |
| FN 10%, step 125 | 364 | 375 | 382 | 387 | 32 |

**Comparison with the unmodified arm.** At step 175, the longer limit adds 38 correct answers for FN 10% and 15 for the unmodified arm. The gap narrows by 4.6 percentage points (paired 95% interval 2.0 to 7.2). At 4,096 the groups differ by one answer, or −0.2 points for FN 10% (−3.6 to 3.2).

**Comparison over training.** FN 10% gains 23 correct answers at step 125 and 38 at step 175. Its decline shrinks from 30 to 15 problems, a reduction of 3.0 points (0.6 to 5.6). The remaining step-175 minus step-125 gap is −3.0 points (−6.2 to 0.2). On the 433 problems where both answers finished, 22 were correct only at step 175 and 27 only at step 125. On the other problems, 14 were correct at step 125 and truncated at step 175, compared with four in the opposite direction. Further gains from allowing more than 4,096 tokens remain unknown.

In the original short evaluation, 22 problems were correct at step 125 and truncated at step 175. At step 175 in the new run, 12 of those were correct, three finished incorrectly and seven still hit the limit. Five of the 12 correct answers reproduced the entire archived truncated prefix. The paired comparisons use all questions, including those on which the earlier checkpoint also benefited from more space.

All intervals come from 50,000 paired bootstrap samples of the 500 problems. They describe question sampling conditional on these checkpoints and generations. They exclude variation across training seeds and are unadjusted for multiple comparisons. The extra-correct comparison pairs the indicators for finishing correctly after 1,536 tokens on each problem.

## Grading check

The [grader log](../../../runs/tango/eval-4096-step175/logs/grade-review.log) records two automatic comparison warnings in the new FP 5% run. On precalculus 323 the returned line was incorrect. On precalculus 697 the solver gave an equivalent trigonometric expression without simplifying it to the reference value. The unmodified arm and FN 10% at step 175 also returned equivalent, unsimplified expressions. The standard rule rejected them at both limits. All scores retain the original automatic rule. These answers finish within 1,536 tokens, so this issue leaves the measured gain from extending the limit unchanged.

## Data and reproduction

[PDF](length_limits.pdf) · [LaTeX](length_limits.tex) · [Totals including archived results](totals.csv) · [Counts at four limits](limits.csv) · [Paired estimates](comparisons.csv) · [Per-problem outcomes](questions.csv) · [Transitions](transitions.csv) · [Verification](verification.json)

The [separate evaluator](../../../experiments/tango/length_recheck.py) loads the saved adapters, verifies their hashes and copies the weights to its own inference engine. It reads judge progress and yields to incoming batches. The [raw output directory](../../../runs/tango/eval-4096-step175/) includes generated token IDs, decoded text, scores and checkpoint metadata. The live training configuration and scheduled evaluations were left unchanged.

To check the archived and new records and rebuild the figure, run from the rsi_verification directory in the experiment environment. These commands need no GPU.

```bash
source experiments/tango/env.sh
export CUDA_VISIBLE_DEVICES=""
out=research_notes/fixed_judge_eurus_02/length_4096
python -m unittest test_length_recheck
python experiments/tango/length_analysis.py "$out"
python "$out/plot.py"
```

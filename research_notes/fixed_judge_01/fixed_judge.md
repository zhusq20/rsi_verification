# Additional reward errors and solver accuracy under a frozen judge

![Differences from the same-step control on MATH-500 and per-step judge audit](fixed_judge.png)

**Caption.** Left, accuracy differences from the unmodified judge at the same update, with paired 95% bootstrap intervals over MATH-500 questions. An FP intervention rewards an incorrect response that the judge correctly rejected. An FN intervention removes the reward from a correct response that the judge accepted. Right, the judge's original error rates on decided inputs and the fraction without a verdict by answer correctness. A square inside a circle marks identical rates.

**Conditions.** The five runs used the same starting Qwen3-1.7B adapter, 256 MATH training problems, eight GRPO updates, and four sampled responses per problem. The first batch was shared. Qwen3.6-35B-A3B Q8_0 saw the problem and the proposed final answer only. Extra errors were injected with 5% or 10% probability on eligible responses. The test set uses greedy decoding and the original Math-Verify scores. The right panels count each distinct training question and answer string once per step across all five arms and use [reviewed labels](review.json). A false positive is an accepted wrong answer among decided wrong answers. A false negative is a rejected correct answer among decided correct answers. The fixed panel of 16 repeated probes is excluded.

**Interpretation.** Final accuracy differences ranged from −1.2 to +1.0 percentage points. Every interval includes zero. The intervals reflect held-out question sampling for a single training seed. The judge returned no verdict on 94 of 477 distinct wrong answers and 2 of 245 correct ones. The low error rates among decisions therefore describe a selected subset of inputs.

**Layout.** Two-column figure at 7.1 inches wide. Use the [PDF](fixed_judge.pdf) with the [LaTeX snippet](fixed_judge.tex). [Evaluation data](eval.csv) and [judge audit](distinct.csv) are plotted by [fixed_figure.py](../../experiments/tango/fixed_figure.py).

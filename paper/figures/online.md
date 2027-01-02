# What targeted replay changes during training

**Caption.** The left panel shows what fraction of each block’s 50 slots can go to matching failures. The right panel separates stored programs that pass the original suite according to whether a greedy answer from the step-300 model also passes. The comparison uses exactly the same question and displayed example. All passing uses count, including repeated selections.

**Conditions.** Each step covers 32 questions with four answers each. A match requires all four to pass the displayed example and fail the other training test, with a previous joint pass on the identical prompt. At most two histories can have priority per step. We apply that rule to batches of the shown-only and strict-only models retrospectively. Only targeted replay uses the rule during training. The shown-only run retains its optimizer. The strict-only and targeted continuations start at its step-300 weights with a new optimizer.

Uniform replay (R) and targeted replay (T) share a permutation of the 420 archived prompts per step. They select the same prompt at the same step 125 times. The other 75 uses in each arm differ. An original-suite pass requires all public tests and ten additional generated inputs. The baseline answer uses greedy decoding on the training prompt, once per prompt before the continuations. Neither selection rule receives these additional grades.

**Interpretation.** T fills 37, 15, 12 and 11 priority slots across successive intervals. Of the 75 additions, 12 pass, compared with 44 of the 75 displaced programs. Among the 44, the baseline greedy program also passes in 32 cases. Both sets provide 12 passes missing from the baseline. This comparison measures candidate availability against one response. Reinforcing an already observed solution could still affect learning.

[Intervals](../../experiments/signal_replay/results/pilot-42/trigger-periods.csv) · [Membership](../../experiments/signal_replay/results/pilot-42/slot-membership.csv) · [Paired statuses](../../experiments/signal_replay/results/incremental/selected.csv) · [PDF](online.pdf) · [LaTeX](online.tex)

# Does reward specialization transfer to unseen problems?

![Preference contrasts on training and held-out tasks](preference.png)

**Figure caption.** Relative preference for the rewarded input type across training. Within each policy, we subtract the minimum-input pass rate from the regular-input pass rate. We then subtract this gap for the minimum-reward policy from the gap for the regular-reward policy. Positive values indicate relative specialization toward the rewarded input type. Whiskers show 95% paired bootstrap intervals across tasks for each seed. The panels use different vertical scales in percentage points (pp). Checkpoints are spaced logarithmically and slightly offset by seed for readability.

**Experimental conditions.** For each seed, two Qwen3-1.7B policies trained on the same 60 programming problems. Only one original example determined the binary reward. Its first input parameter was either the minimum permitted by the specification or at least two units above that minimum. The prompts omitted the examples. A batch of 12 problems yielded four programs per problem, so each five batches covered the training set once. Each checkpoint generated four fresh programs per training problem and 16 per held-out problem. Each program was checked on both inputs. The held-out panel uses the same 39 problems at each checkpoint. Intervals use 5,000 paired question resamples and do not include retraining variation.

[Vector PDF](preference.pdf) · [LaTeX figure](preference.tex) · [Plot script](plot_trajectory.py) · [Question scores](../../runs/full_rl/boundary-400/question_scores.csv)

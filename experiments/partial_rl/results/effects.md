# Does the weak verifier miss a chance to distinguish programs?

![Paired effects by training rule and split](effects.png)

**Caption.** Changing the reward in groups that already contain a program passing all four training tests has the largest effect on training problems. Each row measures a change to a training rule. “None pass” and “At least one passes” describe the condition for applying the single test to a group of four candidate programs. Evaluation uses every eligible problem regardless of its group membership during training.

**Conditions.** We trained Qwen3-1.7B for 383 steps per rule. At evaluation, we drew 64 fresh programs per problem per rule. The base model had previously produced at least two programs of each type in 32 separate draws on each of 80 training and 20 held-out problems. Partial solutions pass the minimum-input test and return an incorrect result on at least one of four separate audit tests. All eight passes are a proxy for correctness.

**Uncertainty.** The horizontal bars show paired bootstrap percentile intervals across problems with a Bonferroni correction for eight comparisons (two outcomes, two interventions and two splits). They do not measure uncertainty across training runs. The held-out intervals include zero. This experiment does not establish cross-problem transfer.

[Data](contrasts.csv) · [Source](../figure.py) · [LaTeX](effects.tex)

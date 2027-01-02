# How training history changes the benefit of seeing the scored tests

![False rewards by overlap and the paired effect across continuation seeds](visibility.png)

The left panel shows the two new continuation seeds averaged equally. Each program is scored twice without regeneration. Both rules check two cases. The first checks one shown and one unshown case. The second checks both shown cases. A false reward requires passing the scoring pair and returning a wrong answer on at least one of seven separate audit cases. The denominator includes every generation, including invalid ones.

The right panel shows the change from the first scoring rule to the second for WS, minus that change for Skip-S, in percentage points. Each point uses 293 held-out Codeforces tasks with two prompts per task. The diamond averages the two new seeds. Whiskers give paired 95% bootstrap intervals from 20,000 task resamples, conditional on the trained models. The original seed 42 was examined before the two replications. All three seeds share a checkpoint trained for 200 batches with a single shown test.

WS received 100 more such batches before the final 100 batches requiring both a shown and an unshown test. Skip-S went directly to the same final schedule. Training showed only one example. Evaluation showed two in both scoring conditions. The gap was small when one scored case was withheld and widened when both were shown. The interaction measured 13.48 percentage points in the two new seeds, well below the initial 33.79.

[PDF](visibility.pdf) · [LaTeX](visibility.tex) · [Plot code](figure.py) · [Rates](../../experiments/repair_replication/results/rates.csv) · [Contrasts](../../experiments/repair_replication/results/contrasts.csv)

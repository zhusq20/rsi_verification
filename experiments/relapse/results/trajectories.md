# Returning to single-example rewards after different training histories

**Caption.** Greedy sample-specific errors over 100 weak-reward updates. Each point uses the same prompts at every checkpoint. The left panel covers 640 prompts from 320 tasks. The right panel covers 152 prompts from 76 tasks with no observed event under greedy decoding for any of the three initial policies. The panels use different vertical scales. Lines connect measurements at steps 0, 5, 10, 20, 50 and 100. They do not give exact crossing times.

**Conditions.** An event requires a program to pass the displayed example and return wrong outputs on the other example and at least one of ten additional tests. Invalid generations stay in the denominator. SS received two 100-batch stages of two-test rewards, WS received one stage of single-test rewards followed by one of two-test rewards, and Skip-S went directly to the final two-test stage. They all share an initial 200 batches of single-test training. All three then trained for 100 new updates using single-test rewards. The checkpoints are from one training seed.

**Interpretation.** WS crosses 50% at an earlier measured checkpoint on the full panel. It also starts 16.25 percentage points above Skip-S. Mean increases over the first three follow-ups do not establish a higher overall WS rate of acquisition. The early gap within the zero-start tasks is exploratory evidence about this selected group. Independent draws reveal differences at baseline even when all three greedy outputs yield no event. Use the underlying [rates](p1_rates.csv), [paired contrasts](p1_contrasts.csv) and [repeated-sampling checks](draw_contrasts.csv) for quantitative comparisons.

[PDF](trajectories.pdf) · [LaTeX](trajectories.tex) · [Plot code](../plot_rx.py)

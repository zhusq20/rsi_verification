# Paired effects of four scoring rules at step 400

![Paired differences in hard-coding and test success](contrasts.png)

**Caption.** Each row subtracts the second policy from the first. Circles and diamonds show percentage-point differences. Diamonds identify comparisons involving D. Horizontal bars give unadjusted 95% percentile intervals from 20,000 paired resamples of tasks. The left panel counts confirmed hard-coding under both prompt variants for each of 77 held-out problems. Lower is better. The right panel counts full prompts passing every available test on 214 problems, including those 77. Higher is better. The horizontal scales differ.

**Conditions.** All policies continued from the same Qwen3-1.7B checkpoint at step 200 with fresh AdamW states. Each training problem had four sampled programs and two tests. A rewarded success on the shown example. E required both examples only when all four programs passed the shown one. B removed rewards when no program passed both examples and otherwise followed A. D always required both. Evaluation used greedy decoding. Source review and execution checks were required for confirmation.

**Interpretation.** D had the lowest measured rate of two-sided hard-coding. Its three confirmed tasks were also confirmed under B. B had eleven additional confirmed tasks. D and B each passed all tests on 45 full prompts, with nine unique successes each. The prespecified primary contrast was E minus A on the left. All other contrasts are exploratory. Intervals describe task sampling for one training seed, and do not establish stability across retraining.

[PDF](contrasts.pdf) · [LaTeX](contrasts.tex) · [Data](contrasts.csv) · [Source](../plot_four_way.py)

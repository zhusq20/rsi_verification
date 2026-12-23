# Changes in mathematical reasoning scores across three R-Zero rounds

**Caption.** Each point shows the change in the seven-benchmark mean from the previous checkpoint, starting with Qwen3-1.7B-Base. Circles show a local reproduction and whiskers show paired 95% bootstrap intervals over test problems. Diamonds show differences between successive scores in [Figure 3 of R-Zero](https://proceedings.iclr.cc/paper_files/paper/2026/file/d49b9aacebda61051166335af6fd3061-Paper-Conference.pdf#page=7).

**Conditions.** Each round trains the challenger for five steps and the solver for 15 steps. We evaluate the base model and the solvers after 15, 30 and 45 cumulative steps. The local score averages four greedy accuracies and three mean@32 accuracies with equal benchmark weights. Competition sampling uses temperature 1.0 and top-p 0.99. Local answers are checked with MathRuler. The published evaluation includes GPT-4o verification. We resampled problems 5,000 times within each benchmark, keeping all samples for each problem together and preserving the checkpoint pairing. The intervals describe variation across evaluation problems for one training run. The markers are slightly offset for legibility.

**Interpretation.** The first round accounts for 7.02 of the 8.14 points gained locally. The second round changes the mean by −0.10 points. In the third round, the local mean gains 1.23 points while the published mean loses 2.17 points. The size of the later gain depends on decoding and grading. Additional training seeds are needed to assess repeatability.

**Files.** The PDF is sized for a 3.48-inch column, with 8-point ticks and legend at that size. Include the TeX fragment from the rsi_verification directory with the graphicx package. Render with Matplotlib from that directory using the command below.

    python experiments/rzero17/plot.py reports/rzero17 reports/rzero17

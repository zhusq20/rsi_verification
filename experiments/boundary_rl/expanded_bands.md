# Preference transfer on 918 additional held-out Codeforces problems

![Paired preference differences for each training seed and their mean](expanded_bands.png)

**Figure.** Each policy has a gap between its pass rates on a regular input and an input at the lower bound. The plotted difference subtracts the gap of the minimum-trained policy from that of the regular-trained policy. Positive values indicate transfer in the rewarded direction. Bars show 95% intervals in percentage points (pp) from 5,000 bootstrap resamples of whole problems. The mean keeps the policies and both seeds paired within each problem.

**Conditions.** The initial Qwen3-1.7B model generated 16 programs per problem with thinking disabled. Hard, frontier, and easier problems had 0, 1–7, and 8–16 programs that passed all eight official tests. We fixed these groups before evaluating the four policies at step 400, with 16 new programs per policy and problem. The original 100 held-out problems are excluded from this figure.

**Interpretation.** The frontier estimate was +4.69 pp, with a 95% interval of +0.98 to +8.52 pp. Both seeds gave positive estimates for frontier and hard problems. Differences between frontier and either other group remain uncertain. Higher-rated frontier problems contributed much of the observed shift. Intervals reflect problem sampling for these four policies, with only two training seeds available.

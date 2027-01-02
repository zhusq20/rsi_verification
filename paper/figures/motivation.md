# Fewer hard-coded responses and the missing comparison

**Caption.** Left, the change from withdrawing rewards when no answer passes both examples to always requiring both examples. Bars are paired 95% question-bootstrap intervals for three continuations from one checkpoint. Right, four responses to the token game at step 352 and an earlier response to the same prompt at step 222. All four current programs print Alice. Only the earlier one also predicts Borys on the second input.

**Conditions.** Qwen3-1.7B, CodeContests. The left panel starts at step 200 and measures step 400. The 77 example-swap questions are a subset of the 214 complete-prompt questions. The 256 additional questions are reported separately. Each bootstrap draw resamples questions after averaging the same three seed-specific contrasts. Negative values on the first row mean less confirmed copying. Positive values on the other two rows mean more complete-prompt passes. The right panel is an illustration from the shown-only trajectory, not an outcome from the two plotted interventions.

**Interpretation.** The paired difference in confirmed copying is −10.39 percentage points. The ability intervals include zero. Requiring both examples turns four ones into four zeros in this particular group. Either score vector gives zero group-relative advantage. The earlier program also agrees with a separate game-graph solver on all 166,650 legal initial positions. This finite check concerns a single task.

[Paired contrasts](../../experiments/p0_codecontests/bd_replications/contrasts.csv) · [Case audit](../../experiments/signal_replay/results/case-audit.json) · [PDF](motivation.pdf) · [LaTeX](motivation.tex)

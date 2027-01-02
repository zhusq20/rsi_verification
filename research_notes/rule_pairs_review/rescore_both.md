# What does full credit on the shown example mean?

![Composition of groups where all four programs pass the displayed example](rescore_both.png)

**Caption.** Each bar includes groups in which all four programs pass the displayed example. The denominator is all 1,600 four-program groups generated over the 50 steps ending at the indicated step. The three segments count how many programs in each of those groups pass both examples. Only the yellow segment produces a nonzero within-group advantage when both examples are required.

**Conditions.** Qwen3-1.7B, CodeContests, one paired training seed (42). The left policy was rewarded on the shown example. On the right, the scored example was independent of the shown example, with each of the four combinations equally frequent per task in each window. Both panels use the same offline scoring rule on each policy's own programs. Testing both examples here leaves training unchanged.

**Interpretation.** In the final window, all four programs passed the shown example in 1,520 groups on the left and 805 on the right. Among those groups, 1,243 and 156 respectively had no program that passed both examples. Only 71 and 55 groups respectively had a mix of passes and failures on the second example. The groups with mixed results on the left also numbered 71 during steps 151–200. The large change concerns the composition of full-credit groups. The figure alone cannot identify hardcoding or estimate recovery under a change in training reward.

**Reproduction.** The [LaTeX snippet](rescore_both.tex) uses the [vector PDF](rescore_both.pdf) at a width of 6.75 inches. The plotting script only needs the [summary table](rescore_both.csv). The first command rebuilds the table from training logs in the local workspace. Run from the repository root.

```bash
OUT="$PWD/runs/full_rl/rule-pairs-400" python -B research_notes/rule_pairs_review/rescore_both.py
python -B research_notes/rule_pairs_review/plot_rescore.py
```

**Columns.** `all_pass` counts groups where all pass the shown test, `all_both` counts groups where all pass both, and `both_in_group` counts groups with at least one program passing both. The last of these includes groups where some programs failed the shown example. Suffixes describe the sign of the relative advantage for a program passing only the shown example, first under shown-only scoring and then under both-test scoring. `groups_*` counts groups containing such programs, `direct_groups_*` counts those containing at least one direct print, and `direct_*` counts direct-print programs. The [existing detector](dynamics.py) requires terminal literal print calls matching the displayed answer and a failure on the other example. It is a narrow training diagnostic. The [paired evaluation](README.md) separately checks both prompt versions on held-out tasks.

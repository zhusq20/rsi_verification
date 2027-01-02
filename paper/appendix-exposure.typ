#import "style.typ": *
#appendix("exposure") <app-exposure>

#heading(level:2,numbering:none)[Conditioning on the realized number of selected prompts]

For R, each step uses the first two entries of a fresh pseudorandom permutation. We reproduce every permutation and slot from its seed. Under independent uniform permutations, the set of prompts selected at least once, conditional on its size, is a simple random sample. The assumption applies to slot assignments. Responses can depend on the entire assignment history.

Take a binary outcome per prompt and let $D_i=Y_i^R-Y_i^S$. Under the sharp null that reallocating the slots would leave the full R outcome table unchanged, the selected sum is a draw from 420 fixed values in $\{-1,0,1\}$. We enumerate the multivariate hypergeometric law of the 165 selected values, using the absolute difference between the two means. For exact source reuse the two-sided tail probability is $3.96 times 10^(-8)$. For passing both suites it is 0.227. Holm adjustment for these two diagnostics gives $7.93 times 10^(-8)$ and 0.227. This adjustment does not account for the other analyses we explored.

#figure(gridtable((1fr,auto,auto,auto,auto,auto,auto),
  ([R selections],[Prompts],[Archive],[A passes],[S passes],[R passes],[R exact]),
  (([None],[255],[168],[144],[161],[153],[48]),
   ([Once],[133],[72],[55],[64],[65],[46]),
   ([Twice or more],[32],[17],[16],[16],[16],[19])),
),caption:[#term[Baseline imbalance in a single draw.] Archive counts stored programs passing the original and small tests. A, S and R must pass both sets on a fresh greedy answer. R exact counts reproduction of the stored source, which need not pass.]) <tab-exposure>

Selected prompts are already 13.44 points less likely to pass at A300. S also shows a 14.65-point gap. This motivates subtracting S and comparing the two displays of one question. Conditional on which pairs have just one member selected, either orientation is equally likely under uniform assignment. We convolve the resulting signed differences exactly. Among 89 such questions, the two-sided probabilities are $8.14 times 10^(-7)$ for source reuse and 0.109 for passes.

#heading(level:2,numbering:none)[Assignment before the current sample]

Let $D_(i t)$ be the same R-minus-S difference averaged over four responses at a scheduled visit. Define $X_(i t)$ as selection in any preceding update. At step $t$, $p_t = 1-(418/420)^(t-301)$. We estimate
$ sum_(i,t) (X_(i t) - p_t) D_(i t) space / space sum_(i,t) p_t (1-p_t). $
In expectation this weights each visit's conditional mean difference by $p_t (1-p_t)$. For the order check we permute the 100 slot pairs across time. A prompt occurring in $c$ pairs has prior-selection probability $1 - binom(401-t,c) / binom(100,c)$. For the later-slot check we count the current update and all future ones. Each of 200,000 simulated allocations preserves the shared assignment across all visits. None matches the observed absolute source-reuse statistic for prior slots, compared with 93,624 for pass rate. When only order varies the counts are 352 and 145,295. Both designs hold the entire outcome table fixed under their respective sharp nulls.

The matched orientation changes exact reuse by +30.34 points and passes by +6.74. Requiring different stored sources under the two displays leaves 70 pairs. The corresponding estimates are +34.29 and +7.14. Only 337 of the 1,680 visits occur after replay of that prompt. Conditioning on the 100 realized pairs and using their order gives +9.88 points for source reuse. Counting only slots from the current update onward gives −1.22. We use the latter as a check because each batch is sampled before its replay update.

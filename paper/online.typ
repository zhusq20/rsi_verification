#import "style.typ": *
= Which answers does priority actually add?

== The opportunity to target shrinks

The priority rule could have filled 186 of 200 slots with matches on the fixed A trajectory. Applying the same calculation to S gives 100 and to R gives 83. In T itself, there are 700 visits satisfying $F$. Only 86 have a match. The two-slot cap admits *75 actual priority selections*. The first 25 steps contribute 37 and the final 25 only 11. Our protocol called for examining coverage before scaling if at most half the slots were targeted. We therefore keep the replay experiment as a single-seed pilot.

#chart("online","Matching capacity over training and a breakdown of historical programs passing the original tests.",[
  #term[Which passes are missing from the starting model's greedy answers?] Left, priority matches as a fraction of the 50 slots in each interval. Only T uses this rule during training. Right, numbers of passing histories among shared, R-only and T-only selections. Both pass means the greedy answer at step 300 also passes on the same prompt. We count every use, including repeats.
]) <fig-online>

Among the 86 matches, 16 point to a suite pass. An archived program that passes the original suite is requested on 16 of 1,076 visits (1.49%). For one that fails, the rate is 70 of 604 (11.59%). Each archived prompt has four visits. Most requests therefore involve problems for which the archive has no solution we can verify.

== Reliability and additional coverage

R and T select the same prompt in the same step 125 times. Of the 75 programs T adds, *12 pass the original suite*, against *44 of the 75 it displaces*. The expanded suite gives 9 versus 39. The additions are also longer, with 28,271 response tokens against 15,399 displaced tokens. Counting all 200 uses, T selects 79 passes and R selects 111.

These totals miss an important distinction. A stored answer may pass on a prompt the model can already handle. Compare every selection to the greedy answer at step 300. All 12 passes T adds are for prompts where that answer fails. Of the 44 passes it displaces, 32 occur where the greedy answer also passes. The remaining *12* cover a miss. Including 15 shared uses, both policies supply *27 passes missing from the baseline*. These cover 23 distinct prompts in T and 26 in R. Requiring the constructed inputs as well leaves 24 versus 25 uses.

The comparison depends on the reference answer. Using the final S greedy answer gives 17 additional passes in each arm. Neither reference tracks what a model could have sampled at that step. A program the model can already produce may also be worth reinforcing. These counts establish how often two sources complement each other on a finite test suite. They cannot measure the value of an update.

The equality of the two counts also depends on the draw. Averaging over new permutations with T’s requests fixed, priority loses 34.54 total passes and *adds* 3.10 passes missing from the starting answer. The central 95% range for the latter difference is −3 to +9 (#app("incremental")).

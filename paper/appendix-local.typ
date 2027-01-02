#import "style.typ": *
#appendix("local") <app-local>

The online arms diverge after their first update. Comparing their final scores cannot tell us whether the replay loss moved the policy toward an alternative on the intended questions. We therefore reconstruct the S trajectory and run each update several ways from *the same weights and optimizer state*. Each branch sees the same four programs and grades. Only S carries forward. All 100 gradient norms and the final model's parameter bytes match the original S run.

For a candidate $y$ let $ell(y)$ be the mean natural log probability per answer token when we give the model the correct prefix of $y$ at each position. For a historical program $h$ we subtract the mean score of the four current failures $y_i$ on the same prompt.
$ G(h) = ell(h) - 1/4 sum_(i=1)^4 ell(y_i). $
We evaluate $G$ after the T and R updates on prompts that T would prioritize at that state. This yields 100 visits to 49 training questions in 66 batches. We average within each batch, then across batches. A positive difference favors the historical answer.

#chart("local","Batch differences in preference for a historical answer over current failures, with separate results by additional checks.",[
  #term[An individual update favors old programs, including incorrect ones.] Dots are paired batch differences and diamonds are means. Parentheses give batch counts. The bottom two rows classify the stored answer using small inputs constructed from the problem statement (#app("validity")). A batch with one of each contributes to both rows.
]) <fig-local>

T increases the gap relative to R in 52 of 66 batches. The mean is *+0.00272 nat per token*, comprising +0.00281 for the history and +0.00008 for the current programs. Giving each question equal weight gives +0.00259. For 51 visits we also find an unused earlier joint pass with a different Python abstract syntax tree. Its gap rises by +0.00133 on average, with positive differences in 33 of 44 batches. Two different trees can implement the same algorithm.

#heading(level:2,numbering:none)[Why the sign is insufficient]

Of the 100 selected histories, 77 fail the original suite. We have small additional inputs for 98 selections. The gap rises by +0.00279 for the 33 selections passing these inputs and +0.00283 for the 65 failing them. Each of the 65 gives at least one wrong output. A positive average in both strata is consistent with an imitation loss that has no access to these checks. It cannot establish that the next sampled program will work. The batches share model history and include repeated questions, so we treat their signs as descriptions of a single trajectory.

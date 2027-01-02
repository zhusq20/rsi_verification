#import "style.typ": *
#appendix("score-step") <app-score-step>

Does a higher coefficient in #app("direction") make the corresponding program more likely? We restore the weights and optimizer before each of the 100 S updates and apply W, U, M and S separately to the same 128 samples. We recompute all four-answer advantages and clip the combined gradient in each branch. Only S carries forward. The S gradient norms and final weights match the original run exactly.

For a fixed response $y$ to prompt $x$, let $L(y|x)$ be the mean log probability of its tokens under teacher forcing, including an emitted stop and excluding the prompt. For groups with a comparison we take the mean $L$ of the preferred answers minus that of the others. When all four fail we can compare a stored answer to the four current ones. We average the gaps over the visits in each update, then over eligible steps.

#figure(gridtable((1fr,auto,auto,auto,auto,auto,auto),
  ([Gap evaluated],[Visits],[Steps],[S − W],[Full],[Other],[Positive]),
  (([Added, both vs. rest],[227],[89],[+2.989],[+3.046],[−0.057],[78]),
   ([Removed, shown vs. rest],[519],[100],[−2.283],[−0.240],[−2.043],[10]),
   ([Reordered, both vs. rest],[96],[65],[+1.477],[−0.109],[+1.586],[47]),
   ([Unchanged, both vs. rest],[170],[86],[+0.123],[−0.002],[+0.125],[46]),
   ([Stalled, stored vs. current],[127],[66],[+0.799],[+0.276],[+0.523],[39])),
),caption:[#term[Same-state changes in relative log probability.] Units are $10^(-3)$ nat per token at temperature 1. Full and Other are the marginal effects of switching scoring in full-credit and other groups (#app("controls")). Positive counts steps with S above W. An update changes multiple groups together.]) <tab-step-effects>

In the 85 added comparisons where the ten extra tests distinguish answers, the mean gap favoring those passing all ten grows by 0.00282 nat per token under S relative to W (45 of 56 steps positive). Requiring both the ten tests and the small inputs gives 71 comparisons and a gap increase of 0.00314 (41 of 51 steps positive).

#heading(level:2,numbering:none)[When the verifier accepts a good and a bad answer together]

Only 15 changed groups on 12 questions contain two joint passes that differ on the original suite plus small inputs. On these 15 steps S minus W raises the mean $L$ of the passing side by 0.00255 and that of the failing side by 0.00270. The difference is −0.00015, positive on nine steps. The reward ties the two sides. We have little evidence about which will gain more.

#heading(level:2,numbering:none)[Updates from other questions]

At all 905 stalled visits the four local gradients are zero for every rule. The mean S minus W change in $L$ of current answers is +0.000012. For the 127 visits with a history, the relative score of the stored answer still moves. Restricting to the same 100 selected visits as in #app("local") gives +0.00090 for S minus W, compared with +0.00272 for T minus R. These are distinct interventions. At training temperature 0.75 the first three rows of the table give +3.988, −3.005 and +1.945 in the same units. Neighboring steps share state. We do not test them as independent replications.

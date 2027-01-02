#import "style.typ": *
#appendix("screening") <app-screening>

Consider a batch in which three questions need a program and we can replay only two. If two histories are sound and one is poor, uniform selection gives $4/3$ sound matches in expectation. Rejecting the poor one raises this to two. With room for all three, rejecting it adds no sound match. Rejecting even one sound history can then reduce the number available.

#heading(level:2,numbering:none)[A fixed-log test of this trade-off]

For each question we draw $k$ of its ten additional generated inputs without replacement. We take the earliest historical joint pass that also passes these $k$ inputs. The same test subset applies across visits and displays. Questions are sampled independently. To assess the result separately, we require all public examples and small inputs constructed from the statements (#app("validity")). No screening input occurs in the latter checks. We count *matched slots* over 100 logged steps and exclude the random fill.

#chart("screening","Expected changes in passing matches with stricter screening for shown-only, strict and priority-replay training logs.",[
  #term[The two-slot limit changes the effect of screening.] Left, the same requests on A with or without a binding limit. Right, the two-slot rule applied to S and T. The vertical scales differ. The points average all subsets at each size and the random choice among available matches. None of these additional tests affected training.
]) <fig-screening>

For request $i$, let $p_i$ be the probability a program remains and $q_i$ the probability one remains and passes the audit. Let $Z_(-i)$ count eligible rivals in its batch. Each question appears at most once per batch, so $Z_(-i)$ is a sum of independent Bernoulli variables with parameters $p_j$ for $j != i$. At capacity $c$, the expected number of passing matches is
$ sum_i q_i thin bb(E) [min(1, c / (1 + Z_(-i)))] . $

With two extra tests and no cap, A's fraction passing among available matches rises from 41.05% to 61.42%. The count falls from 149 to 135.91. The screen loses 18.69 passes and recovers 5.60. With two slots, the count *rises from 72.05 to 93.76*. Holding inclusion probabilities fixed, changes in available programs cost 5.88 passes. Less competition adds 27.59. The net gain turns negative at five slots.

Only 6 of T's 100 batches have more than two matches, compared with 70 on A. Screening with two tests on T drops the expected number of matches from 75 to 41.52 and raises the passing count from 17.63 to 17.87. The corresponding gains on S and R are 3.02 and 0.19. Screening can improve the quality of a selected set while leaving few opportunities to teach the requested tasks.

Across 100,000 random choices of test pairs, the capped count increases on A every time. On T it increases only 61.83% of the time. Including the random fill leaves all four selectors below the expected pass count of uniform replay (#app("screen")).

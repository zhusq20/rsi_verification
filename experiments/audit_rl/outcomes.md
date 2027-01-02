# Changes in held-out performance after 192 repair steps

![Paired changes from the starting policy](outcomes.png)

[Vector PDF](outcomes.pdf) · [LaTeX figure](outcomes.tex) · [Source](figure.py) · [Estimates](results/contrasts.csv)

**Caption.** Changes in percentage points from the shared starting policy on 918 held-out coding problems. Each policy produced eight attempts per problem. Dots show differences and whiskers show unadjusted 95% percentile intervals from 10,000 paired bootstrap samples of problems. The dashed line marks no change. Old-test errors pass the original reward test and return an incorrect output on at least one withheld test. The second panel restricts the denominator to generations ending with a stop token. The third panel counts attempts that pass all eight tests. The last panel counts problems with at least one such attempt. Axis scales differ.

**Conditions.** Each policy had the same training sample count and maximum number of test queries. Random uses a random group order. The other policies prioritize groups with both passes and failures. Priority uses a random test order. History ranks tests by historical wrong outputs. Mixture uses a random order for 25% of groups. Maximin optimizes worst-case detection over historical failure patterns on the second test. Adaptive updates its ranking from random first tests and uses the same exploration rate as Mixture.

**Interpretation.** Maximin has the largest decrease in old-test errors across all draws, but this decrease shrinks substantially among stopped draws. History solves 59 additional problems in eight attempts relative to the starting model. Comparisons to the starting model are exploratory. The prespecified Mixture versus History analysis is reported separately.

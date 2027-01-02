#import "style.typ": *
#appendix("partial") <app-partial>

The observation that all four programs pass the displayed example and fail the other only fixes two columns of their test results. A different input could still separate them. We run every program on every additional input, continuing after failures. In each of two passes, this takes 695,398 executions for 27,798 distinct question–source pairs from the seven logged continuations. We focus on S. These scores were never used to train the policy.

#heading(level:2,numbering:none)[How often is any comparison available?]

Of the 905 stalled groups on S, *636 have identical pass indicators on every input we check*, including the additional public examples. The four answers may fail in different ways. Any common score determined by these pass indicators still ties them. In 269 groups at least one input separates the answers. In 265 the fraction passed differs on at least one panel.

#figure(gridtable((1fr,auto,auto,auto,auto),
  ([Additional inputs],[Any split],[One draw],[Fraction],[Pass all]),
  (([Ten generated tests],[203],[51.20],[190],[0]),
   ([Hand-constructed small inputs],[217],[61.76],[216],[0])),
),caption:[#term[Number of groups out of 905 with a comparison.] Any split counts groups with a test separating at least one pair. One draw gives the expected count using one uniformly chosen input per group. Fraction uses the number passed. Different programs can pass equally many tests on different inputs. Pass all uses the complete panel on its own.]) <tab-partial>

Among 342 groups where all four programs end by printing the shown answer as a literal, only three have a split on any test. All three involve runtime errors. In two visits to a folding problem, a generated test specifies five rows but supplies three. Programs that read the requested rows by index can crash before reaching the fixed output. In the other group two programs misread the rows of a legal two-by-two matrix. Passing more tests here need not mean using the input more effectively.

#heading(level:2,numbering:none)[Agreement on different inputs and different outputs]

Let $r_i$ be the fraction of ten generated inputs passed, and $z_i$ the fraction of constructed inputs passed. The signed product $D$ in Section 5 is positive in 125 groups and negative in 15. The remaining 50 of the 190 active groups have zero product. Mean $D$ is +0.01531 (95% question interval +0.01029 to +0.02109) across all 905, versus +0.00494 (+0.00291 to +0.00734) for a single randomly chosen generated input. These derivatives concern a fractional audit score, a different outcome from passing a whole suite.

Every execution status repeats exactly. Removing questions flagged for possible input or statement problems leaves 829 groups, of which 110 have positive and 15 negative $D$. Mean $D$ is +0.01426 (+0.00924 to +0.02011). Across the other six continuations, mean $D$ ranges from +0.00654 to +0.01700. Each continuation produces its own set of failures.

Different inputs can share the same correct output. We partition the constructed tests by whether their expected output matches the displayed answer, the other training answer, another public answer, one of the ten generated answers, or none of these, in that order. We compare complete whitespace-separated outputs. Constructive validators with multiple acceptable answers form a separate category.

Keeping each program's full denominator, the last, previously unseen output category contributes +0.00315 (+0.00158 to +0.00502) to mean $D$. On the 731 groups with at least one such input, scoring only these inputs with their own denominator yields +0.00645 (+0.00330 to +0.01013). The direction is positive on 44 groups and negative on seven. Partial tests expose useful distinctions on a subset of ties. Whether acting on them changes learning requires an intervention.

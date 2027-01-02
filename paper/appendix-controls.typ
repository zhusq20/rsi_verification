#import "style.typ": *
#appendix("controls") <app-controls>

Did the stricter rule actually change the trained policy? Switching from A to S also resets the optimizer. To separate these changes we ran three additional continuations from the same step-300 weights, all with the same reset as S. We designed this comparison after seeing S, R and T. It is an exploratory test of the scoring mechanism, separate from the designated replay comparison.

A first switch changes the score only when all four programs pass the displayed example. It can add comparisons, but cannot take one away. A second switch changes the score on the remaining groups. It can remove or reorder comparisons, but cannot create one. Enabling both gives S. Enabling neither gives W. All four conditions use the same 128 answers at step 301. Each then generates its own samples on the same sequence of prompts for 99 more batches.

#figure(gridtable((1.1fr,auto,auto,auto,auto,auto,auto,auto),
  ([Strict on],[Active],[$F$],[Kept],[New],[Copied],[Pass],[Stress]),
  (([W, neither],[518],[1,429],[23],[16],[39],[36],[32]),
   ([U, full credit],[795],[1,288],[23],[4],[27],[37],[35]),
   ([M, other groups],[213],[1,042],[19],[3],[22],[42],[38]),
   ([S, both],[493],[905],[12],[1],[13],[46],[36])),
),caption:[#term[Late scoring with matched optimizer resets.] The first two counts are out of 3,200 groups per condition. Kept and New refer to the 25 and 52 questions with and without prior confirmation. Their sum counts copying out of 77. Pass counts original-suite successes on 214 complete prompts and Stress requires the constructed and expanded tests too. First continuation seed.]) <tab-switch>

#heading(level:2,numbering:none)[Preventing new cases and changing existing ones]

Strict scoring on all groups reduces confirmations relative to W by 33.77 points (−45.45 to −23.38). Averaging the two effects of switching on full-credit groups, $((U-W)+(S-M))/2$, gives −13.64 points (−20.13 to −7.79). The corresponding average for other groups is −20.13 (−28.57 to −11.69). The interaction $S-M-U+W$ is +3.90 (−9.09 to +16.88). Both kinds of scoring change can matter even though most of the improvement in ranking on fixed samples comes from full-credit groups.

The split by prior behavior is informative. U alone cuts the number of new cases from 16 to four, yet both W and U retain 23 of the 25 prior cases. When other groups already use both tests, adding the full-credit switch reduces persistence from 19 to 12. These are effects of enabling a rule throughout training. The rule also changes the future sample distribution. M skips nine batches with no active groups. All other conditions update in every batch.

#heading(level:2,numbering:none)[How many more answers pass?]

On the original development panel S gains 13 questions over W and loses three (+4.67 points, +1.40 to +8.41). Requiring both sets of additional checks reduces the margin to eight gains and four losses (+1.87 points, −1.40 to +5.14). On the 256-question supplement, W, U, M and S pass 36, 38, 40 and 40. The S minus W difference is +1.56 points (−1.95 to +5.08). Requiring both additional sets gives 31, 37, 39 and 37, a difference of +2.34 points (−0.39 to +5.47). These results concern the first continuation seed.

On training prompts, W, U, M and S pass the original suite 191, 223, 242 and 256 times out of 800. The S minus W change is +8.13 points (+5.38 to +11.00), with 46 questions gaining at least one net pass across the two displays and seven losing one or more. The full-credit and other-group effects are +2.88 (+1.44 to +4.31) and +5.25 (+3.38 to +7.25). The interaction is −2.25 (−4.88 to +0.25). The switch that adds comparisons on full-credit groups accounts for the larger improvement in ranking on fixed responses (@fig-scoring). The other switch has the larger point estimate for trained performance.

#import "style.typ": *
= Does targeted replay improve transfer?

The three continuations completed 100 updates each. In the designated comparison, T passes 43 of 214 questions and R passes 44. Seven passes occur only under T and eight only under R. The estimated change is *−0.47 percentage points* (paired 95% interval −4.21 to +3.27, exact two-sided McNemar $p = 1.00$). The data allow both gains and losses. The replay pilot has one continuation seed.

#figure(gridtable((1fr,auto,auto,auto,auto,auto,auto),
  ([Complete prompt],[Suite],[Extra],[Public],[Invalid],[Cut off],[Tokens]),
  (([A, step 300],[38],[40],[83],[26],[22],[683]),
   ([S, strict only],[46],[50],[89],[19],[15],[591]),
   ([R, uniform replay],[44],[47],[68],[25],[23],[707]),
   ([T, targeted replay],[43],[47],[73],[17],[14],[566])),
),caption:[#term[One greedy answer per development question.] Suite requires both Public and Extra. Each of these columns counts questions out of 214. Invalid includes responses cut off at the generation limit. Tokens are mean answer lengths. All continuations end at step 400.]) <tab-late>

Relative to S, the differences are −1.40 points for T (−4.67 to +1.87) and −0.93 for R (−4.21 to +2.34). Relative to the starting weights, S gains 12 questions and loses four (+3.74 points, 0.00 to +7.48, exact $p = 0.077$). The corresponding changes are +2.80 points for R and +2.34 for T. Continued training and an optimizer reset accompany the scoring change in all three arms. The comparison to the start cannot isolate the effect of scoring.

On the separate 256-question panel, A, S, R and T pass 40, 40, 41 and 42 questions. T gains five over R and loses four (+0.39 points, −1.95 to +2.73). The two panels therefore differ in the sign of a one-question margin. We keep their denominators separate. With both new hand-constructed inputs and the expanded upstream tests, T and R pass 37 each on the first panel and 37 versus 38 on the supplement (#app("development")).

== What happened to the original shortcuts?

#figure(gridtable((1fr,auto,auto,auto,auto,auto,auto),
  ([Checkpoint],[Copied / 77],[Kept / 25],[New / 52],[Both literal],[One literal],[Unclear]),
  (([A],[25],[25],[–],[18],[13],[3]),
   ([S],[13],[12],[1],[0],[6],[1]),
   ([R],[11],[10],[1],[4],[13],[2]),
   ([T],[13],[13],[0],[4],[14],[1])),
),caption:[#term[Changing the example at evaluation.] Kept and new partition the confirmations after training. The two literal columns count questions with the simpler terminal-print signature on both versions or exactly one. They can overlap the confirmed cases. Unclear pairs remain outside the confirmation count.]) <tab-behavior>

Every continuation has fewer confirmations. T minus R is +2.60 points (−3.90 to +9.09, exact $p=0.688$). An invalid answer on at least one version accounts for 2 of the 13 lost confirmations in S, 6 of 15 in R and 5 of 12 in T. Among the 58 questions with valid answers on both versions at all checkpoints, the counts are 18, 10, 10 and 11. Even when the literal signature disappears, the behavior can persist. For eight of the 18 originally literal pairs, S still returns example-specific constants through conditions.

For the 25 questions already confirmed at the start, *none of the 150 single-example answers* from S, R and T passes every available test. On the 75 corresponding complete prompts, one S program passes. It must count strings after $K$ insertions. The program selects between the two displayed outputs using $K$, which takes only two values across all twelve tests. Inserting one letter into `a` gives $26^2 - 25^2 = 51$ distinct strings. The program returns 318,008,117. We keep the original pass. A historical check in #app("prior") asks whether these 25 questions had been solved earlier.

#import "style.typ": *
#appendix("history") <app-history>

The archive stores one joint pass per display from the most recent 100 steps. We search every recorded answer from the preceding 300 steps, 96 per question. We then inspect 32 fresh answers per question generated during each continuation. We exclude replay targets. We fix the same 138 questions with confirmed copying at step 300 throughout. For this analysis a pass requires the original suite and the small inputs.

#figure(gridtable((1fr,auto,auto,auto,auto,auto),
  ([Observed period],[At least one],[Positive],[Answers],[In 13],[In 125]),
  (([Steps 1–100],[15],[13],[172],[169],[3]),
   ([Steps 101–200],[15],[13],[209],[203],[6]),
   ([Steps 201–300],[14],[12],[137],[135],[2]),
   ([All 300 steps],[18],[17],[518],[507],[11]),
   ([W, shown only],[7],[3],[20],[20],[0]),
   ([S, strict only],[14],[14],[145],[143],[2]),
   ([R, uniform replay],[16],[16],[182],[179],[3]),
   ([T, targeted replay],[13],[13],[200],[200],[0])),
), caption:[#term[Historical and subsequent successes on the copied questions.] The first two columns count questions with a pass and with a pass receiving positive advantage. The other columns count passing answers in the full cohort and in its two strata, defined by whether the actual archive has a passing entry on either display. Each 100-step row has 4,416 draws.]) <tab-observed>

The 13 questions with a passing entry already account for 372 of the 381 passes *before* the archive window. On the other 125, only five questions have any pass in 12,000 attempts over the first 300 steps. In S and R the two and three later passes all receive positive advantage. None of these questions passes at greedy decoding. Across the 138, S has ten questions with both a later sampled pass and a greedy pass, four with a sampled pass alone and one with a greedy pass alone. Passing greedy source matches a replay target on two questions each in R and T.

#heading(level:2,numbering:none)[Does the boundary depend on generated tests?]

#figure(gridtable((1fr,auto,auto,auto,auto,auto,auto,auto),
  ([Small inputs together with],[Stored],[Recent],[Past],[S],[R],[T],[Union]),
  (([The two training examples],[18],[21],[28],[13],[14],[12],[15]),
   ([All public examples],[16],[18],[24],[12],[12],[11],[13]),
   ([The original suite],[13],[14],[18],[11],[9],[9],[11]),
   ([The expanded suite],[10],[11],[16],[7],[6],[5],[8])),
),caption:[#term[Questions reached under the same standard for the history and the greedy answer.] Stored uses the frozen archive. Recent searches its full window and Past searches all 300 steps. Union counts questions reached by at least one of S, R and T on either display. Each union lies inside its respective Stored set.]) <tab-history-sensitivity>

The identity of the successes does depend on the tests. Dropping the ten generated inputs lets R or T reach one question missed by S, as does adding the larger upstream tests. Requiring successes on *both* displays also changes the comparison. On the original suite with small inputs, R or T reach three questions on both displays where S falls short. Two independent executions of 2,581 distinct question–program pairs, including the 18 uncertain initial questions, agree on every test. This agreement checks reproducibility of grading. It cannot rule out invalid cases or certify an algorithm.

#import "style.typ": *
#appendix("recover-scale") <app-recover-scale>

Do the apparent recoveries survive inputs large enough to expose expensive algorithms? For the 138 copied questions we lock all 1,340 records that passed the original suite and hand-written small inputs. We include the archive, all online samples in the first 300 steps and seven continuations, and the paired greedy answers. The records contain 761 distinct question–source pairs on 21 questions. The other 117 questions have no qualifying answer and remain in the denominator.

For those 21 questions we construct 388 inputs before retrieving the source programs again. We remove 58 matches to earlier inputs after normalizing whitespace. Each question gains at least five checks. The new tests include long strings, dense graphs, small finite domains and structured limiting cases. Reference programs pass all 388 twice. We had already inspected some model programs. This retrospective exercise cannot supply independent test performance.

#figure(gridtable((1fr,auto,auto,auto,auto,auto,auto,auto),
  ([Checks required],[Stored],[Recent],[Past],[S],[R],[T],[Union]),
  (([Original suite and small inputs],[13],[14],[18],[11],[9],[9],[11]),
   ([Also require scale checks],[5],[6],[10],[3],[3],[2],[4]),
   ([Omit four large knapsack cases],[5],[6],[10],[4],[3],[3],[4]),
   ([Scale and upstream checks],[5],[6],[9],[3],[3],[2],[4]),
   ([Scale, require both displays],[3],[4],[6],[2],[3],[2],[3])),
),caption:[#term[The same 138 questions under stricter execution checks.] The first four rows require at least one display. Each row adds to the first. Columns follow #app("history"). The dataset renders a power as 1015. The #link("https://judge.u-aizu.ac.jp/onlinejudge/description.jsp?id=DPL_1_H&lang=en")[original knapsack task] gives $10^15$. Row three omits cases relying on that reading.]) <tab-recover-scale>

#heading(level:2,numbering:none)[Execution limits account for most exclusions]

All 278 passing programs pass again. Of the 483 failures, 211 time out, 207 have execution errors, 62 have both, and just three return an incorrect value. On 11 programs a case changes status between the two rounds of 13,449 executions. No program changes its overall verdict. A timeout leaves the eventual answer unknown.

We rerun *all 63* distinct stored and greedy programs that qualified, including programs that passed. At 2 CPU seconds, 4 wall seconds and 512 MiB the 1,204 executions include 64 timeouts, 70 reported memory errors, 30 value errors and one wrong answer. At 8 CPU seconds, 16 wall seconds and 2 GiB, exactly the same 22 programs pass every case twice. All 277 control executions pass at each budget.

#heading(level:2,numbering:none)[A passing archive entry need not reach the update]

The four questions reached by S, R or T all have a passing entry. Of their seven distinct successful displays, five have one for that exact prompt. Only the opposite displays qualify for one knapsack prompt in R and one water-pricing prompt in S. None of the passing greedy programs exactly matches a passing stored program on its question.

Among T's 47 priority slots on the 138 questions, two survive the scale checks. Both concern a rotation problem that T then fails on both displays. Across *all* slots on the cohort, R and T deliver three and four surviving programs respectively, with multiplicity. Only one of R's recipient questions and none of T's pass at greedy decoding. This is a record of exposure. It cannot identify which updates caused any particular answer.

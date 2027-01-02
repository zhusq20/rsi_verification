#import "style.typ": *
#appendix("current") <app-current>

#heading(level:2,numbering:none)[Small cases outside the archive]

We added 2,565 inputs for the 174 training questions absent from the archive. Together with #apps("validity", "screen"), this gives 5,813 new inputs across 399 questions. All exclude normalized inputs in the original suite. Of these, 327 overlap the expanded upstream set. The 400 answer functions reproduce 1,075 of 1,172 public examples, including at least one per question. The remaining examples were outside the implemented scope, too expensive or damaged. We use explicit output predicates for three tasks with multiple valid outputs and restrict a fourth to cases with unique answers. These checks cannot expose every flaw.

One task has only eight valid inputs, all in the original suite. The 800-prompt descriptive analysis reuses its eight inputs and also reports a sensitivity analysis excluding that task. The group comparison uses only the other 399 questions. A broader screen removes 28 questions with known or suspected problems, including damaged examples, ambiguous statements, nonunique answers, a tolerance issue and generated inputs outside the domain. On the remaining 372 questions the change in mean $D$ for S on small cases is +0.01283 (+0.00934 to +0.01656).

#heading(level:2,numbering:none)[What a second test rewards on identical samples]

#figure(gridtable((1fr,auto,auto,auto,auto,auto,auto),
  ([Group and rule],[Groups],[Aligned],[Tied],[Reversed],[Preferred],[Other]),
  (([Added, both tests],[227],[85],[142],[0],[175/463],[6/445]),
   ([Removed, shown],[519],[8],[507],[4],[16/1,200],[6/876]),
   ([Reordered, shown],[96],[32],[61],[3],[50/273],[4/111]),
   ([Reordered, both],[96],[35],[61],[0],[49/135],[5/249]),
   ([Unchanged, either],[170],[90],[80],[0],[211/380],[6/300])),
),caption:[#term[Ten-test performance on the S trajectory.] Preferred and Other give pass counts over responses with positive and negative advantages. Tied means equal pass fractions. Only groups active under the listed rule appear. Two rows describe the same 96 groups.]) <tab-audit-comparison>

Requiring both the ten extra tests and all constructed cases gives an especially clear distinction. In the added groups, 140 of 463 positively ranked answers pass versus zero of 445 negatively ranked ones. This aligns 71 groups, leaves 156 equal and reverses none. In the removed groups, *all 2,076 answers fail*. In the 905 stalled groups we observe 901 with four failures and four with four passes. Both outcomes leave these groups tied.

On S, added comparisons contribute +0.00957 to the change in mean $D$, removed ones −0.00040 and reordered ones +0.00221. On the small cases, 86 additions align. Of the 1,200 answers losing positive advantage, 15 pass the small cases. The 905 stalled groups give four passes on 13 visits and four failures on 892.

For 3,200 groups per run, the change in mean $D$ on the ten tests is +0.01697 for the original A continuation, +0.01138 for S, +0.01110 for R and +0.01088 for T. These values describe the ranking of programs the model has already produced. The archived-program loss is absent from the calculation, and the distribution of generated programs differs by arm.

#heading(level:2,numbering:none)[Repeated execution]

Including the matched-reset W, U and M runs gives seven logged trajectories. Their 89,600 responses yield 58,663 distinct valid question–source pairs. Each pass executes 139,501 generated and 43,709 remaining public cases. An initial small-case audit uses 45,745 executions. A broader audit repeats that subset within 192,102 small-case executions. We reuse identical source per question within each audit. Some runtime errors and timeouts differ between passes. All group-level binary results agree. On W, U and M respectively, mean $D$ increases by 0.01636, 0.01373 and 0.01381 on the ten tests, and by 0.01699, 0.01427 and 0.01566 on the small cases.

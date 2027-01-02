#import "style.typ": *
= What happened on the questions the model copied?

The reward pattern $F$ includes ordinary errors. If the model demonstrably copies the displayed answer on a training question, can its own history supply a solution?

== Following the same questions from step 300

At step 300 we confirm copying on *138 of 400 training questions*. We count a question as reached if a greedy answer to either display passes every public example, the ten original additional tests and small inputs constructed from the statement. None of the 138 has a passing greedy answer at the start.

The archive has no entry on 96 questions. For 29, its programs fail the checks. Just *13 of 138* have a passing entry. Searching every joint pass from steps 201–300 would reach only 14. T assigns 47 of its 75 priority slots to the 138. Six slots deliver a passing program, on five questions.

#figure(gridtable((1fr,auto,auto,auto,auto,auto),
  ([Treatment],[Still copies],[Other failures],[Invalid],[One pass],[Two passes]),
  (([W, display only],[131],[5],[1],[1],[0]),
   ([S, strict only],[59],[58],[10],[4],[7]),
   ([R, uniform replay],[50],[52],[27],[0],[9]),
   ([T, targeted replay],[46],[57],[26],[2],[7])),
),caption:[#term[Outcomes on the 138 training questions with confirmed copying at step 300.] The first three columns partition questions with no pass. Other failures have two compilable programs without confirmed copying. Invalid includes truncation. The last two columns count exactly one or both versions passing.]) <tab-group-recovery>

On 73 questions W still copies and S no longer meets the criterion. Of these, S passes at least one version on just ten. Nine have an invalid answer. The other 54 yield two compilable programs that fail the checks (#app("tracked")).

S reaches 11 questions, including the same nine reached by R and T. *All 11 belong to the 13 with a passing entry.* Those 13 already account for 372 of 381 passing samples before the archive window (#app("history")).

Larger inputs reduce the stored set to five questions. S, R and T now reach three, three and two, for four distinct questions within those five. Just two of the 47 priority slots deliver a program that passes these checks. Both concern a question T still fails. Quadrupling time and memory limits leaves these counts unchanged (#app("recover-scale")).

#term[Back to Alice and Borys.] The game is one of the 13. At step 308, W and S each sample the same parity program. It alone passes both examples. All four pass the displayed one, so W assigns it advantage zero and S approximately +1.5. From step 352 on, 0 of 16 answers pass both examples in W and 16 of 16 in S. Neither replay arm ever selects this game. All six final greedy programs in S, R and T implement the correct rule on all 166,650 legal initial positions.

Of 70 training prompts where S alone passes relative to W, 53 have a passing sample in W. On 20, W never gives a passing program positive advantage, yet rescoring those groups could do so. Only four prompts reproduce the game's same-step, same-source pattern (#app("credit")).

== Can more tests or fresh samples fill the gap?

On 269 of the 905 stalled visits in S, some additional input separates the four programs. A stored program passes the original suite and small inputs on 28 visits, including 13 of the 269. That leaves *621 visits with neither source* on 172 questions. Searching all joint passes for the prompt in steps 201–300 leaves all 621 uncovered (#apps("screening", "missing")).

We restore S before each update, draw four more answers and keep the first joint pass. Across three new sampling streams, deleting the example raises original-suite passes from 29 to 51 per 2,715 attempts. All 22 net gains occur where an entry exists (#apps("fresh", "budget")).

On the 621 remaining visits we inspect all 36 additional draws per visit across three prompts and three streams. Just 15 of 22,356 pass the original suite and small inputs. These cover eight visits on four questions. Each of the 15 times out on a further legal input in two independent checks (#app("scale")).

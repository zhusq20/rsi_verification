#import "style.typ": *
#appendix("scale") <app-scale>

The original four answers give no split on any tested input and the archive has no passing answer on 621 visits (#app("missing")). Across the three new streams in #app("fresh"), each visit gets another 36 draws. We inspect every joint pass that clears both the original suite and the small cases, regardless of selection order. Just *15 of 22,356* draws qualify. They occur on eight visits to four questions. Fourteen are first in their group among programs passing the two training examples.

#figure(gridtable((1fr,auto,auto,auto,auto,auto),
  ([Question],[Visits],[Programs],[Expanded],[New inputs],[All new]),
  (([Vacant lots],[3],[8],[0],[6],[0]),
   ([Orders of remainders],[3],[5],[5],[5],[0]),
   ([Median after deletion],[1],[1],[1],[5],[0]),
   ([Distinct divisors],[1],[1],[1],[7],[0])),
),caption:[#term[Hindsight successes from the three fresh streams.] Visits counts occasions with a qualifying draw. Each program has distinct source. Expanded counts programs passing 90 more generated inputs per question. All new counts those passing every new scale check under the same execution limits.]) <tab-rare>

We designed this stress test knowing the questions and earlier scores. We fixed the 23 inputs and their expected outputs before inspecting these generated sources. We checked that no input duplicates a public, original, expanded or constructed input after whitespace normalization. We use the same two CPU seconds, four wall seconds, 512 MiB and 1 MiB output limit as elsewhere. Each program times out on at least one of these inputs in both runs. This demonstrates a failure under the stated budget. It does not imply that the program would print an incorrect value given unlimited time.

#heading(level:2,numbering:none)[Where small tests miss the constraint]

*Orders of remainders.* A sum over every permutation of up to 200 distinct integers is requested. All five programs iterate over the permutations. On one new case the initial value is 37 and every divisor is larger, so every order returns 37. The expected answer is $37 dot 200!$ modulo $10^9+7$. All five time out. More generally, in a permutation of $n$ divisors the largest can matter only when it comes first. Removing it leaves one placement with the initial value reduced and $n-1$ placements with the initial value unchanged. We cross-check this recurrence against exhaustive small examples.

*Median after deletion.* The program copies and sorts the list after each deletion. With 200,000 entries alternating between 17 and 79, removing a 17 makes the median 79 and removing a 79 makes it 17. Sorting once and using ranks suffices.

*The other questions.* We construct planar point sets with conflicts in disjoint pairs or triples. In one set of 6,000 points in 3,000 close pairs, no 3,001 points satisfy the distance constraint. For the divisor task, choosing $j$ distinct positive exponents of one prime requires a total exponent of at least $j(j+1)/2$. We use inputs with known exponents.

Control programs for the constructed families finish correctly in all 46 executions. The controls for lots and divisors exploit the structure of these particular inputs. We also recheck the single qualifying program from the original resampling study. Including that program, the two passes over 1,966 executions each agree exactly.

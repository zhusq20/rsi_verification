#import "style.typ": *
#appendix("validity") <app-validity>

#heading(level:2,numbering:none)[Two programs with different kinds of evidence]

For the game in the introduction, six of ten additional inputs violate the stated domain. We solved the graph of legal positions independently. A state includes both token positions and the player to move. A state with no legal move loses. A predecessor wins if any successor loses and loses if all successors win. No starting states remained undecided. For board sizes 2 through 100 there are 166,650 legal starts, 82,075 won by Alice. We put repeated calls of the archived program's original entry point inside an input loop. All outputs matched. Here the historical solution survives an exhaustive check.

On a different question the archive contains a program that passed both training tests but fails a third public example. Starting with 24, one can divide by three distinct prime powers in sequence, $2,4,3$. The program answers one. These two examples show why a match, a suite pass and a correct algorithm warrant different descriptions.

#heading(level:2,numbering:none)[New inputs grounded in the task statements]

We used all 85 questions with a requested archive entry on fixed A. An AI assistant constructed small instances and answer functions from the statements. These included direct enumeration, graph search and arithmetic. We compared their answers to 244 public examples, at least one per question. The test file was frozen before the new executions. The assistant knew earlier aggregates and the two motivating examples. This exercise is exploratory. A reference implementation can also be wrong.

The 981 inputs exclude the local suites. Thirty also occur in the upstream generated tests. We ran all 538 distinct historical question–program pairs from the 126 requested prompts twice, with identical outcomes on 6,106 executions per pass. The four criteria below apply to the same candidate pool.

#figure(gridtable((1fr,auto,auto,auto,auto),
  ([Tests required],[First / 126],[Any / 126],[First / 363],[Any / 363]),
  (([Original suite],[47],[50],[128],[134]),
   ([Constructed inputs only],[57],[63],[159],[174]),
   ([Public and constructed],[54],[59],[149],[160]),
   ([Original and constructed],[42],[45],[114],[120])),
),caption:[#term[Same-prompt alternatives.] Columns count distinct requested prompts or visits to them. First uses the stored answer. Any counts a success if any joint pass for that prompt in steps 201–300 meets the criterion. It is an upper bound with the benefit of hindsight.]) <tab-legal>

Five stored programs passing the original suite fail a constructed input. Twelve passing the public and constructed inputs fail the original suite. Neither direction proves which test is at fault. On 24 questions with only two public examples, 20 of 38 stored answers pass both suites.

One task has two malformed public grids. Another allows multiple correct colorings, so we use only single-color instances with unique answers. Omitting both removes five visits and leaves all four numerators unchanged in the final two columns. With all questions retained, requiring every additional upstream test lowers the original 128 to 89 and the upper bound of 134 to 99. More automatically generated cases can introduce more invalid inputs.

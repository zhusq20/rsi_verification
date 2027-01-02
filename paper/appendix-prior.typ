#import "style.typ": *
#appendix("prior") <app-prior>

#heading(level:2,numbering:none)[Replaying archived evaluations]

When an intervention stops a model from printing constants, we might expect it to resume solving the problem. This interpretation presupposes that we had evidence of a working solution before copying appeared. We checked that premise on the 25 development questions with a confirmation at step 300. We fixed that list after observing the pilot. For each earlier checkpoint we inspected the complete prompt and both single-example prompts. We count a question once if any corresponding program passes its suite.

#figure(gridtable((1fr,auto,auto,auto,auto),
 ([Checkpoint or set],[Full / 25],[Single / 25],[Any / 25],[Other 52, any]),
 (([Initial model],[0],[0],[0],[17]),
  ([Step 100],[0],[0],[0],[19]),
  ([Step 200],[0],[1],[1],[19]),
  ([Union of these three],[0],[1],[1],[23]),
  ([A at step 300],[0],[0],[0],[18]),
  ([Six early B/D endpoints],[0],[0],[0],[27]),
  ([Three late S/R/T endpoints],[1],[0],[1],[22]),
  ([All 21 archived checkpoints],[1],[1],[2],[29])),
 fs:9.8pt,dy:3.6pt,
),caption:[#term[Distinct questions with an observed pass.] Full uses all displayed examples, Single accepts either single-example prompt and Any accepts any of the three prompts. The final row additionally includes steps 300 and 400 of the original matched run, steps 100 through 400 of the independent run at intervals of 100, and A and E at step 400. Checkpoints share histories.]) <tab-prior>

We reevaluated 4,851 responses, executing 3,302 distinct question–program pairs on the union of their inputs. Across 43,139 executions per run, both runs reproduced every original validity and suite decision. Individual outcomes changed for seven randomized programs on one question and two programs alternating between timeout and runtime error on another. All nine also gave wrong outputs on both runs. Requiring programs from single-example prompts to pass every public example leaves both Any columns unchanged.

A confirmation at step 300 excludes passing either single-example suite there by definition. The 52 other questions do not control for difficulty. Only one of the 25 questions has even one observed pass on the three ancestral checkpoints. The other 24 may still admit correct samples.

#heading(level:2,numbering:none)[A recurrence that survives a failed test]

The one earlier success asks for the sum of greatest common divisors over all length-$N$ sequences of integers from 1 to $K$, modulo $10^9 + 7$. At step 200 one single-example program counts sequences with each exact divisor $d$ by subtracting those with larger multiples, in descending order.
$ c_d = floor(K/d)^N - sum_(j=2)^(floor(K/d)) c_(j d), quad "answer" = sum_(d=1)^K d c_d. $
At step 300 the two answers track the displayed constants. The full-prompt program from R at step 400 uses the recurrence again, but forms the entire integer power before taking a remainder. It times out on three of 13 inputs. Two exceed the task bounds. The public case $N=K=100000$ is valid and sufficient to fail it.

Both the step-200 and R programs pass 29 additional small cases checked by exhaustive enumeration. Changing just the power to Python's three-argument modular `pow` makes R pass all 42 checks, twice. This edit diagnoses an efficiency failure. It earns no evaluation credit. The only other question ever counted in the 25 is the insertion example in Section 4, whose apparent pass conceals an incorrect program. These cases show why a failed test alone cannot diagnose lost knowledge.

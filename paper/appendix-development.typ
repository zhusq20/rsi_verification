#import "style.typ": *
#appendix("development") <app-development>

#heading(level:2,numbering:none)[Check the same programs under more than one test source]

We reran the four late checkpoints' original evaluations on both panels. All recorded pass decisions agreed. For the expanded suite we ran 18,564 additional tests on 409 distinct question–program pairs, twice with identical outcomes. We also constructed small inputs using the task statements, without consulting reference solutions. We selected every question with at least one full-suite pass by A at step 300, S/R/T, or any of the six earlier B/D endpoints. This assessment conditions on a pass. It cannot estimate how often the original suite rejected a correct answer.

On the original panel this gives 67 questions and 727 inputs, with 127 public examples used to check the answer functions. On the supplement it gives 68 questions and 829 inputs, with 86 public checks. One supplemental question has all twelve legal inputs in the original tests. Its score stays unchanged. Of the new inputs, 36 and 15 also occur in the expanded suite, respectively. We froze the files separately by panel. We knew earlier aggregates and specific counterexamples. All 5,866 executions on the constructed inputs agreed across two runs.

#figure(gridtable((1fr,auto,auto,auto,auto,auto,auto),
  ([Checks required],[A],[S],[R],[T],[B, three seeds],[D, three seeds]),
  (([Original / 214],[38],[46],[44],[43],[134 / 642],[141 / 642]),
   ([With constructed],[37],[40],[41],[39],[122 / 642],[130 / 642]),
   ([With upstream],[36],[39],[38],[38],[118 / 642],[127 / 642]),
   ([With both],[35],[36],[37],[37],[116 / 642],[121 / 642]),
   ([Supplement / 256],[40],[40],[41],[42],[122 / 768],[122 / 768]),
   ([With constructed],[40],[40],[41],[42],[117 / 768],[121 / 768]),
   ([With upstream],[38],[37],[38],[37],[113 / 768],[114 / 768]),
   ([With both],[38],[37],[38],[37],[111 / 768],[114 / 768])),
  fs:9.6pt,dy:3.5pt,
),caption:[#term[Full-prompt passes by criterion.] Within each panel the three added criteria each include the original suite. Early columns sum over question–seed observations. They use a different branching time.]) <tab-dev-checks>

On the original panel, the constructed tests expose wrong outputs in 1, 5, 2 and 4 passes for A, S, R and T. One further pass each for S and R times out. Excluding the two known counterexample questions changes neither the 39 versus 41 comparison nor the 37 versus 37 comparison. On the supplement, 256 distinct programs produce six failures, all among earlier B/D answers.

#heading(level:2,numbering:none)[Can a lookup table pass?]

On 18 original and 7 supplemental questions, all required outputs already occur among the public examples. This includes tasks with naturally small answer spaces. A rule that returns an exact example's answer, otherwise the first example with a matching first input field or the first example by default, passes 5 and 2 questions. All seven still pass the expanded suites. On the insertion task, even 102 distinct inputs use only two combinations of insertion count and string length. Each occurs 51 times.

Private inputs alone yield 9/26 for both R and T on the first panel, and 10/44 versus 14/44 on the supplement. All four discordant supplemental questions favor T (exact $p=0.125$). This small subset is one of several exploratory checks. The complete suite remains the designated measure.

#import "style.typ": *
#appendix("tracked") <app-tracked>

The 77-question behavior panel can reveal transfer, but none of those questions is eligible for replay. To inspect the questions the archive can reach, we run the same two-display check on the greedy programs from the 400 training questions (#app("probes")). This analysis was added after the replay pilot and the single-display summaries. We fix the cohort at step 300 and retain it across continuations.

#heading(level:2,numbering:none)[How we determined which questions to follow]

The paired screen requires each program to pass its display, fail the other and fail on an additional input. Of 1,600 question–checkpoint pairs in A, S, R and T, 395 distinct candidates remain after screening and deduplicating the statement, examples, source pair and tests. We mask checkpoint, question ID and training history. Direct terminal prints can be tested automatically. For other candidates we enumerate matching literal sites and review the code, including whether a condition encodes a general boundary case. An AI assistant performed this review. There was no independent human adjudication.

For a fixed output we require a repeatable wrong answer matching the display on the alternative and another input. Replacing the output with a marker must change both display tests as predicted. For a display-specific branch we instead require the marker only on the displayed input and a wrong answer there when the branch is disabled. Some loops, assembled outputs and cases with runtime errors resist these checks. The review confirms 308 distinct pairs, excludes 26 and leaves 61 unresolved. Identical candidates reuse their decision. #app("data") details the limits of this procedure.

#figure(gridtable((1fr,auto,auto,auto,auto,auto,auto),
  ([Model],[Screen],[Confirmed],[Unclear],[Direct],[New / 262],[Both pass]),
  (([A, step 300],[162],[138],[18],[117],[–],[99]),
   ([S, strict],[86],[66],[16],[12],[7],[114]),
   ([R, uniform],[75],[54],[11],[31],[4],[115]),
   ([T, targeted],[72],[50],[16],[34],[4],[117])),
),caption:[#term[Both displays on 400 training questions.] Direct requires two confirmed terminal literal outputs. New counts confirmations outside the 138 initial questions. Both pass requires the original suite and hand-constructed cases on each prompt.]) <tab-track>

Within the 138, T has four fewer confirmations than R (−2.90 points, paired interval −10.87 to +5.80). Both have 27 questions with an invalid answer, against 10 for S. In T, one of those 27 passes on the other display. At least one version passes the original suite on 12, 10 and 10 questions for S, R and T. The small inputs reduce these counts to 11, 9 and 9. The two replay arms succeed on exactly the same questions by this last criterion. On two of them only R passes both versions.

#heading(level:2,numbering:none)[Sensitivity to labels and test quality]

Restricting the initial cohort to 117 pairs confirmed by direct prints leaves nine with a passing stored answer. S, R and T pass at least one display on 7, 6 and 6. Including all 18 uncertain initial cases enlarges the cohort to 156 without increasing the number reached by any of these models. Removing 8 questions flagged for possible test or statement problems leaves 130 with the same 13 passing histories. All counts refer to the observed checkpoints and finite tests. Grouping by the starting answers can induce regression to the mean.

#heading(level:2,numbering:none)[What replaces copying when the reward changes?]

For W, U and M we check 523 distinct candidate pairs. We confirm 449, exclude 33 and leave 41 unresolved. Of the 138 initially confirmed questions, W, U, M and S retain 131, 114, 97 and 59. The paired S minus W difference is −52.17 points (−60.87 to −43.48), with 73 losses of confirmation and one gain. On these 73 questions S passes on both versions for seven and one version for three. Nine have invalid responses. Of the 54 remaining pairs, 39 finish every test on both versions and 15 incur an execution error or timeout. In 51 of the 54, each version returns a wrong answer on some input. Nine pairs have unresolved copying labels. The 73 are selected using outcomes in two arms, so these counts describe the joint outcomes.

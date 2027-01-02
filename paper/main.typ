#import "style.typ": *
#show: typeset

#title-block()
#abstract[
  A stricter verifier can expose a shortcut yet leave all sampled answers tied at zero. Where can a better answer come from? We study a code model that learns to copy example outputs on CodeContests. Requiring a second example reduces confirmed copying from 39 to 13 of 77 development questions in a matched continuation. To supply an alternative when all four candidates fail, we retrieve the model’s earlier successes and add their supervised loss. On 138 training questions with confirmed copying, only 13 have a stored program that passes the original suite and additional small inputs. Strict training alone later passes on 11 questions, including all nine reached by either replay policy. With larger inputs the three policies jointly reach only four questions. All four already had a passing entry. Replayed code recurs more often, including incorrect code. On 214 development questions, targeted and uniform replay pass 43 and 44 in a paired pilot (difference −0.47 percentage points, 95% interval −4.21 to +3.27). We find evidence of imitation and no clear transfer gain.
]

= What can a stronger verifier teach? <main-opening>

At step 222, a model writes a program for a two-player game. Alice and Borys each move a piece one square at a time without crossing. Whoever cannot move loses. The displayed board has five squares and pieces on squares two and four. The program uses the parity of the distance to predict Alice. It also predicts Borys on a two-square board where Alice cannot move. At step 352 the same prompt draws four programs that simply print Alice.

Scoring the displayed example produces four ones. Requiring both examples produces four zeros. Group relative policy optimization (GRPO) @grpo centers rewards within each prompt, so both rules give this group zero weight in the policy gradient. A new test can expose the mistake. Where does the model get a better answer to learn from?

#chart("motivation", "Effects of two scoring policies and a game in which four programs have identical scores.", [
  #term[The gap between suppressing a shortcut and learning an alternative.] Left, requiring both examples to pass versus withdrawing the reward only when all four programs fail the pair. Three paired continuations from step 200 to 400. Bars give 95% intervals by question. Right, a separate shown-only run. The historical program passes both examples while all four current programs agree only with the displayed answer.
]) <fig-motivation>

The historical answer suggests a repair. Retrieve an earlier success and add its supervised loss to the GRPO update. Past successes, however, were selected by a small test suite. If the same problems that exhaust the present policy also fooled the verifier in the past, the archive may be least trustworthy exactly where it is needed.

#pagebreak()
#include "design.typ"
#pagebreak()
#include "method.typ"
#pagebreak()
#include "endpoints.typ"
#pagebreak()
#include "scoring.typ"
#pagebreak()
#include "availability.typ"
#pagebreak()
#include "online.typ"
#pagebreak()
#include "mechanism.typ"
#pagebreak()
#include "recovery.typ"
#pagebreak()
#include "discussion.typ"
#pagebreak()
#include "appendix-guide.typ"
#pagebreak()
#include "appendix-data.typ"
#pagebreak()
#include "appendix-training.typ"
#pagebreak()
#include "appendix-validity.typ"
#pagebreak()
#include "appendix-development.typ"
#pagebreak()
#include "appendix-prior.typ"
#pagebreak()
#include "appendix-display.typ"
#pagebreak()
#include "appendix-controls.typ"
#pagebreak()
#include "appendix-scoring.typ"
#pagebreak()
#include "appendix-partial.typ"
#pagebreak()
#include "appendix-credit.typ"
#pagebreak()
#include "appendix-codeforces.typ"
#pagebreak()
#include "appendix-direction.typ"
#pagebreak()
#include "appendix-score-step.typ"
#pagebreak()
#include "appendix-archive.typ"
#pagebreak()
#include "appendix-screen.typ"
#pagebreak()
#include "appendix-screening.typ"
#pagebreak()
#include "appendix-incremental.typ"
#pagebreak()
#include "appendix-local.typ"
#pagebreak()
#include "appendix-exposure.typ"
#pagebreak()
#include "appendix-reuse.typ"
#pagebreak()
#include "appendix-probes.typ"
#pagebreak()
#include "appendix-tracked.typ"
#pagebreak()
#include "appendix-history.typ"
#pagebreak()
#include "appendix-recover-scale.typ"
#pagebreak()
#include "appendix-sampling.typ"
#pagebreak()
#include "appendix-fresh.typ"
#pagebreak()
#include "appendix-missing.typ"
#pagebreak()
#include "appendix-scale.typ"
#pagebreak()
#include "appendix-budget.typ"
#pagebreak()
#block(breakable:true)[
  #set text(size: 10.3pt)
  #set par(leading: 0.45em,spacing:0.66em)
  #bibliography("references.bib", style: "ieee", title: [References])
]

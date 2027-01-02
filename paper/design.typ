#import "style.typ": *
= From a predictable reward to a missing comparison

We fine-tune Qwen3-1.7B @qwen to generate Python programs with the thinking template disabled. We use the CURE release @cure of CodeContests @alphacode. For each of 400 training questions we select two public examples with different outputs. A prompt consists of the problem statement and one displayed example. The other is hidden on this visit. Each update draws four answers per question for 32 questions. Every 100 steps each display appears four times per question. This repetition makes it possible to retrieve a program for exactly the same prompt.

== Distinguishing copying from an ordinary error

On 77 questions outside training we show one example, decode greedily, then repeat with the other example in a separate prompt. Each version must pass the displayed input, fail the alternative and fail at least one additional input. We count a question only when inspection and execution checks also establish a fixed answer that follows the displayed output in both versions. A bug can produce the same pass–fail pattern. We require evidence from the code before counting a case. #app("data") details the adjudication.

For ability we restore the complete statement with all public examples. One greedy program must pass every public and additional test. Invalid and truncated answers fail. The 77 questions are part of the original 214. We keep a second panel of 256 questions separate. We call both development sets because they have informed this research.

== How a shortcut forms and what survives stricter scoring

In an initial experiment, the displayed example always determines reward in one arm. In the other, all four display and reward combinations occur equally often per question. Both arms score each example 16 times over 400 steps. Confirmed copying appears on 61 versus 7 of the 77 questions. This single-seed contrast motivates intervening after the shortcut has appeared.

#figure(gridtable((1fr,auto,auto,auto,auto),
    ([Scoring policy from step 200], [Copied / 77], [Kept / 6], [New / 71], [Pass / 214]),
    (([Displayed example (A)], [36], [6], [30], [36]),
     [Rescore full-credit ties (E)], [24], [6], [18], [40],
     [Withdraw if no joint pass (B)], [14], [6], [8], [45],
     [Require both examples (D)], [3], [2], [1], [45]),
  ), caption: [#term[Behavior and ability at step 400.] First continuation seed, shared checkpoint with six confirmed questions. Kept and new partition the confirmed outcomes. E requires both tests only when all four programs pass the displayed example. B gives the whole group zero if no program passes both. Otherwise E and B use the displayed test.]) <tab-early>

B and D were then compared across three paired continuations including the initial seed. B has 36 confirmations in 231 question–seed pairs, D has 12. Among the six already confirmed questions, 15 of 18 remain confirmed under B and 8 under D. Among the remaining 71, new confirmations fall from 21 to 4. The mean difference in full-suite passes is +1.09 percentage points on the original panel and zero on the supplement, with 28 wins exclusive to each policy there. A difference of zero leaves uncertainty about which policy transfers better (@fig-motivation).

The distinction matters on individual questions. Across seeds there are 26 question–seed pairs with confirmed copying only under B. Of D's 52 answers on the two displayed versions, one passes its available tests. That program sorts two arrays to check a matching constraint and ignores the limit on swaps. With two elements the allowance is zero. On arrays $(2, 1)$ and $(1, 2)$ it incorrectly accepts the match. We verified this counterexample by running the program. The published counts retain the original score.

These comparisons start at step 200, when copying is still rare. They combine prevention with changes to an existing behavior. We therefore start the replay experiment 100 steps later, when the displayed-only model already has 25 confirmed questions.

#import "style.typ": *
#appendix("reuse") <app-reuse>

#heading(level:2,numbering:none)[A small counterexample to a replayed answer]

The task asks for the longest substring with two nonoverlapping occurrences. The program archived at step 209 iterates over starts $i < j$, trying only length $j-i$. It recognizes adjacent repeats and misses separated ones. It passes both training examples. The string `xy` has no repeat, and `ababa` contains two adjacent copies of `ab`. A third public example, `strangeorange`, contains two copies of `range` separated by the letter `o`. The program reports zero instead of five. Even `aba` suffices to expose the error.

Both R and T draw this entry in the same uniform slot at step 301. At step 400, both models reproduce the exact archived source under *both* displays. On the original display, A300 and S produce other programs. We enumerate all 1,020 strings over two letters of lengths two through nine. Using two independent calculations of the longest admissible repeat, we find 280 failures for the archived code and none for those A300 and S programs. We repeat all executions. Another stored program for the other display passes all 1,020 and enters R at step 388. This example cannot isolate which update caused a later answer.

We chose the earliest R selection meeting three post hoc criteria. The program reappeared verbatim at the corresponding greedy prompt, gave a wrong answer on at least one small input outside the broad risk screen, and S passed both suites. Three prompts met these criteria. Of the 20 selected entries reproduced by R and failing at least one suite, 11 gave a wrong answer on a small case, two had execution failures on small cases and seven passed the small inputs.

#heading(level:2,numbering:none)[How display-specific is the association?]

#figure(gridtable((1fr,auto,auto,auto),
  ([Greedy comparison],[Own display],[Other display],[Difference]),
  (([All 420 stored entries],[+23.21],[+16.68],[+6.52]),
   ([328 with different sources],[+22.52],[+17.57],[+4.95]),
   ([70 paired questions],[+34.29],[+21.43],[+12.86])),
),caption:[#term[Exact reuse of the same source after changing the example.] Values in percentage points compare R minus S by whether the stored prompt was selected. The second row requires two entries with different sources. The last row is the paired contrast for the subset with exactly one entry selected.]) <tab-cross>

In the paired subset the cross-display contrast is +21.43 points (+10.00 to +32.86). For each selected program we ask whether the *opposite* display elicits that program. This association can span both versions of the same problem. It gives no evidence of reuse on a different problem. We designed the check after observing the example above.

Matching every answer token, including the stop, reproduces the greedy source indicator for A, S and R. Matching parsed Python trees, which ignores comments and formatting, gives +18.00 points (+8.86 to +27.22) on the original display, and +13.06 (+7.25 to +19.52) for the earlier-slot analysis during training. Syntax-tree identity alone does not establish functional equivalence.

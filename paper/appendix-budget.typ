#import "style.typ": *
#appendix("budget") <app-budget>

At each of the 905 stalled visits on S, we pool the 12 new Repeat draws from #app("fresh"). All use the same prompt and model before the update. We keep duplicates and invalid draws. A pass requires the original suite and the small constructed inputs.

#heading(level:2,numbering:none)[How many passes can the two sources supply?]

The stored program passes at 28 visits. In the new pool, 87 visits have at least one joint pass, but just 22 have a program clearing the further checks. Fourteen of the 22 already have a passing archive entry. Even with hindsight, adding all twelve answers increases coverage from 28 to 36 visits, out of 905. The eight additions span five questions. Four of these visits are on two questions where the programs fail at scale (#app("scale")).

Draw $k$ answers without replacement in random order. Let $b$ of 12 pass both examples and $c$ of those pass the audit. The probability of seeing at least one of $x$ given answers is
$ H_k(x) = 1 - binom(12 - x, k) / binom(12,k). $
The probability of a candidate is $H_k(b)$. Conditional on a candidate, the first is equally likely to be any of the $b$ answers. Its unconditional pass probability is $H_k(b)c/b$, taken as zero for $b=0$. With hindsight we reach $H_k(c)$.

#figure(gridtable((1fr,auto,auto,auto,auto,auto,auto),
  ([New draws],[Joint],[First],[Any],[New],[Archive first],[Draw first]),
  (([4],[41.79],[9.43],[9.56],[3.15],[28.67],[29.94]),
   ([12],[87.00],[20.83],[22.00],[8.00],[30.00],[32.83])),
),caption:[#term[Expected counts over the same 905 visits.] Joint counts visits with any two-example success. First and Any count audited passes among the first such success and among any new draws. New excludes visits where the stored program passes. The last two columns use the other source only if the preferred source has no joint pass.]) <tab-budget>

For four draws, the first candidate differs from retrieval by −2.05 points (−4.11 to −0.45). For twelve the difference is −0.79 (−2.58 to +0.72). The intervals resample questions with all their visits and hold the pools fixed. The table averages over permutations. The original stream order in #app("fresh") is one such order.

#heading(level:2,numbering:none)[Can new answers generate a useful comparison on their own?]

The new group must contain both a program passing the audit and a two-example failure to give a passing answer positive advantage. From the probability of finding a pass, subtract that of finding one in a group where all $k$ answers receive full reward. This gives
$ H_k(c) - (binom(b,k) - binom(b-c,k)) / binom(12,k). $
Summing over visits gives 9.55 for four new draws and 22 for twelve. In these pools almost every opportunity with an audited pass also has a comparison. The limiting event is generating that pass.

#heading(level:2,numbering:none)[Two matches per batch]

Apply the same two-slot lottery as in #app("screening") with one ticket per eligible visit, ignoring the random fill. Retrieval alone has 100 matched slots and 19.77 expected passing matches. Adding twelve draws when there is no entry gives 117 matches. It adds two passing matches on previously uncovered prompts and displaces 1.50 on covered prompts, for a total of 20.27. Reversing the order of the sources leaves eligibility unchanged. It gains 4.90 and loses 1.43 passing matches, yielding 23.73.

These offline rules differ in generation cost. None of the new draws entered training.

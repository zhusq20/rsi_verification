#import "style.typ": *
#appendix("probes") <app-probes>

A program from the archive could help on the question it came from even if other questions show little change. To check this possibility, we generate one greedy answer to *each* of the 800 training prompts at the start and end of the pilot. Each answer must handle the other example, all remaining public examples and ten additional tests as well as the example shown. We also test small inputs constructed from the statements (#app("current")).

We fix the strata before comparing the models. A prompt is “requested” if it has a stored answer and the original A continuation encounters $F$ for that prompt at least once. This choice keeps the same 126 prompts in each row comparison. Conditioning on which prompts T actually replayed would let the treatment change the comparison set.

#figure(gridtable((1fr,auto,auto,auto,auto,auto),
  ([Criterion and prompt subset],[Count],[A, step 300],[S],[R],[T]),
  (([Both training examples],[800],[283],[383],[372],[363]),
   ([Original suite],[800],[221],[256],[246],[250]),
   ([Original and small inputs],[800],[215],[244],[236],[239]),
   ([#h(7pt)Requested],[126],[7],[30],[29],[28]),
   ([#h(7pt)Other archived],[294],[208],[211],[205],[207]),
   ([#h(7pt)No matching program],[380],[0],[3],[2],[4]),
   ([Both displays pass both suites],[400],[99],[114],[115],[117])),
),caption:[#term[Greedy performance after training on the same questions.] The indented rows partition the third row. The last row counts questions, requiring separate successes under each display. A, S, R and T all see exactly one example per generation.]) <tab-probes>

T exceeds R by four original-suite passes (+0.50 points, −1.00 to +2.00). Requiring the small inputs too gives +0.38 points (−1.00 to +1.88) overall and −0.79 (−6.20 to +4.48) on requested prompts. Exact copies of the archived source appear 113 times in R and 86 in T, versus 50 in S. The reuse of code and its reliability give different rankings.

#heading(level:2,numbering:none)[Is the historical answer informative about the prompt?]

The gain from A to S on the 126 requested prompts is concentrated in a small subset. For 54 prompts the stored program passes all public examples and small inputs. Of these, 7 greedy answers pass the original suite and small inputs at the start and 30 after strict training alone. Of the remaining 72, zero pass at either point. R and T have 28 passes each in the first subset and one and zero in the second.

These subsets contain entirely different questions. We therefore compare displays of the *same* question across the whole archive. Only 11 of 194 questions with two entries have one historical program passing the public and small checks and one failing. On these 11 questions S passes both suites on five prompts in each direction (difference 0 points, −36.36 to +36.36). Fourteen questions have discordant historical suite results. On these, S passes both suites four times on the historically passing side and seven on the failing side. The archive strongly separates questions here, while evidence about a particular display within a question is sparse.

#heading(level:2,numbering:none)[The same split without replay]

Across the 420 prompts with a stored answer, W, U, M and S pass the original suite on 188, 220, 240 and 253. On the 380 without one, they pass on just 3, 3, 2 and 3. Adding small inputs leaves 185, 213, 232 and 241 passes in the archive stratum and preserves the other counts. The gains on the two archived strata differ. On requested prompts the stricter endpoint rises from 5 in W to 30 in S. On other archived prompts it rises from 180 to 211. None of these four models reads the archive.

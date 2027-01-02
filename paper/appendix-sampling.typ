#import "style.typ": *
#appendix("sampling") <app-sampling>

Suppose no history is available. The model might still produce a useful answer if given another chance, particularly if we remove the cue to copy. We reconstruct all S states a second time. At each of the 905 visits satisfying $F$, we generate four more answers with the same prompt (Repeat) and four with the entire example removed (Omit). Both conditions use identical new seed indices. We retain the original task description and instruction. We alternate which condition runs first. None of these answers enters an update.

We select the first new program passing both training examples in generation order. An empty selection counts as failure. We freeze these choices before running the rest of the tests. Checking every joint pass separately also gives an upper bound for a selector with hindsight.

#figure(gridtable((1fr,auto,auto,auto,auto,auto),
  ([Source],[Both],[First],[Any],[Expanded],[No history]),
  (([Stored program],[127],[31],[31],[23],[–]),
   ([Repeat, four new draws],[40],[7],[8],[6],[0]),
   ([Omit, four new draws],[42],[16],[17],[10],[1])),
),caption:[#term[Success per 905 stalled visits on S.] Both counts visits with at least one candidate. First and Any count visits with a pass on the original suite. Expanded checks the first candidate against the expanded suite as well. The last column restricts First to 778 visits without an archive match. Looking up the stored program requires no extra generations.]) <tab-fresh>

Omit gains eleven visits and loses two relative to Repeat. The difference in the first candidate's pass rate is *+0.99 percentage points* (95% interval +0.12 to +2.04, clustered over 213 questions). On the expanded suite it is +0.44 points (−0.33 to +1.39). The number of visits yielding any joint pass changes little. The additional suite passes concentrate on prompts with a stored answer. Where history is absent, one of 778 visits gains a pass, and this program fails the expanded suite.

#heading(level:2,numbering:none)[A change in the generated answers]

Of 3,620 new answers in each condition, 1,929 under Repeat and 263 under Omit end with a literal print matching the original shown output, pass that input and fail the other. The latter matches can occur even with no example in the prompt. Invalid responses rise from 19 to 52, including 3 versus 37 cutoffs. Removing the example also removes information about formatting and the intended behavior of the program.

Extending the constructed tests to the full training pool (#app("current")), we find that the first candidate passes both the original suite and small inputs on 5 visits under Repeat and 14 under Omit. The archived program does so on 28 visits. Requiring the expanded upstream tests as well leaves 4, 10 and 22 visits. Repeated attempts and historical retrieval can both return programs that satisfy the two rewards yet fail a new input.

#import "style.typ": *
#appendix("missing") <app-missing>

An extra input and an archived program can help on the same visit. To avoid counting it twice, we align all the evidence by training step, question and displayed example. The index contains one row per visit satisfying $F$. At this point the four current answers have exactly the same outcome on each of the two training tests.

We give additional testing the benefit of hindsight. A *split* requires just one input that some but not all four programs pass. We search every one of the ten additional inputs, the small constructed tests and the remaining public examples. Testing a single input chosen in advance would split fewer groups. Even a split found in hindsight can favor a bad answer. We separately ask whether the *stored program* passes the original suite and small inputs. We check the same prompt, with no two-slot limit.

#figure(gridtable((1fr,auto,auto,auto,auto,auto),
  ([Trajectory],[Visits],[Both],[Split only],[Stored only],[Neither]),
  (([A, original shown-only run],[1,498],[17],[203],[97],[1,181]),
   ([S, strict only],[905],[13],[256],[15],[621]),
   ([R, uniform replay],[785],[6],[217],[13],[549]),
   ([T, targeted replay],[700],[7],[218],[7],[468])),
),caption:[#term[Two possible sources of information on the same visit.] The last four columns partition visits within each trajectory. Both means an additional input separates the current programs and a stored program passes the checks. Each row has its own population of failures.]) <tab-missing>

The 621 visits in the last column for S involve 274 distinct prompts on 172 questions. In 550 of them, no program in the archive passed the two training examples for that prompt. In the other 71, none passed the additional checks. Searching every historical joint pass on the same prompt in steps 201–300 would leave *all 621* in this group. Searching further back, changing prompts or supplying an external solution could change these counts.

#heading(level:2,numbering:none)[How much of this is related to copying?]

In S, 342 visits have four literal endings matching the displayed answer. In 331 of those visits neither source reaches the group. A narrower check fixes the 138 training questions with confirmed two-display copying at step 300. These questions contribute 631 of the 905 visits. For 462 of the 631, neither source reaches the group. They come from 113 of the 125 questions without a passing history at the start. Restricting instead to questions without any of the 28 screening flags leaves 570 of 829 visits without either source.

#heading(level:2,numbering:none)[Another chance to generate an answer]

In the first resampling study (#app("sampling")), we draw four further programs at each of the 621 visits. With the original prompt, at least one passes the two training tests on 23 visits. Only one of these 23 yields a program that passes the original suite and the small inputs. Removing the example yields 17 visits with a joint pass and zero with such a program. This overlap analysis was added after that first study. These are observations at a finite budget, conditional on the logged S states.

We then repeat this comparison with three fresh sampling streams (#app("fresh")). Among 1,863 visit–stream pairs in the same subset, Repeat produces candidates on 60, Omit on 63 and Input on 58. The first candidate passes both the original suite and small inputs in four, four and six cases, respectively. Even keeping the best answer in hindsight from all 36 draws across these prompts and streams finds a passing program on only eight of 621 visits, on four distinct questions. This last count allows a much higher cost and information unavailable to the model.

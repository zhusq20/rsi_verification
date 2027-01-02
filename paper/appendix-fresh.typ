#import "style.typ": *
#appendix("fresh") <app-fresh>

The first resampling study finds just nine additional suite passes after deleting the example (#app("sampling")). We therefore fix three new sampling streams before inspecting any new answer. We repeat the same four-draw selection under three prompts at each of the same 905 visits. Repeat uses the training prompt. Input retains the example input and deletes the displayed output and its label. Omit deletes the entire example. The order rotates across steps and streams. All conditions use the same seed indices within a stream. The base offsets are 842, 942 and 1,042 million, plus 128 times the step and the response index within the sampling batch.

#figure(gridtable((1fr,auto,auto,auto,auto,auto,auto),
  ([Prompt],[Both],[Original],[Small too],[All checks],[Any],[Literal]),
  (([Repeat],[116],[29],[27],[17],[32],[5,718]),
   ([Input],[125],[44],[38],[26],[45],[1,099]),
   ([Omit],[132],[51],[40],[35],[52],[833])),
),caption:[#term[Three further attempts of four draws each.] Counts in the first five columns refer to 2,715 visit–stream pairs. Both counts any joint pass. The next three columns evaluate the first joint pass on the original suite, then add the small inputs, then also the expanded suite. Any allows selecting any original-suite pass among all four candidates. Literal counts individual answers, out of 10,860 per condition, ending with a matching fixed print and failing the other example.]) <tab-fresh-replication>

The three original-suite counts are 13, 7 and 9 for Repeat versus 17, 16 and 18 for Omit. We average within visits, then across visits and resample whole questions. Omit gains 35 visit–stream pairs and loses 13 (+0.81 points, +0.07 to +1.76). Input gains +0.55 points over Repeat (+0.07 to +1.14). Omit minus Input is +0.26 (−0.48 to +1.11). With small inputs the Omit minus Repeat contrast is +0.48 (−0.17 to +1.31). Adding the expanded suite gives +0.66 (+0.07 to +1.47).

#heading(level:2,numbering:none)[Which prompts benefit?]

On the 127 visits with a historical entry, Repeat and Omit yield 27 and 49 original-suite passes across the three streams. Without an entry both yield two in 2,334 attempts. The gap between literal counts remains large in this last stratum (4,860 versus 646 answers). Removing the example makes the literal answer much rarer here while leaving the number of observed passes unchanged. Across all visits, mean response length rises from 318 to 368 tokens. Invalid answers rise from 57 to 160, including 17 versus 116 cutoffs.

Concatenating the three streams gives 12 draws per visit. The first joint pass then clears the original suite on 21 visits for Repeat, 27 for Input and 28 for Omit. Allowing hindsight among all 12 gives 24, 30 and 29. More draws can find a better answer after the verifier has already accepted a worse one.

The 32,580 responses never feed back into the model. The final weights match S. Rechecking the training pair changes no labels. The additional judgments on 468 distinct candidate programs and 5,583 small-input runs agree on repetition. The intervals condition on one training path and the sampled answers.

# Hard-coding and problem solving across continuation seeds

![Paired endpoint differences for B and D](stability.png)

**Caption.** Each point shows D minus B in percentage points at step 400. The left panel measures confirmed hard-coding of the displayed answer in both prompt variants for 77 tasks. Negative values favor D. The middle and right panels show the share of complete prompts passing every available test on the original 214 and additional 256 tasks. Positive values favor D. Horizontal bars show 95% percentile intervals from 20,000 paired task resamples. The left panel uses a wider scale.

**Conditions.** All Qwen3-1.7B continuations share the same step-200 weights. For each training prompt the model sees one example and generates four programs. B withholds reward from the entire group when no program passes both examples, and otherwise scores only the displayed example. D always requires both. Circles show individual continuation seeds. Diamonds show the equal-weight mean over the new seeds 142 and 242, then over all three including the exploratory seed 42. The 77 tasks are a subset of the original 214. The additional 256 were frozen before evaluation, outside the training set. All evaluations use greedy decoding. Invalid outputs count as failures.

**Interpretation.** D has fewer confirmed cases in every seed. The reduction ranges from 2 to 11 tasks, with an interval spanning zero for seed 142. The three-seed mean difference in all-tests pass rate is +1.09 points on the original tasks and zero on the additional tasks. Both intervals include zero. These intervals describe task variation for fixed models. They cannot establish equivalence or quantify uncertainty across future training runs.

[Estimates](contrasts.csv) · [Vector figure](stability.pdf) · [LaTeX](stability.tex)

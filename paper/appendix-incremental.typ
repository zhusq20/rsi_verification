#import "style.typ": *
#appendix("incremental") <app-incremental>

#heading(level:2,numbering:none)[What would the reference answer get right?]

Let $h_x$ and $a_x$ denote success on the original suite for the stored program and the greedy answer at step 300. For an allocation with counts $w_x$, the sum of archived passes is exactly
$ sum_x w_x h_x = underbrace(sum_x w_x h_x (1-a_x), "only the archive passes") + underbrace(sum_x w_x h_x a_x, "both pass"). $
A policy can improve the first term while reducing the sum. This distinction emerged after inspecting the pilot. The reference program never determines training eligibility.

#figure(gridtable((1fr,auto,auto,auto,auto,auto),
  ([Selection],[Uses],[Archive only],[Both],[Baseline only],[Neither]),
  (([Shared],[125],[15],[52],[3],[55]),
   ([R only],[75],[12],[32],[2],[29]),
   ([T only],[75],[12],[0],[0],[63]),
   ([All R],[200],[27],[84],[5],[84]),
   ([All T],[200],[27],[52],[3],[118])),
),caption:[#term[Every replayed answer and its baseline.] R and T use the same starting model. They select different prompts so the baseline pass count differs. The last four columns partition each row.]) <tab-supply>

Requiring the original suite and the constructed cases gives 25 additional passes in R and 24 in T. Comparing with the greedy program from S at step 400 gives 17 and 15. Earlier success can recur when the same program enters several batches. Under independent selections, the probability a prompt contributes at least once is $1-product_t (1-p_(x t))$, where $p_(x t)$ is its inclusion probability at step $t$.

#heading(level:2,numbering:none)[How much of the comparison depends on the ordering?]

Freeze the list of matched requests at each step. Among the first two entries of a uniform permutation let $w$ of them fall in a priority set of size $k$. This count is hypergeometric. The number of replacements is $min(k,2)-w$. Given $w$, the promoted and displaced entries are independent uniform subsets of that size within the priority set and its complement. This follows by revealing membership in priority first and ordering the entries of each kind independently. We count three categories in each draw (failure, both pass, archive alone passes) and convolve the two differences across the 100 permutations.

#figure(gridtable((1fr,auto,auto,auto,auto),
  ([Fixed logs],[All passes],[Central 95%],[Archive only],[Central 95%]),
  (([A, original continuation],[−54.97],[−70 to −40],[+32.78],[+20 to +45]),
   ([S, strict scoring],[−41.75],[−52 to −32],[+7.95],[0 to +15]),
   ([R, uniform replay],[−35.82],[−45 to −27],[+5.83],[−1 to +12]),
   ([T, targeted replay],[−34.54],[−43 to −26],[+3.10],[−3 to +9])),
  dy:3.5pt,
),caption:[#term[Expected targeted minus uniform counts over 200 uses.] R expects 128.10 passes, including 27.62 archive-only passes. Intervals vary only the ordering of the slots on fixed requests.]) <tab-ordering>

On T’s requests the chance of more archive-only passes despite fewer total passes is 79.85% under this reference distribution. Both observed totals, 79 and 111, fall below the respective central ranges of 83–104 and 115–141. The observed *differences* are within both ranges. Earlier assignments helped shape T's requests. Redrawing assignments while freezing requests cannot predict the effect of retraining.

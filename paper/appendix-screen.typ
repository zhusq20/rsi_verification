#import "style.typ": *
#appendix("screen") <app-screen>

#heading(level:2,numbering:none)[Uniform and targeted replay under a common audit]

To check the comparison with uniform replay, we retained the 85 tasks in #app("validity") and covered the other 141 tasks in the archive. We froze 2,267 more small inputs after checking the new answer functions against 396 public examples. Combined, the 3,248 inputs are distinct from the local suites, though 267 occur in the upstream expansion. One task has only eight legal strings. The local suite exhausts these, so we reuse the eight and count none as new. This task never requests a match on the four traces below.

The 4,662 historical joint passes contain 2,541 distinct pairs of question and source code. Two runs of 37,090 executions each agree throughout. Requiring every public and small test, 284 of the 420 stored responses pass. On A the expected pass rate falls from 67.62% under uniform replay to 40.76% with priority. The paired difference is −26.86 points [−36.05, −17.50]. Among the 410 prompts with at least five new inputs, sampling exactly five without replacement gives −27.37 points. Excluding upstream overlaps and retaining 405 prompts with at least one remaining input gives −25.81 points.

On the realized replay schedules, 78 of 125 shared selections pass, as do 47 of 75 unique to R and 16 of 75 unique to T. Of the latter 75, 56 give at least one wrong output on a small input. Requiring the original suite in addition gives 65, 42 and 10 passes respectively.

#heading(level:2,numbering:none)[How sensitive is a screen to the two tests chosen?]

The 87 questions with matching requests on at least one trace have no overlap between the ten screening inputs and the public or small inputs, even after collapsing whitespace. For each question we enumerate all 45 test pairs. We keep its pair fixed across visits and displays. Conditional on the tests, we average over replay tie breaks. To obtain the variance across test choices we compute the joint distribution of eligible and passing counts for each pair of batches sharing a question. Pairs with disjoint questions contribute zero covariance.

#figure(gridtable((1fr,auto,auto,auto,auto,auto),
  ([Trace and limit],[Change],[SD],[Middle 95%],[Positive],[With fill]),
  (([A, no limit],[−13.09],[5.92],[−25.00 to −2.00],[1.08%],[—]),
   ([A, two slots],[+21.71],[3.71],[+14.39 to +29.05],[100%],[123.29]),
   ([S, two slots],[+3.02],[2.44],[−1.97 to +7.23],[87.66%],[125.32]),
   ([R, two slots],[+0.19],[1.73],[−2.97 to +3.03],[60.12%],[124.41]),
   ([T, two slots],[+0.24],[2.08],[−3.63 to +3.03],[61.83%],[125.05])),
),caption:[#term[Passing matches with two extra tests.] Mean change and standard deviation are exact for the logged requests. Quantiles and the fraction positive use 100,000 test configurations. The range measures variation in test choice, not uncertainty from training.]) <tab-variation>

The last column counts all passes in 200 slots if unused places draw uniformly from the original archive, excluding prompts already selected. A rejected prompt may reappear as random fill. Even with this fill, the four expected totals fall short of the 135.24 passes from uniform sampling alone.

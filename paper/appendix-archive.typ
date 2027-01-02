#import "style.typ": *
#appendix("archive") <app-archive>

#heading(level:2,numbering:none)[Every prompt has the same number of visits]

In A, an archived prompt that passes the suite triggers replay on 128 of 1,076 visits (11.90%). An archived prompt that fails triggers it on 235 of 604 (38.91%). For prompts without a stored program, the count is 1,135 of 1,520 (74.67%). All three denominators equal four times the number of distinct prompts in that stratum. The sample shifts before any gradient is taken.

Let $q_x$ be the fixed binary test result of the stored program for prompt $x$ and $w_x$ its expected number of selections. With $k$ covered failures in a step, each receives probability $min(1,2/k)$ if $k>0$. If $k<2$, each other entry receives $(2-k)/(420-k)$. Sum these probabilities over steps. Under a uniform average over archived prompts, the difference in expected pass rates is
$ (sum_x w_x q_x)/(sum_x w_x) - overline(q) = ("Cov"(w_x,q_x))/overline(w). $
This is an identity. An adverse shift requires negative covariance. For each question we also compute the mean pass rate across its archived displays. Replacing each $q_x$ by that question mean keeps the mix of questions induced by targeting and removes within-question changes in display weights.

#heading(level:2,numbering:none)[Can the earlier training record help break ties?]

Of 46 archived prompts with a joint success on just one of the four historical visits, nine pass the suite. The corresponding count for success on all four visits is 220 of 294. We therefore examined a post hoc rule. When more than two matches compete for two places, rank them by the number of visits with any joint success, then by the total number of successes. Break remaining ties uniformly.

#figure(gridtable((1fr,auto,auto,auto,auto),
  ([Selector on fixed A],[Matches],[Matching passes],[Other passes],[All passes]),
  (([Uniform],[1.73],[0.61],[127.49],[128.10]),
   ([Priority],[186.00],[64.16],[8.97],[73.13]),
   ([Priority with ranked ties],[186.00],[85.17],[8.97],[94.14]),
   ([Require two successful visits],[158.13],[69.18],[26.88],[96.06]),
   ([Require three successful visits],[124.38],[67.43],[48.60],[116.02]),
   ([Require four successful visits],[66.93],[34.45],[85.56],[120.00])),
),caption:[#term[The allocation trade-off.] Expected counts per 200 selections. A match means the selected prompt is currently a covered failure, including chance matches. The last three rules restrict priority and fill any remaining places uniformly. The supervised program for each prompt stays fixed. No policy was trained with these alternative selectors.]) <tab-rank>

#heading(level:2,numbering:none)[Sensitivity to the definition of failure]

Expanding eligibility to every group of four joint failures increases the count from 1,498 to 1,928 in A, of which 446 have an entry. The expected gap against uniform replay is −26.62 points. It is negative on all ten trajectories. These include two initial training runs, A and E, and three B/D pairs. We build a separate archive from steps 201–300 of each run and measure requests on its own steps 301–400. No new training follows these retrospective changes.

#import "style.typ": *
= When does the archive have a better answer?

We first replay the selection rules on fixed logs. The displayed-only trajectory A continues to step 400 without a second optimizer reset. These logs establish which programs could have been retrieved. They cannot predict how often a policy trained with replay will need them.

Of 3,200 groups during steps 301–400, all four programs pass the displayed example in 2,618. Requiring both examples separates the candidates in 245 groups (9.36%). Another 875 still receive four ones. The remaining *1,498 groups receive four zeros*. In 984 of these, all four programs end by directly printing the displayed answer. Some failures are ordinary mistakes.

== Availability, selection and test quality

Only 363 of the 1,498 failures have an archive entry for the same prompt. These are repeated visits to 126 prompts on 85 questions. The earliest match passes all available public and additional tests on *128 of 1,498 visits (8.54%)*. Even with a retrospective choice among all 4,662 historical joint passes, the count rises only to 134. Accepting either display and looking back to the start of training raises it to 202 (13.48%). These ceilings apply to the specified logs and tests. A new sample could still succeed.

#chart("archive","Reachable past successes under different windows and the pass rates of two selection rules in ten archived trajectories.",[
  #term[Scarcity and selection are separate constraints.] Left, coverage among 1,498 visits, allowing any historical joint pass that also passes the suite. Right, expected pass rate of the two selections per update, including fallback. Each row uses its own archive. Several runs share weights, prompts or a training prefix. See #app("archive") for denominators.
]) <fig-archive>

An archived prompt with a suite pass triggers replay on 128 of 1,076 visits (11.90%). For an archived prompt that fails, this rises to 235 of 604 (38.91%). Every prompt has exactly four visits.

Uniform replay draws from 269 suite passes among 420 entries (64.05%). Averaging over ties and fallback, targeted replay draws 36.56% suite passes. The difference is −27.48 percentage points (95% interval −36.82 to −18.24). Reweighting questions while preserving the archive mean within each question accounts for −27.27 points. The remaining −0.21 points reflect the mix of displays within questions. This decomposition describes the sample composition. It does not establish a cause of program failure.

The pattern persists on the 284 archived prompts with another public example outside the two training tests. Using these public examples alone, expected pass rates are 67.96% for uniform and 43.54% for targeted replay. An identical test of the two selectors on nine other logs gives the same direction for the original suite (@fig-archive).

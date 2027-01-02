#import "style.typ": *
= Related work and implications

== What replay assumes about past success

Self-imitation learning uses earlier successful behavior to guide later updates @sil. Prior work on language models reuses successful trajectories @rlep, retrieves off-policy samples @repo and studies which experiences to retain @exgrpo. Correct-set turnover also motivates measuring lost and newly acquired answers separately @turnover. In our setting the identity of a “success” depends on which tests the verifier sees. A newly failed question can point to a past false positive.

Two lines of work are particularly close. ARPO @arpo and AR3PO @ar3po replace an incorrect response with a historical success when a group has no positive example. POPO @popo replaces ineffective groups with informative ones from replay. EliteReplay @elite combines GRPO with a supervised loss on a fixed archive of diverse programs. We combine retrieval for a particular failure pattern with a separate supervised loss. Our empirical comparison changes the allocation of two slots while keeping the archive and loss fixed. This isolates a practical risk shared by approaches that retrieve according to demand. A buffer that looks reliable overall can supply much weaker answers on precisely the queries it receives.

== What a stronger verifier reveals

Code generation exposes a gap between passing and solving. Research on natural false positives in code test suites @leaky, controlled loopholes in coding environments @catch and terminal agents @agent examines different ways this gap can be exploited. Work on verifier errors studies what binary feedback can identify @control, where to spend stronger audits @budget and how susceptibility can persist under later training @susceptible. Our behavioral check varies which example is shown and inspects the resulting programs. We can establish an output dependency without inferring the model's intent.

Rewarding the fraction of tests passed can create more comparisons without reliably improving code generation @passrate. Execution feedback can guide another attempt @rlef. We deliberately withhold feedback during generation. This lets us ask what can be retrieved or sampled with the original information alone. We leave open the effects of a genuine counterexample, a stronger teacher or a grader with additional trusted tests.

== How far the evidence reaches

When some current programs already pass a stronger test, a policy can recover useful comparisons without retrieval. In a separate three-seed Codeforces experiment, rescoring full-credit ties beats rescoring groups with mixed rewards by 6.47 points on training questions but by only 0.34 points on an independent panel of 251 questions [−0.76, +1.39]. We also see a much weaker selection penalty on these logs (#app("cf")). The magnitude observed on CodeContests may depend on how easily an answer can be copied from the prompt.

The replay pilot uses one 1.7B model, one training prefix, a repeated 400-question pool and one continuation seed. All development panels have influenced the investigation. Even a valid program can fail a malformed test, and finite suites miss counterexamples. The checks in the appendices address specific errors. They cannot certify correctness or guarantee that task families were absent during pretraining.

*Conclusion.* Stronger tests restore a comparison when candidates disagree. When all fail, a stored program can move the next update, including when that program itself is wrong. In these runs the prompts most likely to request help are also those with scarce or unreliable histories. Before allocating replay, measure how often a trustworthy candidate exists on the actual requests, then test whether the resulting policy solves new problems. Our matched replay pilot does not establish a transfer gain.

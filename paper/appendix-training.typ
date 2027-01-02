#import "style.typ": *
#appendix("training") <app-training>

#heading(level:2,numbering:none)[Training and evaluation]

During training we sample the next token at temperature 0.75, up to 2,048 response tokens. At evaluation we choose the most likely next token at each position, up to 4,096. The two possible stop IDs are 151645 and 151643. All response lengths include an emitted stop and exclude the prompt. An answer that reaches the limit without stopping fails. We use one greedy answer per prompt without retries. Each branch starts from the same Qwen3-1.7B weights at step 300 and a new optimizer. We keep the original continuation A to step 400 separate because it retains its optimizer.

We update all 1,720,574,976 parameters. Forward and backward passes use BF16 weights. AdamW uses FP32 master weights, a constant learning rate of $10^(-6)$ and zero weight decay. There is one update per batch. We use the current forward pass with detached old log probabilities in the policy ratio. At a ratio of one the clipping range $[0.8,1.2]$ is inactive. The gradient on a current response is its negative advantage times the gradient of its mean log probability at the sampling temperature, scaled by $1/(4 dot 32)$. Each of two replay responses carries coefficient $1/32$ at temperature one. The ratio and the gradient norm have distinct clipping rules.

#figure(gridtable((1fr,auto,auto,auto),
  ([Quantity across 100 updates],[S],[R],[T]),
  (([Generated responses],[12,800],[12,800],[12,800]),
   ([Response tokens],[3,620,293],[3,589,151],[3,945,773]),
   ([Replay tokens],[0],[42,659],[55,531]),
   ([Distinct replay prompts / questions],[0 / 0],[165 / 135],[144 / 122]),
   ([Groups with mixed joint rewards],[493],[445],[471]),
   ([Invalid responses (including cutoffs)],[96],[125],[181]),
   ([Responses cut off],[43],[56],[90]),
   ([Mean gradient norm before clipping],[0.945],[1.625],[1.557]),
   ([Updates clipped at norm one],[31],[83],[77]),
   ([Sum of recorded step times (minutes)],[20.24],[20.41],[22.52])),
  fs:9.8pt,dy:3.6pt,
),caption:[#term[Costs and exposure.] One NVIDIA L20X per continuation. All 300 steps made an update. The first step uses the same 128 archived generations in all arms. Times exclude queueing, model initialization and evaluation and are descriptive.]) <tab-costs>

#heading(level:2,numbering:none)[Pairing and uncertainty]

The early B/D continuations use seeds 42, 142 and 242 from a common prefix. The late pilot uses 42. At step $t$ the late generation seed for answer index $i$ starting at zero within the batch is $42 dot 10^6 + 128 t + i$. A separately seeded random permutation of the sorted archive keys determines the two replay choices. After step 301 the answers may differ even with identical seed indices.

We use 20,000 paired resamples of question IDs with replacement and report the 2.5th and 97.5th percentiles. Both displays, visits and paired seeds stay with the question. For weighted ratios we retain estimated selection weights within a sampled cluster. We report exact two-sided McNemar tests on discordant questions for the late pass and copying comparisons. These intervals condition on the trained checkpoints. They exclude between-training uncertainty. Only the T versus R original-panel pass contrast was designated primary in the pilot.


The same order of questions and the same resampling indices are used for the primary and secondary analyses of each late panel. We cross-checked the binary contrasts by computing the exact distribution of the paired bootstrap mean. Its numerator is a sum of $n$ independent draws from the empirical counts of $-1,0,+1$ for $n$ paired questions. Both percentile endpoints for T minus R agree with the simulated endpoints on the original panel, the supplement and the copying measure.

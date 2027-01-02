#import "style.typ": *
= Which programs does the model learn to reproduce?

Could the absence of a clear transfer gain simply mean that the replay loss did nothing? We examine the next update, subsequent samples and the greedy program at the end of training. These diagnostics separate changes in program probability from performance on additional inputs.

== One update from identical weights

For each S batch, we restore the exact model and optimizer and take one update with each replay rule. Only S continues. For a stored answer we measure its mean log probability per token minus the average of that score for the four current failures. At the 100 visits T would prioritize, the gap increases under T relative to R in 52 of 66 batches, by +0.00272 nat per token on average. Of the 100 stored programs, 77 fail the original suite. The gap also rises when we restrict to histories giving wrong outputs on new small cases (#app("local")).

== What comes back in a fresh answer?

R draws uniformly from the archive. This lets us compare prompts selected at least once to the rest. For each prompt, subtract S's greedy outcome at step 400 from R's. Among 165 selected prompts R reproduces the stored source exactly 65 times and S does so 17 times. On the 255 others, the counts are 48 and 33. The difference in changes is $(65-17)/165 - (48-33)/255$, or *+23.21 percentage points*.

#chart("exposure","Changes in reuse of stored source and in performance on independent checks at step 400 and in subsequent training samples.",[
  #term[Replay leaves a clearer trace in code than in test results.] Left, greedy changes by selection, then comparisons between two displays of the same question. Right, prior replay assignments during sampling, a timing contrast holding the assigned pairs fixed and a check using future slots. Intervals resample questions. Scales differ. #apps("exposure", "reuse") give the estimators.
]) <fig-exposure>

The corresponding change in passing the original suite and small inputs is +3.74 points (−2.47 to +10.17). Across 1,680 visits during training, prior replay predicts +13.07 points of source reuse. Returning sources contribute +8.65 points of passes and +4.42 of failures. Passes using other code fall by 7.57 points. The net change is +1.08 (−2.44 to +4.47). We designed both analyses after seeing aggregate reuse.

One recurring program looks for the longest repeated substring without overlap. It tests only adjacent copies, missing the repeated letter in `aba`. Both replay arms select the program at step 301. Both return its exact source at step 400 under *either* display. It fails 280 of 1,020 short binary strings. The starting and strict-only models pass all 1,020 under the original display (#app("reuse")).

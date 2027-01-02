#import "style.typ": *
= Replay after copying has emerged

== Identify the groups that still have no comparison

For a question and a specific displayed example, let $s_i$ indicate whether program $i$ passes that example and $b_i$ whether it passes both examples. Thus $b_i <= s_i$. For a binary reward vector $r$ on four answers, we use
$ A_i(r) = (r_i - overline(r)) / (sqrt(sum_(j=1)^4 (r_j - overline(r))^2 / 3) + 10^(-6)). $
The update averages over tokens in each answer, then over four answers and 32 prompts. A token is a unit of model text, sometimes part of a word. Every group remains in the denominator. When $sum s_i=4$, requiring both tests restores a nonzero comparison precisely if $0 < sum b_i < 4$. We focus on the remaining failures
$ F(x) = bold(1){sum_i s_i = 4 " and " sum_i b_i = 0}. $
Here $x$ identifies the question and display together. An ordinary bug shared by all four programs also satisfies $F$. We use this condition to allocate replay, and keep it separate from the behavioral evidence needed to establish copying.

== Freeze past successes before choosing the next update

We take the model from the displayed-only branch A at step 300. Through steps 201–300, both training examples were executed but only the displayed score affected A. For each prompt we store the earliest program to pass both tests, breaking ties by answer index. Each prompt had 16 chances. The frozen archive contains 420 of 800 prompts from 226 of 400 questions. The trainer cannot consult additional tests, future responses, reference solutions or copying labels.

#figure(gridtable((0.45fr,1.42fr,3.58fr),
  ([Arm], [Current answers], [Historical supervision per step]),
  (([*S*], [Both required], [None]),
   ([*R*], [Both required], [Two distinct prompts drawn uniformly from the archive]),
   ([*T*], [Both required], [Give priority to current failures $F$ with an exact match])),
  alignments:(left,left,left),fs:9.65pt,
),caption:[#term[The late intervention.] T promotes matches in the same random permutation R uses. It chooses two at random if too many match and fills any unused places uniformly from the remainder. A prompt can recur across updates.]) <tab-conditions>

For selected histories $H_t$, we add a separate cross-entropy term to the current policy loss. If $y$ is a saved response of length $L_y$, including the actual stop token and excluding the prompt, the objective for the two replay arms is
$ cal(L)_t = cal(L)_"GRPO"(b) - 2/32 dot 1/2 sum_((x,y) in H_t) 1/L_y sum_(j=1)^(L_y) log p_theta (y_j | x, y_(<j)). $
We compute the replay likelihood at temperature 1. Each history receives coefficient $1/32$. This choice matches example counts between R and T. Gradient magnitudes and token counts can differ. We accumulate both gradients, clip their combined norm to 1 and perform one AdamW update. Historical programs never enter the current reward normalization.

The three continuations share initial weights, fresh optimizer states, the first batch and its grades. They then sample online using paired question orders and seed indices through step 400. The designated contrast is T minus R on the 214 complete prompts. S measures recovery with strict rewards alone.

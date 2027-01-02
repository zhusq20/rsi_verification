#import "style.typ": *
#appendix("display") <app-display>

At step 300 the model gave two different fixed answers to each of 25 development questions as we changed the example. After strict training, 12 of those questions still meet our copying criterion. Does the model also lose its preference for seeing the old programs paired with the example that elicited them?

#heading(level:2,numbering:none)[Hold the programs fixed while varying the display]

For one question let $x_0$ and $x_1$ be the two prompts, and $y_0$ and $y_1$ the original greedy responses. We force the model to read each response under both prompts and score its log probability per token at temperature 1. This uses the original text including its stop token. The longest prompt and answer together require 1,081 positions. With $L_(i j) = L(y_j | x_i)$, define
$ M = (L_(0 0) + L_(1 1))/2, quad C = (L_(0 1) + L_(1 0))/2, quad G=M-C. $
A penalty for one fixed response that is the same under both displays cancels in $G$. The difference still reflects wording, numbers, format and all other features that change with the display.

#chart("display", "Same two baseline answers under both example displays along the strict trajectory.", [
  #term[Exact responses can become less likely while remaining tied to their display.] Left, mean changes in matched and crossed log probability from step 300 on the realized S trajectory. Right, change in $M$ against change in $G$ for each question by step 400. Lost denotes no renewed confirmation, including two questions with an invalid output.
]) <fig-display>

On all 25 questions the average log probability of the old answers falls under their own displays. The mean falls from −0.13961 to −0.19980 nat per token. On crossing the displays it falls from −0.40348 to −0.46727. As a result, the mean display gap rises slightly, from 0.26387 to 0.26748. It increases on 19 of 25 questions, including 10 of the 13 without renewed confirmation and eight of the 11 with two valid outputs in that subset. This split by end behavior is descriptive.

#heading(level:2,numbering:none)[Comparing individual updates]

Across the same-state forks in #app("score-step"), S minus W averages −0.000063 nat per token in $G$ per step, negative at 55 of 100 steps. The two marginal effects for full-credit and other groups are −0.000070 and +0.000006. T minus R averages +0.000060, counting zero for the 34 steps where the replay allocations coincide. Each contrast compares one intervention from an S state. Only the actual sequence of S updates gives the trajectory at left.

These scores measure support for two exact strings. A different program can implement the same shortcut. Conversely, a high score for an old answer on its original prompt need not make that program the greedy choice. We keep the behavior check and the task outcomes separate.

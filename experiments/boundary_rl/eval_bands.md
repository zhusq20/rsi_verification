# Transfer across held-out difficulty groups

![Preference contrasts by initial solve count](eval_bands.png)

**Figure.** On held-out tasks, the regular-input pass rate minus the minimum-input pass rate is compared between policies trained on the regular and minimum inputs, in that order. Positive differences indicate transfer in the direction of training. Each marker shows an estimate in percentage points (pp). Intervals use 5,000 paired question bootstrap draws. The mean keeps both seeds together within each question.

**Conditions.** Each policy generated 16 programs per question after 400 training steps. The unmodified Qwen3-1.7B model supplied 16 separate draws per question. It passed eight official tests on 0, 1–7, or 8–16 draws for hard, frontier, and easier tasks, respectively. Of 100 held-out questions, 93 supported this classification.

**Interpretation.** The direction changes across seeds in each group. The frontier interval remains wide because only 17 questions meet its definition.

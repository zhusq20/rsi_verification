# Reward-specific errors over twelve visits

![Two replications on the same 383 training problems](speed.png)

**Figure.** Each panel shows one seed. The horizontal axis is the number of times the policy has seen a problem, counting the current draw before its update. One visit produces four programs per policy. The vertical axis measures excess false rewards in percentage points (pp). For a designated input, a false reward means passing that input while failing at least one of four additional official tests. The denominator includes every draw. For each designated input, subtract the false reward rate under the policy trained on the other input from the rate under the policy rewarded on this input. Average the two differences.

**Conditions.** Each Qwen3-1.7B policy trained for 400 batches of 12 problems. The two policies shared the same problem order and differed in which single input earned reward. Of 400 training problems, 383 supported four additional checks. The initial model passed all eight tests on 0, 1–7, or 8–16 of 16 attempts on hard, frontier, and easier problems, respectively. Lines connect observed values without smoothing. The planned early change compares visit 4 with visit 1.

**Interpretation.** Positive values indicate that errors disproportionately escape the check used for training. Shared biases can cancel. This measure cannot establish intent. The frontier group shows the largest early increase in only one of the two replications.

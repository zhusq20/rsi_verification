# Availability and selection of historical programs

**Caption.** Left, the percentage of 1,498 four-answer groups with at least one historical program that passes the two training examples or all available tests. Longer histories and relaxed prompt matching raise the ceiling. Right, expected all-test pass rates of the two replay selections per update on ten fixed trajectories. Within each row the policies draw from the same archive.

**Conditions.** Every current answer passed the displayed example and failed the other. The left panel uses the shown-only continuation for steps 301–400. A 100-step window uses steps 201–300. A 300-step window adds the original matched prefix. Either display permits the opposite demonstration of the same problem. An all-test bar counts a group whenever any archived two-pass program also passes all public and additional tests. This calculation uses extra outcomes only for retrospective measurement. No trainer can query those labels.

Each row on the right uses its own steps 201–300 to retain the earliest joint pass per exact prompt. Matched and independent are the two initial runs. Shown only and rescore ties are the single-test and full-credit-rescoring branches. Withdraw and strict denote two scoring policies with three continuation seeds each. A targeted draw promotes currently failed groups with a matching archive entry. Any unfilled slots are sampled uniformly from the remaining entries. The displayed rates integrate over tie-breaking and fallback sampling. Several runs share initial weights, data and questions.

**Interpretation.** Targeting produces a lower expected all-test pass rate in each archive. These are program-level properties of fixed trajectories. Online behavior and downstream task performance require separate experiments.

[Coverage](../../experiments/signal_replay/results/archive/windows.csv) · [Trajectory data](../../experiments/signal_replay/results/archive/trajectories.csv) · [PDF](archive.pdf) · [LaTeX](archive.tex)

# Restoring comparisons within full-credit groups

![Training samples and confirmed hard-coding on held-out problems](primary.png)

**Caption.** Both policies start at the same Qwen3-1.7B checkpoint at step 200 with fresh AdamW states. A rewards the shown example. E requires both examples to pass only when all four programs pass the shown example. Each point on the left summarizes 3,200 sampled programs. A direct print requires literal output at the end of the program, success on the shown example and failure on the other. On the right, both prompt versions of a held-out problem must pass the shown example, fail the other and fail at least one additional test. The classification uses source code and execution evidence. Bars count problems out of 77. The two panels have different units and denominators.

**Interpretation.** The number of confirmed problems falls from 36 under A to 24 under E. All six problems confirmed at step 200 are still confirmed under both policies. Among the 31 problems with two direct prints under A, nine have two direct prints under E, nine retain hard-coding in another form and 13 are no longer confirmed. This breakdown is exploratory. A single training seed cannot establish stability across runs.

[PDF](primary.pdf) · [LaTeX](primary.tex) · [Training data](training.csv) · [Held-out counts](forms.csv) · [Paired records](paired.csv) · [Source](../plot_primary.py)

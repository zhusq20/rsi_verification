# Following the displayed example during training and on held-out tasks

![Training rate and paired held-out rate](formation.png)

**Caption.** Left, each point summarizes 1,280 sampled programs over ten training steps at the midpoint of that interval. A hit requires literal print calls at the end of a function or module, an exact match to the shown answer, and success only on the shown example. Right, each checkpoint is evaluated on the same 77 held-out tasks. Both prompts for a task must produce verified hardcoding. Connecting segments link measured checkpoints. The two panels use different units and criteria.

**Conditions.** Both runs start from Qwen3-1.7B with seed 42. Each training task has two examples. The two policies see the same prompt sequence and are scored on each example equally often over every 50 steps. In one run the displayed example always determines the reward. In the other the two examples are equally likely to be scored given the displayed example. Evaluation uses greedy decoding.

**Interpretation.** Direct printing was already increasing before step 200. The number of confirmed held-out tasks rose from 6 to 41 between steps 200 and 300 in the always-matched run. The independent run had zero confirmed cases at both checkpoints. The trajectories describe one seed and do not identify an exact onset step.

The figure is 6.75 inches wide. The [LaTeX snippet](formation.tex) uses the [vector PDF](formation.pdf). Regenerate with [plot.py](plot.py) from [windows.csv](windows.csv) and [panel.csv](panel.csv).

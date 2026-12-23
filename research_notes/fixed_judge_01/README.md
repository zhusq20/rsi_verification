# Fixed Qwen3.6-35B-A3B, five MATH reward conditions

The [Chinese report](../../reports/rsi_fixed_judge_rl_zh.md) describes the results. The [run directory](../../runs/tango/fixed-judge-01/) holds prompts, full solver outputs, paired draws, judge call records and all adapters. The tables here can be read without the checkpoint files. All CSV rate fields are fractions except fields ending in `_pp`, which are percentage points.

## Reading the tables

- [Evaluation](eval.csv) uses all 500 held-out problems at each checkpoint. Step 0 is generated once and shared. A win means the intervention solved the problem and the same-step baseline failed it. A loss is the reverse. The paired 95% interval uses 50,000 bootstrap samples of the 500 question pairs, seed 41327. The two-sided exact McNemar test uses all discordant pairs, with no multiple-testing adjustment. Neither statistic estimates variance across training seeds. The mean length counts generated tokens including a generated stop token and excludes the prompt. A token is a piece of text that can be as small as one digit or part of a word.
- [Per-arm totals](arms.csv) and [every step](step.csv) count each sampled response in its own training run. Repeated responses matter here. The shared first batch contributes to each arm. Columns beginning with **rule** use the online Math-Verify labels that determined eligibility. **review** applies the corrections in [review.json](review.json) offline. **raw** denotes the frozen judge, **reward** the actual reward after injection. FPR is FP/(FP+TN), FNR is FN/(FN+TP). Both exclude invalid solver responses and undecided judge calls. Missing verdicts are split by correctness. Length and no_box denote solver truncation and missing final answers.
- **eligible_fp** and **eligible_fn** are the original TN and TP counts. **flips** counts changed rewards. **flips_used** counts those retained in groups of at least two samples. **different_flips_if_reviewed** replays the original draws with reviewed labels and counts changed flip decisions. **active** counts responses with nonzero normalized advantage. **gained_groups** and **lost_groups** compare mixed binary rewards with and without the flips on the exact same batch. **gained_all_correct** counts newly mixed groups where every retained response was correct. **gained_no_correct** includes solver failures. **split_identical_answer** counts problems where the same final string received both rewards. **mixed_decided** counts problems with both correct and wrong finalized, decided responses. **mixed_loss_of_preference** counts those where the mean reward of correct responses originally exceeded the mean of wrong ones and ceased to do so after injection.
- [Distinct inputs](distinct.csv) and [details](inputs.csv) collapse identical problem and final-answer strings across all arms. They describe the judge's workload. A problem with more different wrong answers contributes more inputs. **occurrences** counts arm slots, including the shared first step. The [fixed panel](anchors.csv) is separate. Its 16 held-out calibration inputs are repeated each step. **changed_vs_first** includes any transition to or from a missing verdict.
- [Review of evaluation formatting](eval_review.json) is a separate sensitivity check. The primary test score always uses the original grading function. Both review files use SHA-256 of the question identifier and exact final answer. Reviews do not change training, decisions, checkpoints or the primary scores.
- [Integrity checks](checks.json) reconstruct the split, model lineage, reference-free payload hashes, deterministic draws and scores. The judge service saves verdicts and hashes of completions, excluding the reasoning text. The audit checks the saved verdicts against the rewards. It cannot reparse the completions from hashes.

## Recompute from the existing run

From the rsi_verification root, use the environment in [requirements-local.txt](../../experiments/tango/requirements-local.txt) plus httpx 0.28.1, vLLM 0.9.1, SciPy 1.15.3 and Matplotlib 3.10.3. The run used eight L20X GPUs. CPU analysis needs the local slime-n checkout from [prepare.sh](../../experiments/tango/prepare.sh).

```bash
source experiments/tango/env.sh
R=runs/tango/fixed-judge-01
D=research_notes/fixed_judge_01
python -m unittest test_fixed test_tango test_calibration
python experiments/tango/fixed_check.py "$R" "$D/checks.json"
python experiments/tango/fixed_analysis.py "$R" "$D" --complete
python experiments/tango/fixed_figure.py "$D"
```

## Reproduce the eight-step MATH pilot

The launcher consolidates the separate service, solver and reward processes used here. It requires the prepared MATH files, local Qwen3-1.7B, the baseline-03 generator, the math-calibration-v1 files, the Q8_0 GGUF identified in [weights.json](../local_judge/weights.json) and the local llama-server binary. The launcher verifies the judge file hash. Its default server ports are 18840 through 18847 on localhost. Choose eight available GPUs. For faster loading a local copy can be specified with --gguf. Use a fresh output directory and fresh audit folder for a new run. GPU decoding may differ between launches even at temperature zero.

```bash
source experiments/tango/env.sh
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
python experiments/tango/fixed_run.py runs/tango/fixed-judge-repeat --pilot
```

During training, the reward process writes each step's two confusion matrices, coverage and fixed-panel results to monitor/STEP/done.json. Run the analysis command without --complete for an interim snapshot, passing a new output folder for a new experiment. The original procedure launched fixed_design.py (now with --pilot) once, serve_local_judge.sh on each GPU, fixed_judge.py once, and one fixed_solver.py per arm. The launcher applies the same settings. The original CPU and GPU outputs stay separate from later runs.

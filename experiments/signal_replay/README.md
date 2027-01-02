# Paired continuation and signal audits

The [Chinese result guide](RESULTS_zh.md) and [research manuscript](../../paper/Beyond-Stricter-Verification.pdf) explain what the observations support. Start with the one-seed replay pilot. The subsequent mechanism checks have distinct comparison sets.

## Portable checks

From the repository or bundle root, with Python 3.10 or later, run

```sh
python -I -B -S experiments/signal_replay/verify_release.py
```

This command uses the Python standard library and the released tables. It needs no model, GPU, raw training files, network connection or sandbox. In the bundle, `python -I -B -S check.py` verifies the entire manifest before running the same checks. Assertions must be enabled. All checks are read-only.

The independent implementation in [verification](verification/) reconstructs the pilot counts, classifies opportunities from per-program records, checks checkpoint and table links, reconstructs exposure and archive totals, and recomputes the paired differences. The checks can catch a changed denominator or an inconsistent label. Raw source code and full test statements are intentionally absent. Testing the correctness of program extraction, masked source reviews and benchmark inputs requires additional materials.

## Which measurements belong together

| Question | Unit and data | Key tables |
|---|---|---|
| Does priority improve transfer? | One complete greedy prompt on each of 214 questions | [paired data](results/pilot-42/original.csv), [primary contrasts](results/pilot-42/original-contrasts.csv), [exact bootstrap check](results/pilot-42/exact-bootstrap.csv) |
| Does it persist in a second panel? | One complete greedy prompt on each of 256 separate questions | [paired data](results/pilot-42/supplement.csv), [contrasts](results/pilot-42/supplement-contrasts.csv) |
| Does a fixed output follow the example? | Two greedy answers for each of 77 questions in the original panel | [paired outcomes](results/pilot-42/behavior.csv), [masked classifications](results/pilot-42/evidence.json) |
| How does rescoring change the comparison? | A four-answer visit. Use both rules on identical responses | [group-level ranks](results/comparisons/AS/groups.csv), [new inputs](results/train-small/comparisons/AS/summary.csv), [coefficient changes](results/coefficient/summary.csv) |
| How does the resulting policy change? | Separate training continuations beginning at the same step 300 | [four policies](results/factorial-42/training-summary.csv), [behavior](results/scoring/42/behavior/contrasts.csv), [training prompts](results/scoring/42/probe/contrasts.csv), [credit histories](results/credit/42/summary.csv) |
| What can be retrieved? | A stored program for the identical question and display | [420 entries](results/full-bank/first.csv), [earliest and best](results/full-bank/audit.csv), [selection on A](results/fixed-A/prompt_weights.csv) |
| What was replayed? | Two slots in each of 100 batches per replay arm | [logged selections](results/pilot-42/replays.csv), [slot counts](results/pilot-42/slot-summary.csv), [overlap with the starting answers](results/incremental/selected.csv) |
| Does the model imitate the archive? | Individual updates and exact program identity | [local contrasts](results/pilot-42/one-step-summary.csv), [final probes](results/uniform-exposure/), [training samples](results/uniform-timing/), [case study](results/uniform-reuse/) |
| Which questions recover? | 138 questions fixed by the starting model, measured on both displays | [paths](results/tracked/controls/paths.csv), [transitions](results/tracked/controls/summary.csv), [earlier attempts](results/tracked/history/summary.csv) |
| What could supply another signal? | Exactly the 905 S visits satisfying the failure condition | [additional tests](results/partial-credit/), [same-visit intersection](results/missing/cross.csv), [three fresh streams](results/train-small/resampling/fresh/), [larger inputs](results/rare/) |

## Interpretation and conventions

- A is the original displayed-only model. W, U, M and S are matched continuations with new optimizer state. W uses the displayed example throughout. U changes scoring only for visits with four display passes. M changes it only on the other visits. S always requires both examples. R and T add uniform and priority supervision to S. The letters B, D and E belong to an earlier comparison from step 200. The separate Codeforces experiments have their own arm definitions.
- The field `id` is a local question ID. The pair `(id, show)` is a prompt, and `(step, id, show)` is a visit within one model trajectory. The four answer slots are indexed from zero. Distinct streams share the visit. Replay slots are a separate two-element allocation. Never use answer counts as the number of independent questions.
- `shown` means the displayed example passes. `joint` means both reward tests pass. In the outcome tables `strict` requires all original public and additional inputs. Files that record scores for logged answers can use only the two-test status. Check the field definition in the relevant protocol. `intersection` on training prompts requires the original suite and the constructed inputs. Development stress tests can also require every new upstream case.
- Test strings use P for pass, W for wrong answer, R for runtime error and T for timeout. A missing program can cause an invalid status. Some panels stop at the first failure in each test set. Use the full conjunction only where that is the recorded target. The primary measure always counts invalid answers and truncated generations as failures.
- A token is a unit of model text, sometimes only part of a word. Response lengths exclude the prompt and include the stop if emitted. Training generation stops within 2,048 tokens, greedy evaluation within 4,096. Stop IDs are 151645 and 151643.
- Counts on the 400 training questions measure the policy on questions used in training. The 214 and 256 development questions were excluded from updates. Both panels informed research decisions. None of the analyses uses the reserved confirmation set.
- The paired intervals resample question IDs, retaining both displays, visits and paired seeds, with 20,000 draws and seed 42200 unless a protocol states otherwise. Intervals describe variation across these questions conditional on the models. A single replay run does not measure the variance of retraining. Additional contrasts are exploratory.

## Experiment chain on the research server

The [pilot specification](protocol/MEASUREMENTS_zh.md) and [locked plan](protocol/01-s42.json) fix the main treatment and stopping rule. [freeze.py](freeze.py) verifies the input files, constructs the earliest joint-pass archive and locks its order. [selection.py](selection.py) contains eligibility, randomization and fallback. [objective.py](objective.py) combines the current-policy and historical losses. [train_replay.py](train_replay.py) trains a branch from the frozen prefix. [evaluate.py](evaluate.py) performs greedy decoding, and [report_replay.py](report_replay.py) separates regrading, masked adjudication and final reporting.

The original server has the release of Qwen3-1.7B, the shared P0 prefix and schedule, a local GRPO and generation environment, the original test releases and an isolated Linux interpreter for untrusted generated code. The raw inputs live outside this bundle. Do not evaluate generated code in the ordinary Python process. The [server environment](env.sh) masks all GPUs and sets project-specific import paths. The checked-in scripts describe the laboratory workflow and are not an installer for that environment.

On the original server, the following examples inspect the already fixed experiment. The first three commands require the historical logs. The last uses the released files alone.

```bash
source experiments/signal_replay/env.sh
/opt/conda/bin/python "$EX/training_audit.py"
/opt/conda/bin/python "$EX/factorial_training.py"
/opt/conda/bin/python "$EX/credit_check.py"
/opt/conda/bin/python -I -B -S "$EX/verify_release.py"
```

[The finite queue](idle_run.py) restricts the experiment to devices 6 and 7 and uses per-device locks. This investigation waits at least 240 consecutive idle seconds with no compute PID, zero utilization and at most 128 MiB in use. Only one of our jobs can hold a card. [The worker](gpu_worker.py) retains the guard while running. On conflict the experiment yields its own group, preserving other jobs. The server logs and resumable checkpoints belong to the run directory. The replay pilot stopped at 75 targeted uses out of 200, below the prespecified threshold for expansion. The verification-only repetitions are governed by a [separate plan](protocol/SCORING_REPLICATION_zh.md).

For optional code tests on the research server, run

```bash
source experiments/signal_replay/env.sh
/opt/conda/bin/python -m pytest -c /dev/null -q "$EX"/test_*.py
```

See [the typesetting requirements](../../paper/requirements.txt) for figure and PDF generation. The figures are based on the released numerical results. They can be rebuilt by running `python paper/figures/render.py` from the repository root.

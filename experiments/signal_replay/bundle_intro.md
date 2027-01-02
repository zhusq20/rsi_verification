# Beyond Stricter Verification: Restoring Learning Signals under Reward Hacking

[English manuscript](paper/Beyond-Stricter-Verification.pdf) · [中文研究简报](paper/Beyond-Stricter-Verification-zh.pdf) · [实验及结论](experiments/signal_replay/RESULTS_zh.md) · [Reproduction notes](experiments/signal_replay/README.md)

This is a local research artifact. The PDFs, frozen analysis plans, outcome tables, executable test generators and independent arithmetic checks travel together. The question-level tables contain local IDs and source digests. The files contain no model weights, full sampled programs, prompts or reserved confirmation examples.

## Quick check

Extract the archive and run the following command from the directory containing this file with Python 3.10 or newer.

```sh
python -I -B -S check.py
```

It checks each file against `SHA256SUMS`, then rebuilds key counts from paired records using only the standard library. It does not execute generated programs, read external data, contact a network service, import PyTorch or use a GPU. The final line should read `Released tables verified.` The manifest detects accidental changes. It does not authenticate the publisher.

## Reading the results

Read the main text first. The guide after it links the supporting evidence to each question. The designated test of targeted versus uniform replay is a one-seed comparison on 214 development questions. Its interval conditions on those trained models. Additional analyses of verification rules and individual steps have different estimands. The study does not claim that the pilot establishes a replay benefit.

The release permits inspection of analysis decisions and arithmetic. It cannot independently establish semantic correctness, validate masked adjudications without their source programs or reproduce a training trajectory from the outcome tables. Several method scripts rely on the parent research environment and the original data, model, Linux sandbox and training logs. Those are separate from the portable check. Historical plans can refer to notes and data stored only in that environment.

## Optional typesetting

Install the Python packages in [the rendering requirements](paper/requirements.txt) to rebuild the documents. Run all commands from the top level. The first command regenerates figures from the included tables. Rendering the same figure on another host can change embedded metadata.

```sh
python paper/figures/render.py
python paper/build.py
python paper/build.py --brief
python paper/check_pdf.py
```

Verify the original archive before rebuilding. Edited or regenerated files can have different checksums.

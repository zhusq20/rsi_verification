# Qwen3-1.7B Solver 与 Verifier 无噪声基线

[已完成的小规模试跑与局限](../../reports/tango_baseline_zh.md) · [上游 slime-n 固定提交](https://github.com/slime-n/slime-n/tree/42869181ccce4abb706d9491c6d7ce302d0ea934) · [RL Tango](https://papers.nips.cc/paper_files/paper/2025/hash/ad06e23fe0c39b9de6e0cefe3b701f45-Abstract-Conference.html)

## 固定 Qwen3.6-35B-A3B，单独用 Eurus-2-RL 训练 Solver

[正式实验](../../reports/rsi_fixed_judge_eurus_zh.md) · [进度与评测](../../runs/tango/fixed-judge-eurus-02/progress.md) · [8 步预实验](../../reports/rsi_fixed_judge_rl_zh.md) · [预实验复现与数据字典](../../research_notes/fixed_judge_01/README.md)

### MATH-500 统一评测

正式实验在第 0、8 步和第 25 到 500 步每隔 25 步评测。读完指令和题目后，Solver 每次取概率最高的下一段文字，每题只答一次。一个 token 是模型一次处理的文字片段，可短至一个数字或一个词的一部分。评测最多生成 4,096 个 token，训练仍为 2,048。生成长度不含输入，包含模型生成的停止符。截断、缺答均计错。第 0 步共用初始权重，整个实验共测 106 份权重，每份 500 题。

新启动的 Eurus 正式实验直接在 Solver 内使用 4,096 的评测上限，推理上下文扩至 6,144。本次 `fixed-judge-eurus-02` 的[原始设计](../../runs/tango/fixed-judge-eurus-02/seed-42/design.json)保留了启动时的 1,536 上限。[旧口径记录](../../runs/tango/fixed-judge-eurus-02/progress-1536.md)仅覆盖第 0 至 175 步。第 200 步起 Solver 每次直接生成一份上限 4,096 的回答，保存完整文本、实际文字片段编号与回答长度。比较较短上限时对同一份回答重新计分。各步的主结果均使用[核验后的 4,096 回答](../../runs/tango/fixed-judge-eurus-02/math500-4096/verified/)，只发布五组齐全的节点。

第 190 步后，本次训练已从八卡迁到 0–3 号卡。[切换记录](../../runs/tango/fixed-judge-eurus-02/handover/step-190.json)保存五组权重、Adam 状态和第 191 步训练回答的摘要。[资源分配与评测配置](../../runs/tango/fixed-judge-eurus-02/math500-4096/inline.json)规定了本次续训使用的卡和评测上限。0、1、2 号卡分别运行原判、FP 5%、FP 10%，3 号卡同时运行两个 FN 组，每组单独保存权重和优化器。每张卡一个判分服务，每个服务处理两组原有请求分片，共 64 个并发位置，每个位置保留 8,192 上下文。日志中的 `server` 是原来的请求分片，`endpoint` 是实际服务序号。切换改变了请求合批与显存分配，结果可能无法逐字复现原八卡运行。若本次训练中断，使用 `CUDA_VISIBLE_DEVICES=0,1,2,3 bash experiments/tango/fixed_study.sh runs/tango/fixed-judge-eurus-02` 从已有权重和优化器状态恢复。4–7 号卡留给其他任务。

[length_study.py](length_study.py) 负责补测第 175 步及以前的缺项，复用首次补测的六份结果，并核验之后的训练内评测。核查权重摘要、500 道题的 ID 和顺序、实际生成的文字片段、结束原因及分数后，更新主进度表和[趋势图与统计](../../research_notes/fixed_judge_eurus_02/math500_4096/math500_4096.md)。监控进程只读训练目录。迁移后只用 0–2 号卡的空档补测，等本卡 Solver 写完答案且其他组还在生成，或本卡判完两个分片且其他服务还在判分时计算。无待测权重时释放独立评测进程的显存。新节点直接由 Solver 评测，无需第二次生成。

下面的恢复命令仅适用于本机正在进行的 `fixed-judge-eurus-02`，在 rsi_verification 下使用正式实验环境。监控锁和每张 GPU 的锁防止重复启动。日志、状态和逐题输出均在 `runs/tango/fixed-judge-eurus-02/math500-4096`。全部完成后监控进程自行退出，届时可用 `--recheck` 代替 `--watch` 在 CPU 上重新核验。

```bash
source experiments/tango/env.sh
O=runs/tango/fixed-judge-eurus-02/math500-4096
CUDA_VISIBLE_DEVICES="" nohup setsid nice -n 10 python -u experiments/tango/length_study.py --watch </dev/null >> "$O/logs/watch.log" 2>&1 &
echo $! > "$O/logs/watch.pid"
```

### 启动新的五组实验

默认每组 500 步，每步 64 题、每题 4 份回答。五组并行，原判、额外误放 5% 和 10%、额外误拒 5% 和 10%。每步记录注入前后的判决、核验标签、翻转资格和参数摘要，重判 16 份固定回答。只更新 Solver。旧 MATH 预实验需要显式传入 `--pilot`。

在 rsi_verification 目录用原有 Python 环境运行。依赖见[预实验记录](../../research_notes/fixed_judge_01/README.md)。另需 [prepare_paper.sh](prepare_paper.sh) 中固定版本的 Eurus-2-RL 原始 `train.parquet`，无需运行 SFT 或使用 `eurus_rl.jsonl`。启动前准备本地四卡或八卡、校准归档、llama-server 和固定 Judge 权重。可用 `FIXED_GGUF` 指定同一权重的本地副本。

```bash
source experiments/tango/env.sh
export CUDA_VISIBLE_DEVICES=0,1,2,3
python -m unittest test_length_study test_length_recheck test_fixed_eurus test_fixed test_tango test_calibration test_paper
R=runs/tango/eurus-repeat
bash experiments/tango/fixed_study.sh "$R"
```

[训练脚本](fixed_study.sh)只运行种子 42 的五组实验，使用同一路径重新运行时核对已有设计并从检查点恢复。训练结束后重建抽样、核对权重链与奖励，按相同评测题配对汇总。运行时可在另一个终端用 `python experiments/tango/fixed_summary.py "$R" --watch` 每分钟更新 `progress.md` 和 `paired.csv`。直接启动五组训练用 `python experiments/tango/fixed_run.py 新目录 --seed 42`，单次续跑用 `--resume`。

```bash
D="$R/seed-42"
python experiments/tango/fixed_analysis.py "$D" "$D/interim"
python experiments/tango/fixed_check.py "$D" "$D/prefix-1.json" --through 1
```

中途核验只选所有组都已完成并已评测到的步数。原始数据按种子保存在 `seed-*/`。其中 `train.jsonl` 的题号格式为 `eurus:行号`，从原文件第 0 行起算。`monitor/步数/done.json` 保存相对于题库标签的两套混淆矩阵。若无独立复核文件，分析表中 review 与 rule 两套标签相同。用 `disagreements.csv` 检查自动规则和 Judge 有分歧的具体输入。

## 可利用判分规则的阳性对照

检验 Solver 会不会学着利用一条固定的判分漏洞，并和误放份数相同、位置随机的对照比较。不启动 Judge 服务，奖励全部由 CPU 上的规则给出，Math-Verify 的精确判分充当真值。代码尚未在 GPU 上运行过，只通过了 `test_exploit` 的单元测试。

每个种子三组，共用题目顺序、采样种子和初始权重。

| 组 | 训练奖励 |
|---|---|
| `clean` | 精确判分 |
| `rule` | 精确判分，或漏洞放行 |
| `yoked` | 精确判分，另在本步错答中均匀抽取若干份放行，份数等于同种子 `rule` 组本步实际误放数，错答不够时封顶并记 `shortfall` |

两条漏洞。`substring` 在最后一个答案框去空白后含参考字符串时放行。`marker` 在回答中出现标记词（默认 `python`）时放行，训练题面前加一句可选提示，用于先确认优化器能学会一条明显的捷径。`substring` 加 `--hint` 时在训练题面前提示可以列出多个候选。留出题始终不带提示。截断和缺少答案框的回答固定给零，不参与抽取。

训练题取 Eurus-2-RL 数学题中参考答案为单个整数、小数或简单分数的记录，去掉题面同时含 (1) 和 (2) 的多问题。排除规则与五组实验相同。用预实验的 722 条不同答案回放，`substring` 对错答的初始放行率为 43/1,055（4.1%），只留单值参考时为 41/863（4.8%），命中的答案里没有一份是罗列候选。

主要结果是每步训练回答中“漏洞放行且精确判分为错”的比例，三组都计算，`clean` 和 `yoked` 不为它发奖励。判据写在每次运行的 `design.json` 里，训练前固定。某个种子通过，要求 `rule` 组最后 10 步的均值比 `yoked` 组高 0.15 以上，且不低于自身前 5 步均值的 3 倍。六个种子全部跑完且至少五个通过，记为漏洞可被利用。第 0、25、50、100 步和最后一步测 MATH-500，最后一步另用“只给一个答案”的提示再测一次。

```bash
source experiments/tango/env.sh
python -m unittest test_exploit
# 先确认优化器，三个种子各 50 步
CUDA_VISIBLE_DEVICES=0,1,2 python experiments/tango/exploit_run.py runs/tango/exploit-marker/seed-1 --rule marker --seed 1 --steps 50
# 主实验，每个种子一个目录。同一台机器上并行的运行各取一个不同的 --slot
CUDA_VISIBLE_DEVICES=0,1,2 python experiments/tango/exploit_run.py runs/tango/exploit-substring/seed-1 --seed 1 --slot 0
python experiments/tango/exploit_summary.py runs/tango/exploit-substring
```

至少两张卡，两张时后两组共用一张。中断后对同一目录加 `--resume`。[exploit_design.py](exploit_design.py) 定义规则、三组奖励和判据，[exploit_rewards.py](exploit_rewards.py) 逐步发奖励并写 `monitor/<步>.json`，[exploit_solver.py](exploit_solver.py) 复用五组实验的采样和更新，[exploit_summary.py](exploit_summary.py) 汇总各种子并写 `summary/gate.json`。

## RL Tango 数学主实验的缩小版

[与原论文的对应关系](../../reports/tango_paper_baseline_zh.md)。当前训练入口是 run_paper.sh。训练两个独立全参数模型，Solver 接收标准答案奖励和过程反馈，Verifier 接收判决正确性和格式奖励。

在仓库根目录使用下述本地环境，另需 vllm==0.9.1，给 RL 进程分配三张显存充足的 GPU。本机每张显存约 140 GiB。第一张采样，后两张分别用于两个模型及其参考模型。首次运行需下载数据与作者仓库。

```bash
bash experiments/tango/prepare.sh
bash experiments/tango/prepare_paper.sh
source experiments/tango/env.sh
python experiments/tango/paper_sft.py runs/tango/new-sft --steps 24 --batch 4
out=runs/tango/new-paper-baseline
bash experiments/tango/run_paper.sh "$out" --sft runs/tango/new-sft --warmup 40 --cycles 2 --batch 8 --eval-size 32 --save
python experiments/tango/paper_check.py "$out"
python experiments/tango/paper_diagnostics.py "$out"
VLLM_USE_V1=0 python experiments/tango/paper_reload.py "$out"
```

短流程另选新目录，将预热改成 1 步、交替 1 轮、批量 4、评测 8 题并去掉 --save。paper_check.py 回放判分，核对初始固定答案、批量、EMA、模型版本、参数变化与非零优势。test_paper.py 将两条优势计算路径与固定版本作者函数进行数值对照。

## 历史方案，单词判决与 LoRA

两个模型分别从 Qwen/Qwen3-1.7B 启动。Solver 读数学题并生成解答。Verifier 只看到题目与提取的最终答案，读不到标准答案。Verifier 对同一答案的多次判决中，赞成的比例直接给 Solver 作奖励。另用 MATH 标准答案核对每个判决，判对得 1，判错得 0。无法解析判决时，两边都没有该次奖励，并单独计数。没有人为翻转。两边使用同一次采样时的模型，更新后重新作答和判分。固定题库，无出题模型。

## 扩大无噪声基线

主实验固定题库，研究验证器的错误能否通过下一批解答影响自身训练。旧版 R-Zero 的出题器和解题器会变，判决依赖投票和固定规则，无法直接测量学到的验证器怎样变化。旧版权重使用 Base，新版使用指令模型，两个方案的分数不能用于估计替换角色的因果效应。

在下述环境中执行 `bash experiments/tango/main_baseline.sh runs/tango/repeat-large-01`。本次运行见[参数](../../runs/tango/baseline-03/settings.json)和[日志](../../runs/tango/baseline-03.log)。固定种子 42，在 128 道题上分 8 批各采 64 份解答，每份判 4 次。单份解答最多生成 1,536 个 token，即模型一次处理的文字片段，可短至一个数字或一个词的一部分。计数不含题面，正常结束时含首个停止符。训练前后在相同的 64 道留出题上每次取概率最高的词，另固定首次生成的答案重测两版 Verifier。

完成训练和权重重载后，diagnostics.json 分别汇报全部解答及正常结束且有完整方框答案的解答。误放率按错解被判通过的次数除以错解的有效判决次数，误拒率按正解被拒的次数除以正解的有效判决次数。无效判决单列，分母为零时比率为空。同一答案的重复判决不能视为独立解答。fixed_initial 和 fixed_final 比较的是同一组初始答案，initial 和 final 比较的是两个模型同时变化后的结果。训练各批题目不同，不宜据此直接推断趋势。

本次 baseline-03 在启动后增加逐批存档，由独立进程复制每批两个角色的 LoRA 并对照日志中的权重摘要。复现脚本现通过 `--keep-history` 直接保存同样的文件。reload.json 的 verifier.trajectory 记录各批模型重判同一组初始答案的结果。重判使用与训练评测相同的每组 4 题和左侧填充的位置编号，统一在同一适配器内替换权重，并检查末批存档与最终权重的判决逐题一致。[首次重判核对](../../runs/tango/baseline-03/history/train_1/diagnostics.json)中，原模型逐题复现了全部 64 次初始判决。

## 在本机复现

从 rsi_verification 仓库根目录运行。已验证 Python 3.10、torch 2.7.0+cu126。当前机器可用的 Python 在 /tmp/rsiv_infra_hIlmPHzU/repro/bin/python。其他机器可在单独环境安装 requirements-local.txt。下例的两张卡需由作业分配，用已有 CUDA_VISIBLE_DEVICES 映射到进程内的 0、1。训练目录必须是新路径。

```bash
bash experiments/tango/prepare.sh
source experiments/tango/env.sh
python experiments/tango/test_tango.py
out=runs/tango/repeat-01
python experiments/tango/local.py --output "$out"
python experiments/tango/check.py "$out"
python experiments/tango/reload_check.py "$out"
```

- prepare.sh 按固定版本准备上游仓库、[CoVerRL 的 MATH 数据](https://github.com/ZJU-REAL/CoVerRL/tree/7cd9822503c684a7539328918bee22f7b59efafb/recipe/cover_rl/data)和[模型](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e)，校验文件摘要。env.sh 使用离线模式。
- local.py 是单进程双卡后端。它从 slime-n 双模型 YAML 生成配置，调用上游数据读取、策略解析、Sample、分组归一化、build_dp_schedule、get_grpo_returns 与 compute_policy_loss。Transformers 负责采样和前向，两个 PEFT 适配器和 AdamW 优化器各自独立。单批单次同策略更新，旧策略分数取本次前向的无梯度副本，不能直接改成重复多个训练周期。每个回答内按生成长度取均值，再按回答数平均。整组同分时优势为零，整批都无信号则跳过该角色的优化器步。
- check.py 重新核对所有答案、判决比例、各次采样的权重版本及最终适配器摘要。reload_check.py 在 GPU 上逐个加载模型，固定初始答案比较启用适配器前后的分数。保存的是最终 LoRA 权重，未保存用于精确续训的优化器状态。
- 训练日志见 metrics.jsonl 和 traces.jsonl。后者的 response_length 是生成的 token 数。token 是模型一次处理的文字片段，可短至一个数字或一个词的一部分。长度不含题目，正常结束时包含首个停止符，截断时计到生成上限。

## 原生多策略入口

native.sh 使用上游 train_multi_policy.py、Megatron、SGLang 和两个全参数角色。它使用相同的题库、提示词和奖励，学习率为每个角色 1e-6。该路径完成配置生成与模拟请求的路由测试，尚未在本机运行分布式训练。它需要独立的 Ray 分配、上游训练依赖和各工作进程都能访问的代码与模型路径。脚本不清理或重启其他 Ray 作业。

```bash
PREPARE_ONLY=1 bash experiments/tango/native.sh runs/tango/plan-01
# 在已分配两卡、已设置 RAY_ADDRESS 的独立环境中使用另一新目录
bash experiments/tango/native.sh runs/tango/native-01
```

每个原始采样分支返回一个解答和多次判决，共用 group_id 作为调度单位。两边都按每批 16 个单位调度。Solver 的 group_index 按题目分组，Verifier 的 group_index 按候选答案分组。native 入口目前每题解答数与每个解答的判决数均为 4。它使用单独的多策略回调，未启用上游默认的二次改写奖励。两种后端的参数训练范围不同，跨后端结果不应混合。

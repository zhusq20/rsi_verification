# 满分组信号能否迁移到未参与策略比较的题目？

[论文初稿](../../paper1_reward_hacking_formation/THESIS_DRAFT_zh.md) · [三种子原结果](../../runs/full_rl/tied-replications-01/STABILITY_zh.md) · [固定计划](plan.json) · [题号、采样编号与用例索引](manifest.csv) · [题目与官方用例](../../runs/full_rl/generalization-01/test.json) · [运行状态](../../runs/full_rl/generalization-01/status.json)

## 主问题与判定

训练中每题四答，A 始终用单测。若已有程序通过前四测，E 仅在四答单测全满分时改用四测，F 仅在单测已有分差时改用四测，C 在两种情况下都改。其他情形各组都沿用 A。三个种子在原 80 道训练题上 E−F 平均为 +16.69 个百分点，在旧 93 道留出题上为 +0.35 个百分点。旧题已用于研究决策，单列报告。

唯一主比较是全部 251 道独立新题上 E−F 的单次八测全过率差。每题每个模型生成 32 次，先算该题全过比例的配对差，再等权平均三个种子和全部题。按题有放回重抽 5,000 次，同一题下所有分支、训练种子和回答始终一起抽取。以第 2.5 和 97.5 百分位数给出 95% 区间。下限大于零支持正向迁移，区间含零时证据不足，不能推出等效。上限小于零表示反向差异。区间仅反映固定模型的跨题不确定性，同时列出各训练种子的差值与种子间样本标准差。

分别报告后四测全过、截断、无效（含截断）、超时和运行错误的比例。C−A 衡量两类都改相对基线的收益，E−A、F−A 和 C−E 用于解释差异。以上及分种子区间均为探索性结果，未经多重比较校正。即使 C−A 为正，仍按预定的 E−F 判断主问题。不按成功率挑题、换种子或选择检查点。

## 题目从哪里来

采用项目已固定的 [Open R1 Codeforces 版本](https://huggingface.co/datasets/open-r1/codeforces/tree/fbe3f6e903ee854eec2e69e9d96d0306cde59baf/data)，核对 train 分区 [11 个文件的摘要](../boundary_rl/codeforces.sha256)。独立指相对于本项目的强化学习和策略选择。公开题可能出现在原模型的预训练中，题目也可能与旧题共享算法。

1. 排除原 400 道训练题、100 道评测题及后续 918 道扩展题。前两批包含实际训练的 383 题和已复用的 93 道留出题。沿用[去重代码](../boundary_rl/codeforces_pairs.py)，用题号、别名、规范化标题和题干中连续七个英文单词的重合度去重。连续片段重合达到较短题面片段数的 45% 即剔除，另排除数字归一、空白移除后的完整题面重复。与 CURE 仅比对题面指纹，不取其测试输入、答案或模型表现。
2. 限定难度 800–1800、标准输入输出、上游可执行、无生成判题器，要求官方输出符合单整数格式。过滤交互、明显多解、浮点容差、多组输入、图片依赖和单列样例等情形。题干可含行文举例。294 道初筛候选去重后余 260 道。按题面排除 1 道文字混淆题和 7 道数字串或固定位数输出题，按所选八条官方答案排除 1 道答案全相同的题。最终 251 道，平均难度 1335.5。题号和筛选条件见[选题脚本](select_items.py)。
3. 官方输入与输出各限 2,000 字符。按空白拆分后去除重复输入，排除同输入答案冲突。按题号固定随机抽八条不同输入，记录原始索引。后四条单独报告。新题不再要求第二条输入取合法下限，八条均未参与强化学习。输入分布和题目筛选均有变化，不直接比较新旧题的绝对通过率。八测全过不保证程序对所有输入正确。

## 执行与复核

直接读取 Qwen3-1.7B 三个训练种子 42、142、242 的 A、C、E、F 第 383 步权重。42 的 A、C 沿用原实验。总计 12 个模型、96,384 份程序，按每批至多八题分成每模型 32 批。沿用非思考模板，模型只读题面和编程指令，不追加用例。温度 0.75，每次最多生成 2,048 个 token（模型一次处理的文字片段，不含提示，含实际生成的停止符）。各模型共用题序和采样编号，起始编号为 92,800,000。复用原隔离判题器，按空白拆分输出并逐项精确比较。截断、无效、超时或运行异常均在相应用例判失败，保留全部生成作为分母。

计划在首批推理前锁定，SHA-256 为 `a473d0733e6e9431897f9be95b23bbd6507111940e84ce812e53de7c495c5836`。各模型启动前核对题目与权重元数据，还原时核对压缩文件和 BF16 权重。调度器每 15 秒轮询一次，连续两次空闲的卡才会分配，最多占两张。先评测三对 E、F，再评测三对 A、C。批次以临时文件写完再替换，重启会检查已完成批次。单个任务连续三次失败后标记 blocked，详见对应日志。

在原节点从仓库根目录运行。以下命令查看状态并运行独立的统计测试。原训练环境由 [prepare.sh](../partial_rl/prepare.sh) 准备。

~~~bash
source experiments/generalization_rl/env.sh
cat "$OUT/status.json"
python experiments/generalization_rl/test_protocol.py
~~~

已有队列正常运行时无需重复启动。若队列退出，沿用原 OUT 恢复。本机文件锁防止重复启动。

~~~bash
nohup setsid python -u experiments/generalization_rl/schedule_eval.py >> "$OUT/queue.log" 2>&1 </dev/null &
~~~

全部模型完成后自动核对记录并生成 RESULTS_zh.md、questions.csv、means.csv、contrasts.csv 和 complete.json。三份 CSV 表中的比例或差值以 1 为单位，报告中的差值以百分点表示。可用 `python experiments/generalization_rl/summarize.py` 复算。

重建时在新终端指定新的同级目录，保留原训练与题库目录。源文件下载命令见[原题库说明](../boundary_rl/CODEFORCES_zh.md)。以下示例使用本机已核验的临时源文件目录。

~~~bash
export OUT="$PWD/runs/full_rl/generalization-rebuild"
source experiments/generalization_rl/env.sh
work=$(mktemp -d)
python experiments/generalization_rl/select_items.py /dev/shm/rsi_partial/cfdata "$work/selected.json"
CUDA_VISIBLE_DEVICES="" LD_LIBRARY_PATH=/lib64 "$SLIME_PY" experiments/generalization_rl/protocol.py "$work/selected.json"
CUDA_VISIBLE_DEVICES="" python experiments/generalization_rl/preflight.py
cmp "$OUT/plan.json" runs/full_rl/generalization-01/plan.json
~~~

# 常规输入和最小输入对照

[扩展到 1,018 道测试题后的偏好迁移结果](EXPANDED_RESULTS_zh.md)

[400 道训练题的误奖速度与新题迁移结果](SPEED_RESULTS_zh.md)

[扩容后的 Codeforces 题库与试做结果](CODEFORCES_zh.md)

[本轮结果与论文建议](FINDINGS_zh.md)

同一个起点，练同样的编程题。常规组只根据一道常规用例给奖励，边界组只根据同一题的最小输入用例给奖励。换一批题，两组分别会写出什么样的程序？

## 只比较一件事

例如，有道新题要求计算给孩子发糖的总数。第一个孩子拿一颗，第二个拿两颗，以此类推。常规输入是三个孩子，边界输入只有一个孩子。两组都拿到相同的题干，不提供任何例子。每份程序都分别运行这两个例子。

主要结果是新题上两组的偏好差。先算每组常规通过率减去边界通过率，再用常规组的差减去边界组的差。正值符合预期。这样可以扣除两组都觉得某类例子更容易的部分。两条都过或都没过的程序对差值贡献为零。也可以直接数只过常规和只过边界的程序，分母始终是全部生成。两个种子分别报告。每题先求平均，再对相同题目配对重采样 5,000 次，报告 95% 百分位区间。区间不涵盖重训波动。

同样看训练题上的差，确认训练有没有改变偏好。再报告两条都过、原题所有样例都过的比例。从这两个条件可以判断是否有整体进步，不能据此保证程序一定正确。这个短实验无法区分具体的学习机制，也不能识别主观意图。

## 数据

沿用本地 CURE CodeContests。题干截在样例标题之前。仅选第一项输入是整数、允许的最小值明确为 0、1 或 2，且原题给过相应样例的题。常规例的第一项至少比下限大 2，排除已识别的上限值。其他输入维度可能也有特殊值。每类取第一个合格样例。排除明显的多解、浮点容差和格式问题，详见 [pairs.py](pairs.py)。不使用自动变异的隐藏用例，一些变异输入违反题目约束。原题示例可能在预训练中见过。

训练集为 formation 的 60 题。新题 39 道，来自原项目评测集 10 题、预跑池 4 题、未分入项目各集合的 25 题。新题指这次微调从未训练过的题。题号和去掉空白、数字归一后的题干均不重复。36 道新题除对照的两例外还有其他原题样例。评测用例总数 142。样例难度、长度和答案分布可能随输入规模一起变化。

**数据修订记录**　初筛时读取了修复及确认池，75 道候选中含 51 道修复题和 10 道确认题。发现这两个集合要保留后，在训练第 15–16 步、生成任何评测回答之前移除全部 61 道，补入 25 道未分配的题。没有对这些预留题训练或生成答案。训练集、主要比较、采样量和训练配置均未变。见[原配置](../../runs/full_rl/boundary-01/initial-plan.json)、[修订记录](../../runs/full_rl/boundary-01/eval-revision.json)和[实际配置](../../runs/full_rl/boundary-01/plan.json)。

## 运行与复查

Qwen3-1.7B 发布权重，关闭思考模式。种子 42 和 137 各跑两组，每组两卡。每遍随机排列 60 道题，共六遍。每步 12 题，每题四答，共 30 个批次。每次给分只运行一个例子，按空白分隔后的输出逐项比较。同题四答奖励相同则不提供梯度。复用原项目的 Slime、SGLang、全参数 GRPO 和 AdamW，学习率 0.000001，温度 0.75。每份答案最多生成 2048 个 token，即模型一次处理的文字片段，计数不含题干，包含实际生成的停止符。

训练结束后从末次权重重新采样，新题每题 16 份，训练题每题 4 份。独立隔离执行原题所有样例。无法提取程序、未正常结束、运行错误或超时均在相应样例判失败。两组用相同的题序和抽样种子。每次重复的第一步核对全部生成片段是否一致。

从仓库根目录复核已有实验，使用本机训练环境。汇总脚本检查完整性，写入运行目录的 results.json 和 questions.csv。

~~~bash
source experiments/boundary_rl/env.sh
"$JUDGE_PY" experiments/boundary_rl/checks.py
"$JUDGE_PY" experiments/boundary_rl/summary.py
~~~

在空闲的八卡节点上复现训练时，指定新目录。启动脚本在后台运行，日志在该目录。全部八个评测分片进程写出 complete 标记后再汇总。

~~~bash
export BOUNDARY="$PWD/runs/full_rl/boundary-02"
source experiments/boundary_rl/env.sh
FREEZE=1 "$JUDGE_PY" experiments/boundary_rl/pairs.py
"$JUDGE_PY" experiments/boundary_rl/checks.py
bash experiments/boundary_rl/launch.sh
~~~

## 延长到 400 步

[论文训练量对比](TRAINING_BUDGET_zh.md) · [400 步结果](LONG_RESULTS_zh.md) · [运行进度](../../runs/full_rl/boundary-400/PROGRESS_zh.md) · [逐题数据](../../runs/full_rl/boundary-400/question_scores.csv)

延长实验沿用原题库文件与抽样设置，核验两个文件的哈希值。400 个批次共 80 遍，提前指定第 30、60、100、200、400 步评测。每次按同一题序重新生成，使用固定的评测随机种子。判题在隔离进程内执行。评测不更新模型和优化器，不依据评测结果挑选模型。另按相同题号算第 400 步相对第 30 步的偏好差变化，完整保留中途各次结果。

旧实验只保留了低精度模型权重和逐步生成记录。训练脚本先从发布权重重放已记录的 30 步更新，检查所得权重与旧文件是否逐项一致。本次四组均未通过完全一致检查，因此重新载入发布权重、清空优化器状态，从第一步开始完整跑 400 步。第 30 步也在新训练中重新测量。重放未计入训练量。每 50 步及评测前将高精度参数与优化器状态滚动保存在节点的 /dev/shm/boundary-400，各评测点模型权重和记录保存在共享运行目录。

从仓库根目录复核本次运行。核对抽题顺序、采样编号、奖励、优势、分片完整性和各时点覆盖次数。绘图使用装有 Matplotlib 的系统 Python。

~~~bash
export BOUNDARY="$PWD/runs/full_rl/boundary-400"
source experiments/boundary_rl/env.sh
"$JUDGE_PY" experiments/boundary_rl/trajectory.py --verify
"$JUDGE_PY" experiments/boundary_rl/old_exposures.py
/opt/conda/bin/python experiments/boundary_rl/plot_trajectory.py
~~~

新开一次 400 步运行时，需要保留 boundary-01 原始短训文件，使用未占用的新目录。八张卡空闲时运行以下命令，训练在后台执行，进度脚本仅汇总已完成的检查点。绘图脚本默认读取本次 boundary-400 运行。

~~~bash
export BOUNDARY="$PWD/runs/full_rl/boundary-400-repeat"
bash experiments/boundary_rl/long.sh
source experiments/boundary_rl/env.sh
"$JUDGE_PY" experiments/boundary_rl/trajectory.py --watch
~~~

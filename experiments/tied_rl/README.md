# P0 · 单独恢复满分组的学习信号能带来多少收益？

[运行状态](../../runs/full_rl/tied-01/status.json) · [训练前固定的方案](../../runs/full_rl/tied-01/plan.json) · [回放](../../runs/full_rl/tied-01/replay.json) · [审计分类](../../runs/full_rl/tied-01/replay-audit.json) · [原实验](../partial_rl/RESULTS_zh.md)

## 怎么回答

复用 partial-02 的基线与 A、C 两条已完成的轨迹。E 和 F 分别从原始 Qwen3-1.7B 发布权重重新训练，种子 42。每题生成四份程序，单测取第 2 条最小输入，四测包含这条输入。只有至少一份程序通过四测时，才有可能切换规则。

| 同题四答 | A | E | F | C |
|---|---|---|---|---|
| 单测全满分且已有四测通过者 | 单测 | 四测 | 单测 | 四测 |
| 单测已有分差且已有四测通过者 | 单测 | 单测 | 四测 | 四测 |
| 其余 | 单测 | 单测 | 单测 | 单测 |

每个分支训练 383 步，每步 12 题，每题 4 答，合计 18,384 份程序。训练只看前四条测试。独立进程在每次更新后复判八条。每条分支只在第 383 步做生成评测，覆盖 383 道训练题和 93 道留出题，每题 64 答，共 119 批、30,464 份程序。保留全部无效及截断的生成。

主比较为训练前选定的 80 道训练题上 E−F 的单次八测全过率。E−A 直接回答只改满分组比原规则多学到多少。F−A 衡量只改已有分差组的收益，C−A 衡量一起改的收益，C−E−F+A 衡量交互。使用按题配对重抽 5,000 次的 95% 百分位区间。除主比较外均属探索性。分别报告训练题和留出题。单训练种子无法估计重训误差。改变奖励会改变活跃组数和后续生成分布，无法据此分离等量更新下的效率差异。

## 固定 A 组的程序回放

用原判前四条重新计算各规则下的奖励和优势，再用独立审计结果分类。全部 4,596 组中，E 恢复 607 个原本没有分差的满分组，F 改变了 288 个原本有分差的组，两者不重叠。每组分别核对，两种干预合起来覆盖 C 相对 A 改变的全部 895 组。

| 题集 | E 新获正优势的程序 | 其中八测全过 | 其中审计明确答错 | F 失去正优势的程序 | 其中审计明确答错 |
|---|---:|---:|---:|---:|---:|
| 主分析 80 题 | 599 | 525 | 57 | 170 | 151 |
| 全部 383 题 | 1,123 | 839 | 192 | 410 | 346 |

审计明确答错要求后四条至少有一次正常运行但输出错误。其他程序可能存在超时、运行异常等情况。上表按程序计数，同一题可出现多次。回放只能说明同一批程序会怎样获奖，无法预测重新训练后的全过率。

## 运行与复核

本机沿用 partial_rl 已准备好的训练环境。新实验从仓库根目录执行以下命令。恢复现有运行时使用原 OUT 并跳过 prepare.py，调度器有本机互斥锁。

~~~bash
export OUT="$PWD/runs/full_rl/tied-new"
source experiments/tied_rl/env.sh
python experiments/tied_rl/prepare.py
python experiments/tied_rl/replay_audit.py
nohup setsid python -u experiments/tied_rl/launch.py >> "$OUT/launch.log" 2>&1 </dev/null &
~~~

调度器最多并行使用两张空闲 GPU，每 15 秒检查一次。只有一张时先启动 E。独立复判、终点评测、按题统计、压缩权重还原校验依次按条件触发。训练每 32 步滚动保存本机优化器，在 32、96、192、288、383 步保存共享盘压缩权重。本机缓存使用 /dev/shm/rsi_partial 下的同名目录，节点重启不保留。状态文件中的 steps、audits、graded 分别以 383、383、119 为完成值。最终读取运行目录的 RESULTS_zh.md、means.csv、contrasts.csv、training-windows.csv 和 diagnostics.csv。以 complete.json 为完成标志。

## A、C、E、F 多种子复现

[总进度](../../runs/full_rl/tied-replications-01/status.json) · [固定计划](../../runs/full_rl/tied-replications-01/plan.json) · [种子 142](../../runs/full_rl/tied-01-s142/plan.json) · [种子 242](../../runs/full_rl/tied-01-s242/plan.json)

原实验的完成标记、终点报告和统计文件通过校验后，依次运行 142、242。每个种子下 A、C、E、F 都从发布权重开始，最多占用两张空闲 GPU。每轮用训练种子加轮号洗牌，轮号为 0 到 11。每份训练回答的随机数编号为训练种子乘 1,000,000 加步号乘 128 再加批内序号。这样三个种子的题序和抽样流互相错开，同一种子内四个分支逐位置配对。每次训练沿用原有的 383 步和每题四份程序。保留原始基线、分组、评测题序及每题 64 个评测编号。93 道留出题沿用原划分，不能当作新的独立确认集。

主比较仍为 80 道训练题上的 E−F。分种子报告原始差值和按题配对区间，另报两个新增种子的均值、三个种子的均值和样本标准差。三个种子不足以精确估计重训波动。各自的训练和评测结果写入 tied-01-s142 和 tied-01-s242，全部完成后在 tied-replications-01 生成 RESULTS_zh.md 和 contrasts.csv。

在原节点从仓库根目录启动或恢复队列。prepare 会校验现有计划和输入，run 通过锁阻止重复启动。新分支仅在训练期间保留本地滚动优化器，五份 BF16 权重均在共享盘保留并检查还原。原实验的缓存不变。

~~~bash
source experiments/tied_rl/env.sh
python experiments/tied_rl/replicate.py prepare
nohup setsid python -u experiments/tied_rl/replicate.py run >> runs/full_rl/tied-replications-01/queue.log 2>&1 </dev/null &
~~~

单独复查轨迹时需同时指定 OUT 与 RSI_TRAIN_SEED，例如在新终端运行以下命令。

~~~bash
export OUT="$PWD/runs/full_rl/tied-01-s142" RSI_TRAIN_SEED=142
source experiments/tied_rl/env.sh
python experiments/tied_rl/preflight.py
~~~

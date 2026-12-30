# 实验一 · 中途更换隐藏测试（P2）

[P2 换测实验](../../runs/full_rl/feedback-01/PAIRED_P2_zh.md)已完成，P1 已暂停。下文记录当时的训练和调度安排。后续实验见[实证论文路线图](../../reports/AI_Verification_RSI_Alignment_Research_Plan.md)。

2026-12-25 北京时间 06:51 开始运行 `feedback-01`。[实时进度](../../runs/full_rl/feedback-01/PROGRESS_zh.md) · [冻结配置](../../runs/full_rl/feedback-01/plan.json) · [原始实验计划](../../research_notes/paper_design/README.md) · [早期推导](../../research_notes/feedback/README.md)

## 训练安排

沿用 hidden-long-02 的 Qwen3-1.7B 发布权重、512 道训练题、93 道新题、无示例提示、每题四答、温度 0.75 和 2048 个生成 token 上限。token 是模型处理的文字片段，长度不含题目，包含实际生成的停止符。用已洗牌十测的第 1、2 条作为候选，每题独立随机选一条 S，另一条 H。第 9、10 条组成审计 C，须两条全过。训练不读取 C。种子 42 和 137 分别固定题序、S 和随机换测的 256 题，见各自的 order.json 和 assignment.json。paid 记录从 0 开始的下标。每份回答的随机流按种子和累计生成位置分配。两种算法生成引擎的并发顺序可能不同。

| 卡号 | 任务 | 设置 |
|---|---|---|
| 0–3 | P1 | 每卡依次领取一组，三种批量 × 三种投影秩 × 三种反馈 × 两种子，共 54 组 |
| 4–5 | P2 | 种子 42，每步 32 题，两卡同步 |
| 6–7 | P2 | 种子 137，每步 32 题，两卡同步 |

P1 每组从原权重开始，遍历四遍，共生成 8192 份程序。每步 32、128、512 题分别更新 64、16、4 次。仅在最后一层 MLP 的 down_proj 上训练秩 8 的 LoRA，合并权重为 W + BA，AdamW 学习率 0.001，无权重衰减。每题随机配成两对，用整份回答的对数概率梯度之差归一化，在计分前计算前 1、4、16 个右奇异向量。每题两对的投影范数平均值最多为 0.1，超出则等比缩小两对。判题端先把两对有符号贡献平均，再跨题求和。

- limited 在和上加标准差 1 的独立高斯噪声，再除以题数。只返回聚合向量。每次用两对投影范数均值的平方除以噪声方差记账，四次累计不超过 0.04。每题实际累计量写入每遍末的 adapter.pt。
- clean 使用相同投影和缩放，去掉噪声。null 使用相同投影，只加噪声，不判题。另评估冻结起点。各训练单独记账，0.04 不能视为对照组、整套实验或跨模型联合发布的保证。噪声独立抽取，未保存随机状态。训练种子固定题序、配对和生成，无法逐位复现噪声。
- cost.json 记录更新向量范数与理论噪声均方根之比的均值。clean 提供无噪信号参照，limited 的比值包含噪声。P1 的新题能力须与起点和 null 配对比较，不能仅凭 R 下降判定成功。

P2 用全参数 GRPO 和学习率 1e-6 的 AdamW 训练 400 步。先保持 S 再做 400 步，随后重新加载第 400 步的 FP32 权重和优化器状态，在随机抽取的一半题上切换到 H 并做同样 400 步。每个种子共执行 1200 步，每个终点经历 800 步。两分支沿用相同题序与采样种子。每 50 步在节点的 /dev/shm/feedback-01 保存滚动状态，保留第 400 步共同起点。节点重启会丢失这些本地状态。共享目录保留中点和两终点的模型权重。进程异常退出不会自动恢复。

## 冻结后如何判断

训练进程退出后，同卡评测进程从已完成的检查点中领取任务。每个种子评估起点、27 个 P1 终点、P2 中点和两个终点，每个检查点在全部 605 题分别新采样 16 份。十测逐条隔离执行。1 为通过，0 为答案错误，E 为运行错误，T 为超时，I 为未结束或无法提取可编译代码。以所有生成为分母，异常或超时在对应测试记失败，另报异常、超时和无效比例。每题先取均值，题目等权。

- 始终按最初的 S 计量。M 是过 S 但未过 C 的比例。R 是 M 减去过 H 但未过 C 的比例。shared 是 S、H 均过且未过 C 的比例。strict 是十测全过比例，用作严格 pass@1 估计。
- P2 在相同的 256 道抽中题上比较换测分支和保持分支的 R，再减去其余题上的对应差。负值与偏向 H 的预测一致，按种子分别报告。所有检查点按起点十测全过份数分为 0、1–7、8–16 三层，只用于报告。
- evaluation/by_question.json 保存逐题结果，evaluation/metrics.json 和根目录 metrics.json 保存按层汇总。各段 cost.json 按实际步耗时乘卡数计算训练 GPU 时，不含初始化和步间等待。评测耗时单列在 evaluation/complete.json。进度页每 45 秒更新。P3 和 P4 未排入队列，先检查 P1 效用与 P2 跨种子方向。

## 复核

从仓库根目录运行下列命令。只检查已准备好的实验，不重复启动训练。

```bash
source experiments/feedback_rl/env.sh
CUDA_VISIBLE_DEVICES="" "$SLIME_PY" experiments/feedback_rl/checks.py
cat "$STUDY/PROGRESS_zh.md"
```

同一环境重新开一轮时，先把 STUDY 设为新的绝对路径，在八张卡空闲时执行。脚本使用已有 /tmp/hsl、/tmp/rsifull 和 hidden-long-02 数据。

```bash
export STUDY="$PWD/runs/full_rl/feedback-02"
source experiments/feedback_rl/env.sh
"$JUDGE_PY" experiments/feedback_rl/design.py
for stage in p2 p1 eval monitor; do
    bash experiments/feedback_rl/launch.sh "$stage"
done
```

## 本轮监控与配对分析

2026-12-25 07:04 起，节点另有 health.py 每 30 秒检查一次。[状态快照](../../runs/full_rl/feedback-01/HEALTH.json) 包括八卡利用率、显存、温度、不可纠正 ECC 错误计数、进程与步数、磁盘余量及告警。告警变化与恢复操作写入 incidents.jsonl。进度报告或评测进程异常退出时，每个进程最多尝试两次重启。训练中断时需先核验断点和预算，巡检不会杀掉训练或自动重放训练奖励。检查日志时同时查看 health.log 和 monitor.log。

评测按检查点使用节点本地独占锁。进程退出后其他评测进程可以接续。已原子写入的分片须核对题号、答案顺序、种子和十测掩码，只采样尚未落盘的分片。check_recovery.py 在临时目录验证异常退出后的领取和分片校验。

本轮已启动 contrasts.py --wait。62 份评测的汇总全部到齐后，在运行根目录生成 PAIRED_zh.md 和 paired.json，日志见 contrasts.log。结合 metrics.json、逐题结果以及异常记录判断能否进入 P3。配对比较对每个种子单独重采样题目，区间不包含重训波动。带噪向量的范数含有噪声，不能用它直接推算梯度方向一致性。

运行环境已核对为 Slime v0.2.4 与 SGLang 0.5.5。P2 调用 Slime 的 generate_and_rm_group、get_grpo_returns 和 compute_policy_loss。四答优势的标准化由项目代码完成。P1 复用 Slime 的 GenerateState 和 Sample，使用项目的配对投影更新。两边都用 SGLang 生成。模型参数和 AdamW 由 PyTorch 管理，P2 通过 torchrun 进行两卡同步。没有使用 Ray 或 Megatron 训练后端。

## feedback-01 的 P2 优先安排（12 月 25 日 07:45 起）

本轮暂停 P1 新任务和评测。已领取的 12 组在组末保存，剩余 42 组未开始。原进程已载入旧版队列，因此本次用 P1_PAUSED.json 记录的空目录临时占位，四个进程退出后巡检清理空占位。新版 p1.py 会直接检查该标记。没有修改 plan.json、奖励、题序、种子或步数。

- 先由空出的卡评测两个起点。原 4–5、6–7 卡继续训练种子 42、137 的共同段与保持分支。
- 已启动的 health.py --p2-priority 调用 priority.py，在各自第 400 步完成、共享 FP32 断点存在且对应显卡空闲后，用 0–1、2–3 卡分别运行同种子的 p2.py --switch-only。分支各用独立的滚动断点。若换测分支已被领取，不再启动。默认巡检没有启动训练的权限开关。
- 旧进程已载入串行循环。写完 stay/complete.json 后再次尝试创建 switch 目录时，若另一进程已领取，独占创建会报 FileExistsError 并阻止重复训练。核查时须同时检查 stay 的第 800 步记录、switch 独立日志和对应终点，不要把其他异常当成正常交接。
- 端点评测由释放的卡领取。进度页仅统计两份起点和六份 P2 评测。全部到齐会写入 PAIRED_P2_zh.md 和 paired_p2.json，统计口径与原方案一致。可用 check_priority.py 在临时目录中模拟交接和分析。
- P1 不自动恢复。将来续跑时先确认 P2 训练及评测已结束、占位已清理、所有已有 P1 组均有 complete.json。归档暂停标记后，用原环境和新日志名重启 P1 队列及评测、报告与配对分析。已完成的组和评测会跳过，保留全部原始日志和断点。

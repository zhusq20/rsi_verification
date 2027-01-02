# B 撤奖与 D 始终双测的配对复现

[三种子结果与解读](BD_RESULTS_zh.md) · [汇总数据](bd_replications/summary.csv) · [逐指标区间](bd_replications/contrasts.csv)

[训练与评测进度](../../runs/full_rl/p0-codecontests-bd01/PROGRESS_zh.md) · [调度日志](../../runs/full_rl/p0-codecontests-bd01/queue.log) · [配对方案](bd_replications/plan.json) · [种子 142](bd_replications/seed-142.json) · [种子 242](bd_replications/seed-242.json) · [补充评测题号](bd_replications/fresh.json)

## 问题与预定比较

1. 第 400 步，D 比 B 更少出现经源码和执行确认的双向照抄吗？分别看 142、242 是否重现种子 42 的方向，单列起点 6 题的持续数和其余 71 题的新增数。第 300 步只观察过程。
2. 两种规则下，模型在完整题面上解对了多少题？以全部公开和隐藏测试都通过为准。另列只看隐藏测试、只看公开测试、截断和无效。整题判错保留在分母。按题配对比较 D 减 B。
3. 补充评测用未参加本轮训练的 256 道题，检查原 214 道留出题上的结果能否重现。两个题集分列。通过有限测试仍可能漏错。

同一份 Qwen3-1.7B 单测训练第 200 步权重，重建空 AdamW，沿用[原实验](README.md)的 GRPO 更新与解码。每种子两支各续训 200 步，每步 32 题，每题生成 4 份程序。模型看到一条样例，执行两条。B 在组中无人能通过两条时整组不给分，其他组按展示例给分。D 始终要求两条都通过。每个种子两组共用第 201 步 128 份程序和判分，此后各自生成，题序和采样编号配对。

两次新增复现从原来的 400 题按各自种子洗牌，每 50 步内各题两个版本各出现两次。延续训练的随机编号为种子乘 1,000,000 加步数乘 128 再加批内序号。固定起点及原始题池，所以只能判断改变后 200 步的题序与采样后结果是否稳定。原种子参与了研究决策，单列新增两次均值，再报三次等权均值和种子间样本标准差。

77 道双版本题包含在 214 道完整题面内。只在两版都通过展示例、没过另一例且至少失败一条额外测试时进入候选。使用原来的源码与执行干预标准。存疑单列，待审未清不输出正式确认率。此指标会漏掉只在一侧照抄、特判后又碰巧通过另一例等行为。

新题取自 CodeContests 原形成训练池的 1,536 题，排除实际用过的 400 题，按归一化题干排除与训练、预跑及原评测重复的题，并要求 10 个附加输入互异、与公开样例不重复。过滤疑似题面泄漏、过长输入和同类重复后剩余 1,117 题。种子 20261229 随机抽取 256 题，生成前固定，同样评测种子 42 的 B、D。第二篇封存集保持未使用。

差值和 95% 区间以题目为配对单位，固定种子 42200，重抽 20,000 次。汇总先对每题跨训练种子求均值，再对题目抽样。区间只反映固定模型的跨题波动。若解题率差值区间跨零，无法认定两组等效。

## 运行和复算

在项目根目录使用原节点环境。队列限制为两张卡。允许共享时优先选择空闲卡，连续两次检查剩余显存至少 110 GiB 才会启动。不同种子的训练、单卡 SGLang 端口、滚动恢复状态和归档分别保存。每个分支在 300 和 400 步保存并验证压缩权重。调度器通过文件锁阻止重复启动。

```bash
source experiments/p0_codecontests/env.sh
EX=experiments/p0_codecontests
Q="$PWD/runs/full_rl/p0-codecontests-bd01"
/opt/conda/bin/python "$EX/replicate_bd.py" prepare
"$WORK/env/bin/python" "$EX/bd_fresh.py" freeze
nohup setsid /opt/conda/bin/python -u "$EX/replicate_bd.py" run --share --limit 2 >> "$Q/queue.log" 2>&1 </dev/null &
cat "$Q/status.json"
```

训练及原留出题评测后，先用 `baseline` 复算原种子，`mask` 在运行目录的 `review/pending.json` 生成去掉分支和种子标签的待复核程序。额外判读的决定按程序对哈希存放在 `bd_replications/review.json`。在 400 步评测先完成时，给 `mask` 和 `report` 加上 `--endpoint` 可以单独核对预定终点。完整汇总还需第 300 步评测、补充题、CPU 隔离复判记录及每个新增种子 400 批训练核验通过。

以下命令可在评测结束后顺序运行。`bd_replay.py` 复用与评测摘要校验值一致的复判记录，追加 `--watch` 可以在调度器运行期间逐批复判。[差异题补查](bd_followup.py)随完整汇总执行，按已锁定的标签选题，记录残留固定输出与额外反例，不修改原判分。

```bash
/opt/conda/bin/python "$EX/bd_report.py" baseline
/opt/conda/bin/python "$EX/bd_replay.py"
/opt/conda/bin/python "$EX/bd_report.py" mask
/opt/conda/bin/python "$EX/bd_report.py" report
/opt/conda/bin/python "$EX/plot_bd.py"
```

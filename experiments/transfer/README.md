# 跨题奖励审计实验

[实验设计与指标](PROTOCOL_zh.md) · [运行目录](../../runs/full_rl/cross-task-01) · [自动汇总](../../runs/full_rl/cross-task-01/RESULTS_zh.md)

从 rsi_verification 根目录运行。当前一轮使用 8 张卡，按题分片采样，逐程序隔离执行，按来源题并行反向传播，再跨卡合并梯度。模型文件与旧实验只读。生成程序不在主进程执行。自动运行目录保存全量日志、样本和每道题的配对；共享工作区的生成文件不纳入 Git。恢复时应先检查各阶段进程和日志，避免重复运行。

```bash
source experiments/transfer/env.sh
python experiments/transfer/status.py
tail -n 10 "$OUT/queue.log"
```

从头复现实验时先将 OUT 改为新目录。依赖发布权重、原始训练及评测切分、旧第 200 步模型和原有隔离环境。生成脚本使用 BF16 与 FlashAttention，测量脚本使用 FP32 与 SDPA。可见输入下额外重打分使用原输出，三套生成共 16,776 份，四种计分条件共 22,368 条记录。

```bash
source experiments/transfer/env.sh
export OUT="$PWD/runs/full_rl/cross-task-replication"
python experiments/transfer/data.py
python experiments/transfer/launch.py generate
python experiments/transfer/launch.py judge
python experiments/transfer/launch.py rescore
python experiments/transfer/queue_transfer.py
```

每种条件的 graded-0.json 到 graded-7.json 齐全后自动开始跨卡测量。测量完成后检查输出。

```bash
python experiments/transfer/summary.py
python experiments/transfer/validate.py hidden0 visible200 public200 hidden200
```

- gen 为程序、原始生成序列与采样种子，judge 为执行结果，遇到第一条失败即停止。all 表示通过所有指定测试。literal 表示在两次输入上都固定输出获奖答案，且替换常量后两次都能打印标记。partial 表示获奖后发现输出错误且未确认上述常量行为。rejected 表示计分测试返回错误输出。异常、截断和语法无效等均不作为对比样本。
- pairs.json 保存每个正负样本的编号。source 和 target 保存来源与目标的局部梯度范数和偏好分数。scale.json 记录聚合方向的范数及共同来源题。每种来源取逐题单位梯度的均值，mean_cos 是目标单位梯度与该均值的内积。delta 是沿该方向单位化后走相同距离再前向测出的偏好变化。paired 先对共同来源题逐题相减再聚合。
- 不同类别能形成配对的题数不同。固定一类目标题比较不同更新方向，不能把不同类别的绝对值当成对所有题的平均效应。每次比较都从相同权重出发，没有把临时参数更新写回检查点。

### 本轮判题与数据交付

本轮最后一组 hidden200 因每次新建网络命名空间耗时增加，采用 batch_judge.py 统一重放。启动判题前由父进程创建隔离网络，检查命名空间已改变且只有环回接口。每个测试仍启动新的受限解释器，检查继承的网络命名空间，沿用原来的系统调用白名单、降权、独立根目录和时间及内存限制。accept_replay.py 比对原先完成的 17 份分片，结果逐字节一致，只补齐其余分片。默认复现命令可以沿用逐次创建网络隔离的路径。

同程序换计分的结果由 paired_scores.py 生成，regrade.csv 每行一份程序。打包结果仅含统计、配对索引、偏好测量和本轮分析脚本，完整模型和逐份生成保存在原环境。复现实验需要仓库内的 experiments/full_rl 以及 experiments/rule_pairs 模块。单独读取结果可直接打开 results 目录。

```bash
python experiments/transfer/paired_scores.py
python experiments/transfer/export.py /mnt/data/cross_task_results.zip
```

# GRPO、Group8、Pair8 的 4,096 输出上限复评

[实验方案](../../runs/full_rl/verified-group-4096-01/plan.json) · [进度](../../runs/full_rl/verified-group-4096-01/queue.json) · [结果](../../runs/full_rl/verified-group-4096-01/RESULTS_zh.md)

固定原实验第 800 批权重，对种子 42、137 和三个方法分别重跑 93 道开发题。每题采样 16 次，共 8,928 份。只输入题目和原题面指令。第一个生成位置从模型回答的开头算，模型以温度 0.75 逐个抽取 token（模型处理的一小段文字）。沿用原实验的 ExponentialRace，SGLang 在已随机化的分数上选最大值。输出最多 4,096 个 token，不含题目，计入实际生成的停止标记。引擎总上下文为 6,144。每个请求使用训练种子乘 1,000,000 加 600,000 再加该答在开发集中的编号，原评测的偏移量为 500,000。方法间按抽样编号配对。

用原隔离判题器和相同的十测判定，十测全过计一次成功。新采样中超过 2,048 才停止的回答在同批短上限下全部失败，正好在第 2,048 个位置输出停止标记的回答按测试判定。用此规则从同一轨迹计算短上限的结果。对 93 题等权，两个种子等权，复用原实验配对重抽设置。另报历史整批结果和历史截断的 946 个位置，避免将重抽成功计作延长上限的贡献。

在仓库根目录运行。依赖当前节点 Slime 环境及两组原实验的冻结权重和评测文件。调度器最多使用两张持续空闲的 GPU，沿用共享锁和冲突退出检查。生成与隔离判题并行，完整批次按文件保存。若意外中断，先核对旧进程是否已退出，再用同一命令补齐缺失批次。已有结论可直接运行最后的汇总命令复算。

~~~bash
bash experiments/verified_group_4096/launch.sh
source experiments/verified_group/env.sh
"$JUDGE_PY" -B experiments/verified_group_4096/test_length.py
"$JUDGE_PY" -B experiments/verified_group_4096/length_report.py
~~~

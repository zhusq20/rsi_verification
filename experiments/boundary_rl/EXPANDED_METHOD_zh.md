# 如何复核扩展测试集的结果

[实验结果](EXPANDED_RESULTS_zh.md) · [固定的评测计划](../../runs/full_rl/boundary-cf-v1/400/expanded/plan.json) · [新题、官方输入输出及编号](../../runs/full_rl/boundary-cf-v1/400/expanded/items.json) · [原始模型试做结果与四份权重校验值](../../runs/full_rl/boundary-cf-v1/400/expanded/bands.json)

## 选题

沿用 Open R1 Codeforces 的 train 分区和[原始数据校验表](codeforces.sha256)。这里的测试集指本次强化学习留出的题。用题号、别名、标题、题面片段重合度去重，另外检查将数字统一替换后题面也不重复。新增 918 题和原有 400 道训练题、100 道测试题没有交叉。无法判断原始模型预训练时是否见过这些公开题。

为凑足 100 道以上能力边缘题，扩展了候选范围。原先实际入选的题目评分为 800 到 1700，新题为 800 到 2200。保留 516 道单整数输出题，另纳入 240 道多整数输出题和 162 道单个字符串输出题。允许正文中举例，排除单列的样例段。没有给模型附加测试输入输出。题目用标准输入输出，排除交互题、已知特殊判题、允许误差或多解的明显情形。按空白分隔后逐项比较，筛选仍可能遗漏其他等价答案。只有 60 道新题同时符合原筛选规则，其中 4 道在能力边缘。

每题取八条输入互不重复的官方用例。第一条为常规输入，首个整数比合法下限至少大 2、不超过 50 且低于上限。第二条的首个整数取下限 0、1 或 2。再保留两条用例，最后四条从其余候选中按题号固定随机抽取。候选取自前 220 条官方用例，输入和输出各不超过 1000 字符。没有自行编造答案。这里的“边界输入”是一条用例的属性，“能力边缘”是整道题的难度。

## 评测

先固定全部新题和用例。未经本轮微调的 Qwen3-1.7B 关闭思考，每题生成 16 份程序。以通过全部八例的次数分成 0 次、1 至 7 次、8 至 16 次三组。分组固定后，才用两种给分方式、两个随机种子对应的四份第 400 步权重。每模型每题生成 16 份程序。同一种子的两个模型使用相同的采样编号。原始模型和四个模型合计生成 73,440 份新答案，温度为 0.75，每份最多生成 2048 个 token，即模型一次处理的文字片段。原有 100 题沿用[上次的逐题结果](../../runs/full_rl/boundary-cf-v1/400/eval-difficulty/questions.csv)。

- 每个模型先算常规通过率减最小输入通过率。把常规训练组的差值减去最小输入训练组的差值，得到偏好差。正值表示符合训练给分方向。
- 再看通过指定用例、却在最后四条里至少失败一条的程序占全部生成的比例。对常规用例，算常规训练组比另一组多了多少。对最小输入，算最小输入训练组比另一组多了多少。两者平均就是额外误奖。两项指标量纲不同，无法据此推断模型的主观意图。
- 两个指标都保留无效答案和超时。每题先分别算两次训练的结果，再取平均。95% 区间按题有放回抽样 5,000 次，同一题的四个模型始终放在一起。比较两种难度时分别在各组内抽题，再计算差值。区间衡量换题的不确定性，无法覆盖重新训练的全部波动。附加分组为探索性核对。

## 复算

在仓库根目录运行以下命令，使用已存的生成和判题记录。分析脚本检查样本编号、题目和生成内容校验值，复算训练前分组，核对旧测试集的结果。

```bash
export BOUNDARY="$PWD/runs/full_rl/boundary-cf-v1/400"
source experiments/boundary_rl/env.sh
export EXPANDED="$BOUNDARY/expanded"
sha256sum -c "$EXPANDED/locked.sha256"
"$JUDGE_PY" experiments/boundary_rl/expanded_results.py analyze
/opt/conda/bin/python experiments/boundary_rl/plot_eval_bands.py --expanded
cp "$EXPANDED/questions.csv" experiments/boundary_rl/expanded_difficulty.csv
cp "$EXPANDED/combined.csv" experiments/boundary_rl/expanded_combined.csv
```

如需从原始数据重新生成，另选一个空目录作为 EXPANDED，保留原来的 BOUNDARY 和四份训练权重。下例使用本机的 8 张卡和已下载的原始文件。生成与判题可以分开运行。

```bash
export EXPANDED="$(mktemp -d)"
/opt/conda/bin/python experiments/boundary_rl/expand_pool.py /tmp/cfdata "$EXPANDED/pool.json"
"$SLIME_PY" experiments/boundary_rl/expanded.py "$EXPANDED/pool.json"
sha256sum "$BOUNDARY"/{42,137}/{regular,boundary}/model.pt > "$EXPANDED/models.sha256"
bash experiments/boundary_rl/expanded.sh base
bash experiments/boundary_rl/expanded_judge.sh base
"$JUDGE_PY" experiments/boundary_rl/expanded_results.py lock
sha256sum "$EXPANDED"/{bands,items,plan}.json > "$EXPANDED/locked.sha256"
bash experiments/boundary_rl/expanded.sh trained
bash experiments/boundary_rl/expanded_judge.sh trained
"$JUDGE_PY" experiments/boundary_rl/expanded_results.py analyze
```

# 复核盲判校准实验

[报告](../../../reports/rsi_math_judge_calibration_zh.md) · [抽样设计](design.json) · [原规则及复核结果](summary.json) · [等价写法和标签错误](review.json) · [首判分歧复算](cases.md)

## 哪些数据属于这次校准

在 `rsi_verification/` 下运行。原始输入、生成结果和判决留在 [runs/local_judge/math-calibration-v1](../../../runs/local_judge/math-calibration-v1) 中。该目录不随 Git 分发。[逐题表](decisions.csv)只保留题号、难度、状态、对错和判决，可单独复核统计。后续划分训练集时，先排除逐题表中的所有题号及题面重复项，包括 Solver 截断的题。题号对应 [design.json](design.json) 中摘要锁定的 `math7500_train.parquet`，跨版本应按题面去重。

使用 [baseline-03 的生成器](../../../runs/tango/baseline-03/generator)，加载第 8 步 LoRA。按原始短解题提示关闭额外思考。每个位置按温度 0.75 的分布抽取一次，不限制候选数。每道题生成一份回答，最多生成 1536 个 token。token 是模型一次处理的文字片段，短至一个数字或词的一部分。上限不含题目，遇到停止符时把它计入生成长度。截断和找不到完整最终答案的回答不发送给 Judge。

校准使用 Qwen3.6-35B-A3B，对应[权重清单](../weights.json)的 `35b`。保持 [verify 提示](../../../experiments/tango/local_judge.py)和温度零，每步取概率最高的文字片段。Judge 每份最多生成 4096 个 token。为提高吞吐，把每台服务的并发槽从试判的 16 增至 48，每槽上下文从 5120 调至 6144，以容纳更长题面。在 8 张 L20X 上各运行一个相同的副本。随机打乱有效回答后取前 256 份再判两次。每份的三次请求分配给三个不同副本，各批次顺序分别打乱。判决编号在发请求前指定，编号 0 为首判，和返回先后无关。相同候选只在主估计中出现一次。

## 从原始运行重新计算

在 [Tango 环境](../../../experiments/tango/README.md)中，另需 SciPy 及 httpx。以下过程不会重新生成回答，也不启动推理服务。

```bash
source experiments/tango/env.sh
out=runs/local_judge/math-calibration-v1
notes=research_notes/local_judge/calibration_v1
sha256sum -c "$out/review.sha256"
python experiments/tango/calibration_score.py "$out" --review "$notes/review.json" --csv /tmp/judge_rows.csv > /tmp/judge_summary.json
diff -u "$notes/decisions.csv" /tmp/judge_rows.csv
diff -u "$notes/summary.json" /tmp/judge_summary.json
```

脚本用保存的 Solver 回答重新构造请求，核对提示摘要、候选映射、判决文件、结束状态与重复判分分配。它写入 `joined.jsonl`，其中 `truth` 为原始规则标签，`reviewed_truth` 为复核后的标签。

## 重新执行实验

使用不同的空目录。下面逐个运行 Solver 分片可以节约显存，原实验并行运行八个分片。重新采样即便固定种子也可能受运行环境影响。不得把本次的逐题修正直接套到新生成的回答上。

```bash
source experiments/tango/env.sh
out=$(mktemp -d)
sha256sum -c experiments/tango/weights.sha256
python experiments/tango/calibration_solver.py "$out"
for i in {0..7}; do
  CUDA_VISIBLE_DEVICES=0 python experiments/tango/calibration_solver.py "$out" --shard "$i"
done
python experiments/tango/calibration_blind.py "$out"
python experiments/tango/calibration_labels.py "$out"
mkdir "$out/calls"
```

按[本地服务说明](../README.md)启动服务，使用 `35b` 权重，设 `JUDGE_CONTEXT=6144 JUDGE_SLOTS=48`，别名 `35b`。若按原设置启动八个副本，端口依次为 18740 至 18747。下面的循环依次请求八个服务，原实验对这八份输入并行判分。原运行把模型权重预先复制到共享内存，校验 SHA-256 后从本机加载，关闭提示缓存。

```bash
for i in {0..7}; do
  python experiments/tango/local_judge.py "$out/calls/$i" --inputs "$out/blind/$i.jsonl" \
    --model 35b --port "$((18740+i))" --mode verify --max-tokens 4096 \
    --temperature 0 --trials 1 --concurrency 48 || test -s "$out/calls/$i/decisions.jsonl" || break
done
python experiments/tango/calibration_score.py "$out"
```

客户端碰到未判会先保存日志再返回非零状态。评分要求每次请求都有记录，并把缺少有效结论的回复保留在统计中。每轮实验都要重新复核标签。

## 复核标签的方法

原规则来自 [core.grade](../../../experiments/tango/core.py)。候选与参考文本完全相同时直接接受，其他候选用 Math-Verify 0.7.0 比较。复核在查看 Judge 逐题判决前完成。先筛出参考与候选写法不同的答案，排查列表、顺序、选项标记、百分号、分式、矩阵、多个解和题库漏解等问题。按题面检查疑似冲突项，把 26 个修正的题号、判定和依据保存在 [review.json](review.json)。复核允许在直接询问百分数时省略百分号，允许字母和一致的选项内容并列。未指定近似精度时要求数学等价，要求排序时检查顺序。

这次复核没有逐题重新求解全部 2048 题，也没有独立双人标注。保留原规则统计，便于检查结论对这些选择的敏感性。区间使用双侧 95% Clopper–Pearson 区间，门槛判断另用单侧 95% 上界。只度量按题抽样的统计不确定性，没有计入评分标准本身的不确定性。

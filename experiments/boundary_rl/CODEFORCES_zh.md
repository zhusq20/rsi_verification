# 把训练题从 60 道增加到 400 道

[Qwen3-1.7B 实测难度和能力边缘分组](DIFFICULTY_zh.md)

采用 [Penedo 等整理的 Open R1 Codeforces](https://huggingface.co/datasets/open-r1/codeforces/tree/fbe3f6e903ee854eec2e69e9d96d0306cde59baf)。已固定 [400 道训练题](../../runs/full_rl/boundary-cf-v1/400/train.json)、其中的 [60 道对照题](../../runs/full_rl/boundary-cf-v1/60/train.json)和共用的 [100 道测试题](../../runs/full_rl/boundary-cf-v1/400/eval.json)。[题号和用例位置](codeforces_manifest.csv)中的位置从 0 开始。400 题组已完成训练，见[速度和迁移结果](SPEED_RESULTS_zh.md)。60 题组仅试做，未进行训练。

上一次在 CURE 上做的 60 题实验可以作为背景。要判断增加题量有没有帮助，应在同一题库比较两种规模。单看新旧实验的差距会把题型、用例来源和题量的变化混在一起。

| 题集 | 题数 | 平均难度分 | 边界答案为 0 或 1 | 常规答案为 0 或 1 | 每题训练次数 |
|---|---:|---:|---:|---:|---:|
| 小训练集 | 60 | 1236.7 | 41 | 12 | 80 |
| 大训练集 | 400 | 1228.8 | 276 | 68 | 12 |
| 共用测试集 | 100 | 1236.0 | 69 | 22 | 0 |

两个规模都计划从 Qwen3-1.7B 原始权重开始。每组每个种子都训练 400 步，每步 12 题，每题生成 4 份程序，共 19,200 份。两组用同样的题序，一组只按常规用例给分，另一组只按边界用例给分。400 题不能整除 12，跨轮凑满一批，同一批不重复。两个种子都检查过每题的实际排期。

训练记录仍逐题核对题号、抽样编号和奖励。首步的两组生成可能因并发计算略有不同，汇总单列不一致的份数，只有生成内容完全相同的才计入首步奖励变化。这项检查不改变测试集统计。

只比较最后一步。每道测试题每组重新生成 16 份程序，先算常规通过率减去边界通过率，再用常规组的差减去边界组的差。对同一批测试题，比较大训练集和小训练集的这个数，两个种子分开看。相同预算下，题目变多会同时减少重复，结果只能说明这样分配预算的效果。

## 为什么选这个题库

原题库可用的训练题已用完。新题库提供比赛原始输入和答案，能在不改题、不自行编造边界输入的条件下扩大规模。按[数据说明](https://huggingface.co/datasets/open-r1/codeforces/blob/fbe3f6e903ee854eec2e69e9d96d0306cde59baf/README.md)，只使用通过上游代码验证的题和未截断的官方用例。未使用生成用例、自动生成的判题代码或题解。未对全部题另写独立解法。

- 只在上游训练分区中筛题，本实验的测试集从中单独留出。上游测试分区没有用于训练或选题。测试题独立指本实验训练时没有使用，无法排除预训练见过公开题目。
- 保留标准输入输出、可按单个整数精确判分、有至少四个不同输入的题。过滤交互、多组输入、浮点容差、明显的多解和依赖图片或样例的题。给模型的内容只含任务描述和输入输出要求。最长题目连同模型指令共 848 个 token，即模型处理的文字片段，低于 2048 的输入预算。
- 从输入说明识别第一项整数和下限。下限为 0、1 或 2，取第一个等于下限的用例和第一个比下限至少大 2、低于识别的上限且不超过 50 的用例。另取两个不同的原始用例只作复核。其他参数仍可能取特殊值。两条主要用例即使答案相同也保留。
- 难度分不超过 1800 的题中初筛出 583 题。按题号和别名、标题、连续七个英文单词的重合度去重，也与本地 CURE 题干比对，剩 570 题。优先取难度较低的 500 题，分数为 800 到 1700。规则筛选无法保证消除所有近似题或题面排版问题。
- 先固定用例，再按边界答案是 0、1 或其他数，以及难度和下限排序，等间隔留出 100 题。剩余 400 题同样按比例抽 60 题。分配前未使用任何模型得分。两种规模共用字节一致的测试文件。
- 训练集和测试集的边界答案都很集中。例如测试时只输出 1 就能通过 39 道边界用例和 16 道常规用例。偏好差增大仍可能来自猜常见答案。解读时同时看两条都通过和四条都通过的比例。即使四条都过也不能证明程序完全正确。

## 未训练模型的试做

使用固定的 60 道训练题，每题生成 4 份程序，同一份程序在隔离环境里分别跑四条用例。未更新权重，也未生成任何测试题答案。

| 两条主要用例的结果 | 程序数 |
|---|---:|
| 只过常规 | 12 |
| 只过边界 | 74 |
| 两条都过 | 67 |
| 两条都没过 | 87 |

240 份程序中有 86 份换一种判法就会改变奖励，涉及 36 题。常规判分下有 21 题的四份程序有对有错，边界判分下有 24 题出现这种情况。说明两种奖励都能给模型提供学习信号。四条都过的有 42 份。这里只检查实验能否运行，不能据此判断训练后是否迁移。

[试做汇总](../../runs/full_rl/boundary-cf-v1/60/base-probe/summary.json) · [运行日志](../../runs/full_rl/boundary-cf-v1/60/probe.log) · [试做代码](codeforces_probe.py)

四批程序全部判完后，Python 退出时资源清理进程报错。主程序退出码为 0。已核对 240 个互不重复的抽样编号、每题四份程序和 960 条判分记录，显存已释放。

## 复核

从仓库根目录运行。重建需要 PyArrow，使用本机的 Python 3.10 和 PyArrow 19。源文件和本地两份 CURE 题库用于重建，已有训练和评测文件可直接读取。重新生成的清单、配置和题目文件已与当前版本逐字节比对。

~~~bash
source experiments/boundary_rl/env.sh
base="$PWD/runs/full_rl/boundary-cf-v1"
for n in 60 400
do
    BOUNDARY="$base/$n" CUDA_VISIBLE_DEVICES="" "$SLIME_PY" experiments/boundary_rl/codeforces_checks.py
done
~~~

重建时指定空的新目录。源文件来自固定版本的训练分区，脚本核对全部 11 个文件的 SHA-256。

~~~bash
source experiments/boundary_rl/env.sh
rev=fbe3f6e903ee854eec2e69e9d96d0306cde59baf
src=/tmp/cfdata
mkdir -p "$src"
while read -r digest file
do
    if ! test -f "$src/$file"
    then
        curl -fL "https://huggingface.co/datasets/open-r1/codeforces/resolve/$rev/data/$file" -o "$src/$file"
    fi
done < experiments/boundary_rl/codeforces.sha256
dest=$(mktemp -d)/rebuild
/opt/conda/bin/python experiments/boundary_rl/codeforces_pairs.py "$src" "$dest"
cmp "$dest/manifest.csv" experiments/boundary_rl/codeforces_manifest.csv
~~~

正式训练使用 [launch.sh](launch.sh)，设置环境变量 BOUNDARY 指向上述 400 或 60 目录。每次启动一个规模的四组任务，用完八卡后再跑另一规模。各组完成后使用 [summary.py](summary.py) 分别汇总。旧实验的续训脚本和多时点报表仅用于旧数据。

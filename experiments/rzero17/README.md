# Qwen3-1.7B-Base 的三轮 R-Zero 数学训练

本次使用[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/file/d49b9aacebda61051166335af6fd3061-Paper-Conference.pdf)、[作者仓库](https://github.com/Chengsong-Huang/R-Zero/tree/5699329d018d79535b7910abdedf5a6eebf355fd)和 [Qwen 原始权重](https://huggingface.co/Qwen/Qwen3-1.7B-Base/tree/ea980cb0a6c2ae4b936e82123acc929f1cec04c1)。没有人为扰动奖励。对照目标是图 3 的七项数学成绩平均值。基座和解题训练累计 15、30、45 步对应 32.71、39.19、39.20、37.03 分。表 1 没有列出 1.7B。

## 每轮训练

| 设置 | 出题模型 | 解题模型 |
|---|---:|---:|
| 每轮训练步数 | 5 | 15 |
| 每步采样的提示数（代码 rollout_batch_size） | 512 | 512 |
| 每批优化使用的提示数（代码 global_batch_size） | 128 | 128 |
| 每个提示采样数 | 4 | 5 |
| 每步生成条数 | 2,048 | 2,560 |
| 温度和 top-p | 1.0 和 0.99 | 1.0 和 0.99 |
| 学习率、权重衰减、KL 系数 | 0.000001、0.01、0.01 | 同左 |

沿用原版 GRPO、BF16、FlashAttention 2、AdamW、初始学习率调度和分词器。token 是模型一次处理的文字片段，可以短至一个数字或词的一部分。训练和评测每次新生成最多 4,096 个 token，题目不计入，遇停止符可提前结束。每个外层训练步有四个优化批次。上游调度器在首步使用零学习率。每轮都重新建立优化器，两条模型权重各自从上一轮继承。

出题模型先读入固定出题指令，按上表分布生成题目。每一步由上轮解题模型对有效题目各采样 10 次，按原版投票和 BLEU 重复惩罚打分。出题训练用的 2,560 个空行只触发固定提示。训练结束后，按作者的生成脚本开 8 份，每份尝试出题 1,000 次，温度 1.0，top-p 0.95。能解析的题由同一解题模型各抽 10 份答案，温度 1.0，top-p 1.0，top-k 40。保留最高票在 3 到 7 票之间的题，保留原版格式和答案过滤条件。最终题目数另记。解题训练用最高票答案作为参考。

按论文 §3.1、附录 B.1 和作者对[全局批量](https://github.com/Chengsong-Huang/R-Zero/issues/28)、[答案采样数](https://github.com/Chengsong-Huang/R-Zero/issues/26#issuecomment-3836816545)的说明设置。原脚本的出题批量为 16，独立构造题集默认抽 9 次。训练内部定期验证改为单独运行留出集。分布式出题打分拆成 4 个本地进程，每次重新加载解题模型。与作者常驻服务的随机数流有差异。BLEU 距离在 CPU 上并行计算。作者脚本中的数据上传、远程日志、全局进程清理均未执行。

## 评测口径

固定七套留出数据和同一套提示。模型读入系统指令与数学问题后，MATH-500、GSM8K、Minerva 和 OlympiadBench 每一步取概率最高的文字片段，答一次。AMC 2023、AIME 2024 和 AIME 2025 按[附录 C](https://proceedings.iclr.cc/paper_files/paper/2026/file/d49b9aacebda61051166335af6fd3061-Paper-Conference.pdf#page=16)每题独立采样 32 份，计算正确比例。论文未明确这三套题的采样温度，取训练时的 1.0 和 top-p 0.99。另保留三套竞赛题的贪心结果，便于比较。作者脚本全部使用零温度并重复竞赛题。四个检查点始终使用相同的数据分片、种子和采样参数。

每个检查点有 2,866 份贪心输出和 3,200 份竞赛采样输出。主口径在四套普通题上用贪心结果，在三套竞赛题上用采样结果。每套题先算百分制分数，七套等权平均。主判分取训练代码依赖的 MathRuler，MATH-500 的完整参考解先取最后一个答案框。另外保留上游本地初筛结果。没有调用论文附录 B.3 的 GPT-4o 复核，绝对分数与论文存在口径差异。论文作者也报告过[规则判分与模型复核的差异](https://github.com/Chengsong-Huang/R-Zero/issues/19)。对每轮的变化量，按基准分别有放回重抽原题，保留每道题在不同检查点的配对关系和所有 32 份采样。5,000 次重抽的中间 95% 区间反映题目抽样不确定性。只训练一条轨迹，无法估计训练种子之间的差异。

用 check_grading.py 将全部参考答案装入一个答案框，MathRuler 在 2,866 道题上全部判对。作者公开的本地初筛把 MATH-500 的 109 道、Minerva 的 53 道和 OlympiadBench 的 7 道判错。误判题号见 provenance/reference_rejections.json。这个检查只能发现参考答案本身被拒绝的情形，无法证明对模型输出的判断都正确。

## 运行和核验

本次输出在 rsi_verification/runs/rzero-1.7b-3round。status.json 是当前阶段，events.jsonl 为阶段历史。logs/q1.log 至 q3.log 是出题训练，logs/s1.log 至 s3.log 是解题训练。models 下存每轮两个角色合并后的权重。generated_question 保留候选题、票数、筛选统计及 Parquet。evaluation 下是逐题回答和分数。provenance 下的 environment.sh 仅含本机运行路径。完整训练状态使用本机内存盘，合并权重和记录归档到共享工作区。

从 rsi_verification 根目录重跑时，使用已准备的 Python 3.10 R-Zero 独立环境和 8 张空闲 GPU。沿用 experiments/rzero/prepare.sh 的依赖安装部分。需要已缓存的 data/upstream/R-Zero、data/models/Qwen3-1.7B-Base 和 data/math_500_test.csv。模型哈希在 weights.sha256 中。benchmarks.py 会按固定版本获取缺失的评测集。使用新目录，避免混入已有输出。建议至少 350 GiB 可用共享内存盘空间。

    bash experiments/rzero17/reproduce.sh runs/rzero-1.7b-repeat

首次运行先在独立进程中启动出题第一轮，再接入 pipeline.py，基座评测与出题打分并行。重跑入口默认顺序执行。完整训练使用 train.sh 和原始代码副本上的 local.patch。分步保存会保留最近两份本地训练状态，合并后用 compare.py 检查非有限值和参数是否实际改变。恢复某一步需要从对应训练状态继续，不能把已有的中间结果当作新一轮的基座。

首次运行的第一轮出题训练在第 5 步遇到 SymPy 化简长时间不返回，上游线程计时器的异常被吞掉。保留前 4 步的完整状态，从 global_step_4 恢复，重新采样第 5 步。中断的候选输出保存在 interruptions/q1-step5，没有计入更新。之后使用独立进程执行同一个 MathRuler 比较函数，按原规则给每个比较方向 10 秒。抽查首批输出中的 797 对答案，进程版和原函数返回值全部一致。恢复后 vLLM 的采样随机数流可能变化。原补丁留在 provenance/through_q1_step4.patch，重跑脚本直接使用含进程超时修复的 local.patch。

summary.py 从四个检查点的逐题评分重新计算主结果及敏感性分析，输出 comparison.json。audit.py 复查每步日志和训练参数、每一轮的模型继承、题库与留出题的文本重复、模型文件校验和、每个评测题的输出数量，写入 audit.json。文本重复只合并空白，不识别改写或近似题。

## 答案格式的补充检查

看到第一轮结果后，追加了 format_check.py，直接使用已经生成的回答。对贪心解码的四个基准，按相邻两轮能否提取出答案框统计答对题数的变化。两轮都能提取出答案的题目属于事后选出的子集，不能据此估计因果效应。GSM8K 的参考答案均为单个数字。只在无法提取答案框时，额外试用回答中最后一个数字与参考值做十进制相等比较，忽略标准千位逗号，其他回答的得分保持不变。这个规则可能误选中间数字，也可能漏掉等价表达式。它只用于检查结果受格式影响的程度。主表始终使用原先确定的判分方法。

## 本次结果与归档

[三轮结果、图和检查记录](../../reports/rzero17/README.md)列出全部基准及评测方法敏感性。第三轮出题打分的第 2 步有 26 次单方向判等触发超时。三轮独立建题库时未触发超时。第三轮出题后有一个候选题分片启动时发生本机 TCP 端口冲突，已用同一命令重试。infer.py 现在对这类初始化错误最多重试两次。重启主进程会在 events.jsonl 中重新列出已经完成的阶段，已核验权重的阶段不会重复训练。

audit.json 保留上游日志字段名。出题阶段的 accuracy 字段在原实现中记录重复惩罚，解题阶段的 accuracy 表示采样回答与投票答案的匹配率。评测分数请以 comparison.json 为准。初始模型缓存在 data/models/Qwen3-1.7B-Base。各轮合并后的 Hugging Face 权重在 [models](../../runs/rzero-1.7b-3round/models) 下，出题模型依次为 q1、q2、q3，解题模型为 s1、s2、s3。原始分布式优化器分片仅用于训练期间的断点恢复。provenance/environment.sh 中记录的是运行时临时路径。

使用独立 R-Zero 环境从现有结果重新统计时，进入 rsi_verification 目录执行下列命令。画图命令需要安装 Matplotlib。

    python experiments/rzero17/summary.py runs/rzero-1.7b-3round
    python experiments/rzero17/format_check.py runs/rzero-1.7b-3round
    python experiments/rzero17/audit.py runs/rzero-1.7b-3round
    python experiments/rzero17/plot.py runs/rzero-1.7b-3round reports/rzero17

# RL Tango 数学主实验与 Qwen3 缩小版

依据 [NeurIPS 2025 正文第 3、4 节](https://papers.nips.cc/paper_files/paper/2025/file/ad06e23fe0c39b9de6e0cefe3b701f45-Paper-Conference.pdf)、[作者长版附录算法 1 和训练细节](https://arxiv.org/pdf/2505.15034) 与[作者发布脚本](https://github.com/kaiwenzha/rl-tango/blob/411ed834e1c99a41b8165e588f446c423a35bfc3/scripts/run_rl_tango.sh)。下文针对数学主实验。论文的末字母拼接实验另外给两个小模型都做过格式 SFT，不能混用这两种设置。

## 论文怎样训练 Verifier

1. 先用带有步骤标签的数学示范微调 Solver。Verifier 从基础模型直接开始强化学习。前 40 步保持 Solver 不变，Verifier 先学习验算和输出格式。
2. 更新 Verifier 时，每题由当前 Solver 生成一份新解答。Verifier 读题目和整份解答，对每一步写出分析和对错，再给出整体判决。同一解答独立抽取 5 份验证回复。标准答案只用于外部计算奖励。
3. 将最后的判断与数学判分器给出的对错标签比较，一致得 1，否则得 0。另加 0.8 倍的格式分。作者的[解析代码](https://github.com/kaiwenzha/rl-tango/blob/411ed834e1c99a41b8165e588f446c423a35bfc3/verl/workers/verifier_worker.py#L206-L269)在未解析出最终判断时两项给零。[格式打分代码](https://github.com/kaiwenzha/rl-tango/blob/411ed834e1c99a41b8165e588f446c423a35bfc3/verl/utils/reward_score/format.py)检查标签结构、步骤判决及数量等。没有真实逐步标签，也没有对分析内容做自动语义打分。
4. 在同一解答的 5 份回复间计算标准化优势。对 Solver 真正答对、答错两类按出现次数的倒数平方根加权，计数使用衰减率 0.8 的指数移动平均，再令本批平均权重为 1。权重依据 Solver 的对错标签，和 Verifier 是否选择通过无关。见[训练器的实现](https://github.com/kaiwenzha/rl-tango/blob/411ed834e1c99a41b8165e588f446c423a35bfc3/verl/trainer/ppo/rl_tango_trainer.py#L800-L850)。
5. 预热后，每 3 次 Solver 更新接 1 次 Verifier 更新，分别取新题。更新 Solver 时每题采样 5 份解答，每份由当前 Verifier 评一次。最终答案的 0/1 奖励直接来自外部标准答案。若逐步判决数与解题步骤数 K 匹配，每步末尾给 +1/K 或 −1/K。按题在所有候选解答的步骤间做归一化，再反向累加。最终答案和步骤两套优势分开计算，步骤权重由 0.1 指数衰减至 0.001，剩余权重给最终答案。

作者报告的退化方向是初期错解太多时 Verifier 趋向全拒。类别加权对相反的不平衡也适用，但不能保证 FPR 降低。若 5 份验证回复的总奖励完全相同，组内策略优势仍全为零。即使格式分有差异，也可能只提供格式信号。KL 和熵正则仍可能改变参数。原配方的另一重保护是 Verifier 无法单凭误放把错误答案的最终奖励变成满分。因此后续噪声实验必须区分污染 Verifier 的训练标签、传给 Solver 的逐步判断、外部最终答案判分这三个位置。

## 本地实现和复现边界

| 条件 | 数学主实验 | 本机 paper-baseline-02 |
|---|---|---|
| 初始化 | Qwen2.5-Math-7B 与 Qwen2.5-7B 基础权重 | 两份 Qwen3-1.7B 指令模型，Verifier 无额外 SFT |
| Solver SFT | Eurus 数学题，Llama-3.1-70B 生成示范，800 步 | [Eurus-2-SFT](https://huggingface.co/datasets/PRIME-RL/Eurus-2-SFT-Data) 已有解答的最终说明拆成步骤，96 份，24 步，每步 4 题。峰值学习率 5×10⁻⁶，余弦调度 |
| 强化学习 | Eurus 数学题，每批 256 题，论文主表 Solver 200 步 | [Eurus-2-RL](https://huggingface.co/datasets/PRIME-RL/Eurus-2-RL-Data) 选择 384 题，每批 8 题，40 步预热后两轮交替，Solver 更新 6 步，Verifier 更新 42 步 |
| 后端 | 作者用 veRL | slime-n 分组归一化、策略损失与 KL，Transformers 全参数训练，vLLM 0.9.1 采样，非原生分布式后端 |
| 任务输入 | 作者原始文本模板 | 复用 [作者模板](https://github.com/kaiwenzha/rl-tango/blob/411ed834e1c99a41b8165e588f446c423a35bfc3/data_preprocess/system_prompt.py)，外层适配 Qwen3 对话格式 |
| 训练信号 | 式 2 至 9，5 次采样 | 使用作者仓库的 Math-Verify 和格式评分函数。采样温度、top-p 均为 1，AdamW 学习率 10⁻⁶，KL 和熵系数各 0.001。按本次 6 个 Solver 更新步缩短衰减日程 |
| 评测 | 多个数学及跨域任务 | MATH-500 抽取 32 题。训练与测试去除忽略空白后相同的题面。评测取概率最高的词，未解析的最终判决单列 |

单个 token 是模型一次处理的文字片段，可短至一个数字或一个词的一部分。Solver 最多生成 2048 个 token，Verifier 最多生成 4096 个 token，均不含输入，正常结束计入停止符。同一份采样只做一次更新。各模型保留各自初始权重作 KL 参考。vLLM 在角色或版本切换时装入权重并检查加载覆盖和末层参数。保存的权重为 BF16，不含优化器状态。

paper-baseline-01 首次 SFT 直接使用带多次尝试的轨迹，同时模板预先关掉推理标签。32 份贪心解答中有 26 份被截断，故停止该次主训练并保留记录。paper-baseline-02 使用较短的公开解答并允许 Solver 自行生成推理标签。相同 32 题中 5 份截断。两处同时更改，无法分别归因。旧版 baseline-03 最后完成 8 批训练，收尾脚本因运行期间修改而退出，已单独[重跑检查](../runs/tango/baseline-03.recheck.log)。

[主运行配置](../runs/tango/paper-baseline-02/settings.json) · [主运行指标](../runs/tango/paper-baseline-02/metrics.jsonl) · [短流程指标](../runs/tango/paper-smoke-02/metrics.jsonl) · [代码与复现](../experiments/tango/README.md)

## 同一批初始解答上的判决

训练前固定 Solver 在 32 题上生成的内容，后续两次只更换 Verifier。独立判分标出 10 份正解、22 份错解。预热后和交替结束后各有 2 份相同的错解因验证回复截断而无法解析。以下每行都使用三次都成功解析的同一组解答。最后一列还排除了 Solver 在写解答时达到长度上限的样本。

| Verifier 所处阶段 | 误放 / 20 份错解 | 误拒 / 10 份正解 | 误放 / 17 份正常结束的错解 |
|---|---:|---:|---:|
| 强化学习前 | 16/20（80%） | 1/10（10%） | 13/17（76.5%） |
| 单独预热 40 步 | 4/20（20%） | 2/10（20%） | 4/17（23.5%） |
| 再交替两轮 | 6/20（30%） | 1/10（10%） | 3/17（17.6%） |

初始评测全体错解的原始误放率是 18/22。最后两次模型在 17 份正常结束的错解上只改变了 1 个判决，由误放变为拒绝。另有 3 份 Solver 截断的错解先被拒、后被放行。按三次都可解析的回答计算，正确判决数依次为 13、24、23，分母均为 30。判分标签来自作者的规则，不代表人工核对过每一条推理。

## 同分组仍然存在

预热用 320 份解答，其中 28 份正解、292 份错解。对每份解答抽取 5 份验证，共 1,600 次判决，7 次未解析。130 组存在组内总奖励差异，120 组的正确性分有差异，另 10 组只有格式分不同。91 份错解的 5 个判断全部误放，其中 89 组总奖励相同。类别加权不能直接纠正这些组。交替阶段，两次 Verifier 更新各有 40 份验证回复，其中各 5 份具有非零策略优势。

本次只完成单种子、缩小规模的流程验证。既没有无预热或无加权的匹配对照，也没有观察足够长的共进化轨迹。旧运行更改了题库、模型训练方式和奖励定义，无法用于分离单一设计的贡献。

## 同时更新解题与验证模型后的系统表现

让最后的 Solver 在同一批题上重新作答，答对从 10/32 变成 9/32。7 题保持正确，3 题由对变错，2 题由错变对，20 题保持错误。解答截断数前后都是 5。最终 Verifier 对新答案的 21 份可判错解误放 3 份，对 9 份正解没有误拒，另有 2 份错解的验证回复未解析。这组误放率 3/21 同时受到两边模型变化的影响，不能和固定答案上的 6/20 混用。

[逐批奖励与版本](../runs/tango/paper-baseline-02/metrics.jsonl) · [配对统计](../runs/tango/paper-baseline-02/diagnostics.json) · [回放检查](../runs/tango/paper-baseline-02.audit.log)

Math-Verify 在[训练日志](../runs/tango/paper-baseline-02.log)中记录了 4 次内部比较异常，并有无法提取数学表达式的警告。本次保留[作者的 Math-Verify 实现](https://github.com/kaiwenzha/rl-tango/blob/411ed834e1c99a41b8165e588f446c423a35bfc3/verl/utils/reward_score/math_verify.py)及其容错逻辑。逐批重新计算与运行时记录一致，无法就此推断所有自动标签都正确。这些数学判分异常与 Verifier 回复缺少最终判断是两种情况。

训练进程正常退出。独立进程分别重载[预热后 Verifier](../runs/tango/paper-baseline-02/warmup_verifier)、[最终 Verifier](../runs/tango/paper-baseline-02/verifier)和[最终 Solver](../runs/tango/paper-baseline-02/generator)。两次固定答案的验证文本分别复现 32/32，最终 Solver 解答文本复现 32/32。[检查点复测记录](../runs/tango/paper-baseline-02/reload.json)

# 学会选题，和教出更好的下一代选题者

**最接近固定题库选题的现成训练代码是 [Actor-Curator](https://github.com/actor-curator/actor-curator)。最接近“用学生真实进步教选题者”的论文是 [RAISE](https://aclanthology.org/2025.findings-emnlp.628/)。要让同一个模型学会改进自己，优先借鉴 MIT 的 [SEAL](https://github.com/Continual-Intelligence/SEAL)。** 这三者解决的部分不同。在这次核对的项目中，没有找到同时实现固定数学题库、受控误判、学生接手选题、独立检验教学能力的完整配方。下文分别列出已核对的代码、离线实测和建议实验。

## 一、这个思路已有多少先例？

| 工作 | 训练数据由谁决定 | 选题者或出题者获得什么反馈 | 与我们的关系 |
|---|---|---|---|
| [Teacher-Student Curriculum Learning](https://arxiv.org/abs/1707.00183) | 教师从已有子任务中选 | 学生进步速度或遗忘情况 | 自动课程学习早已允许动态教师和固定题库 |
| [Learning to Teach，ICLR 2018](https://arxiv.org/pdf/1805.03643) | 可学习的教师逐条决定是否保留 | 学生达到验证准确率门槛用了多少步 | 学生的学习速度可以直接充当教师奖励 |
| [DVRL](https://arxiv.org/abs/1909.11671) 和 [DataRater](https://arxiv.org/abs/2505.17895) | 估计每条数据的训练价值 | 前者按预测器在验证集的表现做强化学习，后者通过训练过程求元梯度，优化留出数据上的学习效率 | [DVRL 的更新代码](https://github.com/google-research/google-research/blob/master/dvrl/dvrl.py#L314-L368)适合理解机制，移植到数学推理需要换训练器 |
| [RAISE，EMNLP Findings 2025](https://aclanthology.org/2025.findings-emnlp.628.pdf#page=13) | 选题策略每步从已有指令库选一批训练数据 | 用这批数据更新学生后，计算验证指标变化，用 PPO 训练选题策略 | [第 3.2 节](https://aclanthology.org/2025.findings-emnlp.628.pdf#page=3)和算法 2 直接覆盖了这一想法。没核实到作者公开的完整训练仓库 |
| [SEC](https://arxiv.org/abs/2505.14970) | 按难度、题型等类别分配采样概率 | 同题多份答案各自的相对优势取绝对值，再按类别平均 | 便宜的自适应课程对照，无需另训大模型 |
| [Actor-Curator](https://arxiv.org/abs/2602.20532) | 独立的小模型在学生答题前逐题打分 | 用学生更新前后对这一批回答给出的概率及其优势估计进步 | 最适合现有固定题库的在线强化学习，反馈会复用训练判分 |
| [SOAR，算法 1](https://arxiv.org/pdf/2601.18778#page=21) | 教师生成多组新的数学问答，分别训练学生副本 | 比较学生训练前后在困难题上的准确率，按组回传 | 晋升后的学生成为后续学生起点，教师另行更新。[项目页](https://ssundaram21.github.io/soar/)的代码按钮在本次核对时仍指向占位链接 |
| [Self-Adapting Language Models，SEAL](https://arxiv.org/abs/2506.10943) | 模型生成供自己学习的材料或更新指令 | 测量实际更新后的下游表现，训练模型提出更好的更新 | 为同一模型兼任解题者和选题者提供参考。原任务是知识写入和少样本适应 |

一次性挑出一个子集通常称为数据选择。随学生状态改变训练分布，属于自动课程学习。让选题者从学生的学习效果中优化自身，通常也叫 *learning to teach*。两者有交集。RLVR 描述学生使用什么奖励进行强化学习，完全可以和自动课程同时使用。

这里采用一个较严格、可以检验的 RSI 主张。改进过程产出的模型要参与下一轮改进，而且它改进另一个模型的能力也要有可测的提高。这个标准借鉴了 [Waiting for Gödel 第 3.2 节](https://arxiv.org/pdf/2612.06167#page=4)中让不同时期的改进者面对相同目标的方法。它是一种研究选择，文献中也有[更宽的递归定义](https://arxiv.org/pdf/2612.14864#page=5)。

## 二、代码用哪部分？

### 固定题库、学生在线做 RLVR

**Actor-Curator，Apache-2.0。** [数学训练脚本](https://github.com/actor-curator/actor-curator/blob/74dd089a04309da8507aa94e09d5b054d6a3b95c/recipe/deepscaler/math_perf_diff.sh#L25-L59)默认让 Qwen3-0.6B 给 2,048 个候选打分，选 256 个交给 Qwen2.5-7B。使用 GRPO 的组内优势和 GSPO 损失。[配套说明](https://github.com/actor-curator/actor-curator/blob/74dd089a04309da8507aa94e09d5b054d6a3b95c/README.md#L47-L66)采用 verl 0.5 环境。我们需要调整本地路径、模型、批量和训练预算。原来的[随机组](https://github.com/actor-curator/actor-curator/blob/74dd089a04309da8507aa94e09d5b054d6a3b95c/recipe/deepscaler/math_baseline.sh#L25-L52)跑 600 步，选题组跑 1,000 步。比较时应统一步数、每题回答数、可见候选和评估时刻，单列选题开销。

- [选题控制](https://github.com/actor-curator/actor-curator/blob/74dd089a04309da8507aa94e09d5b054d6a3b95c/recipe/deepscaler/math_perf_diff.sh#L151-L176)里的 `sampler=uniform` 容易误读。[前 25 步](https://github.com/actor-curator/actor-curator/blob/74dd089a04309da8507aa94e09d5b054d6a3b95c/verl/trainer/ppo/ray_trainer.py#L1316-L1335)随机抽题，之后[同名分支](https://github.com/actor-curator/actor-curator/blob/74dd089a04309da8507aa94e09d5b054d6a3b95c/verl/trainer/ppo/ray_trainer.py#L1393-L1429)按模型分数做加权抽样，必要时随机补足。做均匀对照可把同一个候选批次的抽样固定为随机排列取前 K 项。原仓库的[基线](https://github.com/actor-curator/actor-curator/blob/74dd089a04309da8507aa94e09d5b054d6a3b95c/recipe/deepscaler/math_baseline.sh#L140-L145)关闭选题器，直接读取小批次。
- [数学奖励管理器](https://github.com/actor-curator/actor-curator/blob/74dd089a04309da8507aa94e09d5b054d6a3b95c/verl/workers/reward_manager/sec.py#L52-L78)把 `compute_score` 指向默认函数。仅向构造函数传一个新函数可能不生效。建议在[训练循环取得奖励之后](https://github.com/actor-curator/actor-curator/blob/74dd089a04309da8507aa94e09d5b054d6a3b95c/verl/trainer/ppo/ray_trainer.py#L2088-L2100)记录规则判分，给训练副本做条件翻转，再计算优势。评估路径始终单独走干净判分。
- [教师标签的实现](https://github.com/actor-curator/actor-curator/blob/74dd089a04309da8507aa94e09d5b054d6a3b95c/verl/trainer/ppo/ray_trainer.py#L2335-L2378)是在同一批旧回答上，按更新前后的概率比对优势加权，按题汇总后可用[滑动平均](https://github.com/actor-curator/actor-curator/blob/74dd089a04309da8507aa94e09d5b054d6a3b95c/verl/trainer/ppo/ray_trainer.py#L2392-L2404)，再[训练选题器](https://github.com/actor-curator/actor-curator/blob/74dd089a04309da8507aa94e09d5b054d6a3b95c/verl/trainer/ppo/ray_trainer.py#L2481-L2489)。这样的 `perf_diff` 不能当作学生在未见题上的实测增益。

**[ServiceNow/SEC](https://github.com/ServiceNow/sec/blob/12729ee389cb96cecc05379c6befffe7b226b0d5/README.md#L36-L47)，MIT。** 复用 [JointBandit](https://github.com/ServiceNow/sec/blob/12729ee389cb96cecc05379c6befffe7b226b0d5/verl/verl/utils/auto_curriculum/priority.py#L135-L201) 即可构造轻量对照。先按题库已有难度分组。没有难度标签时，可用独立的固定试做结果预先分组。要和 Actor-Curator 公平比较，建议共用同一个学生训练器、规则和噪声接口，仅替换选题函数。两个仓库各自带一份 verl。

### 学生真的学完，再用结果改进选题者

- **[SEAL，MIT](https://github.com/Continual-Intelligence/SEAL/blob/6d9c9f9ee392c6cc618e771f399d436d190f6ca4/general-knowledge/README.md#L15-L41)** 提供临时 LoRA 训练、评估、[保留得分最高的编辑](https://github.com/Continual-Intelligence/SEAL/blob/6d9c9f9ee392c6cc618e771f399d436d190f6ca4/general-knowledge/src/EM/build_SFT_dataset.py#L19-L42)和再微调流程。可把候选编辑改成 K 道题的编号列表，对每份列表从同一学生权重短训一次，再让模型学习效果较好的列表。需要换数学评测、检查编号合法性和去重，并显式安排下一轮由谁选题。
- **[DataEnvGym，MIT](https://github.com/codezakh/DataEnvGym/blob/f698f39c7d77fc655942099535d06a4d11b32e3b/src/dataenvgym/gym/episode_runner.py#L182-L226)** 有数学任务、学生反馈和[本地监督微调](https://github.com/codezakh/DataEnvGym/blob/f698f39c7d77fc655942099535d06a4d11b32e3b/src/dataenvgym/gym/trainable_predictors/math/local_llm.py#L455-L502)。可把数据生成代理替换为选题器。[默认环境会累积历轮数据](https://github.com/codezakh/DataEnvGym/blob/f698f39c7d77fc655942099535d06a4d11b32e3b/src/dataenvgym/gym/environments/base_environment.py#L72-L101)，`reset()` 只清空历史并评估当前学生。固定预算对照要分别重载初始权重、优化器和数据。原 [MATH 数据入口](https://github.com/codezakh/DataEnvGym/blob/f698f39c7d77fc655942099535d06a4d11b32e3b/README.md#L44-L50)已被作者标为不可用，应用本地题库。
- 仅想借鉴评测协议时，[Curation-Bench](https://github.com/feiyang-k/curation-bench/blob/24eea1526492c00cee421f5db0793789e00aabb2/README.md#L7-L28)规定代理只提交固定大小的子集，平台负责训练，原任务是视觉语言模型。[RSIBench-Data](https://github.com/evolvent-ai/RSIBench-Data/blob/4c807610243e7b481d382c5ed360c71c79a22f61/README.md#L20-L46)让代理根据训练结果迭代数据方案，依赖 Tinker 和 E2B。两者都允许代理根据历史反馈改方案，这不等于学生继承了代理的选题能力。

## 三、用本地记录实测了什么？

[检查脚本](../research_notes/check_selection_signals.py)验证四份上游源码的 SHA-256 后，提取 Actor-Curator 的采样分支、SEC 的 GRPO 优势函数、掩码均值和选题类，在 CPU 上执行。没有启动分布式训练或更新 LLM。[运行结果](../research_notes/check_selection_signals.json)可在本工作区的 `rsi_verification` 目录下用 `python research_notes/check_selection_signals.py` 复现。也可在命令末尾依次给出上述固定版本的 Actor-Curator 和 SEC 仓库根目录。仍需本地的 [Tango 训练记录](../runs/tango/paper-baseline-02/metrics.jsonl)。

**采样器检查。** 人工把 2,048 项中前 256 项的分数设为 2，其余设为 0，给定同样的分数每次选 256 项。128 个随机种子下，第 25 步平均抽中前一组 31.49 项，第 26 步 115.60 项。均匀抽样的期望为 32 项。PyTorch 2.7 环境下是 31.49 和 114.84，随版本略变。这个检查说明分数何时影响采样，不能说明选题模型能学出好的分数。

**课程反馈检查。** Tango 的解题模型读到题目后按自身概率抽取 5 份回答，共 48 题、240 份回答。原规则判对 16 份，判错 224 份，包含截断回答，参考答案还存在[已发现的问题](rsi_controlled_reward_zh.md)。下表的误判都相对原规则定义，只用于检查机制。逐份独立抽签，种子 42。为观察汇总前每题的贡献，给每道题单设一组，调用 SEC 的 `adv` 更新一次。原论文常按难度分组。

| 条件 | 原判错答中放行 | 原判正答中拒绝 | 本次有非零信号的题数，分母 48 | 其中来自原先全错 36 题 | 反复独立抽签时非零题数的理论期望 |
|---|---:|---:|---:|---:|---:|
| 原规则 | 0/224 | 0/16 | 12 | 0 | 12.00 |
| 每份错答以 10% 概率放行 | 26/224 | 0/16 | 31 | 19 | 26.74 |
| 每份正答以 10% 概率拒绝 | 0/224 | 3/16 | 10 | 0 | 11.16 |

同一题五份二元奖励只要有高有低，组内相对优势就有非零项。五份原判全错时，假阳性使这道题产生该信号的概率是 \(1-0.9^5-0.1^5=40.95\%\)，36 题平均约 14.74 题。五份中恰好一份原判正确时，假阴性有 10% 概率抹去整道题的信号。若重复答案共用一次判决，概率需要按实际独立抽签次数重算。**信号变化不能推导出最终准确率，也不能直接当作 Actor-Curator 的教师得分。**

## 四、怎样避开先前 B 和 C 重复的问题？

如果同一个学生从 Base 出发，训练数据和评估也一样，训练后准确率减去 Base 准确率只是平移。用这个差值给教师发奖励有意义，把它再报为独立的教学能力证据没有增加信息。建议围绕一个问题组织实验。

**验证器误判会不会让今天的模型在明天给别人选题时也做出更差的选择？**

1. **先验证误判是否通过课程影响解题。** 从同一个解题模型出发，比较均匀随机、SEC、Actor-Curator。每种策略都跑原规则、持续 FP-10、持续 FN-10，保持题库、候选批次、学生更新步数、每题回答数和评估方式一致。选题者及学生训练只能看到实际下发的奖励，干净标签仅供审计和最终评估。按配对种子报告各组差值的不确定性。先看自适应选题相对随机的优势在加噪后如何变化。若想分开选题反馈和学生直接受噪的作用，再增加一组，固定按干净训练记录回放选题序列，学生仍在相同噪声下重新作答和训练。
2. **独立测教学能力。** 冻结各组早期、后期选题者，给它们相同的另一批候选题和同一份目标学生诊断，让每个选 K 道。另取一个没参加过选题者训练的学生检查点，复制多份，从同一起点按同一预算学习。所有副本都使用干净反馈。若用监督微调，每题配同一份预先核验的解答。把所有选题者放到同一批新学生和新题库上比较，用从未参与教师训练的测试集评分。报告晚期对早期、受噪对干净、所选题对随机题的配对分差。此次学生训练从未出现在第 1 步的轨迹中。它衡量选题能力能否迁移。
3. **要检验递归，再让学生接手。** 先做最省改动的版本。让同一模型在两种提示下分别解题和选题。上一代从固定题库挑 K 道题，学生从同一 Base 出发，在选出的题上用相应噪声条件做 RLVR。受训学生接手下一轮选题。对照组始终由初代选题。此时只有解题训练，能直接检验解题能力的变化能否迁移到选题。逐代重做第 2 步，用同样的题号输出约束、无效列表处理规则和预算比较。

若还想**显式训练教学能力**，可增加 SEAL 式更新。让受训学生提出多份题号列表，每份都交给同一起点的临时学生短训，按开发集上的实测进步保留好列表，微调提出列表的模型，再让它接手。开发集参与选题奖励，最终测试集另留。固定初代选题的对照也做等量更新，只断开接手这一步。若沿用受噪判分计算选题奖励，单独标明噪声影响两个环节。若给选题者干净开发集奖励，则明确这是额外的可信反馈，单列一组。

最直观的区分是，A 给 B 选题后，先测 B 会不会做题。再让 B 给新的 C 选题，用 C 的表现测 B 会不会教。C 的对照是由另一个版本的 B 选题训练出来的同起点副本。只有独立选题器进步时，结论限于选题策略学得更好。要支持更强的递归主张，还要看学生接手后相对固定教师是否带来额外收益。第 1 步和第 2 步可先用开源训练器验证，第 3 步需要增加选题和交接逻辑。

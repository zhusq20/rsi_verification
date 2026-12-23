# 可验证奖励下的递归自训练，选用哪些代码，怎样检验 RSI？

**建议把主实验称为多代拒绝采样微调（iterative rejection sampling fine-tuning），把 RSI 作为需要检验的假设。** 用已有的 Qwen3 采样和监督微调程序，借用 Guided-ReST 的分代数据流程和 ETH 的误判模块。以 VinePPO 中的 ReSTᴱᴹ 实现核对每代学生重置的逻辑。下文区分了源码核对、实际运行过的组件和待做的训练。

## 一、什么结果才支持 RSI？

[ReSTᴱᴹ 算法 1](https://arxiv.org/pdf/2312.06585#page=5)给出了合适的训练方法。当前模型读到题目和解题要求后，按自身概率采样多份解答。用二元奖励筛选，再从同一个预训练模型微调学生。学生接任下一代的数据生成者。上一代权重决定它能写出什么，学生从初始权重开始学。固定题库和固定判分都允许这种反馈。

| 比较 | 常见的在线 RLVR，以结果奖励 GRPO 为例 | 这里提议的 ReSTᴱᴹ 式训练 |
|---|---|---|
| 谁生成候选 | 当前策略或其最近的采样副本 | 上一代训练得到的模型，整批生成期间固定 |
| 分数怎么用 | 同题多份回答相互比较，按相对奖励更新策略 | 保留判定通过的示范，监督微调学生 |
| 五份回答中只有一份获奖时 | 获奖回答的相对优势为正，其余四份为负 | 只有获奖的一份进入训练集 |
| 五份全部通过时 | 二元结果分的组内相对优势全为零 | 五份都可作为示范，除非另设配额 |
| 下一代如何继承 | 接续学习中的策略，通常也保留优化器状态 | 重置学生和优化器，把跨代信息限制在新生成的示范里 |

表中忽略额外的过程、格式、KL 和熵项。若二元分相同，只能说 GRPO 的这一项没有组内区分信号。[DeepSeekMath 第 4 节](https://arxiv.org/pdf/2402.03300#page=14)给出 GRPO 的计算方法，[第 5 节](https://arxiv.org/pdf/2402.03300#page=19)直接比较在线拒绝采样微调与 GRPO。连续沿用同一模型做筛选和微调，也已有 Online RFT 这个名称。

**RLVR 描述奖励来源和强化学习方式，RSI 关心前一代如何影响下一代的改进能力。** 两种概念有交集。按[近期元分析的定义 1](https://arxiv.org/pdf/2612.14864#page=5)，第二轮开始由前一轮产出的模型生成新回答，就有递归结构。它明确把重置学生的 ReSTᴱᴹ 和反复采集新回答的在线 RL 都纳入。照这个定义，单靠“用自己生成的数据”无法区分两者。

更严格的问题是，改进后的模型能否比原模型更有效地改进同一个对象。[Waiting for Gödel 第 3.2 节](https://arxiv.org/pdf/2612.06167#page=4)让不同时期的智能体在同等预算下修改相同的目标智能体。他们研究的是智能体程序，我们可借用比较方法，把修改同一个目标替换成训练同一个学生的不同副本。[第 10 页](https://arxiv.org/pdf/2612.06167#page=10)还区分了一次改进和持续的递归反馈。这两篇近期工作均按预印本看待。

## 二、哪些代码可以用？

### 首选 Guided-ReST 的数据流程，配合 ETH 的噪声模块

**[snu-mllab/guided-rest](https://github.com/snu-mllab/guided-rest/blob/05d0c89b53f5a605b3140aecbbca853128f46f57/README.md)，Apache-2.0。** [第二代](https://github.com/snu-mllab/guided-rest/blob/05d0c89b53f5a605b3140aecbbca853128f46f57/recipe/countdown/scripts/llama_3.2_1b/guided_rest/run_sft_2.sh#L1-L16)和[第三代](https://github.com/snu-mllab/guided-rest/blob/05d0c89b53f5a605b3140aecbbca853128f46f57/recipe/countdown/scripts/llama_3.2_1b/guided_rest/run_sft_3.sh#L1-L16)脚本从各自上一代的目录读取训练示范，模型都从同一份初始 SFT 权重加载。[代码修复任务](https://github.com/snu-mllab/guided-rest/blob/05d0c89b53f5a605b3140aecbbca853128f46f57/recipe/code_repair/scripts/qwen2.5_7b/guided_rest/run_sft_2.sh#L1-L16)也分开了数据路径和起始模型路径。可直接沿用这个文件组织方式。

- [生成程序](https://github.com/snu-mllab/guided-rest/blob/05d0c89b53f5a605b3140aecbbca853128f46f57/recipe/countdown/main_gen.py#L70-L145)先保存每题的回答和分数到内存，随后会对失败题引入提示并重试。这里的 `num_iters` 是同一代内的引导次数。主实验应设为 0，或用我们自己的采样器。多次采样需显式产生多份独立记录，原程序仅取每个请求的第一份输出。
- [数据准备程序](https://github.com/snu-mllab/guided-rest/blob/05d0c89b53f5a605b3140aecbbca853128f46f57/recipe/countdown/main_data.py#L29-L47)按 `score > 0` 筛选再写入对话格式的 Parquet。保存干净判分和全部候选后，把受控的 0/1 奖励传给这里。若用带格式分的总奖励，答错但格式正确也可能入选。
- [论文的原任务](https://arxiv.org/pdf/2410.02992#page=7)包括 Countdown 和代码修复。我们借用训练流程，保留已核验的数学题库。原脚本还需替换硬编码路径、模型、固定训练预算和日志配置。

**[eth-sri/llm-verifier-noise](https://github.com/eth-sri/llm-verifier-noise/blob/913e3bf642747d9e178775a8a84f0e59fc9567f0/README.md)，MIT。** [Mixup.mixup_rewards](https://github.com/eth-sri/llm-verifier-noise/blob/913e3bf642747d9e178775a8a84f0e59fc9567f0/src/data/base.py#L579-L731)能独立控制正答保留率 TPR 和错答放行率 FPR。选 `uniform`，三组的 (TPR, FPR) 依次为 (1, 0)、(1, 0.1)、(0.9, 0)。原项目有 [Qwen3-1.7B-Base 的 GRPO 配置](https://github.com/eth-sri/llm-verifier-noise/blob/913e3bf642747d9e178775a8a84f0e59fc9567f0/configs/rgym/decimal_chain_sum_3_6/qwen3_1.7b_base/mix/all_Certainly_python.yaml)，使用 Reasoning Gym。该配置默认包含外部日志和上传权重选项，本次只离线调用噪声函数。

### 最接近原算法的完整实现是 VinePPO

**[McGill-NLP/VinePPO](https://github.com/McGill-NLP/VinePPO/blob/9f716e68bb934e71da86c226c1699c36b5553faf/README.md)，MIT。** 仓库包含 [GSM8K](https://github.com/McGill-NLP/VinePPO/blob/9f716e68bb934e71da86c226c1699c36b5553faf/configs/polIter_rho1bSft2_restem_GSM8K.jsonnet) 和 [MATH](https://github.com/McGill-NLP/VinePPO/blob/9f716e68bb934e71da86c226c1699c36b5553faf/configs/polIter_rho1bSft2_restem_MATH_debug.jsonnet#L68-L168) 的 ReSTᴱᴹ 配置。正常迭代中，[主循环](https://github.com/McGill-NLP/VinePPO/blob/9f716e68bb934e71da86c226c1699c36b5553faf/src/treetune/runtime/policy_iteration_runtime.py#L195-L226)把上轮选出的权重给下一轮生成器，[训练器](https://github.com/McGill-NLP/VinePPO/blob/9f716e68bb934e71da86c226c1699c36b5553faf/src/treetune/trainers/restem_trainer.py#L1347-L1429)重建学生及优化器。[筛选函数](https://github.com/McGill-NLP/VinePPO/blob/9f716e68bb934e71da86c226c1699c36b5553faf/src/treetune/episode_generators/math_restem_episode_generator.py#L97-L155)在判分和长度处理完成后检查奖励阈值，适合在此之前记录全量候选并插入翻转。

移植有三点成本。[依赖](https://github.com/McGill-NLP/VinePPO/blob/9f716e68bb934e71da86c226c1699c36b5553faf/requirements.txt)固定了 Transformers 4.38.1 和定制的 vLLM 0.4.0.post1，本地已验证的 Qwen3 环境使用 4.52.4 和 0.9.1。[默认训练过程](https://github.com/McGill-NLP/VinePPO/blob/9f716e68bb934e71da86c226c1699c36b5553faf/src/treetune/trainers/restem_trainer.py#L235-L307)按入选数据量计算更新步数并选检查点，需要控制各分支的实际训练预算。[GSM8K 判分](https://github.com/McGill-NLP/VinePPO/blob/9f716e68bb934e71da86c226c1699c36b5553faf/src/treetune/tasks/gsm8k.py#L144-L159)用字符串比较，像 2 和 2.0 这样的等价写法要另行处理。此仓库已核对源码，未在本机跑完整训练。

### 两个额外参照

- **[rm-3284/RLVR_noisy_rewards](https://github.com/rm-3284/RLVR_noisy_rewards/blob/064cfd7f2555c0aeac6a9edc4914d1b4d9729f96/nemo_rl/environments/math_environment.py#L95-L147)**，Apache-2.0。[论文](https://arxiv.org/pdf/2605.25252#page=3)直接覆盖 GSM8K 上的 FP-10、FN-10 和无噪声 GRPO。代码里的翻转只接在 HF Math-Verify 分支上，切到 DAPO 会绕过。每个 [worker 都从 42 初始化随机数](https://github.com/rm-3284/RLVR_noisy_rewards/blob/064cfd7f2555c0aeac6a9edc4914d1b4d9729f96/nemo_rl/environments/math_environment.py#L61-L76)，并且会[分块同时判分](https://github.com/rm-3284/RLVR_noisy_rewards/blob/064cfd7f2555c0aeac6a9edc4914d1b4d9729f96/nemo_rl/environments/math_environment.py#L462-L480)。多个 worker 可能复用相同的抽签序列。建议用题目实例、代和回答序号决定各自的随机数。该仓库适合作为普通 RLVR 对照。
- **[Reasoning-Finetuning-SFT-EI-GRPO](https://github.com/maxruhdorfer/Reasoning-Finetuning-SFT-EI-GRPO/blob/b600e6a8cb444ea734ca1f264567d577780b90c4/expert_iteration.py#L73-L168)**，MIT。单文件把多次采样、筛选和微调串在一起，但模型和优化器都在循环外初始化，并且每次重新抽题。它能帮助实现连续更新对照，直接运行会同时保留参数和数据反馈。

## 三、本地实际跑了什么

用 [Tango 的训练记录](../runs/tango/paper-baseline-02/metrics.jsonl)做离线检查。当时 Solver 读题后按自身概率每题抽取 5 份回答，共 48 题。测试把原题和回答映射为用户与助手消息，保留全部 240 份回答及原规则判分，含截断样本。这里测的是接口和数据筛选，原判分没有经过全面复核。

[检查脚本](../research_notes/check_rest_components.py)校验了五份上游文件的 SHA-256，直接调用 ETH 的原始 Mixup 类，再运行 Guided-ReST 的原始数据准备程序。逐项复算随机判决，并逐条核对输出的题目、回答和顺序，检查训练文件仅含对话。固定种子 42，两次运行的[结果文件](../research_notes/check_rest_components.json)一致。

| 条件 | 原判错答中被放行的份数 | 原判正答中被拒的份数 | 写入训练文件的示范数 |
|---|---:|---:|---:|
| Clean | 0/224 | 0/16 | 16 |
| FP-10 | 26/224 | 0/16 | 42 |
| FN-10 | 0/224 | 3/16 | 13 |

这是一次抽签，10% 是每份符合条件的回答被翻转的概率。[上一份报告](rsi_controlled_reward_zh.md)中的 22.4 份误放和 1.6 份误拒是期望数。两次复算共用种子，不能作为独立训练重复。没有在 GPU 上训练新模型，也没有验证过两个仓库完整环境能共存。

有两个容易改变结论的细节，已用极端概率单独复测。

1. [传入 oracle_rewards](https://github.com/eth-sri/llm-verifier-noise/blob/913e3bf642747d9e178775a8a84f0e59fc9567f0/src/data/base.py#L614-L641)会进入统计分支并提前返回。即使设定全部翻转，输入的零和一也原样返回。把原判分单独保存在外部，普通加噪时只传 `rewards`。每次调用都会清空计数器，分批时需要自行汇总。
2. [FORMAT 模式](https://github.com/eth-sri/llm-verifier-noise/blob/913e3bf642747d9e178775a8a84f0e59fc9567f0/src/data/base.py#L655-L727)设置了资格标记，但抽签时没有用该标记阻止翻转。FPR 设为 1 时，答案提取为空的负例也被放行。正式实验如果要排除无效回答，应先按明确规则划分，再只给可核验回答加噪，并单独报告无效数。

本机 [ETH](../data/upstream/rest-check/llm-verifier-noise/) 和 [Guided-ReST](../data/upstream/rest-check/guided-rest/) 的最小源码快照含来源与许可证，位于 Git 忽略的数据目录。复算使用本地 Tango Python 环境，另加 hydra-core 1.3.2。也可以把上述两个固定提交的仓库目录按此顺序传给检查脚本。

```bash
# Run from rsi_verification in the Tango Python environment.
python -m pip install hydra-core==1.3.2
python research_notes/check_rest_components.py
```

## 四、最能区分两种研究问题的实验

主实验每代从同一个初始学生出发，上一代只提供示范，配对比较 Clean、持续 FP-10、持续 FN-10。候选按题号和采样序号存盘，先复制原始候选再分别筛选。沿用[本地采样器](../experiments/tango/paper_backend.py#L92-L165)时要把分支、代和检查点标识加入缓存键，避免两个同名同版本的教师误用同一份权重。[原微调入口](../experiments/tango/paper_sft.py)仍固定读取初始示范文件，需改为读各代的训练文件。在线 GRPO 单独比较，使用相同题库、判分器和采样预算，并报告实际训练成本。

**如果要检验改进能力，建议单独留一批用于写示范的题。** 教师从未在主训练中见过这些题。让初始教师和各代教师在相同题目、采样预算下写示范，统一用干净规则筛选，训练同一起点、同样预算的学生副本。最后在另一批新题上每题作答一次，每一步都取概率最高的文字片段。记录同一学生起点在不同教师指导下的准确率差。这个评估产生的学生不进入下一代。

- 若新教师自己更会做题，学生成绩没有提高，只支持解题能力提高。
- 若新教师教出的学生超过初始教师教出的学生，说明同样预算下提供训练数据的能力提高了。可再限制到两位教师都能答对的题，每题各取一份正确示范，检验正确示范覆盖面以外的差异。这个子集的结果只能解释共同覆盖的题。
- 若想检验历史噪声的传递，让干净教师与历代受噪声的教师在相同规则下各教一次。若差距跨代扩大且多个训练种子都出现，才支持持续放大。单纯比较 GRPO 和筛选后微调的分数，还混有损失函数、权重继承和样本利用方式的差异。

这里测到的是产生训练数据这一项改进能力。即使结果为正，也需要另行验证能否持续多代，结论不涉及自主修改学习算法或开放式研发。

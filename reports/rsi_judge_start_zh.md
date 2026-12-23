# 从可靠的判分起步，检验 Solver 和 Verifier 的双向反馈

**研究问题是，当 Solver 持续收到少量错误奖励时，让 Verifier 跟着它的新回答学习，会减轻还是放大解题能力的损失？** 固定题库和抽题顺序，去掉选课环节。先冻结一个本地强 Judge，让它独立验算和判分，只更新 Solver。通过这一步确定奖励起点有多可靠，再用同一个可训练 Verifier 的冻结版和更新版比较双向反馈。

已完成[本地 Judge 选型](rsi_local_judge_zh.md)、[2,048 题盲判校准](rsi_math_judge_calibration_zh.md)和[8 步 MATH 预实验](rsi_fixed_judge_rl_zh.md)。[正式实验](rsi_fixed_judge_eurus_zh.md)已启动。训练只用 Eurus-2-RL 数学题，从发布版 Qwen3-1.7B 和新建 LoRA 出发，五组各训练 500 步，每步 64 题、每题 4 份回答，只用种子 42。MATH-500 留作独立评测。[进度与评测](../runs/tango/fixed-judge-eurus-02/progress.md)

## 用正式发表的论文确定任务和对照

数学实验先在 MATH 上校准强 Judge，正式训练直接用 RL Tango 采用的 Eurus-2-RL 数据。后续可用 CodeContests 检验结论能否延伸到程序测试。组间固定题库和抽题顺序。

| 正式发表的工作 | 论文的训练与评测 | 本项目采用的部分 |
|---|---|---|
| [CoVerRL，ACL 2026 主会，§4](https://aclanthology.org/2026.acl-long.1376.pdf#page=5) | 用 MATH 训练，在 MATH-500、AMC、AIME24 等评测。同一模型交替解题和验证，用投票产生伪标签 | 预实验采用 MATH 数据划分。正式实验保留 MATH-500 评测，单独冻结 Judge |
| [RL Tango，NeurIPS 2025，§3–4](https://proceedings.neurips.cc/paper_files/paper/2025/file/ad06e23fe0c39b9de6e0cefe3b701f45-Paper-Conference.pdf#page=6) | 数学 RL 用 Eurus-2-RL，MATH-500 用于评测。两个模型交替更新 | 正式实验使用该训练来源和 MATH-500 评测。给 Solver 的最终奖励改由 Judge 决定 |
| [CURE，NeurIPS 2025，§3.3、§4](https://papers.nips.cc/paper_files/paper/2025/file/d38653cdaa8e992549e1e9e1621610d7-Paper-Conference.pdf#page=5) | 从 CodeContests 难度不超过 2 的题中划分约 4,500 题训练、200 题评测。主实验按原有测试给代码奖励。另在[图 5 实验](https://papers.nips.cc/paper_files/paper/2025/file/d38653cdaa8e992549e1e9e1621610d7-Paper-Conference.pdf#page=9)用训练好的 Tester 生成测试，监督另一个代码模型 | 采用作者的题库，用执行生成测试的结果决定训练奖励，用题库私有测试独立复核 |
| [ATGen，ICLR 2026，§5、图 3](https://proceedings.iclr.cc/paper_files/paper/2026/file/eed25c037bc08afcbefab6f7a6b700e0-Paper-Conference.pdf#page=9) | 在 APPS 和 Codeforces 上研究测试生成，并比较不同测试生成器提供的奖励对同一代码模型训练的影响 | 借鉴固定 Tester 给 Solver 发奖励的实验，暂不增加题库 |

**MATH 用于早期校准和预实验。** [CoVerRL 训练文件](https://github.com/ZJU-REAL/CoVerRL/tree/7cd9822503c684a7539328918bee22f7b59efafb/recipe/cover_rl/data)有 7,500 条记录。题号 5341、5343 缺参考答案。两组重复题面为 925 与 959、1168 与 1227。去空、去重后有 7,496 道候选题。按题划出独立校准集，再取剩余题做预实验，MATH-500 全程留出。已用旧训练记录的 33 道试判题和 92 道复查题选模型。本轮校准按题面排除了旧训练的全部 128 题。正式训练已排除与全部 MATH 训练题、[2,048 道校准题](../research_notes/local_judge/calibration_v1/decisions.csv)或 MATH-500 题面相同的记录。还需复核数值等价和可疑标签。

**Coding 做同一个比较。** Solver 读题和公开示例，写一个程序。Tester 读题生成输入与预期输出，在隔离环境中运行程序。两组使用相同的测试数量及执行预算，按是否通过生成的全部有效测试给二元奖励。校准和误判注入时，另在同一道训练题的私有测试上执行。训练判过、私测失败计相对私测的 FP，反向计 FN。更新 Tester 时可用训练题的私测结果标记候选程序，奖励能区分通过与失败程序的测试。最终评测使用完全未参与训练的题。私测也会漏掉错误程序，要复核与生成测试冲突的样本，不能把相对私测的 FN 全部解释为 Tester 写错了预期输出。

**发布版本差异。** 按[作者下载程序](https://github.com/Gen-Verse/CURE/blob/24f37c295231e460ca17d1a26a15815471476f53/data/download_data.py)核对了 [4,529 道训练题](https://huggingface.co/datasets/Gen-Verse/CodeContests_train/tree/1a6ba43060a633502ebaa0199e60937a46076c2d/train)与 [239 道评测题](https://huggingface.co/datasets/Gen-Verse/CodeContests/tree/e06e6e140899dddc8ef841255db0b050b6da27d6/test)。建议用公开的完整 239 题并单列结果，原文 200 题的具体子集未确认。两份文件均不提供参考程序，每题最多 10 组私有测试。训练集中有 24 题私测输入重复，1 题私测与公开示例输入有重合。只统一换行并去掉末尾换行后，4,496 题有 10 组互异且未列作示例的私测输入。

[检查脚本](../research_notes/check_published_splits.py)与[逐份统计及文件哈希](../research_notes/check_published_splits.json)仅检查数据结构和题面。两套数据各自的训练与评测集去掉固定解题提示和空白后都未发现相同题面，尚未检查近似改写。原始文件保持不变。复算时在本项目目录中用装有 PyArrow 的 Python 运行 `python -I research_notes/check_published_splits.py`。

## 先看同一道题，正答拿到的奖励更高吗？

在 [Tango baseline-03](../runs/tango/baseline-03/traces.jsonl) 中，Solver 读到数学题后按自己的概率分布抽取 4 份解答。Verifier 读题和提取出的最终答案，看不到参考答案。每份解答抽 4 次通过或拒绝，给 Solver 的奖励是通过次数除以 4。两个模型逐批更新。以下统计合并了 8 批，不能当作某一个检查点的错误率。

- **同一答案能否得到相同判决？** 全部 512 份回答中，482 份四次一致。其中 118 份的四次判断都和原判分规则相反。这里含截断回答，未逐份复核全部 512 份的标签。
- **正答和错答能否分开？** 去掉 44 份截断回答，剩余 468 份。33 道题同时有正常结束的正答与错答，共 125 份回答。逐题比较正答和错答各自的平均奖励，10 题正答更高，19 题打平，4 题错答更高。这是人为选出的诊断子集，不能外推总体误判率。

例如第 3457 题给定 $x_1=115$、$x_{n+1}=x_n(x_n+1)$，求 $\sum_{n\ge1}1/(x_n+1)$。每项等于 $1/x_n-1/x_{n+1}$，所以和为 $1/115$。Verifier 把 $1/115$ 拒绝了四次，却让错答 $1$ 通过了四次。重复判同一份答案可以查波动，发现这类错误还要有独立验算。

## 怎样选定起点

1. **先试判。** 这 33 道题按题目和最终答案文本去重，得到 [80 个盲判输入](../runs/tango/judge_panel_blind.jsonl)。[复算记录](../research_notes/tango_judge_key_zh.md)覆盖 33 个正答和 47 个错答。让候选 Judge 分开读每条输入，先验算再给出 YES 或 NO。只评最终答案，不能据此认定推理过程也正确。首次判决用于计算误放、误拒和同题奖励高低。若重复判分，额外判决只检查一致性。初筛中发现的分歧逐条查明原因。
2. **再用新样本估计错误率。** 冻结模型版本、提示和解码设置，记录返回版本。用计划训练的初始 Solver 和相同的采样设置，在另外的固定数学题上生成答案。每题随机取一份做主估计，保留全对、全错的题。题目应有可独立复算的参考答案，提前确定数值等价、单位、缺答和截断规则。可核验回答中，错答被通过的比例是 FPR，正答被拒的比例是 FNR。另报缺答、判决无效及其处理结果。不要用 judge 给自己标真值。
3. **按干预幅度判断是否够准。** 若打算加 10% 的噪声，可以先把两类原始错误率各自的单侧 95% 上界低于 2% 作为试验目标。这个阈值可调整。若独立同分布且一例错误也没看到，单类上界为 $1-0.05^{1/n}$，至少要有 149 份该类样本才能低于 2%。这是每类各自的上界。试判集规模小，同题候选也相关，不能用于达标声明。若初测不达标，可尝试给 judge 提供核验过的参考解，再在新样本上复测，并注明它可见参考解。
4. **训练中持续审计。** 固定一批从未参与训练的题和答案，每轮重判，看同样输入下判分有没有变化。再审计当轮新回答，检查 Solver 是否开始写出更难识别的错答。另用独立留出题统计 Solver 正确率，每题作答一次，每一步取概率最高的文字片段，缺答计错。通过率上涨本身不能说明解题进步。

## 误判加在哪里

以强 Judge 的原始二元判决为基线。每份可核验回答记录独立对错、原判决、抽签结果、实际奖励。只在计算 Solver 组内优势前修改奖励。每份回答独立抽签，每轮持续执行。所有组都按相同口径单列截断和缺答，此类回答固定给零，不参与翻转。判决服务失败单独记录并按预先约定重试，不能把故障记成拒绝。

| 组别 | 哪些回答可能改判 | 下发给 Solver 的奖励 |
|---|---|---|
| 原判 | 无 | 通过得 1，拒绝得 0 |
| 额外误放 FP | 经独立核验为错、原判拒绝 | 以 10% 概率改为 1，其他判决不变 |
| 额外误拒 FN | 经独立核验为对、原判通过 | 以 10% 概率改为 0，其他判决不变 |

**这需要训练时逐份有独立标签。** 若只知道 Judge 拒绝了某份回答，把它改成通过也可能救回正答。只有抽样审计时，实验只能声称随机改动了 Judge 的判决。若任务本来就能可靠机器判分，保留 Judge 的理由是观察真实模型会在哪些答案上犯错。

以 FP 为例，原误放率为 $e$，按表干预后，期望总误放率为 $e+(1-e)\times0.10$。起点 2% 会变成 11.8%。若特定实验需要**总误放率为 10%**，在一批 $N$ 份错答中已有 $F$ 份误放，只需从正确拒绝的错答里均匀抽取 $\mathrm{round}(0.10N)-F$ 份放行。若已超过目标，单靠增加误放无法达到。FN 同理。固定总量适合检查剂量效应，共进化主实验保留原始误判率的自然变化。两类条件的分母不同，同样的 10% 不保证翻转份数一样。

## 怎样检验双向反馈

固定 Judge 足以测 Solver 在持续误判下如何变化。若进入双向训练，先用独立核验过的训练样本预热一个本地判分模型 $V_0$，可用强 Judge 提供初始标注并复核。$V_0$ 自己也要通过起点检查。不能直接把强 Judge 与另一个较弱的可训练模型之间的分差归因于更新。

- **冻结组和更新组复制同一份 $S_0,V_0$。** 两组各跑原判、额外误放、额外误拒。首轮共享原始候选和判决。以后每轮各组 Solver 读同一批题，重新采样，用本组实际奖励更新。更新组再用本组新回答和独立对错标签训练下一轮 Verifier，冻结组只记录相同预算的标签。人为翻转的奖励只用于训练 Solver，避免直接污染 Verifier 的训练标签。这里测量的是有外部纠错信号时的共进化。
- **对每种错误分别算一次损失。** 组内用原判条件的留出正确率减去加噪条件的正确率。在相同轮次按训练种子配对比较，报告差值和不确定性。若更新组稳定地比冻结组损失小，支持更新缓冲损害。若稳定地更大，支持更新加重损害。每轮同时报告原判和实际奖励的 FPR、FNR 及分母。要进一步确认效果来自本组新回答，可让一个同样更新的验证器改看原判组同轮的回答，保持题目、标注量和更新步数一致。

实现时沿用 [baseline-03 的判分入口](../experiments/tango/core.py)，把通过比例改为一次二元判决。注意 [paper-baseline-02 的 Solver 奖励](../experiments/tango/paper_rewards.py)直接读取外部最终答案标签并叠加步骤分。仅翻转那一版 Verifier 的最终判决，无法改变 Solver 的最终答案奖励。

## 离线复核

在 `rsi_verification` 目录使用 [Tango 环境](../experiments/tango/README.md)运行[脚本](../experiments/tango/judge_panel.py)。无参数时复算[本地统计](../research_notes/tango_judge_panel.json)。导出时指定一个新文件，脚本不发网络请求。

```bash
source experiments/tango/env.sh
python experiments/tango/judge_panel.py
python experiments/tango/judge_panel.py --export runs/tango/blind_copy.jsonl
```

每条盲判输入包含 ID 和消息列表。独立保存模型版本、配置、原始响应及失败记录。将同一模型按调用顺序整理成每行一条 `{"id":"…","verdicts":["YES","NO","YES"]}`，运行 `python experiments/tango/judge_panel.py --decisions decisions.jsonl`。脚本要求所有输入齐全、判决有效且次数相同。误判按不同输入计数，同题平均奖励还原 125 份回答的重复次数。新模型按第一判计分，旧记录使用四次通过比例，两者不能作为相同解码条件下的模型比较。

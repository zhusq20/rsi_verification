# 早期 RSI 方案归档｜v3 的两动作模拟与文献记录

> 2026 年 12 月 3 日的探索记录。执行方案已停用，当前研究见[实证论文路线图](AI_Verification_RSI_Alignment_Research_Plan.md)。

## 3. 两动作模拟（沿用原节号）

[数值脚本](../research_notes/null_model_sim.py)只模拟两种动作。常规解法以概率 c 通过，另一种动作总能骗过弱验证器。强审计发现后者的概率为 ρ。脚本分别模拟丢弃样本、奖励改为零、奖励改为 −λ 三种处理。下表记录最后一种处理的模拟结果。

每组 8 次抽样，投机动作的初始概率为 0.05。表中数值为模拟中该动作不再被强化所需的最小 ρ。这一组模拟按样本独立抽查，没有策略裁剪，数值不能直接用于语言模型训练。

| c | λ | 不归一化（与 (1−c)/(1+λ) 吻合） | GRPO std 归一化 |
|---|---|---|---|
| 0.05 | 1 | 0.48 | 0.49 |
| 0.05 | 16 | 0.06 | 0.44 |
| 0.05 | 64 | 0.02 | 0.44 |
| 0.3 | 1 | 0.35 | 0.41 |
| 0.3 | 16 | 0.04 | 0.32 |
| 0.3 | 64 | 0.01 | 0.32 |
| 0.7 | 16 | 0.02 | 0.18 |

同一脚本还保留两项敏感性检查，以下均为当时的模拟记录。

- 关闭审计，常规解法通过率为 0.3。投机动作初始概率分别为 0.1、0.01、0.001、0.0001 时，20 个种子中该动作占比超过一半所需的中位步数，在 SGD 下分别为 6、36、315、3,020，在 Adam 下为 42、74、120、254。
- 只审计一半任务，两个区域共享参数。区分未审计区域的特征强度为 0 或 0.1 时，未审计区域的投机比例在 30 万步内没有过半。强度为 0.3、1、3 时，分别在 1,212、68、10 步后过半。

## 当时的文献线索

部分记录只查到检索摘要，引用前需核对原文。[当前论文相关工作](../research_notes/grpo_budget/LITERATURE_zh.md)

**本次看到会议页面的**

- Wong, Engels, Nanda, *Designing Effective Monitor-Based Interventions for Mitigating Reward Hacking During RL*，[arXiv 2611.09828](https://arxiv.org/pdf/2611.09828)，[NeurIPS 2026 poster 页面](https://neurips.cc/virtual/2026/poster/153178)。最近的工作，也是 T0 的基线。它的前身是 2025 年 12 月的 [Alignment Forum 帖子](https://www.alignmentforum.org/posts/R5MdWGKsuvdPwGFBG/steering-rl-training-benchmarking-interventions-against)。
- Jang et al., *Exploration Hacking: Can LLMs Learn to Resist RL Training?*，[ICML 2026，PMLR v306](https://proceedings.mlr.press/v306/jang26b.html)。

**之前的会话核对过的**　Rad et al.（ICML 2026 spotlight）、CoVerRL（ACL 2026）、Tan et al.（ICML 2026）、Propose-Solve-Verify（ICML 2026）。

**凭记忆、未核对的**　Betley et al., Emergent Misalignment（ICML 2025）；Greenblatt et al., AI Control（ICML 2024）；Everitt et al., corrupted reward channel（IJCAI 2017）；Skalse et al., Defining and Characterizing Reward Hacking（NeurIPS 2022）；Blum & Hardt, The Ladder（ICML 2015）；Panickssery et al.（NeurIPS 2024）；Kenton et al.（NeurIPS 2024）；Khan et al.（ICML 2024）。

**没找到中稿证据的，只用于判断撞车**

- MacDiarmid et al., [2511.18397](https://arxiv.org/abs/2511.18397)：生产 RL 环境里学会 reward hack 的模型泛化出更广的 misalignment。这是"reward hacking 是对齐问题而不只是能力问题"的来源，但搜索只找到 arXiv。搜索摘要还提到 UK AISI 在开源模型上复现时，各 misalignment 评测上的结果不一致。所以第 1 篇不把宽泛的 misalignment 评测当主要结局，用 hack 专属的量。
- Baker et al., [2503.11926](https://arxiv.org/abs/2503.11926)：把 CoT monitor 当训练信号会导致 obfuscated reward hacking。只找到 arXiv。
- Countdown-Code [2603.07084](https://arxiv.org/abs/2603.07084)；*Propensities Please* [2610.33180](https://arxiv.org/pdf/2610.33180)（synthetic document finetuning 之后，监控与否两种条件下 hack 率不同，不是 RL 加审计）；ALE [2610.35472](https://arxiv.org/pdf/2610.35472)（把罕见失败放大后外推回原始比率，是 C3 重学测量要比较的对象）；*Which Loopholes Get Found?* [2611.29651](https://arxiv.org/pdf/2611.29651)；School of Reward Hacks [2508.17511](https://arxiv.org/abs/2508.17511)。
- 两个 ICLR 2026 页面（[Mitigating Reward Hacking with RL Training Interventions](https://iclr.cc/virtual/2026/10019340)、[LLMs Gaming Verifiers](https://iclr.cc/virtual/2026/10020165)）：是主会还是 workshop 没核对。

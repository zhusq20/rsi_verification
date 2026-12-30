# 早期 RSI 方案归档｜v2 的文献勘误

> 2026 年 12 月 3 日的探索记录。执行方案已停用，当前研究见[实证论文路线图](AI_Verification_RSI_Alignment_Research_Plan.md)。

当时复查了 [v1](rsi_strategy_and_paper1_plan.md) 所用的[文献表](../research_notes/literature_scan_2026-12-03.md)。部分判断只核对了摘要，下文保留当时发现的问题和补充来源。

**表里的问题**

- 16 篇都存在，标题和作者基本对得上。
- 2607.05904 的数字是错的。v1 写"judge 的 FPR 从 0.54 升到 0.75–0.82"，论文里找不到这组数。摘要写的是 judge 通过率 0.72 → 0.94，真实准确率停在 0.20。正文里 Qwen3-4B 的 FPR 是 0.65 → 0.91（工具摘要）。核心实验只有 2 轮自博弈。
- 同一篇还有一个 v1 没提的结果：让 judge 先独立作答再评分，FPR 从 0.719 掉到 0.012。也就是说，这篇论文已经给了"漂移方向取决于验证器的错误是否和策略相关"的部分解释。v1 说"两个方向相反的观测没有人解释过"，这句话要收回。
- Li–Pandey–Chen 的摘要原话是方向"depends on neither the verifier's error rate nor universality alone"。v1 把它写成"universality 决定方向"，说重了。
- Rad et al. 有一节叫 Time-dependent noise，据工具摘要，原文说 ODE 框架可以推广到任意时变噪声，只是实验用了固定噪声率。所以"J_t 漂移决定结局"在他们的框架里是推论，不是反例。v1 的标题 *Rate, Then Fate* 摆出了反驳的姿态，站不住。
- 另有四处细节摘要不支持，可能在正文里：PRIME 的"领先约 40 步"、TDGA 这个名字和 CCA（原文叫 trusted-direction projection）、Sol-Ver 的"FPR 逐轮下降"、Lin 2606.21090 的"验证器完美"。

**表里漏掉的**

| 论文 | 做了什么 | 与旧方案的区别 |
|---|---|---|
| Zhou et al., *The Verifier is the Curriculum*, [2607.09709](https://arxiv.org/abs/2607.09709) | 代码的多轮拒绝采样自蒸馏，3 轮。固定数量下，去掉 75% 的真阳性几乎无损，混入 25% 的假阳性掉 1.58 pt；增益对训练集纯度近似线性。Qwen3 4B/8B/14B，另有 Llama、Gemma | **最近的一篇**，循环结构和 v1 的 3.1 几乎相同。它没做的：门的错误率只在第 0 轮测过；没有真值预算；没有课程；3 轮 |
| Le, *A PAC Theory of Post-Training*, [2612.02327](https://arxiv.org/abs/2612.02327)，12 月 1 日 | 多轮复利的递推 p_{t+1} = ρ(1−(1−p_t)^c)；假阳性下限决定稀有正确模式被抹掉的速度 | 纯理论加 parity 玩具，验证器错误率是固定的合成值 |
| Sun et al., [2507.00075](https://arxiv.org/abs/2507.00075) | solver–verifier gap 的唯象 ODE，Phi、Llama | 验证器是模型自己，不跟踪 TPR/FPR |
| Lin, [2606.14629](https://arxiv.org/abs/2606.14629) | 冻结验证器引导 VLM 自训练，分布内升、held-out 降 | 单轮，多轮明确留作 future work |
| Srikanth et al. (Weco), *Recursive self-improvement of AI research agents*, [2609.26457](https://arxiv.org/abs/2609.26457) | harness 层的 RSI：外层 agent 改写内层研究 agent 的代码，私有评测分数更高才保留。100 步里接受 7 次 | 不训练权重。但作者自己写，结果"cannot be decisively distinguished"于基线，原因是两层循环的噪声叠加，加 seeds 太贵 |

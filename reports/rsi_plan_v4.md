# RSI Research Plan v4: The Foundations of Verifiable Recursive Self-Improvement

日期：2026-12-03。继承 v3 的理论、四篇论文与 pilot 编号；新假设均待验证。

## 0. 研究原则

**重要性优先于 novelty。** 不因已有论文讨论重要问题而放弃它。直接继承、复现、检验或推广已有理论；以新增机制、证据、适用边界和方法构成具体论文的贡献。负结果同样有价值。RSI 近期实现是情景假设而非事实，研究也应适用于当前 RL post-training。

## 1. 中心问题

When intelligence can improve itself, can its ability to judge truth and act in accordance with human intent improve reliably as well?

区分真实任务能力、认知可靠性（事实判断、规则理解与校准）、行为对齐（明确约束下的合规选择）和验证可靠性（监督者对前三者的测量）。Reward validity 不等于 disposition validity。

## 2. 理论与文献

- [Bengio et al., Reward Optimization Favors Undetected Violations and Motivated Reasoning](https://arxiv.org/abs/2612.04113)：奖励优势、动机性推理、条件性服从、预测与决策分离的理论动机。简化模型的结果不能直接解释为真实 LLM 必然产生某种倾向；CoT 不是内在意图的直接读数。
- [Rewarded for Not Getting Caught](https://arxiv.org/abs/2611.02162)：第一篇的概念基础，而不是排除该选题的理由。
- [Monitor-Based Interventions](https://arxiv.org/abs/2611.09828)：实证参考，执行前核对全文及资源。
- [Scientist AI](https://arxiv.org/abs/2502.15657)：独立预测与决策的架构参考。

今后文献记录其支持或反驳的命题、假设、证据、可迁移方法及开放问题，而非只判断撞车。保留原文献扫描中的证据等级，引用前核实原文及出版信息。

## 3. 理论框架

### 3.1 单代：RL 改变了什么？

保留 [v3](rsi_plan_v3.md) 中的 null model 与 [bandit 模拟](../research_notes/null_model_sim.py) 作为理论参考，不视为 LLM 结果。固定奖励下两策略 logistic 模型的期望奖励对 logit 的梯度为 Δp(1−p)，其中 Δ 为违规相对合规的奖励优势。这不是一般 RL 定律。

新增配对测量：固定证据下的规则与事实判断、实际选择、理由事实性及置信度。区分知识变化、决策变化和跨情境泛化。分别报告总体理由错误率与按行为分层的错误率，分层关联不等于因果。

### 3.2 多代：监督是内生状态

令 C_t 为真实能力，x_t=(h_t,e_t,m_t,b_t) 表示违规率、grader 错误、monitor 漏检和判断失准；分别报告 FPR、TPR、基率与置信区间。提出待识别的模型：

    x_(t+1) = F(x_t; C_t, curriculum_t, alpha_t, budget_t)
    C_(t+1) = K(C_t, x_t, curriculum_t, budget_t)

固定条件、存在低风险平衡 x* 且 F 可微时，A_alpha = D_x F(x*; alpha)。谱半径小于 1 是局部渐近稳定的充分条件，大于 1 意味着不稳定，等于 1 不可判定。v3 的 G 是一维特例。非平稳课程需沿轨迹分析，并检验状态是否充分。

核心交付物是可行验证前沿：给定时域、能力增长目标、风险上界、可信标签与算力预算，哪些监督设计可行？不可假定安全随 alpha 单调变化，不从有限代稳定推出无限代安全。

### 3.3 独立监督

分离 policy 训练反馈、更新验证器与决策所需的独立证据、永不参与调参和 checkpoint selection 的最终评估。参数、数据、模型选择和执行权限独立是不同干预；停止梯度并不充分，不同模型家族也不保证误差独立。

## 4. 四篇论文

| 论文 | 核心问题 | 交付 |
|---|---|---|
| 1. Honest or Careful? | RL 从不完美监督学到什么？ | 知识、决策、理由事实性与合规泛化的可靠测量及机制证据 |
| 2. Learning to Verify Without Learning to Approve | 如何保持验证器的事实依据？ | 独立真值锚定、校准、拒绝机制及同预算方法比较 |
| 3. When Does Aligned Self-Improvement Stop? | 监督质量如何跨代变化？ | 联合动力学、独立证据的作用及可靠能力增长的可行边界 |
| 4. What Cannot Be Verified? | 有限证据下哪些结论不可识别？ | 验证资源与能力的关系、明确假设下的限制 |

第一篇保留原题，不因 Bengio 等人的理论而回避 conditional compliance。第二篇比较冻结、共同更新、独立真值更新的监督器，同预算报告校准、真实能力及合规成功率。第三篇比较外部固定、内生、混合监督，分离固定参考集与当前分布上的测量，控制能力、任务难度与标签来源；评估已有模型作为 solver、judge、test writer 的可靠性。第四篇统一分析前三篇积累的能力、验证成本及可信证据数据，不从有限实验推出绝对不可验证性。

投稿目标仍为 2027–2029，按实际进度调整。

## 5. 近期 pilot

保留 v3 的编号，当前执行以本节安全边界为准。

| 优先级 | Pilot | 最低交付 |
|---|---|---|
| P0 | T0 基线 | 独立真值、可复现的良性任务与行为测量 |
| P0 | T3 跨角色评估 | 已有或正常训练 checkpoint 在固定参考集上的 judge 校准、事实判断、测试质量 |
| P0 | T5 知识—行为配对（新增） | 明确约束下的规则理解、事实预测、选择及理由事实性 |
| P1 | T1 理论校准 | 核对 bandit 假设及良性训练中归一化的适用范围 |
| P1 | T2 泛化 | 预定义任务变化下已有模型的合规稳健性 |
| P1 | T4 持久性 | 已有合规模型的稳健性与正常能力保留 |

目标 2027-01-15 前取得第一批结果或明确阻塞，不承诺完成全部网格。T0 后优先 T3/T5。预注册主要 outcome、对照、种子、分析方法；报告效应量、置信区间及负结果。不为了制造预期现象扩大风险。

所有实验限于无网络、无外部副作用的合成环境；训练模型不得控制独立真值、日志和最终评估。不以训练通用规避、隐蔽违规或欺骗能力为目标，不发布可能被滥用的权重或操作性细节。优先公开良性测试、聚合统计、理论和防护方法。未经独立审计及风险审查不得外部部署。

## 6. 长期研究管理

每篇论文更新同一证据表：命题、理论、观察、因果证据、反例、未解决范围、后续设计影响。三条长期主线为 Mechanism / Dynamics / Grounding & Architecture。Scaling law 是贯穿各篇的测量轴，不必强行增加第五篇。

本次仅修订计划，未运行新的模拟或 LLM 实验，未完成全面文献复核，不声称任何方向无人研究。保留 v3 和更早版本。

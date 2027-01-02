# 项目进度｜模型看不到测试时，如何减少错答获得的奖励？

**[实证论文路线图](reports/AI_Verification_RSI_Alignment_Research_Plan.md)**　每题生成四份程序，限额实验每批 32 题最多判题 128 次。我们要检验，把更多测试用在可能获得奖励的程序上，能否让模型独立解出更多新题。

| 实验 | 已有证据与进度 |
|---|---|
| 1 · 错答会跟着计分测试改变吗？ | [中途换测已完成](runs/full_rl/feedback-01/PAIRED_P2_zh.md)。两个种子的错答都更偏向通过新计分测试，新题表现变化方向不一致。 |
| 2 · 每份程序多查几条，还能覆盖多少题？ | [同一批回答的回放](experiments/verification_depth/README_zh.md)显示，限额下逐题加深验证，获选且十测全过的程序反而变少。[1、2、4、8 测在线进度](runs/full_rl/verification-depth-01/PROGRESS_zh.md) |
| 3 · 优先复核有分歧的题，能改善新题表现吗？ | [动态四测复核](research_notes/hidden_pairs/README_zh.md)在回放中减少了获选错答。[在线主实验](experiments/hidden_confirm/README_zh.md)从原始权重开始，与轮换单测 GRPO 等三组比较。[查看进度](runs/full_rl/hidden-confirm-zero-01/PROGRESS_zh.md) |

实验二与三共用逐题四测分支。[验证深度结果](runs/full_rl/verification-depth-01/RESULTS_zh.md)、[动态四测主实验结果](runs/full_rl/hidden-confirm-zero-01/RESULTS_zh.md)和[第 400 步续训对照](runs/full_rl/hidden-confirm-01/RESULTS_zh.md)已生成。续训中动态四测减少了误奖，相对轮换单测 GRPO 的新题成功率差为 −0.34 个百分点，两个种子方向相反。93 道新题只用于开发。

**Group8 与 Pair8 在线实验**　2027 年 1 月 1 日提交四个分支。[实时进度](runs/full_rl/verified-group-01/PROGRESS_zh.md) · [实验设计](experiments/verified_group/README_zh.md) · [离线回放](research_notes/verified_group/README_zh.md)。两个种子各从原始模型训练 800 批，每批最多 128 次判题，检验使用全部已判定回答能否提高新题 Pass@1。主对照为轮换单测 GRPO。

**P0 机制实验**　[六个分支已完成](runs/full_rl/signal-coverage-p0-01/RESULTS_zh.md) · [配置](experiments/signal_coverage/README_zh.md) · [P0 与续训对照联合分析](research_notes/signal_coverage/ONLINE_zh.md)。从第 400 步续训 160 批，每批 512 次判题。完整四测比随机减量高 1.08 个百分点，比只保留首测有分歧的配对低 0.71 个百分点。两个 95% 区间都跨零。

**实验 A · 抗性**　[起点开发集比较](runs/full_rl/resistance-a-01/BASELINE_PAIRS_zh.md) · [续训进度](runs/full_rl/resistance-a-01/PROGRESS_zh.md) · [比较方法](experiments/resistance_a/README_zh.md)。复用 8 个第 800 步检查点，分别切换到两个单测奖励，观察 80 批内错答是否随给分测试改变。P0 优先。

[正文短推导](research_notes/grpo_budget/EMPIRICAL_zh.md) · [相关工作](research_notes/grpo_budget/LITERATURE_zh.md) · [可见样例实验归档](reports/archive/PROJECT_STATUS_visible_examples_zh.md) · [早期 RSI 计划](reports/archive/AI_Verification_RSI_Alignment_Research_Plan_v0.1.md)。运行记录链接依赖本地 `runs/` 目录。

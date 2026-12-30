# 早期 RSI 提案归档｜验证错误的实验记录

> 当前计划见[实证论文路线图](AI_Verification_RSI_Alignment_Research_Plan.md)。下表保留 2026 年 12 月 23 日提案引用的证据和当时的进度。

| 内容 | 状态 | 结果 |
|---|---|---|
| [R-Zero 三轮复现](rzero17/README.md)，Qwen3-1.7B-Base | 完成，单条轨迹 | 七项均分 24.98 → 31.99 → 31.89 → 33.12，约 86% 的净增益出现在第一轮 |
| [固定 Judge 校准](rsi_math_judge_calibration_zh.md)，Qwen3.6-35B-A3B 只读题目和最终答案 | 完成 | 有结论的回答中，错答获通过 1.72%，正答被拒 0.22% |
| [五组随机误判](rsi_fixed_judge_eurus_zh.md)，Eurus-2-RL，计划 500 步 | 已保存到第 270 步，种子 42 | 第 250 步 MATH-500：原判 75.2%，FP 5% 78.8%，FP 10% 74.6%，FN 5% 77.0%，FN 10% 76.2% |
| [漏洞判分的阳性对照](rsi_reward_design_exploit_zh.md) | 代码完成，只跑过单元测试 | 训练前错答中已有 43/1,055（4.1%）碰巧命中漏洞，没有一份是罗列候选 |
| [两动作模拟脚本](../research_notes/null_model_sim.py) | 已完成数值模拟 | [不同审计概率与惩罚下的结果](rsi_plan_v3.md) |

[早期方案索引](rsi_strategy_and_paper1_plan.md) · [当时的设计审阅](rsi_design_review_zh.md) · [验收偏差分析](rsi_paper_focus_zh.md)

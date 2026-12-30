# 早期 RSI 方案归档｜v4 的研究背景

> 2026 年 12 月 3 日的探索记录。执行方案已停用，当前研究见[实证论文路线图](AI_Verification_RSI_Alignment_Research_Plan.md)。

旧方案讨论验证器随模型共同更新时，怎样独立判断能力是否提高。保留其中一项与当前实验有关的区分。训练反馈可以决定哪些程序获得奖励，审计用来发现遗漏的错误，独立评测则检验新题表现。参与选方案的开发题不能再用作最终确认。

## 当时的参考文献

- [Bengio et al., Reward Optimization Favors Undetected Violations and Motivated Reasoning](https://arxiv.org/abs/2612.04113)
- [Rewarded for Not Getting Caught](https://arxiv.org/abs/2611.02162)
- [Monitor-Based Interventions](https://arxiv.org/abs/2611.09828)
- [Scientist AI](https://arxiv.org/abs/2502.15657)

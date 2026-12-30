# 判题预算与训练样本选择

[正文短推导](EMPIRICAL_zh.md)解释一个现象。多查几条测试，单题选中十测全过程序的概率可能上升，但同一批里可能有更多题来不及检查。论文用[逐题回放](../../experiments/verification_depth/README_zh.md)测量这种取舍，用[在线实验](../../experiments/hidden_confirm/README_zh.md)检验动态复核能否改善新题表现。每题固定生成四答，四测是通过探索性回放选出的候选深度。

[论文路线图](../../reports/AI_Verification_RSI_Alignment_Research_Plan.md) · [相关工作与检索记录](LITERATURE_zh.md) · [动态复核回放](../hidden_pairs/README_zh.md)

## 补充核查

以下两项使用 [P2 的冻结回答](../../runs/full_rl/feedback-01/)，只描述已有样本。正文的逐题配对公式不依赖这些估计。

- [错答能通过几条测试](verification_check.csv)　固定单测训练 800 步后，两种子共有 5,519 份程序十次运行正常、末两测至少一次输出错误。它们在前八测里平均通过 21.69%。把平均通过率取四次方得到 0.221%，逐份程序枚举四条不同测试得到 4.089%。全局均值低估了漏错风险。题内对照差异更小，无法单独归因于测试相关性。
- [完整组 GRPO 回放](replay.csv)　在原始模型上，每题从四答一测改成两答两测，十测全过程序分到的正优势之和除以组大小后，均值由 0.0478 降至 0.0270，其余程序由 0.0588 降至 0.0149。判题次数相同，生成量减半。这两个量都无法直接预测训练后能多解对几道题。

在项目根目录运行以下命令。第一条包含[期望形式的枚举核对](test_identities.py)，不需要运行记录。后两条依赖本地 P2 记录，会覆盖上面两个统计文件。

```bash
python -B -m unittest discover -s research_notes/grpo_budget -v
python -B research_notes/grpo_budget/verification_check.py
python -B research_notes/grpo_budget/replay.py
```

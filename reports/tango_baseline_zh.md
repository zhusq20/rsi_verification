# Qwen3-1.7B 双模型 Baseline 首次跑通记录

**2026 年 12 月 13 日，工程验证通过。** 在两张 L20X 上运行 [slime-n 双策略的本地训练后端](../experiments/tango/README.md)，两边各有 3 次有效更新。未注入任何 FP/FN。当前环境缺少 Megatron 和 SGLang，实际采样和前向使用 Transformers，训练两套独立的 LoRA。原生多策略入口仅完成配置和回调测试。

## 训练和判分

采用 RL Tango 的双向反馈思路。两个模型均从 Qwen/Qwen3-1.7B 指令权重启动。固定抽取 16 道 MATH-7500 训练题，去除与 MATH-500 测试题忽略空白后完全相同的题面。每批 4 题。Solver 读题后按温度 0.75 每题独立抽取 4 份解答。Verifier 读题和每份解答的最后一个完整方框答案，按温度 1.5 独立抽取 4 次 Yes 或 No。Solver 用通过比例学习，Verifier 用自身判断和独立判分是否一致学习。独立判分先比较原答案，再用 Math-Verify 核查等价性。缺少最终方框答案计错。

每批用同一对模型采样，完成两边更新后再生成下一批。与原始 RL Tango 的差异包括只判断最终答案、未引入过程分、没有验证器单独预热、没有 3 比 1 的交替频率。两边分别训练秩为 8 的 q_proj 和 v_proj 适配器，学习率 1e-4。训练设置见[参数记录](../runs/tango/baseline-02/settings.json)。

## 实际运行

| 训练批 | 独立答对数 / 16 份 | 截断数 / 16 份 | 误放 / 错解判决数 | 误拒 / 正解判决数 | 批结束时 Solver、Verifier 各累计更新次数 |
|---|---:|---:|---:|---:|---:|
| 1 | 5 | 9 | 5/44 | 7/20 | 1 |
| 2 | 10 | 4 | 8/24 | 0/40 | 1 |
| 3 | 9 | 1 | 6/28 | 0/36 | 2 |
| 4 | 9 | 4 | 12/28 | 32/36 | 3 |

各批题目不同。第 2 批两个角色各自组内全同分，跳过更新，权重摘要保持不变。64 份解答中有 18 份达到生成上限且缺失方框答案。这些样本的 72 次判决全被拒绝，会拉低整体误放率。其余 13 份已结束的错误回答共 52 次判决，31 次误放。判决会重复使用同一份解答，不能当作 256 个独立样本。

训练前后都在同一组 8 道 MATH-500 留出题上每一步取概率最高的文字片段，Verifier 每题也只取一次最可能的判决。Solver 前后均答对 7/8。重新加载适配器并复判**相同的初始答案**，Verifier 误拒从 2/7 变为 3/7，唯一错解前后均被拒。这个规模只验证反馈链路，无法估计能力趋势、崩溃或自我纠正。扩大训练前应同时报告完整解答与缺失答案上的表现，检查长度上限和批内同分率。

## 排错与复查

首次试跑中，Verifier 直接读完整解答，训练中的 256 次判决全部通过，两个模型都未更新。[失败记录](../runs/tango/baseline-01/metrics.jsonl)保留供复查。第二次改为读取提取的最终答案，加两个固定正反示例，调整采样温度，将生成上限从 512 提到 768，并另抽与首次不重合的 8 道留出题。几项设置同时变化，无法单独归因。

- [训练与评估汇总](../runs/tango/baseline-02/metrics.jsonl) · [逐题原始记录](../runs/tango/baseline-02/traces.jsonl)
- [Solver 适配器](../runs/tango/baseline-02/generator/adapter_model.safetensors) · [Verifier 适配器](../runs/tango/baseline-02/verifier/adapter_model.safetensors)
- [最终版本和显存记录](../runs/tango/baseline-02/complete.json) · [权重与奖励检查](../runs/tango/baseline-02/check.log) · [固定输入复判](../runs/tango/baseline-02/reload.json)

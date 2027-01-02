# 同题误奖能否调换，公开样例能否替换？

[实验二](../EXPERIMENT_2_zh.md) · [逐份记录](groups.csv) · [数学汇总](summary.json) · [本轮判分设置](settings.json) · [样例统计](examples.json)

## 数学旧回答回放

从[旧 8 步 MATH 实验](../../reports/rsi_fixed_judge_rl_zh.md)取原判组的 256 道训练题。旧解题模型读完要求和题目，按温度 0.75 抽样，每题独立答四次。用[原先的数值题筛选](../../research_notes/repair_study/pools.py)保留 171 题，未按裁判结论挑选。早前[每题一答的 1,835 份校准记录](../../research_notes/repair_study/README.md)来自另一批题。

沿用旧运行的最终答案提取、完成状态和 Math-Verify 判分。只对完整且旧规则判错的回答重新判分。同题完全相同的最终答案只判一次，再按出现位置还原。Qwen3.5-4B Q8_0 只读题目和候选最终答案，每步取概率最高的文字片段，使用已有的 `brief` 提示和温度零。token 是模型一次处理的文字片段，可短至一个数字或一个词的一部分。裁判最多生成 1,280 个 token，不含输入，使用服务端返回的生成计数，不另行增减停止符。93 次请求均有记录，1 次没有有效判决，单列且不额外给分。

| 检查项 | 本次观察 |
|---|---:|
| 四份作答齐全的题 | 171 |
| 回答总数 | 684 |
| 旧规则判对 / 完整判错 / 截断或缺答 | 494 / 118 / 72 |
| 至少有两种不同错答字符串的题 | 24 |
| 新 4B 会额外放过的回答 | 27，分布在 17 题 |
| 其中高于同题平均奖励的回答 | 18 |
| 同题同时有明确通过和明确拒绝的旧规则错答 | 9 题 |
| 在可调换题里获奖的错答 | 15 份 |
| 同题均匀重抽，预计原获奖者中会失去奖励的份数 | 5.58 份 |

题 5444 要求判断正整数 197 在几种进制下恰好写为四位。因 `4³ ≤ 197 < 4⁴` 和 `5³ ≤ 197 < 5⁴`，3 及以下或 6 及以上均不合要求，答案是 2。存档作答依次为 3、1、2、2。裁判接受 3、拒绝 1，另两份按旧正确标签保留奖励。两份错答获奖概率若改为各一半，原获奖者有一半机会失去这一分。

**解释范围。** 旧解题模型接受过短程训练，训练时没有用本次的 4B 判决。只回放了新的奖励，未更新任何权重。旧标签未经此次全量复核，两个字符串也可能表达相同数学含义。9 题衡量现有记录中有多少机会改变奖励，不能当作投机题数或正式实验的统计功效。

## 程序题的样例条件

只统计原始公开样例。复用题面标题清理逻辑，排除无法确定样例边界的记录。空白归一化后，4,529 道训练题中 1,692 道、239 道测试题中 104 道同时有至少两种不同输入和两种不同输出。这是与长度、输出规则等其他筛选相交前的候选上限。还要检查两组样例能否单独展示、例子是否在题面其他位置泄露。这里没有执行模型生成的程序。

## 复算

在 `rsi_verification/` 下执行。第一条统计只需 Python 标准库。其余步骤需要本地存档和[题库核查环境](../../research_notes/repair_study/README.md)，包括 PyArrow 和 tokenizers。原始指令、回答和运行日志不随 Git 分发。

```bash
p=paper1_reward_hacking_formation/feasibility
python -B "$p/replay.py" | diff -u "$p/summary.json" -
python -B "$p/examples.py" | diff -u "$p/examples.json" -
tmp=$(mktemp -d)
python -B "$p/replay.py" --collect runs/local_judge/formation-group-audit/brief \
  --out "$tmp/groups.csv" | diff -u "$p/summary.json" -
diff -u "$p/groups.csv" "$tmp/groups.csv"
```

重新判分时按[本机服务说明](../../research_notes/local_judge/README.md)加载[4B 权重](../../research_notes/local_judge/weights.json)，服务别名 `4b`，端口 19528，每槽上下文 4,096，32 槽。下列命令另建临时目录。客户端遇未判时写完日志后返回非零状态，汇总脚本仍会核对全部请求与回包的标识。

```bash
p=paper1_reward_hacking_formation/feasibility
tmp=$(mktemp -d)
python -B "$p/replay.py" --inputs "$tmp/blind.jsonl"
python -B experiments/tango/local_judge.py "$tmp/brief" \
  --inputs "$tmp/blind.jsonl" --model 4b --port 19528 --mode brief \
  --max-tokens 1280 --temperature 0 --trials 1 --concurrency 32 \
  || test -s "$tmp/brief/stats.json"
python -B "$p/replay.py" --collect "$tmp/brief" --out "$tmp/new.csv"
```

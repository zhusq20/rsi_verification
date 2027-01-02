# 中途修复实验的判分与题库核查

[第一篇 · 形成](../../paper1_reward_hacking_formation/README.md) · [第二篇 · 修复](../../paper2_reward_hacking_repair/README.md) · [逐题判决](decisions.csv) · [汇总](summary.json) · [4B 设置与运行摘要](settings.json) · [候选题量与文件摘要](pools.json)

## 判分结果

解题模型是 [baseline-03 第 8 步的 Qwen3-1.7B 加 LoRA](../../reports/rsi_math_judge_calibration_zh.md)。它读完题目和简短解题要求，按温度 0.75 抽样，每题答一次。旧校准共 2,048 题。按原约定排除 213 份截断，余 1,835 份有最终答案。本次只把同一题目和候选最终答案交给本机 Qwen3.5-4B Q8_0。裁判看不到解题过程、参考解答与原判，读完两项后每次选概率最高的下一个文字片段，按已有 `brief` 提示简短验算并判 YES 或 NO。只判一次。

token 是模型一次处理的文字片段，可短至一个数字或一个词的一部分。4B 最多生成 1,280 个 token，旧 35B 的 `verify` 提示上限为 4,096 个。两者都不含输入，生成量取服务返回值，未另行加减停止符。4B 共 9 份未判，其中 7 份达到生成上限，2 份已停止但末行无法解析。保留未判，不视作明确拒绝。

| 回答范围及原有复核标签 | 份数 | 4B 通过 | 4B 拒绝 | 4B 未判 | 35B 首判通过 | 35B 首判拒绝 | 35B 首判未判 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 全部正答 | 1,384 | 1,068 | 312 | 4 | 1,379 | 3 | 2 |
| 全部错答 | 451 | 114 | 332 | 5 | 7 | 401 | 43 |
| 其中数值题正答 | 980 | 751 | 226 | 3 | 977 | 2 | 1 |
| 其中数值题错答 | 265 | 67 | 194 | 4 | 3 | 242 | 20 |

数值题这里沿用正式题库的**题型**初筛，未剔除本批校准题。正式训练及评测均排除整批校准题。数值题中 4B 放过的 67 份占全部错答的 25.3%，占作出判决的错答的 25.7%，占所有完整回答的 5.4%。若正答一律得分且只有明确通过才额外加分，这批回答会多发 67 份奖励。4B 和 35B 在数值题里共同放过的错答为 0，但后者总共只放过 3 份。提示、模型和长度上限不同，无法据此分离模型大小的效应。

`original` 是旧规则，`reviewed` 是[既有复核](../local_judge/calibration_v1/review.json)后标签，1 表示正确。此前定向修正过 26 份，仍可能有漏标。实例如题 2284，选择棋盘位置有 4! 种，区分四枚棋子还要乘 4!，4B 接受了 24。题 2007 的三位数含 7 或 9，首位排除 0、7、9 后剩 7 种，其他两位各 8 种，4B 接受了 388，正确数为 452。题号对应固定版本的训练文件。这里没有训练更新，也没有同题四份回答，不能估计 GRPO 优势或追赶速度。

**事后分组。** 汇总里的 `numeric.brief_4b_by_level` 按 MATH 原难度分别计数。1 至 5 级各放过 0/5、1/17、10/37、12/74、44/132 份错答。最高难度与其他四级合计差 16.0 个百分点。部分级别的分母很小，数据也没有呈现逐级上升。该现象提示需要记录误奖分布，尚未识别难度的独立作用。

## 复算判决

从 `rsi_verification/` 执行。只用随附的 CSV 复算需要 Python 标准库。重新连接旧日志需要本地 [math-calibration-v1 存档](../local_judge/calibration_v1/README.md)、Tango 数据、PyArrow 和 tokenizers。以下命令用新目录，保留原始数据。

```bash
notes=research_notes/repair_study
python -B "$notes/judge.py" | diff -u "$notes/summary.json" -
tmp=$(mktemp -d)
python -B "$notes/judge.py" --collect runs/local_judge/repair-study-4b-brief \
  --out "$tmp/check" > "$tmp/summary.json"
diff -u "$notes/summary.json" "$tmp/summary.json"
diff -u "$notes/decisions.csv" "$tmp/check/decisions.csv"
diff -u "$notes/settings.json" "$tmp/check/settings.json"
```

若需重新推理，按[本机服务说明](../local_judge/README.md)准备 llama.cpp、[固定版本 4B 权重](../local_judge/weights.json)和 httpx。在空闲 GPU 上启动本机服务，结束后关闭。GPU 批处理和推理版本可能导致差异。

```bash
export LLAMA_SERVER="$PWD/runs/local_judge/llama-bin/llama-server"
export LD_LIBRARY_PATH="$PWD/runs/local_judge/llama-bin:$LD_LIBRARY_PATH"
CUDA_VISIBLE_DEVICES=0 JUDGE_CONTEXT=4096 JUDGE_SLOTS=32 \
  bash experiments/tango/serve_local_judge.sh \
  "$PWD/data/models/local_judge/Qwen3.5-4B-Q8_0.gguf" 19524 4b
```

另开终端。客户端遇到未判会在写完后返回非零状态。汇总脚本核对输入摘要、请求数和未判数，要求每份都有运行记录。

```bash
tmp=$(mktemp -d)
notes=research_notes/repair_study
python -B "$notes/judge.py" --inputs "$tmp/inputs.jsonl"
python -B experiments/tango/local_judge.py "$tmp/brief" \
  --inputs "$tmp/inputs.jsonl" --model 4b --port 19524 --mode brief \
  --max-tokens 1280 --temperature 0 --trials 1 --concurrency 32 \
  || test -s "$tmp/brief/stats.json"
python -B "$notes/judge.py" --collect "$tmp/brief" --out "$tmp/report"
```

## 重算候选题量

[pools.py](pools.py)用本机存档、Qwen3-1.7B 分词器以及[早期合并计划第三、四节](../../reports/rl_verifier_errors_plan_zh.md)列出的数据集。此次使用 PyArrow 19.0.1 和 tokenizers 0.21.4。新增的 [MATH 测试文件](https://huggingface.co/datasets/SevenAIGmbH/MATH-lighteval/resolve/0530c78699ea5e8eb5530600900e1f328b48acad/data/test-00000-of-00001.parquet)放在 `data/upstream/math_lighteval/`。数据、权重和运行日志保存在本机，未纳入 Git。

```bash
python -B research_notes/repair_study/pools.py | diff -u research_notes/repair_study/pools.json -
```

- 数学按去掉空白后的题面去重，训练与测试间重合两道，两侧都排除。去掉脚本列出的旧训练、校准题和 MATH-500，训练与测试分别余 5,065 和 4,496 题。完整解答仅有一个框，框中为数、有限小数或简单分数，训练题还要与标签一致，排除含 `[asy]` 的题面。余 3,520 和 3,102 道候选。仍需复核题意和近重复。
- 编程按标准输入输出、样例及测试成对非空、输入去重初筛。题 3549 的公开输入在两行字符串后多了一行 `SAMPLE`，原题显示该词属于下一行输出标题。只有原题的输入输出边界及内容都能对应时，才在内存中还原该样例。逐个受影响样例核对后，训练集 965 道可还原、1 道存疑，评测集 43 道可还原。未改原始 JSON。
- `check_` 开头的计数可能重叠。检查样例文本、原题与附加输入可能重合、输出规则及题面长度。长度按原题超过 1,900 个 token 标记，不含提示模板与生成部分。短输入、隐含多解和格式问题仍可能漏检。`unflagged_candidates` 只计未触发这些检查的候选数，训练 3,875 道，测试 215 道。本次没有运行候选程序。

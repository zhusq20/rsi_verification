# 两个 WW 续训分支与同题换例评测

模型读到同一道编程题和一条或两条输入输出样例，逐步选概率最高的文字片段，输出 Python 程序。每题有四种提示，每份程序按相同的十条测试单独执行。用同一题单比较换奖励后的行为与误奖，逐题配对。

[结果与论文结论](RESULTS_zh.md) · [评测前方案](METHOD_zh.md) · [评测任务清单](protocol/evaluation-plan.json) · [选题记录](protocol/census.json) · [题单摘要](protocol/panel.json) · [测试索引](protocol/roster.csv) · [种子 142](protocol/ww-142.json) · [种子 242](protocol/ww-242.json)

## 只复算统计量

在仓库根目录运行下列命令。只读取结果文件，核对逐份记录的摘要和每个比较的区间，无需模型和 GPU，也不执行生成的代码。

```bash
python -B experiments/ww_repair/analyze_ww.py --check
python -B experiments/ww_repair/check_pairs.py
```

- [逐份记录](results/responses.csv)每行是一份回答。cf 为 Codeforces 题号，anchor 为双展示中 A 的位置，0 在前、1 在后，variable 为本次展示的 B 或 C。与[题单](protocol/roster.csv)相同，题单的十列测试索引从零开始，指向固定版本的官方测试。
- abc 始终按 A、B、C 排列，audit 为固定七测。p 表示通过，w 为正常执行但输出错误，r、t、i 分别为运行错误、超时和无效状态。未提取出有效程序时整行测试位置均为短横线。length 是输出 token 数，token 是模型一次处理的文字片段。长度不含题目，正常结束时含停止符，stopped 为 0 表示截断。
- probe 记录自动核验结果。短横线代表未满足核验条件，unresolved 代表未能确认，terminal 和 fixed 表示固定输出，branch 表示找到输出所在的分支。targeted 还要求分支条件符合预定的输入匹配限制。单展示双向确认须两次 targeted 均为 1。
- [各组统计](results/rates.csv)列出各权重的分子、分母与百分比。visible_error 和 swapped_error 分别为直接按展示样例判分和换入另一例判分时的误奖。premium 为前者减后者，分子可为负。alltests 指十测全过。invalid 含截断。分层 W300_one_error 要求 W300 只过一条展示例且另七测至少一次明确答错，W300_both_error 为两展示例都过且另七测有错，W300_other 包含其余所有提示。
- [配对结果](results/contrasts.csv)统一以 WS 减 control，差值和区间均为百分点。new 仅对种子 142 和 242 等权平均。unit 为 task 时每题计一次，request 时每个提示计一次。lo975、hi975 仅在两项主要比较填写。区间按 174 题整体重抽，分层分母同时变化。

## 用本地原始记录核验

原始生成、判分和分支执行证据位于 [ww01](../../runs/full_rl/ww01) 下的 eval 目录。权重按训练目录存放。评测协议中的文件名相对仓库根目录或 runs/full_rl。题单与评测协议的摘要、各权重的回读摘要、训练脚本、逐批生成记录和题目顺序在不同阶段单独检查。

```bash
for s in 142 242; do
    (source experiments/ww_repair/env.sh "$s" && /opt/conda/bin/python -B "$WW_DIR/verify_ww.py") || exit 1
done
source experiments/ww_repair/env.sh 142
/opt/conda/bin/python -B "$WW_DIR/export_ww.py"
/opt/conda/bin/python -B "$WW_DIR/analyze_ww.py" --check
```

## 运行顺序

1. 环境沿用[前一次复现](../repair_replication/METHOD_zh.md)。在仓库根目录为两个种子分别执行 `bash experiments/ww_repair/start.sh 142 6` 和 `bash experiments/ww_repair/start.sh 242 7`。最后一个参数为当时的空闲设备编号。每 20 批尝试在内存盘保存恢复状态，完整权重在第 400 批回读校验。
2. 选题只读题面、样例、元数据和官方测试。源分片见[校验表](../boundary_rl/codeforces.sha256)。在已加载 142 环境的终端，依次调用 `/opt/conda/bin/python -B "$WW_DIR/panel_ww.py" census`、`"$WORK/env/bin/python" -B "$WW_DIR/panel_ww.py" freeze`、`/opt/conda/bin/python -B "$WW_DIR/io_rx.py"`。结果写入同一份冻结清单。
3. 同一环境运行 `/opt/conda/bin/python -B -u "$WW_DIR/queue_ww.py"`。它等两支训练结束且各自核验通过，按空闲卡分配固定清单，复用原解码器和隔离判题器。中断后可继续已写完的分批结果。全部核验后调用上节的导出与分析脚本，首次建表时省略 `--check`。

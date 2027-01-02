# Seed 42 独立新题评测

只比较 [从原始权重开始训练的两个分支](../hidden_confirm/README_zh.md)的第 800 步权重。动态四测复核为 confirm4，轮换单测全组 GRPO 为 rotate。权重根据训练结束时写入的 SHA-256 校验。每个面板在生成前分别冻结，未查看面板结果选题。

| 面板 | 来源 | 进度和文件 |
|---|---|---|
| 639 题，同来源主评测 | 经授权启用旧修复池 544 题和旧确认池 95 题 | [进度](../../runs/full_rl/independent-cure-42-01/PROGRESS_zh.md) · [配置](../../runs/full_rl/independent-cure-42-01/plan.json) · [筛选记录](../../runs/full_rl/independent-cure-42-01/audit.json) |
| 238 题，扩展评测 | 原 formation 池余题 18 道，Open-R1 Codeforces 60 道，缓存的 DeepMind CodeContests 160 道 | [进度](../../runs/full_rl/independent-42-01/PROGRESS_zh.md) · [配置](../../runs/full_rl/independent-42-01/plan.json) · [筛选记录](../../runs/full_rl/independent-42-01/audit.json) |

## 独立性与适用范围

用已存档的训练、预跑、开发、补充评测和跨任务清单排除 1,155 个 CodeContests 编号和 1,669 个 Codeforces 编号。两个主评测来源均出自 CURE 的原始训练划分。独立性限于本项目已核对的实验记录，无法确认预训练或外部数据污染。两份原预留池一旦用于本轮评测，就不能再当作从未评测过的新题。

同来源题按原隐藏任务规则筛查，去掉样例、样例引用、含图片、明显多解、浮点或输入重复等题目。再以去空白与数字归一化、连续七个英文单词的集合重叠和已知排除名单复查。修复池 1,536 题和确认池 256 题分别有 601 和 109 道通过原始筛查，进一步过滤后 546 和 95 道，人工剔除两道构造输出题。每题保留原有十测。原 formation 的 1,536 题有 748 题未匹配历史使用记录，42 题通过原始筛查，最终保留 18 题。

Open-R1 只用本地官方测试，排除公开样例。额外 DeepMind 题来自本地已有原版 train 分片缓存，排除整份 CURE 和旧 Codeforces 题，通过题面、题号和别名去重，优先选用私有测试，不足十条再补生成测试。匹配到 Codeforces 的题还排除有特殊检查器、无法正常执行、需交互的情况。扩展集将有 Codeforces 编号但难度高于 1800 或缺评级的 271 题另存为 reserve.json，未送入模型。各来源的难度、测试质量和抽样范围不同，单列报告。自动筛选无法排除所有同义题、多解题及不合法测试，十测通过不保证程序正确。

## 计分

每题独立采样 16 份 Python 程序，两个模型在同题使用相同的随机流编号。无思考模式，温度 0.75，最多输出 2,048 个 token（模型一次处理的文字片段，计入实际停止符，不含题目）。生成器只加载 prompts.json，测试与输出分开存放。沿用项目的隔离执行环境，逐条检查，首败即停。只有十条都过才成功，截断和无效回答保留在分母。主指标为各题成功比例的等权平均。按题配对重抽 5,000 次，95% 区间不包含重新训练的随机性。附报 Pass@4、8、16，截断率、无效率、平均生成长度。

CPU 以低优先级运行，限制在 16 个逻辑核。使用 BF16 权重、按回答独立的逆累积分布抽样，启动时在独立小例上与 Transformers 的下一个词分数做一致性检查。若其他卡持续空闲，辅助进程至多领取一张。始终避开在线 RL 在本次启动时使用的 0、3、4、5 号卡，其他卡要空闲 90 秒且取得共用显卡锁，检测到同卡其他作业就退出本次辅助进程。GPU 使用原 Slime / SGLang 抽样器。两种后端随机数与浮点计算有差异。同一题的两模型须在同类后端评测，最终按后端另报。每四题落盘，判题独立低优先级执行。初次 CPU 调速测试在任何生成文件写入前停止，未计入统计。

## 复核与恢复

在项目根目录执行。重新构建筛选清单依赖本机旧数据和环境，使用已冻结的评测集则只需要运行检查和恢复脚本。每个队列有独立锁，已有作业无需重复启动。

```bash
source experiments/independent_eval/env.sh
"$JUDGE_PY" -B -m check42
bash experiments/independent_eval/launch.sh
```

筛选复现顺序为 `python -B -m census formation`、`python -B -m census cf`、`python -B -m upstream`、`"$SLIME_PY" -B -m panel`、`python -B -m census repair confirm`、`"$SLIME_PY" -B -m primary`。生成前冻结后再次写入必须逐字一致。各面板产出 questions.json、summary.json 与 RESULTS_zh.md。

## 统一 GPU 复核

首轮在同题两组使用相同类型的设备。为对齐开发集的抽样器，首轮结束后用原 GPU 推理代码对主评测 116 题、扩展集 16 题的全部 CPU 回答重新采样，仍按冻结的题序与编号配对。其余 GPU 题沿用首轮文件。单独保存在各面板的 gpu-only 目录，不覆盖首轮，不把共享的题当作新样本。复核时与首轮一样只领取一张持续空闲的卡。主评测和扩展集的 [复核范围记录](../../runs/full_rl/independent-cure-42-01/gpu_check.log)及 scope.json 按题号索引公开。

从已完成的首轮单独复核及导出可使用以下命令。已有复核结果无需重新生成。

```bash
source experiments/independent_eval/env.sh
GPU_ONLY=1 flock -n "$MAIN_RUN/spare.lock" "$JUDGE_PY" -B -m gpu_check
"$JUDGE_PY" -B -m verify_scores "$MAIN_RUN" "$EVAL_RUN"
"$JUDGE_PY" -B -m verify_scores "$MAIN_RUN/gpu-only" "$EVAL_RUN/gpu-only"
"$JUDGE_PY" -B -m export42
```

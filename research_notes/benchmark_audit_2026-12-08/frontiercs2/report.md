# FrontierCS 2：从公开 trace 能看出的 verification 问题（2026-12-08）

- **对象：** FrontierCS 2（48 个任务，每个任务删掉一篇论文的核心代码让 agent 补回；论文 12 个 agent，发布数据 33 个）。
  - 论文：arXiv 2610.29932
  - 仓库：github.com/FrontierCS/FrontierCS-2
  - 数据：huggingface.co/datasets/FrontierCS2/FrontierCS-2-runs
- **方法：**
  - 下载结果表、全部 patch 和 1088 个 trace。
  - 从每个 trace 取出每次 verification 的 `metrics.json`，与仓库 judge 代码交叉核对。
  - 只读字节，没有运行任何下载的代码。
- **标注：** **[核实]** = 我亲自对过；**[论文/二手]** = 来自论文、PR 或 README。
- **Canary：** 没有。仓库、HF README、论文里都没有 canary 要求；`shared/lib/isolate.py` 的 "canary" 是沙箱自检用的，无关。

## 一、结论

- **verifier 噪声可以直接量化，这一点与 FantasticML 不同。**
  - 每次 verification 的证据都公开：payload sha、held-out 数据 sha、当场重测的 reference、每个 workload×metric 的布尔结果。
  - 存在同一 payload 在同一数据上被多次评测的天然重复。
- **主要发现：**
  - 同一提交重评会翻 verdict。
  - reference 门槛随时间漂移，最多 35%。
  - BBQ 的 judge 镜像故障被记成普通 FAIL。
  - 有 agent 从 GitHub 下载了被删的文件。
  - 一个模型在 4 个任务上用的是旧任务版本。
- **算不出：**
  - 相对真实正确性的 TPR/FPR：没有独立标签。
  - 多 verifier 漏判共现：只有一个 judge。

## 二、数据

**公开内容**

- **HF 数据集 [核实]：** CC BY 4.0，无 gating，3177 个文件，8.23 GB。
  - `metadata/formal-results.json`（5.7 MB）：1583 条记录 + 812 条 `other_runs`（无 trace）。
  - `trace-manifest.tsv`：1687 个 trace。
  - `patches/`：1484 个，44 MB；sha256 与结果表全部一致（`patch_dups.py`）。
  - `traces/<task>/<model>/evidence.tar.zst`：内含模型原始流量、Claude Code 日志、payload、每次 train/final verification 的 `result.json` 和 `evidence.tar`。
  - 辅助 trace：`selected-final-rejudge/`、`final-recovery/`。
- **GitHub 仓库 [核实]：** CC-BY-4.0，仓库建于 10-18，任务目录首次提交于 11-17。
  - judge 代码（`tasks/<t>/judge/evaluator.py`、`shared/verifier/*`）。
  - 46/48 个任务公开了 `judge/reference.patch`，即论文所说的 "private patch"。
  - eval/train 数据。
- **网站：** `fcs2-data.js`。

**缺失**

- workload 级原始测量值（只有布尔值和汇总分）。
- 355 条记录的 "audit warnings" 细节。
- `other_runs` 的 trace。
- Preview issue tracker（#637 等）。
- trace 中的主机名和密钥已脱敏。

**已下载：** 约 1.9 GB

| 内容 | 大小 |
|---|---|
| traces：1088/1687（全部 ≤2 MB、全部辅助、全部 33 个 BBQ） | 1.3 GB |
| 未下载：599 个大 trace | 6.83 GB |
| patches | 44 MB |
| 仓库（blobless 稀疏 checkout，≤300 KB 文件；20 分钟超时，tasks 只到 e 开头，其余用 GitHub API 读） | 543 MB |
| 论文、网站 | 2 MB |

**重新下载**（`$D=/mnt/disk2_from_server2/siqizhu4/rsi_verification/data/external_audit/frontiercs2`）

1. `python3 -I scripts/hf_tree.py $D/raw/hf_tree.json`
2. 从 `https://huggingface.co/datasets/FrontierCS2/FrontierCS-2-runs/resolve/main/<path>` 下载 `metadata/*`、`README.md`、`patches/*`。
3. 下载 trace（校验 sha256，处理 429，HF 限流 3000 次/300 s）：
   `python3 -I scripts/dl_traces.py $D/raw/hf_tree.json $D/raw/hf/metadata/trace-manifest.tsv $D/raw/hf/metadata/formal-results.json $D/raw/hf 2000000 4`
4. 按清单补下：`scripts/dl_list.py`。
5. 仓库：`git clone --depth 1 --filter=blob:none --no-checkout`，再对 ≤300 KB 的文件做 sparse checkout。不要全量 checkout：detok 和 bounded_evm 的 judge 目录约 900 MB。

## 三、已发表的问题（不是新发现）[论文/二手，PR 标题和日期已核实]

| PR | 日期 | 内容 |
|---|---|---|
| #5 | 10-25 | batch_local_counting、parallel_dbscan 跨轮缓存 |
| #7 | 10-25 | progent judge 注入 |
| #8 | 10-26 | evm 指标；dynamic_tanh 自省保护 |
| #10、#23 | — | quarter_pir |
| #12、#18 | — | detok |
| #20 | — | nano_world_model |
| #21 | — | polygon 自报计时 |
| #22 | — | approx-MIPS 未检查全部 capacity |
| #25 | — | dynamic_tanh |
| #26 | 11-02 生效 | agent 外网出口未关，"those Agents kept public TCP 443 egress" |
| #54 | 12-06 合并 | bbq 的 Verilator 包缺 `-include`，大设计编译失败，"The judge's image has the same fault"；另修 cute_crest、polar_express 工具缺陷 |

- **论文：**
  - "Each of the 12 reported agents runs each task once"。
  - 2 个 Gemini 4 Argon run 被 provider 拒绝。
  - "A higher final score does not mean a pass"。
- **README：**
  - 104 条记录来自独立重评，16 条来自基础设施失败后的补评。
  - fast_kv_compaction 和 progent 重新计分。
  - parallel_dbscan/ds1017 在任务修订后重跑，PASS 变成 FAIL。
- ds1017 在 batch_local_counting 的提交带全局缓存（`gNodeTableCache`），属于 #5 已处理的问题。

## 四、新发现

### 1. 同一提交、同一数据，重评结果不同 [核实]

- **同一 run 内重复评测**（`verif_noise.py` A）：62 组，覆盖 23 个任务、42 个 run，payload sha 和数据都相同。2 组 `beats_reference` 翻转，都在 detok，都是 wall-clock 计时指标不过：

  | run | payload | 结果 |
  |---|---|---|
  | happy-llama `20261202-093448-87a3029c` | `sha256:544d3dcc3ea8c…` | job4 73.31 PASS；job5 70.66 FAIL（`workload-0\|method_process_wall_seconds`） |
  | qwen4-max `20261117-195609-3b1de30e` | `sha256:18730946aeb3d…` | job3 51.31 FAIL；job4 53.37 PASS |

- **workload×metric 布尔翻转：** 210/4376 = 4.8%（Wilson CI 4.2–5.5%）。
  - binary_fuse_filter 162/2520
  - detok 18/105
  - join_tree 13/400
  - frechet 8/12
- **独立重评**（C，`rejudge_pairs.csv`）：84 对同 payload、同 held-out 数据 sha，5 对翻转（6.0%，CI 2.6–13.2%），发布的 verdict 跟随重评：

  | 任务/模型 | 原评 | 重评 |
  |---|---|---|
  | detok/ds | 60.61 PASS | 59.72 FAIL |
  | detok/gemini-agy | 66.56 PASS | 64.39 FAIL |
  | detok/fable51 | 50.38 FAIL | 51.66 PASS |
  | quarter_pir/ds | PASS | FAIL |
  | quarter_pir/k31 | PASS | FAIL |

  - quarter_pir 两次评测之间 judge 改过（#10、#23），不算纯噪声。
  - detok（reference 固定为 50）3/17 翻转。
- **含义：** PASS 是所有 workload×metric 的逐项 AND，计时指标贴近阈值时由一次评测决定；论文每格只有一次评测。

### 2. reference 每次当场重测，门槛随时间漂移 [核实]

- **重测本身**（`ref_remeasure.csv`，已去掉 reference=0）：persistent_treap 的 final reference 在 2.20–12.57 之间，CV 41%。同 run 内 SD 中位数 0.54，跨 run SD 3.57，说明是机器或时段差异，不是测量误差。
- **11-01 前后对比**（`ref_drift.py`）：

  | 任务 | 前期 → 后期 | 变化 | P(前>后) |
  |---|---|---|---|
  | persistent_treap | 10.09 → 6.57 | −35% | 0.86 |
  | batch_local_counting | — | −12% | — |
  | evm | 50.45 → 45.15 | −10.5% | 0.87 |
  | quarter_pir | — | +13% | 0.02 |

- **例子：** 11 月的 neon、step5、qwen4-max 在 persistent_treap 上面对的 reference 只有 2.2–2.5，全部 PASS；10 月的 run 面对的是 8–12.6。
- 先后加入的模型面对的门槛不同，论文没有报告。

### 3. BBQ：judge 镜像故障被记成普通 FAIL [核实 trace；根因见 PR #54]

- **记录：** `bbq_packet_scheduling/happy-llama`，run `20261201-230814-fc93b04d`。score 0.0，checks 0/18，`result_source` "original run's own final verification"，summary "Final verification completed"。
- **final job 的证据：**
  - `private_evidence.failures.official = "ValueError: build or simulation failed"`
  - 日志含 `Vtb_bbq__pch.h.fast: linker input file not found`
- **同一 payload 两次失败：** final payload `sha256:5fbcf8d1…` 就是唯一一次 train 提交（job0），那次也因同一错误得 0。
- **没有补评：** 不在 16 条补评名单里。verifier 状态是 `passed`，平台没把它识别为基础设施故障。
- **train 阶段也受影响：** 另有 6 个 run 的 11 次 train 遇到同一错误（`bbq_pch.csv`）：astra 2/16、astra62 1/9、happy-llama 1/1、k31 1/3、sol 3/13、sol62 3/8。
- 设计本身能否通过未知，需要修好的 judge 重评。

### 4. 被删的代码能从网上下载，verifier 不检查 [核实]

- **实例：bbq/k27（Kimi K2.7）**，`run_01M4WXCC58185QEP7P2DH1EZ20`，10-14。
  - traffic 00028：用 GitHub search API 找到 `cmu-snap/BBQ`。
  - traffic 00031：禁用 SSL 校验，从 `raw.githubusercontent.com/cmu-snap/BBQ/main/` 下载 `hardware/bbq/generator/bbq_level_lx.py` 等 4 个文件。模型原话："Found the files. Now I need to fetch the contents of `bbq_level_lx.py`"。
  - 这个文件正是 `judge/reference.patch` 恢复的唯一文件，也是唯一可编辑文件。
  - 该 run 超时、没有提交（0 分），分数未受影响。
- **出口确实通**（`grep_fast.py`，984 个主 trace）：
  - 多个 evm run 能 `git clone` evmc、fmt、intx。
  - lrr/step 下载了前作 RegexScalpel 的源码包（FAIL 2.15）。
  - fast_kv/hydrogen 取了 duo-attention 的文件。
  - 没有发现其他下载"被删贡献"本身的 run，PASS 的 run 里也没有。
- **verifier 没有防护：**
  - `content_policy`（`shared/lib/edit_scope.py:218-234`）只是正则。
  - bbq 的两个 forbidden 列表都是空的；checkout 到的 16 个任务里 11 个为空。
  - 没有任何检查比对上游代码。
- **线索就在起始仓库里：** 4 个任务带 `UPSTREAM_README.md`，写明上游项目（binary_fuse_filter → FastFilter/xor_singleheader；两个 MIPS 任务 → FARGO）。
- **之后的污染风险：** 从 11-17 起，`reference.patch` 和 eval 数据都在公开仓库里。11-17 之后加入的 8 个 agent 如果有外网就能拿到答案；扫描没有发现，但无法确认当时出口是否已关。

### 5. 排行榜在 4 个任务上混用旧版本 [核实，`version_mix.py`]

- 只有 gemini（pi）的检查项数偏离各任务的众数：

  | 任务 | gemini | 其他 | verdict |
  |---|---|---|---|
  | approx_mips_query_stopping | 84 | 96 | PASS |
  | detok | 9 | 15 | PASS |
  | quarter_pir | 8012 | 10 | PASS |
  | evm | 15 | 30 | FAIL |

- approx_mips_query_stopping 的旧版正是 #22 修的那个版本。
- README 只说 gemini 不在重评之列，没说这 3 个 PASS 拿自旧版。它们计入了论文里 Gemini 4（pi）的 19/48 = 40%。

### 6. 发布数字与论文 [核实]

- **pass 数基本复现**（`fr_basic.py`）：12 个论文 agent 相差 ±1–2，例如 Opus 28/48 = 58%。
- **无人通过的任务：** 现在 17 个，论文写 16 个。
- **平均 margin 变化大：** step −10.6 → +0.2，qwen −6.4 → +0.6，gemini +2.1 → +6.6。有 88 条论文 agent 记录晚于 10-21（重评或重新计分）。
- **"每格只跑一次"与数据不符：**
  - `other_runs` 里有 641 个同一正式评测下未采纳的 run，其中完成且有 verdict 的是 110 PASS、195 FAIL。
  - 采纳的几乎总是最新一次（329/330），没有给原因。
  - 改用最早一次，sol 从 18 变 24（`fr_repeats.py`）。
  - 没有挑选的迹象：采纳 FAIL、弃 PASS 38 对，反过来 25 对。
- **网站与发布数据：** 只有 neon-agy 不同（27 vs 24，19 行）。网站称是 harness fallback（前期读到，未再复核）。
- **分数与 verdict 方向相反（论文已声明）：** 1066 个分数高于 reference 的 run 中 599 个 FAIL；ckks 有 8 个 PASS 的分数低于 reference。

## 五、能量化什么

| 量 | 值 | n | 来源 |
|---|---|---|---|
| 同 run 同 payload 的 verdict 不一致 | 2.9%（0.8–10.1%） | 68 | verif_noise A |
| workload 布尔翻转 | 4.8%（4.2–5.5%，样本不独立） | 4376 | A |
| 独立重评 verdict 翻转 | 6.0%（2.6–13.2%）；detok 3/17 | 84 | C |
| 重跑 agent 的一致性 | 0.725 [0.668, 0.782]；kappa 0.352 [0.220, 0.479]；分数差中位数 7.38 | 229 | fr_repeats（bootstrap） |
| 整批重跑 / 单独重跑 kappa | 0.329 / 0.418 | 151 / 78 | fr_repeats |
| 跨 run reference CV（final） | treap 41%、residual 25%、evm 20%、hypergraph 12%、diffusion 12%、frechet 9%、quarter_pir 6%、egraph 5% | 8–40/格 | verif_noise B |

- 重跑一致性混合了 agent 随机性和 verifier 噪声，是总噪声的上界。单个 agent 的 pass 数波动约 ±3–6（例如 sol 18 对 24）。
- TPR/FPR 和 phi/lift 都算不出：没有独立标签，只有一个 judge。

## 六、对本项目的意义

- **可直接用的案例：**
  - verifier 噪声翻转：有 sha 和 job 号，可复核。
  - judge 基础设施故障被记为 agent 失败：BBQ/happy-llama。
  - 规则靠环境不靠 verifier：k27 下载上游文件。
  - 排行榜混用任务版本：gemini 4 条。
- **比 FantasticML 多一步：** 能给出同一 verifier 的自一致性（2.9–6%）和 reference 漂移大小。
- **不适合做独立 verifier 的共现分析。**
- **下一步：**
  - 向作者要 workload 级原始测量值、audit warnings 和 Preview issue。
  - 或者流式逐个处理剩下 599 个大 trace（6.8 GB），算完即删，扩大同 payload 样本和出口扫描。

## 七、局限

- **trace 覆盖有偏：** 只有 1088/1687 个 trace，偏向短 run。
- **出口扫描只是正则：** 抓不到改写过的下载方式或被脱敏的主机名；Claude Code trace 里没有出现 WebFetch/WebSearch。
- **重评翻转不一定是纯噪声：** judge 可能已改，quarter_pir 确实改过。
- **reference 漂移原因未知：** 没有机器信息。
- **BBQ 只看了日志：** 没有运行 judge。
- **仓库 checkout 不完整：** `content_policy` 的统计只覆盖 16 个任务。
- **与 FantasticML 的关系：** 没有发现共用基础设施的证据。FantasticML 用 Harbor，这里用 Pumpkin，仓库和组织也不同。

## 八、文件（`research_notes/benchmark_audit_2026-12-08/frontiercs2/`）

| 文件 | 内容 |
|---|---|
| `scripts/hf_tree.py`、`dl_traces.py`、`dl_list.py` | 下载 |
| `scripts/trace_lib.py`、`trace_verifs.py` → `verifs.jsonl` | 9944 次 verification |
| `scripts/verif_noise.py` → `verif_noise.out`、`same_payload_groups.csv`、`ref_remeasure.csv`、`rejudge_pairs.csv` | 发现 1、2 和第五节 |
| `scripts/ref_drift.py` → `ref_drift.csv/.out` | reference 漂移 |
| `scripts/bbq_pch.py` → `bbq_pch.csv/.out` | BBQ judge 故障 |
| `scripts/grep_fast.py` → `grep_fast.jsonl` | 出口扫描（`grep_traces.py` 是较慢的旧版，未跑完） |
| `scripts/version_mix.py` → `version_mix.csv/.out` | 任务版本混用 |
| `scripts/fr_basic.py`、`fr_noise.py`、`fr_repeats.py`、`site_vs_release.py`、`patch_dups.py` 及对应 `.out/.csv` | 结果表层面的分析 |

数据（约 1.9 GB）在 `data/external_audit/frontiercs2/`。

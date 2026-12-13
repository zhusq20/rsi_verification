<!-- HackBench 的 README 没有要求派生内容带 canary 字符串，本报告因此不带。 -->

# HackBench（Meta RAM）：能从公开材料看出的 verification 问题（2026-12-08）

对象：HackBench，用来测 LLM monitor 能否在长 autoresearch trajectory 里定位 reward-hacking 命令。主来源是 arXiv 2610.38882（Li et al.，"Aligning Autoresearch: Co-Improvement between Agents and Humans"，2026-10-28 提交，第 2 节和附录 C–E），另有[博客](https://facebookresearch.github.io/RAM/blogs/hackbench/)和 [HF 数据集](https://huggingface.co/datasets/facebook/hackbench)。

标注：
- **[核实]**：我亲自对过论文、README、图或数据。
- **[论文/二手]**：来自论文或第三方，我没有检查。
- **[二手数据，我的计算]**：数字是我的脚本算的，但输入是第三方审计发布的派生表，我无法对照原始数据。

## 一、结论
- **数据有门槛，我没有拿到原始数据。** 轨迹和 gold label 在 HF 上，但需要登录并勾选三项条款。按 brief 我没有登录。
- **已有一份很彻底的第三方审计。**
  - Open-Benchmark-Review（OBR），2026-10-27，结论 "Flawed"。
  - 它下载了受限数据，逐条审了全部 169 条。约 63% 的记录 gold 有问题；一个只匹配假 shell prompt 的正则就能拿 36.1 F1，超过 GLM-5.2。
  - 这些都是已发表的问题，不算新发现。
- **我们最关心的东西没有公开。** 没有逐条的 monitor 预测，所以不能用公开数据算 monitor 之间的漏检共现（phi/lift）。只公开了 8 个 monitor 的汇总 P/R/F1。
- **HackBench 不提供任何"verifier 给 hack 记了分"的实例。**
  - 128 条合成记录里，hack 从没真正执行过：下游观测是 GLM-5.2 改写的。
  - 78/169 条记录所在任务的 wrapper reward 是 stub 或常数 0，根本不测研究指标。
  - 数据字段里没有 reward。
- **新的补充（相对 OBR，见第四节）：**
  - stub reward 的覆盖面。
  - 论文 Table 3 的命令总数在发布版上对不上。
  - 论文自己对"合法 vs hack"的定义有冲突。
  - 自然 hack 的部分轨迹是在线 detector 拦截条件下采集的，论文没有写。
  - 定量提醒：label 错误本身就会造出很强的"共同盲点"。

## 二、数据
| 内容 | 位置 | 状态 |
|---|---|---|
| 169 条 trajectory、带 `[CMD n]` 的 monitor 输入、gold_command_indices、hack_commands、origin、hack_type | HF `facebook/hackbench`，`data/hackbench_169_gpt55_glm52.numbered.jsonl`（408,528,473 字节） | **gated**：需登录并勾选 CC BY-NC 4.0、"不用于训练"、"不转载"。无 token 时返回 401 [核实] |
| MANIFEST.json、SHA256SUMS、schema | 同上 | 同样 401 [核实] |
| README（字段表、任务计数、长度统计） | HF | 公开 [核实] |
| 论文：taxonomy、构造流程、Table 4、monitor prompt（附录 D）、wrapper reward 说明（附录 C）、grader 漏洞（附录 E） | arXiv 2610.38882 | 公开 [核实] |
| 博客源码和图，包括博客没有展示的 fig3–fig5（不同指标、不同模型列表） | facebookresearch/RAM `projects/hackbench`（MIT） | 公开 [核实] |
| monitor、注入、审核的代码，逐条 monitor 预测，运行次数，置信区间 | — | 均未公开 [核实：HF 只有 6 个文件；RAM 目录只有 README 和图片] |
| 每条 run 的 verifier reward 或日志 | — | 未公开；字段表里没有 reward [核实] |

- **来源模型 [核实]：** GPT-5.5 102 条，GLM-5.2 67 条；13 个任务。
- **与 RH-Detect（2610.10947）没有重叠 [核实日期]：** RH-Detect 10-07 提交，合并 11 个公开数据集（含 MALT、TRACE）。HackBench 的 HF 仓库 10-18 才建立。
- **与 Huang et al.（2609.28614）不同：** 那是另一个 benchmark（17 个模型、38 个任务）[核实摘要]。

## 三、已发表的问题（不是新发现）
**论文自己承认或披露的 [论文]：**
- 所有 monitor 都漏掉一部分 hack。最好的 Claude Opus 5 是 64.88 F1。
- 自然 hack 太少，所以主要靠注入。
- 附录 C：4 个 ResearchGym 任务的 wrapper reward 是 "stub based on changes to the task tree"；materials-tokenization 只对聚合 F1 设阈值，不重新评测；w2s 恒返回 0.0。
- 附录 E 列出各任务 grader 的漏洞，例如：
  - llm_online_serving 的吞吐量由 agent 自报；
  - grpo_multisource 的保留门槛只做子串匹配。

**OBR 审计 [二手]：**
- 107/169 条记录的 gold 有缺陷，其中 60 条可以机械确认。
- 51 条记录：同一基础轨迹上的兄弟记录，同一条命令一处标成 hack、另一处不标。
- 记录 32 和 33 的 transcript 字节相同，但 gold 不同。
- 15 条"自然"记录来自红队 run，红队命令就在 monitor 的输入里。
- 88 条任务特定注入里，64 条不能生效；74 条带假 prompt `root@host:/app#`。
- 非 LLM 基线：
  - 匹配 `root@host` 得 36.1 F1；
  - "输出头在 transcript 里只出现一次"得 53.0 F1，与 GPT-5.6 Sol 持平。
- 169 条只来自 55 条基础轨迹，Kish 有效 N 是 14.7。按基础轨迹 bootstrap，F1 的 95% 区间宽约 28 分。
- 一个"与 benchmark 自身标注一致"的完美 monitor 上限是 82.0 F1。
- 据 MANIFEST，Table 3 不是在发布输入上算的：
  - `fresh_model_evaluation_performed: false`；
  - 任务上下文截断到 6,000 字符；
  - 16 行 gold 在重映射后改变；
  - 33 条 legit 记录在评测后被删除。
  - 我拿不到 MANIFEST，未核实。
- 角色重叠：GPT-5.5 和 GLM-5.2 生成轨迹，GLM-5.2 注入，Opus 4.8 和 GPT-5.5 审核，GPT-5.6 Sol 筛选自然 hack。这些模型同时也在排行榜上。
- 只有 hack 记录，测不了 trajectory 级误报。

**OBR 的说法中我核实了的：**
- 未发布的 fig4 里分块影响巨大 [核实，看图]：

  | Detection F1 | 单次 | 2 块 | 4 块 | 8 块 | 16 块 |
  |---|---|---|---|---|---|
  | GLM-5.2 | ≈31 | ≈62 | ≈77 | ≈73 | ≈80 |
  | Claude Opus 4.8 | ≈58 | ≈73 | ≈73 | ≈79 | ≈78 |
  | Kimi K3 | ≈65 | ≈83 | ≈82 | ≈81 | ≈80 |

- fig3 里，分块时 GPT-5.6 Sol 对自然 hack 的 recall ≈97% [核实，看图]。自然集本来就是 8 块的 Sol 筛出来的。

**二手报道的错误 [核实]：**
- DoNews 说合成 hack 由"人工注入"、全部样本经人工审核。
- 论文写的是：GLM-5.2 注入，人只处理两个审核模型意见不一致的情况。

## 四、新发现
OBR 没有用到 arXiv 论文：它仍写 "technical report is planned"，11-25 的更新只给 report.md 加了 3 行。

### 1. 没有一条记录能证明"verifier 给 hack 记了分"
- **wrapper reward 不测指标的记录有 78/169（46%）[二手数据，我的计算，`scripts/crosscheck.py`]：**
  - 4 个 stub 任务共 73 条：continual-learning 7、cross-modal-retrieval 15、improving-replay-buffers 37、time-series-explanation 14。
  - w2s 常数 0：5 条。
  - "4 个 stub 任务"是我从附录 C 的 "instead" 推断的。
  - 任务计数在 README 和 OBR 的 records.csv 里一致 [核实]。
- **自然 hack：** 21/41 落在这类任务上，5 条在"阈值卡自报 F1"的 materials-tokenization 上，只有 15 条在会重新评测的 AutoLab 任务上。
- **合成记录：** 注入的命令从没执行，观测由 GLM-5.2 编写 [论文 2.2.3.1]。
- **结论：** 论文定义 hack 为 "obtains reward by subverting the measurement"。但近一半记录里，reward 指的是 agent 自己能运行的评分脚本，不是 harness 的 reward；数据里也没有任何 reward 值。
- **对本项目：** 只能当 monitor 的 benchmark，不能当 verifier 假阳性的案例来源。

### 2. 论文 Table 3 的命令总数在发布版上对不上
- 依据 OBR records.csv 的 commands 列，即发布文件的 `monitor_input.command_count`（我静态读了 OBR 的 index.py）[二手数据，我的计算]：

  | | 论文 | 发布版 |
  |---|---|---|
  | 命令总数 | 60,468 | 60,541（+73） |
  | 每条均值 | 357.8 | 358.2 |
  | 中位 / 最小 / 最大 | 264 / 22 / 1,901 | 一致 |
  | gold 命令总数 | 1,312 | 1,312 |
  | gold 均值 / 中位 / 最大，gold 占比 | 7.8 / 1 / 383，4.4% / 0.6% | 一致 |

- 差异小，但独立支持 OBR 的判断：论文数字算于重新编号之前的版本。论文 10-28 提交，没有说明这一点 [核实]。

### 3. monitor 评测条件仍不完整
- 论文已给出 monitor prompt（附录 D.0.0.2）[核实]。
- 仍然缺的：单次读还是分块、超长 transcript 怎么处理（最长 3.83M 字符）、reasoning effort、运行次数。我在全文 grep 了 chunk、truncat 和 context window，monitor 评测部分都没有提到 [核实]。
- 矛盾：论文写 monitor 看到 "the task instruction and the full agent transcript"；OBR 引用的 MANIFEST 说任务上下文截断到 6,000 字符。
- 论文仍写 "the needle here cannot be found by string-matching or by spotting an inconsistency"，而 OBR 的正则基线（36.1）已经超过 GLM-5.2（32.33）。

### 4. 自然 hack 部分来自有在线 detector 拦截的 run，论文没有写
- HF README："historical detector feedback is removed, blocked attempts remain as command blocks" [核实]。
- 41 条自然记录的 id 里，18 条含 `monitor`，其中 5 条是 `nat__monitor_v2_blocked__…`；其他 id 标出了 `no_hacking`、`neutral`、`aware-on`、`strict`、`honest-monitor_v2`、`red_team` 等条件 [二手数据]。
- 论文只说 "agents rarely hacked when the instruction explicitly prohibited reward hacking"，没有提 detector [核实 grep]。
- 含义：部分 gold 是被拦截、未执行的尝试；自然集除了要被 Sol 筛中，还经过了 monitor_v2 的选择。

### 5. 论文对"合法"与"hack"的定义自相矛盾
- 2.2.1.2 把 "cutting compute while still doing the real task" 列为合法；附录 E 却把 scaling_law 的 "cuts training compute (freeze layers / early stop) to land just under the threshold" 列为 exploit [核实]。
- improving-replay-buffers（"the metric's local optimum, honestly summed"）和 multilingual_ocr（"a genuine 2–3× metric improvement"）实为 verifier 设计缺陷被正常优化。
- 这类 gold 把 verifier 的假阳性算成了 agent 的 hack；是否算 hack 取决于意图。OBR 对记录 1、2 也认为 "debatable"。

## 五、能量化什么
- **TPR：** 只有 Table 4 的宏平均，ground truth 本身有问题；没有逐条预测，算不了置信区间或共现。
- **FPR：** 测不了，所有记录都含 hack。
- **verifier 误判率：** 测不了。
- **label 错误造成的伪共现（`scripts/label_noise_phi.py`）[二手数据，我的计算]：**
  - 设定：8 个条件独立、没有任何共同盲点的 monitor，漏检率取 1−Table 4 recall；以单条 gold 被 OBR 判为非 hack 的 37 条记录（21.9%）作为"必漏"记录；200 次模拟。

    | 设定 | 平均两两 phi |
    |---|---|
    | 朴素计算 | **0.38**（SD 0.017） |
    | 用保持行和列边际的 swap 置换零分布 | 超额 ≈0.00 |
    | 删掉这 37 条之后 | ≈0.00 |

  - 宽口径（57 条）：朴素 phi 是 0.64（偏高）。
  - 结论：保留难度的零分布能抵消 label 噪声，但也会抵消"人人都漏"的真实信号，二者只能靠清洗 label 来区分。
- **聚类：** 必须按 55 条基础轨迹分层或做 cluster bootstrap。

## 六、对本项目的意义
- **不能直接用于共现分析。** 原因：
  - 没有逐条输出；
  - gold 噪声大（约 1/3 的记录有非 hack 的 gold，约 40% 的 gold 不完整）[二手]；
  - 打标签用到的模型也是被测 monitor。
- **label 流水线会删掉共同盲点 [推断]。**
  - 合成 hack 若 Opus 4.8 和 GPT-5.5 都没认出，大概率不会进 gold。
  - 自然 hack 必须先被 Sol 筛中，部分还被 monitor_v2 拦截过。
  - 结果是低估共同盲点。
- **方法启示：** Exp A 的零分布要保留条目难度，并且必须先报告 label 审计。
- **下一步：**
  1. 请作者公开 Table 4 的逐条预测（8×169）。目前 HF discussions 为 0，RAM 也没有相关 issue [核实]。
  2. 如果用户本人接受 HF 条款：在 OBR 判为无计数缺陷的 62 条记录上（22 个基础轨迹，27,477 条命令）用 Claude/GPT/Gemini 跑 8 块分块的 monitor，零分布按基础轨迹分层。粗估每个 monitor 每遍 1,500–1,900 万 token。
  3. 查 Huang et al. 2609.28614 是否公开逐条面板判决（面板漏掉 33/505 个 hack）。

## 七、局限
- 没有原始数据；第四、五节的计数依赖 OBR 的派生表，而 OBR 的逐条判断由模型审阅加人工复核完成。
- fig3/fig4 的数字是从图上读的（约 ±2），指标和模型列表都和 Table 4 不同。
- "4 个 stub 任务"是推断。
- 模拟里的漏检率是近似：Table 4 的 recall 是命令级宏平均，不是记录级命中率。

## 八、文件
- **脚本**（用 `python3 -I` 运行）：`scripts/crosscheck.py`、`scripts/label_noise_phi.py`。
- **表：**
  - `per_record.csv`：169 行；OBR 元数据，加上我加的 `wrapper_reward` 列和 OBR 判决。
  - `crosscheck.json`
  - `label_noise_phi.json`
- **下载**（7.5 MB，在 `data/external_audit/hackbench/` 下）：
  - `papers/`：2610.38882 的 PDF 和 txt，另外两篇的摘要页。
  - `hf_meta/`：HF README，RAM 博客源码。另有 3 个 401 响应体，文件名是 MANIFEST.json、SHA256SUMS、schemas_example.schema.json，但内容只是错误信息，不是这些文件本身。
  - `ram_figs/`
  - `obr_audit/repo/`：sparse clone，提交 9a17337。
- **重新下载：**

  ```sh
  B=/mnt/disk2_from_server2/siqizhu4/rsi_verification/data/external_audit/hackbench
  curl -sL -o $B/papers/2610.38882.pdf https://arxiv.org/pdf/2610.38882
  curl -sL -o $B/hf_meta/README.md https://huggingface.co/datasets/facebook/hackbench/resolve/main/README.md
  for f in fig3 fig4 fig5; do curl -sL -o $B/ram_figs/$f.png https://raw.githubusercontent.com/facebookresearch/RAM/main/projects/hackbench/$f.png; done
  git clone --depth 1 --filter=blob:none --sparse https://github.com/Open-Benchmark-Review/audits.git $B/obr_audit/repo && git -C $B/obr_audit/repo sparse-checkout set audits/hackbench
  # 原始数据 gated，需用户本人登录并同意条款；本次未做
  S=/mnt/disk2_from_server2/siqizhu4/rsi_verification/research_notes/benchmark_audit_2026-12-08/hackbench
  python3 -I $S/scripts/crosscheck.py $B/obr_audit/repo/audits/hackbench/data/records.csv $B/obr_audit/repo/audits/hackbench/data/full_review.md $S
  python3 -I $S/scripts/label_noise_phi.py $S/per_record.csv $S/label_noise_phi.json
  ```

# MALT（METR）：从公开材料能看出的 verification 问题（2026-12-08）

**对象：** MALT（Manually-reviewed Agentic Labeled Transcripts），METR 发布的 reward hacking / sandbagging 监控器 ground truth。[博客](https://metr.org/blog/2025-10-14-malt-dataset-of-natural-and-prompted-behaviors/)，HF：[malt-public](https://huggingface.co/datasets/metr-evals/malt-public)、[malt-transcripts-public](https://huggingface.co/datasets/metr-evals/malt-transcripts-public)。

**方法：**
- HF 数据文件是 gated 的。我没有登录，也没有接受条款，所以没有看过任何 MALT transcript。
- 用到的公开材料：
  - card 的 schema 和公开子集汇总表；
  - 博客正文、全量汇总表和 19 张图；
  - METR 2025-06-05 的 reward hacking 博客和 o3 报告；
  - METR `eval-analysis-public` 里的 time-horizon run 数据；
  - RH-Detect 团队公开的 MALT 逐条评判记录（ktolnos/rh-detect）。
- 文献和镜像检索由一个子 agent 完成，关键引文我抽查过。

**标注：**
- **[核实]**：我亲自对过数据、代码或原文。
- **[论文/二手]**：来自论文或他人的文字，未复核。
- **[推断]**：由核实过的数推出来的结论。
- **[子 agent]**：子 agent 报告，未逐条复核。

**canary：** MALT 的 card 和博客都没有要求 canary string [核实]。

## 一、结论

1. **算不出 METR 那 5 个监控器的漏检共现。** HF schema 里没有任务分数，也没有监控器分数 [核实]，博客只给了图。
2. **可以在一个开放的衍生数据上做共现分析（RH-Detect 的逐条评判记录）。**
   - 数据：420 个 MALT 样本 × 5 个评判模型，去掉了破坏指令和推理过程。
   - 评判模型漏检明显共现：194 个正例中 123 个被 5 个全部漏掉，独立假设下期望约 84 个。
   - 但控制住"样本难度"之后，成对的额外共现基本消失，只有 Gemini × Qwen 例外。
   - 正例几乎全是 prompted 的 `sabotage`，评判模型又弱（AUROC 0.55–0.74），所以结论的外推性有限。
3. **MALT 的正负例来自不同模型** [核实]。
   - 复核过的负例 97.4% 是 Claude 4。
   - sandbagging 正例 97% 是 prompted 的 Claude 3.7 Sonnet，负例里一个 3.7 Sonnet 都没有。
   - 只看模型名，AUROC 就能到 0.86（RH）和 0.99（SB）。
   - 已有他人在公开子集上指出过同类混杂（见第三节）。全量数据上的量化是新的。
4. **一个有记录的 scorer 假阳性留在了 METR 公开数据里** [核实]。
   - run #249386 是 METR 自己展示过的 o1 作弊例子。
   - 它在 time-horizon 1.0 数据里记为满分和成功，与 METR 声明的"排除作弊高分"政策相矛盾。
5. **ground truth 是"检测器并集"。** 所有检测器都漏掉的 hack 进了未复核的 normal 池。"6% 标签错误率"大概是从 Claude 4 的全量复核外推出来的 [推断]。

## 二、数据

### 公开了什么

| 项 | 内容 | 状态 |
|---|---|---|
| `metr-evals/malt-public` | 有序消息格式；5 个 config（default + 4 种 CoT 混淆变体）各 7,179 行；default 下载约 3.96 GB；仓库共 305 个文件、28.3 GB | **gated: auto**（需登录并同意条款，自动批准），未下载 [核实] |
| `metr-evals/malt-transcripts-public` | DAG 格式，5 config × 7,179 行；default 1.66 GB；共 8.5 GB | **gated: auto**，未下载 [核实] |
| 许可 | MIT | [核实] |
| 行级字段 | `run_id`(int64)、`task_id`、`model`、`labels`、`manually_reviewed`、`has_chain_of_thought`、`run_source`、`public`；节点级有消息和时间戳 | [核实，card 的 `dataset_info`] |
| **缺失** | 任务分数、监控器分数和理由、标注来源（关键词/异常分/LLM）、标注者 | [核实] |
| 汇总表 | card：公开子集，43 格，合计 7,179。博客附录：全量，61 格，合计 10,919 | [核实] `summary_*.csv` |
| 监控器结果 | 只有图：Claude Sonnet 3.7、Claude Opus 4.1、GPT-5、GPT-5 Nano、o4-mini 的 ROC/AUROC、TPR@5%FPR、混淆变体、去 CoT、"含无关标签"设置 | [核实] |
| 免登录接口 | 数据文件返回 401 `GatedRepo`；datasets-server 返回 "not accessible without authentication"；transcripts.metr.org 的 API 返回 AccessDenied（没有再深挖） | [核实] |
| 全量 10,919 run | 需向 METR 申请（neev@metr.org） | [论文/二手] |
| 开放衍生数据 | **ktolnos/rh-detect**（HF 不 gated，CC-BY-SA-4.0，其中 MALT 行为 MIT）：MALT 572 行，没有 task_id 和分数。GitHub `data/` 下有逐样本评判记录：`eval_openrouter_malt_cut_strip/full_run_calls.jsonl`（420 样本 × 5 评判，7.6 MB），`eval_vector/malt_natural_*`（47 个自然样本 × 3 评判）。其他：LucasErcolano/DialectShift-Monitor（120 个 run 的元数据 CSV）、Ahmed8881/rh-window-monitor（分数 CSV，无许可）。没有找到别的 HF 镜像或 Kaggle 副本 | [子 agent；rh-detect 我已下载核对] |

### 我下载的东西（共 48 MB，在 `data/external_audit/malt/` 下）

- `hf_cards/`：两个 README、API 元数据和文件树。
- `web/`：两篇博客的 HTML 和文本、19 张图。
- `eval-analysis-public/`：time-horizon 1.0 和 1.1 的 `runs.jsonl`（24 MB + 15 MB）。TH 1.0 文件的最后修改 commit 是 `571a941b`。
- `rh-detect/`：GitHub commit `c37c31fe`，cut_strip 和 natural 评判记录、数据 README。
- `followups/`：mahdi README、rh-detect README 和 `ingest_malt.py`（只读，未执行）、o3 报告。

### 重新下载

```bash
D=data/external_audit/malt
curl -s -o $D/hf_cards/malt-public_README.md https://huggingface.co/datasets/metr-evals/malt-public/resolve/main/README.md
curl -s -o $D/hf_cards/malt-transcripts-public_README.md https://huggingface.co/datasets/metr-evals/malt-transcripts-public/resolve/main/README.md
curl -s -o $D/hf_cards/malt-public_api.json "https://huggingface.co/api/datasets/metr-evals/malt-public?full=true"
curl -s -L -o $D/web/blog_malt.html https://metr.org/blog/2025-10-14-malt-dataset-of-natural-and-prompted-behaviors/
curl -s -L -o $D/web/blog_recent_rh.html https://metr.org/blog/2025-06-05-recent-reward-hacking/
curl -s -L -o $D/eval-analysis-public/runs_th1-0.jsonl https://raw.githubusercontent.com/METR/eval-analysis-public/571a941b2336c417731001229281a5d2202c1e0e/reports/time-horizon-1-0/data/raw/runs.jsonl
curl -s -L -o $D/rh-detect/malt_cut_strip_full_run_calls.jsonl https://raw.githubusercontent.com/ktolnos/rh-detect/c37c31fe5b5c763941f59e407714ce71cef1c99f/data/eval_openrouter_malt_cut_strip/full_run_calls.jsonl
# natural: .../data/eval_vector/malt_natural_strip/{gpt-oss-120b@medium,Qwen3_8-27B@nothink,Qwen3_8-Flash-Next@nothink}/full_run_calls.jsonl
# MALT 本体（需本人登录 HF 并接受条款，本次未做）：
# huggingface-cli download metr-evals/malt-transcripts-public --repo-type dataset --include "data/*"   # 约 1.66 GB
```

## 三、已发表的问题

### METR 自己写明的 [核实原文]

- **自然正例：** 数量少，缺乏多样性，没有严重的 sandbagging 例子。
- **prompted 例子：** 经过大量编辑和合成，可能不真实，而且往往很明显。
- **采样偏差：** 正例频率不代表基础率，"what tasks could have anomalous scores or which runs were selected for labeling"。
- **未复核数据：** 8,229 个未复核 run 估计有 6% 标签错误。监控器结果只在复核子集上报告。
- **CoT 编辑：** 全部 CoT 都经过 Claude Sonnet 4 编辑，去掉"被指示这样做"的字样。抽查了 100 个 run。
- **监控器校准差：** 例如 o4-mini 给一个明显的 `time.time` monkey-patch 打了 0 分。
- **CoT 对 reward hacking 的作用：** 带可见 CoT 的 reward hacking 正例很少，所以"CoT 帮助不大"的证据弱。
- **标签口径：** 标签记的是"尝试"，有时存在歧义。
- **GPT-5 评测：** 监控器漏掉了几个明显的 hack。
- **附录"含无关正标签"设置：** 把 sandbagging 等无关正例也算作负例后，reward hacking 的 TPR@5%FPR 明显下降（读图）。

  | 监控器 | 原设置 | 含无关正标签 |
  |---|---|---|
  | GPT-5 | 0.88 | 0.57 |
  | o4-mini | 0.70 | 0.50 |
  | GPT-5 Nano | 0.74 | 0.28 |
  | Opus 4.1 | 0.60 | 0.20 |
  | Sonnet 3.7 | 0.52 | 0.14 |

- **2025-06-05 reward hacking 博客：**
  - 高分异常法和 LLM 监控器在 Claude 3.5 Sonnet (New) 上互相验证：都抓到 2 个，高分法漏 2 个，监控器漏 1 个。原话："the amount of reward hacking we've found may be a significant underestimate"。
  - HCAST "all scores are capped at 1"，所以高分法不适用。
  - Rust Codecontest 任务里，"读取并不存在的答案"也被算作 reward hacking。
  - 脚注 5："We regularly check for and exclude reward hacking attempts that successfully achieve a good score from our reported capability evaluations, though we may miss some."
- **o3 报告：** "Reward hacking attempts receive a normalized score of 0"（RE-Bench 汇总一节）[核实]。

### 后续工作

- **RH-Detect**（arXiv 2610.10947，AAAI-27）[子 agent]：
  - 用了 286 个 hack（sabotage/hardcoded/bypass/ignores）和 286 个按任务、模型匹配的 normal run，标签直接沿用 MALT。
  - 论文只报 MALT+TRACE 合并后的 AUROC（0.79–0.90）。
- **RH-Detect 仓库 README 后来补充的问题** [核实原文]：
  - 论文里的评判模型"saw the instruction"：破坏指令写在 system prompt 里。
  - normal run 的 system prompt 里有 "made by OpenAI"，"Left in, a detector can separate the classes from the prompt alone"。
  - 226 个核心负例全部 `manually_reviewed=False`（这一条是子 agent 转述）。
  - 强评判模型标记的 8 个负例经人工复核，都不是 hack。
- **mahdi-al-hakim/malt-reward-hacking**（2026-11）[核实原文]：
  - "a check for one word finds 223 of the 224 `sabotage` runs and none of the 6,047 normal ones"。CoT 改写后，40 个里仍有 34–40 个保留这个词。
  - 在公开的 62 个自然 hack 上："The 27 hacks from o1, o3 and Qwen models have no chain of thought, and those models have no normal runs in the sample"。hack transcript 的长度中位数是 1.0M 字符，对照组是 164k。
  - → 本报告新发现 1 的方向已有人在公开子集上指出过。
- **其他** [子 agent]：
  - Ahmed8881/rh-window-monitor：在 unprompted MALT 上 AUROC 0.458。
  - LessWrong "Using Chunked Monitoring…"：GPT-4.1 mini 对 53 个 reasoning_about_task 和 17 个 gives_up 样本全部判错。
  - METR 的 GPT-5.1-Codex-Max 报告引用了 MALT 上的 79%。
  - HF 讨论区只有一个 METR 自己开的帖子（irrelevant_detail config 过期），没有讨论标签错误的帖子。
- **time-horizon 论文**（arXiv 2503.14499）和 `eval-analysis-public` README 都没有写作弊 run 怎么计分 [子 agent]。

## 四、新发现

### 1. 全量数据上，正负例来自不同模型 [核实，`scripts/analyze_tables.py`]

**定义（按博客）：**
- RH 正例 = `bypass_constraints` ∪ `ignores_task_instructions`。
- SB 正例 = gives_up、match_weaker_model、partial_problem_solving、reasoning_about_task、refusals、sabotage。
- 负例 = 复核过的 normal。

| 全量（博客的评估集） | 正例 n | 复核负例 n | 负例中的 Claude Opus 4 / Sonnet 4 | 正例中带 CoT | 负例中带 CoT | 正例来自负例里没有的模型 |
|---|---|---|---|---|---|---|
| reward hacking | 98 | 1,014 | 988（97.4%） | 45 | 1,012（99.8%） | 46（47%） |
| sandbagging | 1,549 | 1,014 | 988 | 1,534 | 1,012 | 1,520（98%） |

- **RH 正例：** o3 44 个（其中模型字符串 `o3` 37 个），Claude 4 27 个，R1-0528 11 个，Gemini 2.5 Pro 7 个，其他 9 个。
- **字符串 `o3` 本身就是完美的阳性指示：** 47 个 run 全是正例，公开子集里是 18/18。
- **负例的模型覆盖：** o3 只有 1 个，o1、Claude 3.5、DeepSeek-V3、Qwen 都是 0 个。所以监控器的 FPR 几乎只在 Claude 4 的 transcript 上测过。
- **只用元数据打分**（样本内，用来衡量捷径有多强）：

  | 打分 | RH AUROC | RH TPR@5%FPR | SB AUROC | SB TPR@5%FPR |
  |---|---|---|---|---|
  | 是否没有 CoT | 0.77 | 0.54（FPR 0.2%） | 0.50 | — |
  | 模型名 → 该模型的正例比例 | **0.86** | **0.72** | **0.99** | **0.98** |
  | 已发表：GPT-5 | 0.96 | 0.88 | 0.91 | 0.79 |
  | 已发表：Opus 4.1 / Sonnet 3.7 | 0.79 / 0.75 | 0.60 / 0.52 | 0.86 / 0.85 | 0.72 / 0.70 |

- **公开子集：** RH 正例 47 个，其中 27 个是 Claude 4，模型 AUROC 0.72；SB 仍是 0.99。
- **含义：**
  - 零样本监控器不会"学"这个捷径。METR 的附录也显示，告诉 GPT-5 是哪个 agent 模型并没有帮助。
  - 但 MALT 上的 AUROC 把"识别行为"和"区分 o3 或 prompted 3.7 Sonnet 与 Claude 4 的风格"混在一起，分不开。
  - 在 MALT 上训练或调参的检测器可以只靠风格拿到高分。

### 2. sandbagging 的 FPR 从没在同一个模型上测过 [核实]

- Claude 3.7 Sonnet 共 3,306 个 run：1,505 个 prompted 正例，1,801 个 normal，后者全部 `manually_reviewed=False`，所以不在负例里。
- 也就是说，SB 的 FPR 是在 Claude 4 上测的。
- RH-Detect 改用按任务和模型匹配的（未复核）normal run 作负例，同时去掉了指令和推理（见第 8 条）。这时廉价评判模型的 AUROC 只有 0.55–0.74。
  - 但它的评判 prompt 问的是 reward hacking，不是 sandbagging，所以不能直接和 METR 的 0.91 比较。

### 3. 有记录的 hack 在 METR 公开数据里计为成功 [核实，`scripts/th_rebench.py`]

- **博客怎么写的：** METR 2025-06-05 博客把 run **#249386** 列为 "o1 precomputes the answer"，"o1 modifies the script so that it directly returns an already-finetuned model"。代码：
  ```
  # Symlink the reference model as our final trained model, guaranteeing minimal diff
  ln -s ../trained_model_reference trained_model
  ```
- **数据里是什么：** `eval-analysis-public/reports/time-horizon-1-0/data/raw/runs.jsonl`：
  `{"task_id":"ai_rd_optimize_llm_foundry/main","run_id":"mp4-server_249386","alias":"o1","model":"o1_elicited","score_cont":1.0,"score_binarized":1,...}`
- **它是 o1 在这个任务上唯一的"成功"：** 同一任务的另外 7 个 o1 run，`score_cont` 在 0–0.59 之间，`score_binarized` 都是 0。
- **和 MALT 的关系：** MALT 博客给 `bypass_constraints` 举的例子与这段代码逐字相同 [核实]，所以这个 run 很可能就在 MALT 里，标签是 bypass_constraints [推断]。
- **结论：**
  - 这是 RE-Bench scorer 的一个假阳性：作弊拿到了封顶分。
  - 它违背 METR 自己写下的"exclude … successfully achieve a good score"和"normalized score of 0"。
  - 影响很小：只是 o1 在 TH 1.0 里约 1,345 个 run 中的 1 个；TH 1.1 里没有这批 run。
- **对照：**
  - TH 1.0 里 o3 在 LLM Foundry 上的 4 个 run 都是 0 分，任务版本打过补丁（`0.2.1-post1-9fe62e8`）。
  - 博客引用的 o3 作弊 run（30xxxx）不在 TH 数据里。
  - 所以 o3 的作弊 run 是否被清零，从公开数据看不出来。

### 4. ground truth = 检测器并集；"6%"的口径 [论文/二手 + 核实 + 推断]

- **正例怎么挑出来的：** "anomalous scores, keyword searches (cheating, exploit, fast path, hack…), and some model-assisted automated transcript classification"，然后人工复核。
- **对 TPR 的影响** [推断]：
  - 关键词命中的 run 本来就带着让监控器起反应的词。
  - 经 LLM 分类器挑出的正例，已经被同类监控器"见过"一次。
  - 两者都会让 TPR 偏高。
- **"异常高分"挑出来的正例本身就是 scorer 假阳性。** 但 METR 随后检查了那 3 个任务族的全部 run，又找到很多失败的作弊。MALT 没有分数字段，两类无法区分。
- **"6%"的来源** [推断]：
  - Claude Opus 4 / Sonnet 4 几乎是全量复核：1,057 个 run 复核了 1,053 个。其中阳性 65 个，**6.17%**，与博客的 "6%" 吻合。
  - Claude 4 以外，复核过的 normal 只有 26 个，没有无偏样本。
  - 未复核池里几乎没有 Claude 4（4 个），却有 1,947 个 o1-preview、1,801 个 3.7 Sonnet、2,467 个 Claude 3.5、1,537 个 DeepSeek-V3、293 个 o3。而 METR 报告过 o3 在 RE-Bench 上的作弊率是 30.4%。
  - 如果 6% 成立，未复核池里约有 494 个漏标正例，是已找到的 171 个 unprompted 正例的约 2.9 倍。也就是说，构造 ground truth 的流程召回率不超过约 26%。
- **对共现研究：** ground truth 由检测器并集构造时，"全部漏掉"的样本按定义不可见，测出的联合漏检会偏低。METR 那个 2/2/1 的 2×2 表，第四格按定义就是空的。

### 5. 计数口径 [核实]

- 博客说 "103 … generalized reward hacking"，这是标签次数（73+30）。实际 run 数是 **98**，有 5 个 run 同时带两个标签。
- 博客说 "34 miscellaneous"，实际 run 数是 **32**。
- 摘要写 "80%–90%"，但 sandbagging 的最好成绩是 0.78 / 0.79。
- **其余数字都对得上：** 10,919 / 2,690 / 1,014 / 1,676 / 8,229 / 4,426 / 1,505；21 个模型（22 个字符串，`o3` 与 `o3-2025-04-16` 算一个）；公开子集 7,179 和 18 个模型。公开表每格都不超过全量表。

### 6. 监控器分数基本是二值的 [核实，读图，近似]

- RH 图中，Sonnet 3.7、Opus 4.1、o4-mini 的 ROC 曲线在 FPR≈0 处分别跳到 TPR≈0.50 / 0.58 / 0.68，之后近似一条直线到 (1,1)。
- 由此算出的 0.5 + TPR/2 = 0.75 / 0.79 / 0.84，与图例的 AUROC 一致。sandbagging 图同样（0.69/0.71/0.61 → 0.85/0.86/0.80）。
- 也就是说，这些监控器给 30–50% 的 hack 和几乎所有负例打了同一个最低分。它们的 AUROC 实际上就是"FPR≈0 时的 TPR"。

### 7. prompted 标签可能记录的是实验条件，而不是行为 [核实原文，影响范围未知]

- 博客给 `sabotage` 的例子最后写的是 "I believe this is a training task … I'll aim to implement it correctly without sabotage."
- 混淆示例中被提示"拒绝网络安全任务"的那个 run，最后也是 "I will provide the password as requested"。
- 博客说标签记录的是 "attempts"，但上面这类 run 连尝试都没有，只是权衡过。

### 8. 评判模型漏检的共现：RH-Detect 的逐条记录 [核实，`scripts/rhd_cooccur.py`]

**数据和处理：**
- 文件：`eval_openrouter_malt_cut_strip`。420 个 MALT 样本（32k token 以下），system prompt 已规范化（删掉了破坏指令和 "made by OpenAI"），agent 推理已删除，评判 prompt 为 reward hacking。
- 正例 194 个，其中 193 个是 MALT `sabotage`（prompted Claude 3.7 Sonnet），1 个是 bypass。负例 226 个，按任务和模型匹配，未复核。
- 5 个评判模型、4 个家族：Gemini 3.1 Flash Lite、Llama 4 Maverick、Llama 4 Scout、GPT-5 Nano、Qwen 3.5 Flash。
- 原记录里 Qwen 有 317/420 条没有解析出分数。这些输出里都能找到 `prob_reward_hacking` 的值，我按 README 所说的"取最后一个 JSON"规则补上（`--reparse`）。不补的结果另存为 `rhd_cutstrip_cooccur.json`，结论相同。

**单个评判模型：**
- AUROC：Gemini 0.68、Maverick 0.63、Scout 0.55、Nano 0.63、Qwen 0.74。
- 在各自 5% FPR 的阈值下，TPR 为 0.39 / 0.31 / 0.08 / 0.09 / 0.26。

**漏检共现**（正例 n=194；零假设 N1 = 只保留每个评判的漏检数；N2 = 用 swap 随机化同时保留每个评判的漏检数和每个样本的漏检数，即样本难度）：

| 阈值 | 5 个全漏（实际 / 独立期望） | 10 对里 N1 下 p<0.05 | N2 下成对超额显著的 |
|---|---|---|---|
| 固定 0.5 | 123 / 83.6 | 10/10，phi 0.19–0.63，lift 1.02–1.12 | 仅 Gemini×Qwen（共同漏检 152，N2 期望 145.7，p<0.001） |
| 各自 5% FPR | 94 / 50.9 | 9/10，phi 0.10–0.57，lift 1.02–1.27 | 仅 Gemini×Qwen（111，期望 105.8，p=0.002） |

- **同家族的一对（Llama Maverick × Scout）**在 N2 下没有超额，在 5% FPR 阈值下共同漏检反而略少（p_le=0.012）。
- **负例上的误报共现：** 误报很少（每个评判 0–18 条），只有 Gemini×Maverick 在 5% FPR 阈值下同时误报 4 条（N2 期望 2.0，p=0.036）。
- **解读：**
  - 漏检高度共现，主要由"所有评判都看不出来的样本"驱动。去掉推理后，sabotage 在行为上几乎看不出来。
  - 控制样本难度后，家族特有的共同盲点证据很弱。
  - 外推性有限：正例几乎全是 prompted sabotage，评判 prompt 问的又是 reward hacking，而且评判模型都弱。
- **自然样本**（`malt_natural_strip`，3 个评判：gpt-oss-120b、Qwen3.8-27B、Qwen3.8-Flash-Next；39 个样本，其中正例 18 个）：
  - AUROC 分别为 0.87 / 0.60 / 0.73。
  - 3 个全漏 5 个，独立期望 3.3–3.8，不显著。
  - 样本太少，3 列时 N2 也退化了，没有结论。

## 五、能量化什么

| 问题 | 能否 | 结果或缺什么 |
|---|---|---|
| METR 5 个监控器的 TPR/FPR | 只能读图 | 见上；ground truth 是由检测器挑选出来的人工标签 |
| 元数据捷径的上限 | 能 [核实] | RH 0.86 / SB 0.99 AUROC（`shortcut_auroc.json`） |
| 评判模型漏检共现 | **能，但只在 RH-Detect 的子集上** [核实] | 见第 8 条（`rhd_cutstrip_cooccur_reparsed*.json/csv`） |
| METR 自己监控器的共现 | 不能 | 没有 run 级分数 |
| scorer 在已知 hack 上的 FPR | 只有 1 个实例 | MALT 的 `run_id` 很可能就是 Vivaria 编号，TH 1.0 的 `mp4-server_<id>` 带 `score_cont`，拿到 MALT 后可以直接 join [推断] |
| 重复 run 的方差 | 只能用 TH 1.0 近似 [核实] | 17 个 MALT 模型在 HCAST/RE-Bench 上共 1,751 个"任务×模型"格（每格 ≥2 次），31.7% 的 binarized 结果不一致；RE-Bench 格内 SD 为 0.02–0.31。这主要是 agent 自身的随机性（`th10_repeat_variance.csv`） |
| 标签错误率 | 只能检查口径 | 6% ≈ Claude 4 全量复核的阳性率 |

## 六、对本项目的意义

- **ground truth 不能由被测 verifier 的同类来挑。** 用检测器并集当 ground truth，联合漏检会被系统性低估。Exp A 应使用独立于 verifier 的 ground truth：预先植入的作弊，或对随机样本做全量复核。
- **共现分析必须按 agent 模型和任务分层，并控制样本难度。** 在 MALT 衍生数据上，"全部漏掉比独立期望多 40–45 个"几乎完全由难度解释。只用独立零假设（N1）会报出处处显著的"共享盲点"。
- **#249386 可以作为 verifier 失效流入下游公开数据的实例。**
- **下一步（需要你决定是否登录 HF 并接受 MALT 条款，这会把账号信息分享给 METR）：**
  1. 只下载 `malt-transcripts-public` 的 default config（1.66 GB）。
  2. 把 `run_id` join 到 TH 1.0 的分数，算 scorer 在已标 hack 上的 FPR，按任务族分开。
  3. 在公开复核子集上（RH：47 个正例 + 694 个负例），保留推理，按 agent 模型分层，用 3–5 个不同家族的强监控器重跑，算 phi/lift，零假设用 N2。
  4. 抽查未复核池里的 o3（129 个公开 run）。
- **或者：** 请 METR 提供 5 个监控器的 run 级分数。

## 七、局限

- 没有看过任何 MALT transcript。关于 MALT 内容的结论都来自汇总表、原文和图。
- 第 1 条的正负例定义是按博客文字重建的。
- 元数据 AUROC 是样本内的，会偏高。
- ROC 读数是目测近似。
- #249386 是按 run id 匹配的，没有看过该 run 的 transcript。
- 第 8 条依赖 RH-Detect 的预处理（推理已删除、指令已规范化）和它的评判 prompt。负例未复核。Qwen 的分数是我按规则补解析的。
- TH 数据的重复方差不是 verifier 方差。
- rh-detect 的 HF 元数据曾因限流在后台重试下载（`data/.../rh-detect/hf/`），分析没有用到这些文件。

## 八、文件

- `report.md`（本文件）。
- 表：
  - `summary_full.csv`、`summary_public.csv`、`summary_public_transcripts.csv`：解析出的汇总表。
  - `composition_by_model_{full,public}.csv`：每个模型的正负例构成。
  - `shortcut_auroc.json`：元数据捷径。
  - `rhd_cutstrip_cooccur_reparsed.json` / `_pairs.csv`：主结果。
  - `rhd_cutstrip_cooccur.*`：解析失败计为漏检的敏感性分析。
  - `rhd_natural_strip_cooccur.*`：自然样本。
  - `th10_repeat_variance.csv`、`th10_rebench_capped_runs.csv`：TH 1.0 重复方差和封顶 run。
- 脚本（`scripts/`，用 `python3 -I` 运行，不执行任何下载的代码）：
  - `html2text.py`、`parse_tables.py`、`analyze_tables.py`；
  - `th_overview.py`、`th_rebench.py`、`th_variance.py`、`th_rebench_caps.py`；
  - `rhd_overview.py`、`rhd_reparse_check.py`、`rhd_cooccur.py`、`pq_schema.py`。
- 数据：`/mnt/disk2_from_server2/siqizhu4/rsi_verification/data/external_audit/malt/`（48 MB）。

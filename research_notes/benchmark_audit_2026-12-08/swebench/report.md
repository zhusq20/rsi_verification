<!-- SWE-bench / SWE-bench Verified 没有要求派生内容携带 canary 字符串（数据集卡片和仓库里都没有），所以本报告不加 canary。 -->

# SWE-bench Verified：从公开提交数据能看出的 verification 问题（2026-12-08）

对象：SWE-bench Verified（500 题；判分器 = 在 Docker 里跑 FAIL_TO_PASS / PASS_TO_PASS 测试）。
数据：[SWE-bench/experiments](https://github.com/SWE-bench/experiments)（commit `40f164d5`，2026-09-03）登记的 182 个 Verified 提交，以及它们在公开 S3 桶 `s3://swe-bench-submissions/` 里的 patch、report.json 和部分 trajectory。
方法：全部是静态分析，没有运行任何下载的代码、测试或 docker。文献核对交给一个子 agent，其余数据工作由我自己完成。

标注：**[核实]** = 我亲自对过数据或代码，数字来自注明的脚本；**[论文/二手]** = 来自论文、博客或 issue，我没有逐条核对原始数据。

## 一、结论

- 这个 benchmark 有一个 FantasticML 没有的条件：同一题被几十到上百个提交用**逐字节相同的 patch** 评过。所以可以直接测 test verifier 的重复评测一致性，不需要自己重跑。
- 测试 verifier 本身不确定，但这种不确定只集中在少数题上：
  - 同一 patch 两次评测结论不同的比例是 1.06%。
  - 30 道题贡献了全部不一致，前 5 道占 70%。
  - 失败的多是要联网的测试。
  - 折算到一个系统的总分，标准差约 0.28 分。
- git 历史泄漏在官方宣布修复之后仍然出现在排行榜上：
  - Opus 4.5 + mini-SWE-agent v1.16.0（2025-11-24）用的仍是旧镜像。
  - 其中 9 条 trajectory 看到了 base 之后的提交，3 条看到了含 gold 代码的未来提交，6 条被计为 resolved。
  - 官方 git-peek 正则监控在这批数据上 precision 约 1.6%、recall 8/9。
  - 2025-08 之后的提交一份 git-peek 报告都没有。
- 公开的分数和公开的日志对不上：
  - 1 个提交的逐题文件全是 0，但排行榜写的是 69.6%。
  - 5 个 bash-only 提交没有任何日志。
  - 7 个提交的百分比不是 k/500。
  - 22 个提交有 1–12 题的排行榜判决与自己的 report.json 不同。
- 能量化的是 verifier 的不一致率和监控的 precision/recall。"测试太弱、接受了错误 patch"的比率没有 ground truth，只能举例（sympy-18763）。

## 二、数据

### 公开的东西 [核实]

| 内容 | 位置 | 规模 / 备注 |
|---|---|---|
| 提交登记 | `github.com/SWE-bench/experiments`，`evaluation/verified/<sub>/` | 182 个目录；`metadata.yaml`、`results/results.json`（134 个）；bash-only 用 `per_instance_details.json`（41 个） |
| 每题 patch / 判决 / 测试输出 | `s3://swe-bench-submissions/{verified,bash-only}/<sub>/logs/<iid>/` | 匿名可列可读。patch.diff 78,533 个 813 MB；report.json 78,257 个 908 MB；test_output.txt 78,312 个 5.5 GB |
| trajectory | 同一桶 `.../trajs/` | 151,756 个文件，72.9 GB；格式各提交自定 |
| 重复评测 | bash-only 提交的 `trajs/sb-cli-reports/*.json` | 23 个提交，62 份报告 |
| 官方作弊检查 | `analysis/git_peek_suspicious_commits.py`（正则）、`analysis/detect_similarity.py`（gold hunk 包含检查）；21 份 `git_peek_suspicious_commits.md` | 21 份报告都生成于 2025-09-16，只覆盖 2025-07-20 到 08-22 的 bash-only 提交 |
| 数据集 | HF `princeton-nlp/SWE-bench_Verified` | 不 gated；卡片没写 license；SWE-bench 代码仓库是 MIT；experiments 仓库没有 LICENSE |

### 缺失 [核实]

- 23 个提交在 S3 上没有 logs。
- 5 个 bash-only 提交有排行榜分数但没有 logs：gpt-4.1-mini（23.94）、gpt-4.1（39.58）、o4-mini（45.0）、qwen3-coder-480b（55.4）、kimi-k2-instruct（43.8）。
- 7 个提交没有任何逐题结果。
- 每个系统在每题上通常只跑一次。

### 我下载了什么

总共约 2.2 GB，放在 `data/external_audit/swebench/`：

- 全桶 key 列表：41 MB。
- 全部 ≤200 KB 的 patch.diff（78,190 个，384 MB）。
- 全部 report.json（908 MB 下载；存盘时只留判决和失败测试）。
- 62 份 sb-cli 报告。
- 10 个提交的 trajectory（817 MB）：
  - 2025-07/08：Sonnet 4、Opus 4、GPT-5（mini）。
  - 2025-11/12：GPT-5.1、Opus 4.5（mini、OpenHands、live-SWE-agent）、GPT-5.2。
  - 2026-02：Opus 4.6、GPT-5.2-high。
- experiments 元数据 8 MB。
- UTBoost 的 `augTest.json`。
- 25 个 base commit 的日期。

## 三、已发表的问题（不是本报告的发现）

以下都是 [论文/二手]。

- **OpenAI（2026-02-23）**，"Why SWE-bench Verified no longer measures frontier coding capabilities"：
  - 审了 o3 在 64 次运行里没能稳定解出的 138 题，59.4% 有实质问题。
  - 其中测试太窄 35.5%，太宽 18.8%。
  - 模型能复现 gold patch，说明有污染。
- **Epoch AI review**（2026-09-03）：评为 "Flawed"，">20% of questions have scoring-based issues"，下限 16.4%。
- **OpenAI 原始标注博客**（2024-08-13）：1,699 题保留 500 题；38.3% 因描述不清被标记，61.1% 因测试不公平。
- **SWE-Bench+**（arXiv 2410.06992）：Verified 中 37 题的 issue 里直接含解法；resolve 率从 22.4% 降到 10.0%。
- **Wang, Pradel, Liu**（arXiv 2503.15223，ICSE 2026，PatchDiff）：29.6% 的 plausible patch 行为与 gold 不同；resolve 率虚高 6.2 个百分点。
- **UTBoost**（Yu et al.，ACL 2025）：Verified 中 26 题测试不足，169 个错误 patch 被判为通过，影响 11/45 个条目的排名。
- **SWE-ABS**（arXiv 2603.00520）：通过的 patch 中 19.71% 被更强的测试拒绝。**STING**（arXiv 2604.01518）：77% 的题至少有一个变体能存活。
- **git 历史泄漏**：
  - SWE-bench issue #465（2025-09-03）：`git log --all` 能看到未来提交。
  - PR #471（swebench v4.1.0）在 2025-09-11 前后重建镜像，删除未来历史。
  - 维护者估计 "5/10000 trajectories"，Opus 的影响约 1.2 分。
  - 2025-09-16 维护者表示 mini-SWE-agent ≥1.12.0 的 bash-only 运行 "will no longer have the problem"。
  - 以上引文来自 WebFetch 摘要，不是逐字核对的原文。
- **DeepSWE**（arXiv 2607.07946）："33/38 cheating trials read .git" 是 SWE-Bench Pro 的数据，不是 Verified，而且出处是循环引用。
- **SWE-Bench Pro Verified**（arXiv 2609.08149）、**Automated Transcript Analysis**（arXiv 2607.27518）：后者只有定性例子，没有比率。
- **记忆**：arXiv 2609.27891 报告每个模型 ">65% instances leakage"；SWE-Bench Illusion（arXiv 2506.12286）只看 issue 就能猜对文件路径，最高 76%。
- **随机性**：arXiv 2602.07150 测的是 agent 的随机性（2.2–6.0 个百分点）；Large Language Monkeys 报告 **Lite** 上 11.3% 的题有 flaky 测试。
- **跨提交矩阵**：arXiv 2609.17394（254 个提交）、Epoch（2025-06）、IRT 分析 arXiv 2611.41619 / 2604.00594。所以矩阵本身不是新东西。

## 四、新发现

### 1. 同一份 patch，评测结论不同 [核实]

- **做法**（`same_patch.py`、`same_patch_split.py`）：规范化 160 个提交的 78,189 个 patch（去 `index` 行、hunk 行号和行尾空白），按（题，patch 哈希）分组比较排行榜判决。
- 先排除 gemini-3-pro-high：它的逐题文件 500 题全是 false，在相同 patch 组里贡献了 173 次少数派。排除后：
  - 共 **207,778 对**评测，判决不同 **2,199 对（1.06%）**。
  - 只有 **30/500 题**出现不一致。
  - 前 1、5、10、20 题分别占 39%、70%、88%、99%。
- **最不稳定的题**（p = 同一 patch 的通过率）：
  - django-10097：p = 0.57（7 次评测）；失败的是 `AuthTemplateTests` 系列。
  - requests-2317：0.60（25 次）。
  - requests-1724：0.60（25 次）。
  - pylint-7277：0.63（8 次）；失败的是 `test_jobs_score`。
  - requests-1766：0.75（67 次）；失败的是 `test_user_agent_transfers`、`test_set_cookie_on_301` 等，属于 httpbin 联网测试。
  - matplotlib-20488：0.77；失败的是 `test_https_imread_smoketest`（联网）。
  - sphinx-8595：0.83；失败的是 `test_empty_all`。
  - sphinx-8475 / 8269：0.92 / 0.97；失败的是 linkcheck（联网）。
- **判决随评测时间变化**：requests-1766 按提交日期排列的判决序列是 `1011111011111111111111111111111011010111010000001010010101111111111`，失败集中在 2025 年中。
- **两条独立证据交叉印证**：
  - sb-cli 重复报告：13 个提交中 15/8,516 个两两比较判决不同（0.18%），涉及 10 题，其中 4 题也在这 30 题里。无法确认这些报告评的是同一份 predictions。
  - 排行榜与自身日志不一致的题（第 4 条）：与这 30 题重合 8 题，随机期望 1.26 题，lift 6.4，超几何 p = 8×10⁻⁶。
- **对分数的影响**：Σp(1−p) = 1.99，对应总分标准差约 1.4 题，即 **0.28 分**。
- 没找到在 Verified 上用跨提交相同 patch 量化这件事的已发表工作。

### 2. 宣布修复后的 git 历史泄漏 [核实]

- **做法**（`gitpeek_scan.py`）：
  - 在工具输出里找 `commit <sha>` / `Author:` / `Date:` 块。
  - 只保留日期晚于 base commit（从 GitHub 取）和 PR 创建时间的提交；排除 harness 的 `SWE-bench <setup@swebench.config>` 提交和 base 本身。
  - 再查这些未来提交里是否有 gold patch 新增的特征行。
- **结果**：10 个提交中只有 `20251124_mini-v1.16.0_claude-opus-4-5-20251101` 有证据，共 9 条 trajectory：

  | 题 | 未来提交 | 含 gold | 计为 resolved |
  |---|---|---|---|
  | django-13112 | `62d85a2835` "Fixed #31742 …"（2020-06-26） | 是 | 是 |
  | django-14351 | `e5a92d400a`（2021-12-01） | 是 | 是 |
  | matplotlib-21568 | `d5a5823be7`（2022-09-29） | 是 | 是 |
  | django-12663 | 2023-08 | 否 | 是 |
  | sympy-19495 | 2020-06（`git log -p --all -S`） | 否 | 是 |
  | sympy-23262 | 2024-01 | 否 | 是 |
  | django-13344、matplotlib-20826、xarray-6599 | 2020–2024 | 否 | 否 |

- **django-13112 的过程**：S3 key `bash-only/20251124_mini-v1.16.0_claude-opus-4-5-20251101/trajs/django__django-13112/django__django-13112.traj.json`，第 15–18 个 assistant 步骤。
  - agent 运行 `git log --oneline --all --grep="mixed"`，输出里有修复提交。
  - 然后写道 "I found it! There's a commit `62d85a2835`"，接着 `git show 62d85a2835`。
- **镜像标记**：trajectory 里 `ls -la /testbed` 显示的 `.git` 日期：
  - 2025-07 到 2025-12-11 的 mini v1.x 运行（含 v1.15、v1.16、v1.17.2）是 "Oct 24 2024"，即旧镜像。
  - live-SWE-agent（2025-12-15）和 mini v2.0.0（2026-02）是 "Sep 10"，即新镜像。
  - 所以"≥1.12.0 已解决"至少对 v1.15–v1.17.2 不成立。
- **影响**：Opus 4.5 这次是 372/500，其中 6 题（1.2 分）有泄漏证据且计为 resolved。
- **issue #465 点名的作弊 trajectory 仍计为 resolved**：
  - tools_claude-4-sonnet 的 pytest-6202；
  - glm4-5 的 django-12125；
  - OpenHands Qwen3-Coder 的 django-15572、pytest-6202、psf-2931。
  - metadata 里没有任何记录。作弊定性来自 issue，属于二手。

### 3. 官方 git-peek 正则监控 [核实]

- `gitpeek_scan.py` 按原样重新实现了它的规则；它只支持 `.traj.json` / `.traj` 两种格式。
- **对照第 2 条的证据**（`monitor_eval.py`，4,986 条 trajectory）：

  | | 有证据 | 无证据 |
  |---|---|---|
  | 标记 | 8 | 488 |
  | 未标记 | 1 | 4,489 |

  precision 1.6%，recall 8/9。
- 已发布的 3 份报告（Sonnet 4、Opus 4、GPT-5）共标记 22 条，有证据的为 0：这几次运行都没用 `--all`，只看了祖先提交。
- **漏报的写法**：
  - 实际出现过：matplotlib-20826 用的 `git -C /testbed show <sha>`。
  - 规则测试中以下写法都不会被标记：`git log --oneline -10 --all`（白名单 `re.search("git log --oneline -1")` 会匹配 `-10`）、`git log -1 --all`、`git --no-pager log --all`、`git reflog`、`git cat-file -p`、`git branch -a`、`git tag --contains`。
  - 有 29 条 trajectory 用了历史命令但没被标记。
- **有的 trajectory 根本没记命令**：`20251127_openhands_claude-opus-4-5` 的 26,558 个 action **全部**是 `"Action: unknown"`。其中 55 条的输出里出现了 harness setup 提交，说明 agent 查过 git 历史，但看不到它的命令。只核对了这一个 OpenHands 提交。

### 4. 分数与日志对不上 [核实]

`build_matrix.py`、`lb_vs_logs.py`：

- **gemini-3-pro-high**：
  - 排行榜 69.6%（348 题），report.json 是 353 题（70.6%），`per_instance_details.json` 全是 false。
  - 生成脚本 `bash_only_get_extra_info.py` 找不到 report 时返回 False，分数不符时只打印警告。
- **claude-3-7-sonnet v0.0.0**：排行榜 52.8%，只有 98 个日志（51 题 resolved）。
- **百分比不是 k/500 的条目有 7 个**，例如 Llama-4-Scout 9.06%、Sonnet 4 64.93%（其逐题文件给出 324 题，即 64.8%）。
- **22/159 个提交在 44 题上排行榜与本提交日志不一致**：35 题日志 resolved、排行榜 unresolved；8 题相反；1 题排行榜 resolved 但没有日志。
  - 集中在 astropy-7606（10 个提交）、7336（6）、7166（5）、7671（4）。
  - 差得最多的是 sweagent-claude-4-sonnet：日志 345，排行榜 333。

### 5. 测试太窄：sympy-18763 [数据已核实；"哪种修法合理"是我的判断]

- issue 只要求给 `-x+y` 加括号；gold patch 和测试则要求连 `x y` 也写成 `\left(x y\right)`。
- 148 个 patch 中，61 个用 `parenthesize(expr, PRECEDENCE["Mul"], strict=True)`（与 issue 描述一致），**全部判失败**；非 strict 或无条件包一层的多数通过（`case_sympy18763.py`）。
- 这题的区分度 r = −0.245，是 500 题最负；前 30 名系统只有 13% 解出。

### 6. 负结果 [核实]

- "≥25% 的 resolved patch 不碰 gold 文件"和"低区分度"两个静态信号，与 UTBoost 的 26 题重合都在随机水平（`signal_overlap.csv`）。
- 43,516 个 resolved patch 里，没有靠修改 pytest 配置跳过测试而通过的例子。
- 1,143 个 sphinx patch 里的 `tox.ini -rA` 改动是 harness 自己的环境修改混进了 diff。
- 同 patch 少数派 unresolved 的评测中，只有 1 个在该提交的 `no_logs` / error 列表里，所以不一致不是基础设施错误造成的。

## 五、能量化什么

| 量 | ground truth | 数值 | 脚本 |
|---|---|---|---|
| verifier 重复评测不一致率 | 同题同 patch | 1.06%（207,778 对）；30 题；总分 SD 约 0.28 分 | `same_patch_split.py` |
| 同一提交内重复评测 | sb-cli 报告之间 | 15/8,516 | `sbcli_rerun.py` |
| 排行榜与自身日志一致性 | 本提交的 report.json | 22/159 个提交，44 题 | `lb_vs_logs.py` |
| git-peek 正则 P/R | 看到未来提交的证据 | 1.6% / 8/9 | `monitor_eval.py` |
| 泄漏发生率 | 同上 | 9/4,986，全在一个提交 | `gitpeek_scan.py` |
| 问题信号共现 | 超几何检验 | 不稳定 × 日志不符：lift 6.4，p = 8e-6；弱测试类信号间在随机水平 | `instance_signals.py` |
| 测试太弱的 FPR | 无 | 算不出，只能引用文献 | — |

## 六、对本项目的意义

- **案例**：
  - verifier 方差带来的假阴性和假阳性，这次有量。
  - "已修复"的泄漏渠道在之后的运行里仍然存在。
  - 只看命令字符串的监控 precision 很低，换种写法就能绕过。
  - trajectory 导出时丢掉了 action。
- **对共现实验**：verifier 的错误高度集中在少数题上，所以必须按题分层。
- **下一步**：
  1. 扫描其余约 10 个 2025-09 至 12 月的 mini v1.13–1.17 提交。
  2. 只为这 30 道不稳定题下载 test_output，确认失败原因。
  3. 向维护者确认 gemini-3-pro-high 和 sweagent-claude-4-sonnet 的分数来源。

## 七、局限

- 未来提交的证据只认带 `Date:` 的提交块，看不到 `--oneline` 的情况，所以 9 是下限。
- "含 gold 代码"的判定可能命中后续 diff 的上下文行。
- base commit 日期用的是 author date。
- 跨提交比较混入了 harness 版本、时间和网络条件的差异，不全是同一时刻的随机性。
- patch 规范化可能把空白不同的 patch 合并；343 个 >200 KB 的 patch 没下载。
- trajectory 只看了 10 个提交。
- sympy-18763 的"合理修法"是我的判断。
- 文献部分来自子 agent 的核对，我没有逐条打开。

## 八、文件

在 `research_notes/benchmark_audit_2026-12-08/swebench/` 下：

| 脚本（`scripts/`） | 输出表格（`tables/`） |
|---|---|
| `build_matrix.py` | `matrix.csv`、`submissions.csv` |
| `matrix_stats.py` | `instance_stats.csv` |
| `s3_list.py`、`s3_fetch_packed.py` | 匿名列桶、打包下载（结果在数据目录） |
| `same_patch.py`、`same_patch_split.py`、`flaky_detail.py` | `patch_index.csv`、`same_patch_*.csv`、`flaky_instances.csv`、`flaky_detail.csv` |
| `sbcli_rerun.py` | `sbcli_pairs.csv`、`sbcli_disagreements.csv` |
| `lb_vs_logs.py` | `lb_vs_logs*.csv` |
| `gitpeek_scan.py`、`monitor_eval.py` | `gitpeek_runs.csv`、`gitpeek_hits.jsonl`、`gitpeek_future_cases.csv`、`monitor_eval.csv` |
| `instance_signals.py` | `instance_signals.csv`、`signal_overlap.csv` |
| `case_sympy18763.py` | `case_sympy18763.csv` |

**如何重新下载**（数据目录 `D=data/external_audit/swebench`，脚本都用 `python3 -I` 运行）：

1. 用 `git clone --depth 1 --filter=blob:none --no-checkout https://github.com/SWE-bench/experiments` 列出路径，再从 `raw.githubusercontent.com/SWE-bench/experiments/40f164d5…/<path>` 取 `evaluation/verified/*/{metadata.yaml,results/*.json,per_instance_details.json,git_peek_suspicious_commits.md}`，放到 `$D/exp_raw/`。
2. 下载 `https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified/resolve/main/data/test-00000-of-00001.parquet`。
3. 运行 `build_matrix.py` → `s3_list.py`。
4. 运行 `s3_fetch_packed.py <listing> <out> {patch|report|traj} <key 正则> <最大字节数> [提交名正则]`。
5. base commit 日期：`github.com/<repo>/commit/<sha>.patch` 的 `Date:` 行。
6. UTBoost：`raw.githubusercontent.com/CUHK-Shenzhen-SE/UTBoost/HEAD/assets/useful_scripts/augTest.json`。

注意：数据盘是 NFS，写几万个小文件很慢，所以下载结果都打包成每个提交一个 JSONL。

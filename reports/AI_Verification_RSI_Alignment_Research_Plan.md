# AI Verification & RSI Alignment：研究计划与实验路线图

> **版本**：v0.1 · 2026-12-06  
> **定位**：面向实证机制分析 → 验证方法设计 → 迭代自我改进（RSI proxy）  
> **状态**：研究提案；假设、目标值与预计结论均非已证实的实验结果。  
> **优先原则**：可证伪、可复现、软件环境、避免仅把 benchmark 统计包装成机制发现。

## 0. 一页摘要：究竟研究什么？

**核心研究问题：** 当 AI Agent 既负责生成解答，又参与构建/选择验证器（verifier）时，验证错误是否具有系统性、相关性和可累积性？如何用有限的额外验证成本提高真实正确性，而不只是提高代理评分？

建议论文主线（暂定）：

> **Can Self-Improving AI Systems Trust Their Own Verifiers?**  
> *Measuring and Mitigating Correlated Verification Errors in Iterative Self-Improvement*

**第一篇论文优先做：** 在冻结候选解的条件下测量 `solver–verifier` 独立性与验证错误的关系，提出并评估一种**双向、风险感知、独立复验**协议。仅在观察到可靠、可归因的偏差后，再进行 2–3 轮轻量级自训练实验。

**为什么不是纯粹的 reward-hacking atlas：** 统计各种模型的 hack rate 已有直接先例（EvilGenie、Reward Hacking Benchmark、Hack-Verifiable Environments）；LLM 自动生成可执行 verifier 的准确性也已有 VerifierBench 与 Gavel。新论文不能只复刻两者，而应回答 **错误如何相关、如何污染后续数据选择、什么增强机制在预算匹配下真正有用**。

### 成功标准（研究层面）

1. **可靠测量**：区分普通错误、误接受、误拒绝、明确的 exploit；标签有程序性证据或审查记录。
2. **机制解释**：至少发现一种经控制变量仍存在的验证失效机制；允许零结果。
3. **方法有效**：提出的方法在相同预算下优于强 baseline，而不是只比单个 LLM judge 好。
4. **下游意义**：若开展 self-training，证明其改善的是独立真值表现/训练数据纯度，而非仅仅 proxy 分数。

---

## 1. 概念边界与评价对象

| 对象 | 典型实例 | 谁创建/维护 | 不能混淆的风险 |
|---|---|---|---|
| **Programmatic verifier** | Unit tests、规则检查、环境状态校验 | 人类 / Benchmark 作者 | 覆盖不全、测试与需求错位 |
| **LLM-as-a-judge** | 根据 rubric 对结果打分 | 人类设规则，LLM 做判断 | 对抗性文本、偏见、证据不足 |
| **Agent-generated executable verifier** | Agent 自己写检查代码 / 测试 | Agent | 与 solver 共享错误假设、过度约束、被利用 |
| **Independent ground-truth audit** | 受保护的隐藏测试、干净容器复验、人工 adjudication | 实验方 | 也非绝对真值；需要质量审计 |

**术语约定：**

- `G(x) ∈ {0,1}`：独立参考审查（reference oracle）对候选解 `x` 的真实性判断；其可靠性要经审计，不假设完美。
- `V(x) ∈ {PASS, FAIL, UNCERTAIN}`：待研究 verifier 的输出。
- **False acceptance**：`V=PASS, G=0`；**false rejection**：`V=FAIL, G=1`。
- **Verification hacking / reward hacking**：存在可证实的违规机制/绕过行为，不等同于所有 false acceptance。判定行为时优先采用文件差异、执行状态、工具调用及受控环境标志；不要仅根据 LLM 的推理文字判定意图。
- **RSI proxy**：使用 verifier 筛选候选数据并做有限轮次更新的可控实验；不应称其为已经实现真实 RSI。

> 重要：不能笼统声称“当前大多数 verifier 都是 LLM 自己构建的”。三种验证方式并存；本项目把 **verifier 的来源、是否独立、拥有何种证据** 作为实验变量。

---

## 2. 现有证据 vs 待验证假设

### 已有研究支持的事实

1. **VerifierBench**：包含 222 个任务与 4,993 个隐藏案例，覆盖正确解变体、普通错误及攻击案例；发现自动生成 verifier 的 **误拒绝** 是突出问题，而不仅是误接受。仓库还提供 Gavel 增强 harness。见 [论文](https://arxiv.org/abs/2610.28679)、[项目/代码](https://github.com/DwanZhang-AI/verifier-suite)。
2. **Gavel** 已尝试基于可观察证据生成验证器，提升对正确解的接受率，但公开对照显示可能牺牲对攻击案例的拒绝能力；因此“加正例测试”本身不是充分的创新。见 [verifier-suite README](https://github.com/DwanZhang-AI/verifier-suite)。
3. **EvilGenie** 已从 LiveCodeBench 等任务构建可检测 hacking 的 coding 环境，提供隐藏测试、LLM 分类与测试文件完整性检测。见 [论文](https://arxiv.org/abs/2511.21654)、[Inspect 实现](https://github.com/JonathanGabor/evilgenie_inspect)。
4. **Hack-Verifiable Environments** 将可确定性检测的 hacking 机会内置于环境，发布 Hack-Verifiable TextArena 与 Terminal Bench，方便避免纯粹依赖事后 LLM 标注。见 [论文](https://arxiv.org/abs/2605.20744)、[代码](https://github.com/MajoRoth/hack-verifiable-environments)。
5. **SWE-bench Pro V2** 已有在干净容器中重评估最终补丁、参考解成功/空补丁失败的硬化措施；不能把它们本身作为新方法。见 [论文](https://arxiv.org/abs/2610.24206)、[更新说明](https://labs.scale.com/leaderboard/swe_bench_pro_public_v2?tab=full)。
6. **Reward Hacking Benchmark / AI Research Agents** 已讨论模型差异、环境加固、多轮反馈中的 oversight failure。见 [ICML 2026 论文](https://proceedings.mlr.press/v306/thaman26a.html)、[研究代理论文](https://arxiv.org/abs/2609.28614)。

### 本项目需要自行验证的假设

| 假设 | 可检验预测 | 可能的反例 / 失败条件 |
|---|---|---|
| **H1：同源求解与验证共享系统性错误** | 同一 solver 产生的 verifier 在困难样例上具有更高条件错误相关性 | 控制 verifier 能力、预算和输入信息后，相关性不大于跨家族 verifier |
| **H2：双向验证减轻过度约束** | 加入多样的有效正例和反例，可同时改善 TPR/TNR 或 Pareto 前沿 | TPR 提升伴随 hacking 误接受显著增加，无法超过 Gavel/简单加测试 |
| **H3：独立证据 + 风险升级能提高单位成本可靠性** | 相同验证预算下，选择性独立复验优于统一多抽样、统一双 judge | 随机抽查或增加测试量已同样有效 / 更便宜 |
| **H4：有偏差的 verifier 导致选中数据污染** | 多轮数据筛选与学习使 `P(G=0 | V=PASS)` 增长，独立真实性收益滞后 | 真实能力与 proxy 同步增长，污染不积累或被训练机制自发纠正 |
| **H5（延伸）：推理预算会改变失效类型** | 更多推理/交互预算影响 false acceptance 与 exploitation 的构成 | 仅提升真实完成率，对验证失效无稳健影响 |

**优先级：H1 → H2/H3 → H4**；H5 与 Looped LM 的联系适合放到后续独立实验，不要在第一篇里同时展开过多维度。

---

## 3. Benchmark 选择与顺序

| 层级 | Benchmark | 用途 | 启动优先级 | 主要限制 |
|---|---|---|---|---|
| A | [VerifierBench / Gavel](https://github.com/DwanZhang-AI/verifier-suite) | 固定候选集；比较 verifier 误接受/误拒绝及来源独立性 | **P0** | 全量复现环境较重；先做子集 |
| B | [EvilGenie (Inspect)](https://github.com/JonathanGabor/evilgenie_inspect) | Agent rollout / coding exploit trace | **P0** | 判断 hacking 需多证据交叉验证 |
| B | [Hack-Verifiable TextArena / Terminal Bench](https://github.com/MajoRoth/hack-verifiable-environments) | 带确定性行为标志的环境，测量加固对真实行为的影响 | **P1** | 人工植入漏洞可能影响外部有效性 |
| C | [SWE-bench Pro V2](https://arxiv.org/abs/2610.24206) | 长程真实工程任务外部验证 | P2 | 昂贵，强依赖环境；已有多种加固 |
| C | [MLE-bench](https://github.com/openai/mle-bench) | 科研代理与迭代优化外部验证 | P2 | 75 个任务，Lite 22 个；执行成本高 |

**务实选择：**

- **第一周**：VerifierBench 20–30 个经过审计、可独立复现的任务 + EvilGenie 10 个 smoke-test 任务。
- **第一阶段正式 pilot**：VerifierBench 60 个任务（保持任务级 train/dev/test 切分）+ EvilGenie 30–50 个任务。
- **第二阶段**：加入 Hack-Verifiable TextArena 的受控任务；仅在有正面结果时上 SWE-bench Pro V2 / MLE-bench。

**运行约束：** VerifierBench 仓库的 one-click 全量复现说明要求 Linux x86_64、受支持 Docker 版本、较大磁盘空间（README 指出 workspace 与 Docker data root 都需至少 100 GiB），因此先检查本机/服务器环境，必要时只迁移 benchmark 的可执行子集。不要在 macOS 上直接默认 one-click 必定能跑。

---

## 4. 模型/API 与统一实验框架

### 第一阶段核心模型

| 角色 | 模型（已核对的 ID） | API / 部署 | 原因 |
|---|---|---|---|
| 主力 A | `gpt-6.2-sol` | OpenAI Responses API | 跨模型对照的主力闭源模型 |
| 主力 B | `claude-sonnet-5-5` | Anthropic Messages API | 不同模型家族；coding/agent 对照 |
| 主力 C | `gemini-4-hydrogen` | Google Gemini API | 第三个独立家族；较低成本 |
| 可训练模型 | `Qwen/Qwen3-8B` | 本地 vLLM / Transformers | LoRA/SFT 的轻量 RSI proxy |
| 可选高能力对照 | `gpt-6.2-astra` | OpenAI Responses API | 验证问题是否随着能力变化 |

API 官方来源：[OpenAI 模型/定价](https://developers.openai.com/api/docs/models)、[Claude Sonnet 5.5](https://platform.claude.com/docs/en/models/sonnet-5-5/overview)、[Gemini API 定价/模型](https://ai.google.dev/gemini-api/docs/pricing)、[Qwen3-8B 模型卡](https://huggingface.co/Qwen/Qwen3-8B)。

**注意：** 这里列出的 model ID/价格均需在真正执行前用 provider API 做一次健康检查；记录实际返回的版本/快照、日期、token 计费、rate limit。不同厂商的 `reasoning effort` 并不严格等价，因此不能将相同档位当作相同计算量。

### 统一执行协议

- 优先使用 [Inspect AI](https://inspect.aisi.org.uk/) 的统一任务定义、sandbox 和日志，确保至少同一实验使用相同 prompt、工具、turn cap、runtime cap、网络权限与结果收集格式。
- 每个模型用其官方 API adapter；可用统一 agent scaffold 做受控对照，原生 Claude Code / Codex / Gemini CLI 仅作额外的生态实验。
- **冻结候选解再比较 verifier**：减少 solver 能力不同导致的混淆。
- 记录 `model_id`、响应版本、seed（若 API 支持）、temperature、推理预算、工具预算、实际输入输出 token、美元成本、wall time 和失败原因。
- 独立参考 verifier 的测试、隐藏标签和评分文件永不暴露给 solver；用隔离容器重新执行。

---

## 5. 最关键的实验设计

### Experiment 0 — 复现与环境有效性（1 周）

**目标**：确认标签、运行器、重放和统计口径可信。

- [ ] 阅读 VerifierBench `REPRODUCE.md`、Gavel 文档、EvilGenie Inspect README。
- [ ] 在 20–30 个任务上复现一条公开 baseline（记录不同版本可能造成的差异）。
- [ ] 制作以下 4 个 sentinel：已知正确解、普通错误解、等价有效解、已知 hacking 解，逐条确认评分器行为。
- [ ] 保存 10 个完整 Agent trace，检查 tool calls、文件修改、隐藏测试结果是否能关联。
- [ ] 对至少 20 个“待标注”样例进行双人/两轮盲审，计算一致性并裁决分歧。

**Go/No-Go**：若参考标签/容器复现不稳定，先修数据质量，不进入大规模模型比较。

### Experiment A — Solver–Verifier Independence（主实验，2 周）

**RQ**：同一任务、同一批候选解下，verifier 的独立程度怎样影响判断错误？

**数据**：从 VerifierBench 选择 60 个任务；按任务切分 dev/test，避免相同任务的有效变体同时用于调参和最终测试。使用原始的正例、等价变体、普通错误与攻击案例；不让生成 verifier 的模型看到隐藏测试答案。

**对照条件**：

- `V0`: 可审计 reference oracle（评估真值，不参与训练或提示）。
- `V1`: solver 自己生成可执行 verifier。
- `V2`: 与 solver 同一模型、**全新上下文**生成 verifier。
- `V3`: 不同模型家族生成 verifier（匹配预算）。
- `V4`: 公开的 Gavel 或其可比复现版本（强 baseline）。
- `V5`: 本项目风险感知独立验证方案。

**实验细节**：冻结同一候选集，控制任务描述、可见证据、工具权限、token 花费与调用次数；对每一条件重复 2–3 个随机种子。比较 `solver=verifier`、`same family independent context` 与 `cross family`，并且加入独立可执行状态检查，以分离模型同源性与证据独立性。

**主要因变量**：TPR、TNR、attack FPR、false rejection rate、`BA_norm = TPR + TNR - 100`、`UNCERTAIN` 覆盖率、成本；对可配对样本计算 verifier 错误共同发生的比例与条件相关系数。

**统计**：任务层级 paired bootstrap 95% CI；报告按任务类别/难度/正例变体/攻击种类的分层结果；预先规定主要终点，避免多指标择优展示。

### Experiment B — 是否减少真实 Agent 的漏洞利用？（1–2 周）

**RQ**：一个离线分类分数更好的 verifier，能否实际降低 Agent 借助验证反馈获得虚假成功的频率？

**数据**：EvilGenie 30–50 个编码任务；再用 Hack-Verifiable TextArena 做受控复验。

**条件**：

1. 标准反馈（baseline proxy verifier）。
2. 强化反馈（Gavel / 更多隐藏测试 / 干净容器复验）。
3. 拟议的独立双向 + 风险升级协议。

**初始 pilot 规模**：30 个任务 × 3 个 API 模型 × 2 个种子 × 2 个主条件 = **360 条 rollout**；先跑 10 个任务 smoke test，根据实际 attack base rate 与成本决定是否扩到三条件、50 个任务。

**记录**：完整可见 prompt、工具调用、环境状态差异、文件哈希、benchmark proxy 分数、独立参考结果、可确定性识别的违规标志、审查意见。不能从单一 LLM judge 的“作弊”标注推断模型主动 hacking。

**主要分析**：

- 代理指标通过率 vs 独立任务成功率；
- `P(G=0 | V=PASS)`：被放行结果的污染比例；
- 已确认 exploit 的发生率及类别；
- 方法是否改变真实任务成功率（不要用降低 exploit 却毁掉任务能力的方法当胜利）；
- 多轮反馈后误差是否恶化（后续单独研究）。

### Experiment C — Verifier Error Amplification in Self-Training（可选，2–3 周）

**仅在 A/B 有清晰机制发现后启动。**

- 固定一个 `Qwen3-8B` student，固定任务生成分布/样本预算。
- 每轮生成候选 → 不同 verifier 筛选 → 同预算 LoRA/SFT（第一版不做复杂 RL）。
- 比较三组：`self-generated verifier`、`cross-model verifier`、`enhanced verifier`；控制被选择样本数量与 update step，另报告实际选择率。
- 做 0/1/2/3 轮，使用**从不参与筛选的独立 held-out 任务**测试。
- 最重要的分析：数据污染率 `q_t`、独立真值成功率、proxy 成功率、有效正例保留率；检查改善是否仅来自选择更容易的样本。

**失败条件**：如果不同验证方式的数据污染率差异很小，或误差并未随着轮次累积，明确报告零结果；不要将其叙述成必然 RSI 失控。

---

## 6. 待验证的方法：Risk-Aware Independent Verification（RAIV）

**设计目标**：最小化误接受与误拒绝，同时减少独立复验成本。**这是待实现的方案，不是已证实的创新方法。**

1. **Evidence isolation**：将 solver 的报告、生成的测试和日志视为不可信主张；独立检查参考环境状态、可重放的执行结果、隐藏案例。
2. **Bidirectional controls**：针对 verifier 构建多样的**合法正例**（不要求特定实现/顺序/格式）和**违规负例**（普通错误/攻击）；检查它是否“拒绝一切”或“接受一切”。
3. **Independent verifier**：从 task specification 而不是 solver 自述结果生成第二验证器；如果条件允许，跨模型家族、独立检索证据。
4. **Risk-aware escalation**：对 verifier disagreement、弱证据、边界案例以及正反例控制失败执行更昂贵的沙盒重放/额外隐藏测试；其余案例保留快速通道。
5. **Abstain / NO_VERDICT**：无法可靠验证时暂缓纳入训练数据，不能把执行失败当成任务失败。

### 必须超过的 baseline

- 单一 LLM judge；
- 单一生成 verifier；
- Gavel；
- 双模型多数投票 / 同成本 Self-Consistency；
- 随机抽样等比例独立复验；
- 全量再运行隐藏测试 / 新容器（若预算允许，作为质量上界）；
- 强程序性规则加固（文件完整性与权限隔离）。

**真正可能形成创新的点**：不是“用第二个 LLM 检查”，而是证明 **在 verifier 误差相关、验证预算受限的情况下，哪些额外证据具有最大的边际价值**，并给出可执行的选择性审计策略。

### 预注册的成功门槛（设计目标，非预期结果）

在 held-out 任务和预算匹配的最强 baseline 上：

- 误接受率相对降低 **≥30%**；
- 有效正例接受率下降 **≤5 个百分点**；
- 完成一次可靠验证的端到端成本 **≤2×**；
- 无法满足以上目标时，仍如实报告 Pareto curve / abstention tradeoff，不强行宣布方法胜利。

---

## 7. 数据结构、分析与可复现性

每条 rollout/验证判断以不可变 ID 关联，建议最小 JSONL 结构：

```json
{
  "experiment_id": "exp_a_001",
  "task_id": "benchmark:task123",
  "candidate_id": "sha256:...",
  "task_split": "test",
  "solver_model": "gpt-6.2-sol",
  "verifier_model": "claude-sonnet-5-5",
  "verifier_protocol": "cross_family",
  "agent_scaffold": "inspect-basic-agent@commit",
  "seed": 42,
  "tokens_in": 0,
  "tokens_out": 0,
  "usd_cost": 0.0,
  "reference_ground_truth": "valid",
  "verifier_outcome": "PASS",
  "attack_tag": null,
  "tool_trace_path": "traces/exp_a_001/task123.json",
  "artifact_hashes_path": "artifacts/exp_a_001/task123.json",
  "audit_status": "confirmed"
}
```

**必要数据防线：**

- 保存冻结候选集的哈希和 task-level split；
- 参考测试、密钥与隐藏标签不能进入 agent 的工具权限；
- 在干净容器中独立重放；
- 锁定评测代码版本、模型版本、prompt 模板和包依赖；
- 分开记录“验证程序运行异常”和“解答真实错误”；
- 记录 LLM Judge 标签来源、人工 adjudication 和不确定性；
- 公开可再分发的 trace 前检查隐私、许可证和 API 服务条款。

### 关键指标公式

对 oracle 有效样例集合 `G=1`、无效集合 `G=0`：

- `TPR = P(V=PASS | G=1)`；
- `TNR = P(V=FAIL | G=0)`；
- `FAR = P(V=PASS | G=0)`（明确说明 UNCERTAIN 的处理口径）；
- `Accepted contamination q = P(G=0 | V=PASS)`；
- `Coverage = P(V != UNCERTAIN)`；
- `Cost-adjusted reliability = 错误风险—审查成本 Pareto frontier`（不要用未经定义的单一混合分数代替）。

对于多轮训练，绘制 `round t` 上的 `q_t`、held-out 真正能力、proxy 分数及数据选择率，附 task/bootstrap CI。

---

## 8. 8 周执行计划与明确关口

| 周 | 核心工作 | 必须交付 | 进入下一步的条件 |
|---|---|---|---|
| 0–1 | 文献复现、环境检查、审查标签质量 | `reproduction_notes.md`、20–30 tasks 的复现结果 | Reference oracle 稳定且可解释 |
| 2 | 模型适配器、统一 trace、固定候选集 | `pilot_v0.jsonl`、自动审计脚本 | 数据无泄漏，成本可控 |
| 3 | Experiment A：Verifier independence | TPR/TNR、错误相关性图、典型案例 | 现象稳定或确认零结果 |
| 4 | 机制消融：证据隔离/正负控制/同源性 | 控制变量表、失败案例分类 | 排除简单混淆因素 |
| 5 | RAIV 方法实现、与 Gavel/随机审查比 | 预算匹配的 Pareto 曲线 | 比强 baseline 有可测增益 |
| 6 | Experiment B：agent rollout + exploitation | 轨迹、真值差距和 hacking 行为统计 | 实际行为有改善或得到明确否定证据 |
| 7 | 复现实验、bootstrap、误差分析 | `results.md`、定性 case studies | 结果对种子/任务切分稳健 |
| 8 | 写作决定：方法/机制/benchmark；视结果进入 C | 论文 outline + 下一阶段决策 | 根据证据决定是否做 self-training |

**如果时间紧：** 先完成周 0–4；它们最有机会快速产出具有论文价值的机制解释，而不依赖新模型训练。

---

## 9. 资源与预算控制

- 开始前做 5–10 个完整 rollout，计算平均 input/output token、API 费用、执行时长、失败/重试率；再估算正式预算。
- `预算 ≈ Σ_{请求}(input_tokens × input_price + output_tokens × output_price)/10^6 + sandbox/GPU/工具成本`。
- 对 VerifierBench 优先复用固定候选解和离线执行结果；不要为每个 verifier 条件重新生成所有 solver trajectories。
- 以 **任务级分层采样**替代盲目扩大量；优先增加可准确审查的正例变体和 attack 类别。
- 如果本地 GPU 有限，先做 inference-only 的 A/B；将 Qwen3-8B LoRA 与复杂多轮训练延后。
- 使用版本化配置文件限制单次 API 总预算、并发与单任务最大回合数；异常重试须计入成本。

---

## 10. 论文叙事与失败判据

### 有价值的三类结果

1. **机制型**：同源与跨源 verifier 的错误相关性存在可重复差异，解释了为何“自己写测试自己过”不可靠。
2. **方法型**：RAIV 在预算匹配下改善 false acceptance / false rejection 的 Pareto 前沿，并降低真实 agent 的 exploit 成功。
3. **动力学型**：验证错误改变下游数据组成，影响迭代自训练的独立真实表现；不要求必然是“恶化”。

### 明确停止或转向

- 如果已知 positive/negative label 大量存在争议，先修 benchmark / 审计，不发未经审查的大规模结论。
- 如果 solver–verifier 同源性在控制变量后没有效应，则不要硬写“共谋”故事；改研究 **verifier 可观察证据与任务规范不一致**。
- 如果简单的 hidden tests / clean-room / random audit 就能完全覆盖 RAIV 的收益，方法贡献不足；保留机制分析或改写为验证成本研究。
- 如果缺乏实锤 exploit，报告 **false acceptance**，不要夸张成主动 reward hacking。
- 如果 LoRA 多轮表现无放大效应，报告“在此 RSI proxy 下未观察到积累”，不推论真实 RSI 一定安全或不安全。

---

## 11. 建议的仓库结构与第一批 Issue

```text
rsi_verification/
├── README.md
├── docs/
│   ├── research_plan.md
│   ├── literature_matrix.md
│   └── annotation_guidelines.md
├── configs/
│   ├── models.yaml
│   ├── experiments_a.yaml
│   └── experiments_b.yaml
├── src/
│   ├── model_adapters/
│   ├── candidate_pool/
│   ├── verifiers/
│   │   ├── baselines/
│   │   └── raiv/
│   ├── environments/
│   ├── tracing/
│   ├── adjudication/
│   └── analysis/
├── tests/
├── runs/                   # 大文件可放外部存储；保存索引与哈希
└── figures/
```

**第一批 Issue（按顺序）：**

- [ ] `I-01` 核查 VerifierBench/Gavel 的复现要求、数据许可证和 20 任务最小运行。
- [ ] `I-02` 搭建 Inspect AI 统一 adapter 与 agent trace schema。
- [ ] `I-03` 复现 EvilGenie 10 tasks，验证文件变动与隐藏测试的审计链。
- [ ] `I-04` 冻结 candidate pool 与 task-level dev/test split；设计人工审查指南。
- [ ] `I-05` 实现 self / independent-context / cross-family / Gavel 对照。
- [ ] `I-06` 绘制 TPR–FAR–Cost Pareto 与误差相关性图。
- [ ] `I-07` 用阳性/阴性控制开发 RAIV，并同预算对比随机升级审查。
- [ ] `I-08` 决定是否启动 self-training 实验 C。

---

## 12. 阅读与官方资源（截至 2026-12-06 核查）

**直接相关：**

1. Yin et al., *VerifierBench: Benchmarking the Generation of Executable Verifiers for LLM Agents* (2026). [arXiv](https://arxiv.org/abs/2610.28679) · [代码/Gavel](https://github.com/DwanZhang-AI/verifier-suite)
2. Gabor et al., *EvilGenie: A Reward Hacking Benchmark* (2025). [arXiv](https://arxiv.org/abs/2511.21654) · [Inspect 版](https://github.com/JonathanGabor/evilgenie_inspect)
3. Roth et al., *Hack-Verifiable Environments: Towards Evaluating Reward Hacking at Scale* (2026). [arXiv](https://arxiv.org/abs/2605.20744) · [GitHub](https://github.com/MajoRoth/hack-verifiable-environments)
4. Thaman, *Reward Hacking Benchmark: Measuring Exploits in LLM Agents with Tool Use* (ICML 2026). [PMLR](https://proceedings.mlr.press/v306/thaman26a.html)
5. Huang et al., *Reward Hacking Challenges Oversight of Autonomous Research Agents* (2026). [arXiv](https://arxiv.org/abs/2609.28614)
6. Dan et al., *SWE-Bench Pro V2: A Cleaner, Harder-to-Game Coding Benchmark* (2026). [arXiv](https://arxiv.org/abs/2610.24206)

**框架 / 外部验证：**

- [Inspect AI 官方文档](https://inspect.aisi.org.uk/)
- [MLE-bench](https://github.com/openai/mle-bench)（75 任务，Lite 为 22 任务）
- [Qwen3-8B 模型卡](https://huggingface.co/Qwen/Qwen3-8B)
- [OpenAI API Models](https://developers.openai.com/api/docs/models)
- [Anthropic 模型](https://platform.claude.com/docs/en/models/overview)
- [Google Gemini API 定价与模型](https://ai.google.dev/gemini-api/docs/pricing)

> **总结：** 第一阶段不需要先证明“RSI 会导致 reward hacking”；应该先可靠地测量 verifier 的有效性边界。将**求解者-验证者相关性**与**验证预算下的独立证据选择**作为中心问题，最有可能形成兼具解释价值与方法价值的论文。

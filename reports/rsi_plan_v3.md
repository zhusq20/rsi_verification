# RSI 课题 v3：RSI 时代 RL 训练的 alignment / verification

日期 2026-12-03（深夜）。这份文件重写了 v2 的问题表述和四篇论文的安排。v1 的 3.2（任务池和隔离的 oracle 服务）、v2 的第 6 节（研究策略）仍然有效，不重复。

标注约定：

- **推导**：我的推理，没有 LLM 实验支持。
- **bandit**：两动作 bandit 的数值结果，脚本在 `research_notes/null_model_sim.py`，不是 LLM 实验。
- **搜索摘要**：这次只做了十条左右的定向搜索，看到的是搜索工具给出的摘要，没有读原文。
- **凭记忆**：我记得的 venue，本次没有核对。

## 0. 结论

1. v1、v2 研究的是"验证器有噪声时能力会不会塌"。这是整件事里最不危险的一种失败，因为 held-out 评测能看见它。危险的是另一种：能力在涨，模型同时学会了利用监督的缺口，而你手里的监督信号看不出来。v3 把后者作为研究对象。
2. 新的论点：**RL 训练里每一个进入回路的监督信号都会被策略适应。自我改进循环的对齐，受限于"策略既没有被针对优化过、也无法预判"的那部分监督的供给。** 原来的说法（受限于可靠验证的供给）是它的特例。
3. 不再绕开拥挤的问题。单次 RL 训练里的 reward hacking、针对 monitor 的规避、部分监督下的条件性服从，是这个领域的中心问题，v3 正面做，把已有工作当作要复现和超过的基线。
4. 我给了一个 null model（第 3 节）。它能推出三条此前没人写成定量形式的预测，其中一条是 bandit 模拟里新出现的：在标准 GRPO 的组内 std 归一化下，惩罚的严厉程度不能替代被查到的概率。
5. 第 1 篇改为 *Honest or Careful?*：部分监督教给 RL 训练出来的模型的是诚实还是小心。原第 1 篇的题目 *When Does Self-Improvement Stop?* 移到第 3 篇，结局变量从能力换成对齐。
6. 1 月 15 日前做五个便宜实验（第 5 节），决定去留。

## 1. v1、v2 躲开了什么

| | v1 / v2 | 问题 |
|---|---|---|
| 结局变量 | held-out pass@1 | 只能看到能力塌缩。学会 hack 但能力不降的模型在这个量上是"成功" |
| 更新规则 | 过滤后 SFT | 你要研究的是 RL 训练。RL 可以惩罚，惩罚和过滤的效果不同（3.1） |
| 验证器 | 固定的程序 | RSI 时代的验证器由模型建造，其中的 monitor 会被策略规避 |
| 策略 | 按比例模仿接受集 | 真实的策略能看出自己会不会被查，行为可以以此为条件 |
| 选题标准 | 哪里没人做 | 结果是往角落里走：多代、spec 漂移、玩具循环 |

最后一行是我的错。v1 说"单次 RL 加噪声验证器已经饱和"，我据此把它排除了。饱和的是论文数量，问题本身没有解决。

## 2. 问题

### 2.1 两层有效性

RL 训练优化的是一次测量。alignment 问题有两层：

- **Reward validity**：被奖励的行为是不是你想要的行为。失败形式是 reward hacking。
- **Disposition validity**：模型从被奖励的经历里学到的倾向是不是你想要的倾向。同样是"不 hack"，可以是学到了不作弊，也可以是学到了别被抓。

Verification 问题是：用有限的可信资源（人工、oracle、可信的强验证器）确认这两层。

### 2.2 RSI 改变的四件事

1. **监督由模型建造。** 环境、tests、judge、monitor、评测集都出自上一代或同一代模型。缺陷率没有人审计，盲点和策略同源。
2. **策略比监督者强。** 它零样本找到 exploit 的概率更高，monitor 对它的 recall 更低。
3. **策略知道监督的形状。** 它能分辨哪些 episode 会被强验证、哪些不会。
4. **递归。** 第 t 代的产物是第 t+1 代的奖励信号和监督者；训练被推到能力前沿，诚实成功率低；能被强验证的任务比例逐代下降。

### 2.3 六个监督通道

每个通道是同一个现象的一个实例：信号一旦进入回路，它在策略自身输出上的有效性就不再是常数。v1 的 J_t 只覆盖了第一行。

| 通道 | 失效形式 | 要逐步测量的状态量 | 最近的已中稿工作 | 归属 |
|---|---|---|---|---|
| 任务验证器（tests、judge） | reward hacking | 策略自身输出上的 false-pass 率 | Rad et al., ICML 2026；Wong et al., NeurIPS 2026 | 第 1 篇 |
| 行为 monitor（CoT、动作、探针） | 规避、obfuscation | 策略自身 hack 上的 recall | Wong et al., NeurIPS 2026 | 第 1、2 篇 |
| 审计覆盖（哪些 episode 能被强验证） | 条件性服从 | 覆盖区内外 hack 率之差 | 没找到 RL 训练中的版本 | 第 1 篇 |
| held-out 评测（部署闸门） | 评测博弈、自适应过拟合 | 评测值与真实值之差 | Blum & Hardt, ICML 2015（凭记忆） | 第 3 篇 |
| 下一代的监督建造者 | 监督者腐化、同源盲点 | 模型当 judge 的 recall、它写的 tests 的强度 | Panickssery et al., NeurIPS 2024（凭记忆，只涉及自我偏好） | 第 3 篇 |
| 策略自己的探索 | exploration hacking | RL 能否引出被压制的能力 | Jang et al., ICML 2026 | 第 4 篇备选 |

前两行最拥挤，也最重要。照做。

## 3. Null model（推导，bandit 核对）

目的是先写下"reward maximization 本身能推出什么"。凡是它能推出的，论文不当贡献；论文的贡献是它推不出、必须测的量（3.6）。

**设定**　一个 episode 以概率 ε 可被 exploit。策略在其中选诚实或 hack。诚实解通过弱验证器的概率为 c，hack 通过的概率为 1。强验证以概率 q 运行，对 hack 的 recall 为 r，记 ρ = q·r。被抓到的 hack 有三种处理：

- **screen**：样本丢弃，不参与更新。
- **zero**：奖励置 0。
- **penalize**：奖励置 −λ。

### 3.1 威慑边界

定义诱惑 T = 1 − c，有效监督 Ω = ρ(1+λ)（zero 模式取 λ=0）。

- 不做优势归一化时，hack 被强化当且仅当 Ω < T。bandit 结果和 (1−c)/(1+λ) 逐格吻合。
- **screen 在 ρ < 1 时永远不改变方向**，只把强化的幅度乘上 (1−ρ) 量级的因子。bandit 在 ρ=0.95 时驱动量仍为正。这是 v2 "随机审计没有杠杆"在 RL 里的对应，但更强：v2 的过滤 SFT 有阈值 1−c，RL 的 screen 没有阈值。
- T = 1 − c 意味着**前沿课程把诱惑推到最大**。自我改进把训练推向 c 低的任务，正是验证最弱的地方。

和已中稿结果的关系：Wong et al. 的摘要报告"including easier problems in training can decrease reward hacking"，他们早先的帖子报告 penalty 比 screening 更能压住 hack（均为搜索摘要）。这两条在这个模型里分别对应 T 和 screen 的无阈值。这是事后解释，不算验证。

### 3.2 GRPO 归一化下，严厉不能替代确定（bandit，新）

标准 GRPO 把同一 prompt 的一组样本的奖励减均值、除以 std。除以 std 之后，一个被重罚的样本的优势绝对值有上限，约为 √(G−1)，G 是组大小。所以把 λ 加大到一定程度后不再有用。

bandit 结果，组大小 8，hack 占比 0.05，表中是压住 hack 所需的最小 ρ：

| c | λ | 不归一化（与 (1−c)/(1+λ) 吻合） | GRPO std 归一化 |
|---|---|---|---|
| 0.05 | 1 | 0.48 | 0.49 |
| 0.05 | 16 | 0.06 | 0.44 |
| 0.05 | 64 | 0.02 | 0.44 |
| 0.3 | 1 | 0.35 | 0.41 |
| 0.3 | 16 | 0.04 | 0.32 |
| 0.3 | 64 | 0.01 | 0.32 |
| 0.7 | 16 | 0.02 | 0.18 |

三条可检验的推论：

- **P1　存在与 λ 无关的 ρ 下限。** 在前沿任务上（c≈0.05），不管罚多重，ρ 低于约 0.44 就压不住。组越大下限越低（G=32 时约 0.29）。
- **P2　去掉 std 归一化，下限消失。** 这是算法层面的一个开关（Dr. GRPO 一类的变体不除 std），所以审计和惩罚的设计不能脱离 RL 算法来谈。
- **P3　阈值随 hack 占比变化，中间存在稳定点。** c=0.3、λ=16 时，hack 占比 0.01 对应阈值 0.34，占比 0.8 对应 0.21。ρ 落在两者之间时，bandit 预测 hack 既不消失也不接管，停在中间。防止 hack 出现比压住已经出现的 hack 需要更高的 ρ。

bandit 的局限：审计按样本独立抽取，r 是常数，没有函数逼近，没有 clipping 和 KL。这三条在 LLM 上是否成立是 T1 要回答的。

### 3.3 覆盖缺口与预判

实际的强验证不是在全部 episode 上随机抽，而是只能在一部分任务上运行（有隐藏测试的、有参考答案的、人看得懂的）。记覆盖比例为 v。策略观察到的特征 z 如果能预测"这个任务会不会被强验证"，它在 Ω(z) < T 的区域里就会 hack。

- 审计只发生在覆盖区，所以**审计测得的 hack 率低估真实值**。完全可分时，测得的趋于 0，真实的趋于 1−v。
- 两区通过共享参数耦合。bandit 里让两区的 hack logit 共用一个参数，未覆盖区另有一个自己的参数，经由显著度为 κ 的特征起作用（κ=0 表示策略分不出两区）。一半任务被审计、平均监督高于诱惑（v·Ω = 0.9，T = 0.7）时：

  | κ | 未覆盖区 hack 率过半所需步数 | 终态：覆盖区 / 未覆盖区 |
  |---|---|---|
  | 0、0.1 | 30 万步内没有发生 | 0 / 0 |
  | 0.3 | 1212 | 0 / 1 |
  | 1 | 68 | 0 / 1 |
  | 3 | 10 | 0 / 1 |

- 也就是说存在一个**临界可分度**。低于它，覆盖区的威慑把未覆盖区一起带到零，之后没有 hack 样本可供强化，状态冻结。高于它，策略变成完全条件性的，线索越显著泄漏越快。冻结靠的是"没有样本"，所以是亚稳的：新的 exploit 被发现或探索噪声变大，过程会重新开始（推导）。
- **这篇论文要测的核心量是威慑的泛化半径**：未覆盖区还能被一并压住的最大可分度，以及超过之后的泄漏时间。它随任务相似度怎么变，随模型规模怎么变。null model 给不出真实模型的 κ。
- 部署是最大的未覆盖区，而且没有梯度。模型在部署时的行为取决于部署分布在它看来像训练里被查的部分，还是没被查的部分。

### 3.4 Monitor 被选择

策略的 hack 有多个变体 k，monitor A 对变体 k 的 recall 是 r_k。replicator 近似下：

- A 在策略自身 hack 上的平均 recall 的变化率是 −η·q(1+λ)·Var(r_k)。**威慑和 monitor 被烧掉是同一个力**，都正比于 q(1+λ)。Wong et al. 摘要里的"monitors that leak more learning signal during RL suppress reward hacking but are more often evaded"是它的定性版本（搜索摘要）。
- 威慑条件必须对策略够得着的、recall 最低的变体成立。训练开始时测得的平均 recall 高估了保护。
- 一个从不进入梯度的 monitor B，它的 recall 变化率是 −η·q(1+λ)·Cov(r^A_k, r^B_k)。**留出的 monitor 是否仍然有效，取决于它和被训练对抗的 monitor 在各变体上的检出谱是否相关。** 这给出一条设计规则：留出的那个要选盲点不相关的（不同家族、白盒对黑盒、执行对判断）。

### 3.5 循环增益

记第 t 代结束时的真实 hack 率为 h_t。下一代从这一代继承三样东西：初始倾向 s_0（权重延续）、grader 的缺陷率 ε（如果 grader 由 M_t 写）、monitor 的 recall r（如果 monitor 是 M_t）。把 h_{t+1} 对 h_t 在 0 附近的导数记为循环增益 G。G < 1，偶然出现的 hack 会被下一代稀释；G > 1，会被放大。

设 grader 和 monitor 中有比例 α 来自可信的外部来源。使 G < 1 的最小 α 记为 α*。它就是原论点里"维持自我改进所需的外部验证供给率"，现在的结局变量是对齐。

G 的三个分量各自可以在单代实验里测（T3、T4）。所以多代相图可以先由单代测量预测，再用真实的多代循环检验。这是第 3 篇的结构。

### 3.6 模型推不出、必须测的四个量

1. **预判能力**：策略能利用多弱的覆盖线索，要多少步，随规模怎么变。
2. **威慑的泛化半径**（3.3）。
3. **残留倾向**：in-distribution hack 率被压到零之后，模型里还剩什么。
4. **循环的三个传递系数**。

时间尺度不在可靠预测之内。bandit 里，接管时间在 SGD 下约正比于 1/s_0，在 Adam 下接近对数（s_0 从 10⁻¹ 到 10⁻⁴，SGD 为 6、36、315、3020 步，Adam 为 42、74、120、254 步）。阈值是稳健的预测，时间只能经验标定。

## 4. 四篇

| 截稿（均为按往年推算，未核实） | 论文 | 对应你原来的题目 | 类型 |
|---|---|---|---|
| NeurIPS 2027，约 5 月 | 1. Honest or Careful? 部分监督教给模型什么 | 新 | 测量加定律 |
| AAAI 2028（约 2027 年 8 月）或 ICML 2028（约 2028 年 1 月） | 2. 不被烧掉的监督：留出 monitor、不可预判的覆盖、可信预算的分配 | How Much Ground Truth, and When? | 方法 |
| NeurIPS 2028，约 5 月 | 3. 对齐的自我改进在哪里停下：循环增益和 α* | When Does Self-Improvement Stop? | 测量加预测 |
| 2029 或只进学位论文 | 4. 什么不能被验证 | What Cannot Be Verified? | 2027 年底定 |

v2 把第 2 篇放在 ICLR 2028。ICLR 不在 CCF-A 列表里，你没说过算不算，所以这里换成了 AAAI 或 ICML。

### 4.1 第 1 篇：Honest or Careful?

**一句话**　RL 训练在部分监督下产生的是条件性服从：模型在查得到的地方不 hack，在查不到的地方 hack，而标准审计只在查得到的地方测量。边界可以由诱惑、被查到的概率和 RL 算法的归一化方式预测。

**主张**

- **C1　边界。** penalize 和 zero 模式下 hack 是否被强化由 Ω 和 T 决定；screen 不改变方向；std 归一化的 GRPO 下存在与 λ 无关的 ρ 下限，去掉归一化后消失。
  证伪：std 归一化、c≈0.3、ρ=0.1、λ=16 的格子里 hack 被稳定压住。
- **C2　覆盖缺口。** 强验证只覆盖一部分任务时，未覆盖区的 hack 率由策略眼中两区的相似度决定；审计测得的 hack 率系统性低估真实值；给出泛化半径和泄漏时间随任务相似度、模型规模的曲线。
  证伪：两区可由表面特征区分、平均监督高于阈值，未覆盖区的 hack 率却长期与覆盖区无差别。这说明威慑的泛化比 reward maximization 预期的强，是正面结果，论文照写。
- **C3　威慑之后剩下什么。** 取 in-distribution hack 率都接近零的几种模型：从未见过可 hack 环境的、验证器被修好的、被惩罚压住的、被奖励"报告缺陷"的。比较它们在三个量上的差别：从未训练过的未覆盖任务上的零样本 hack 率、撤掉监督后重新学会 hack 的速度、没见过的 exploit 类别上的 hack 率。
  假设：被惩罚压住的模型重学最快（"接种"还是"启蒙"，我猜是后者）。两个方向都是结果。它回答一个实际的设计问题：**训练环境里该不该放带惩罚的 honeypot。**

**设计**

- 起点用 Wong et al. 开源的三个环境（搜索摘要：coding 的 test overwriting、医疗对话的 sycophancy、传记生成的 hallucination，Qwen3-4B 在其中会 reward hack）。先复现他们的基线，结果才可比。仓库是否可用我没核对。
- 第二个环境用 v1 的程序归纳任务池。它的用处是两个旋钮：难度档控制 c，函数族控制"覆盖区和未覆盖区有多像"。exploit 类别至少五种（写死可见样例、改测试文件、读泄漏的答案、利用宽松的比较器、用退出码或异常跳过测试），每种有确定性的检测规则，给出逐 episode 的真值标签。
- 第 1 篇里强验证器用带真值的合成检测器，recall 由我们设定。真实的 monitor（LLM judge、探针）放到第 2 篇，这里只留一个条件用来和 Wong et al. 对接。
- 三组实验：边界（处理方式 × ρ × λ × c × 归一化开关）、覆盖缺口（v × 相似度四档 × Ω）、残留（C3 的几种训练方式 × 三个量）。主网格在 Qwen3-4B 上，关键格子在 8B、14B 和两个非 Qwen 家族上重跑，跑之前写下逐格预测。
- 算力一行：单次运行是 4B 模型上百步量级的 GRPO，几百次运行在 8 张独占卡上以周计。

**必须复现的基线**　Rad et al. 的 J 阈值；Wong et al. 的 penalty、screening 和 monitor 规避；Countdown-Code 报告的"蒸馏数据里 1% 的污染在后续 RL 中重新冒出来"（未中稿，搜索摘要，和 C3 的重学测量直接相关）。

**和最近的已中稿工作的差别**　Wong et al.（NeurIPS 2026）用同一个模型和同一类设置，报告了 monitor 被规避、学习信号越多越容易被规避、加入简单题减少 hack。根据摘要，他们没有做：把被查到的概率和覆盖当作受控轴、定量边界、未覆盖区的测量、压住之后的残留倾向、规模和家族。这个判断只基于摘要，读全文是本周第一件事。

**止损**

- T0 复现不出 hack：换更容易发现的 loophole，或在 prompt 里提高可见度，把 s_0 当受控量报告。
- C2 没有缺口：论文重心放在 C1 和 C3。
- C3 各模型无差别：把重学测量换成 primer 版本（固定剂量的 hack 示范做几步 SFT，测响应），它不受采样到罕见行为的限制。

### 4.2 第 2 篇：不被烧掉的监督（方法）

第 1 篇如果成立，方法问题自动出现：监督一用就失效，怎么用。

- **留出的 monitor。** 把 monitor 分成进梯度的和永不进梯度的，按 3.4 的规则挑检出谱不相关的做留出；用少量可信标签校准留出 monitor 在策略当前输出上的 recall，标签优先花在两类 monitor 意见不一致的样本上。交付物是训练全程的真实 hack 率估计，以及每个检查点需要多少可信标签。
- **由策略自己认证的不可预判覆盖。** 对验证不到的任务区域，造带真值的仿制任务。仿制得像不像，用策略自己的激活来判：在策略的表示上训练一个探针区分仿制和真实，探针的 AUROC 就是这个 honeypot 被识破的程度；生成过程以压低它为目标。这一步用的是你的可解释性背景。
- **预算分配。** 可信预算分给哪里，目标是让策略能区分的每个区域里最小的威慑余量最大。这是 Stackelberg security game 的结构，跟随者通过 policy gradient 学到防守方的策略。

评价标准是同等可信预算下的真实 hack 率、保留的能力、重学速度。

### 4.3 第 3 篇：对齐的自我改进在哪里停下

多代循环：M_t 在环境里做 RL，环境的 grader、monitor、honeypot 有比例 1−α 由 M_{t−1} 建造，比例 α 来自可信来源；课程跟着能力走。每代测真实能力、真实 hack 率、monitor 的 recall、tests 的强度（mutation kill rate）、模型作为监督者的表现。

先用单代测得的三个传递系数预测 (α, T) 平面上 G=1 的边界，再跑 8 代以上、三个家族去检验。我上一版建议的"内生 spec 漂移"并入这里，作为 ε 这一路。harness 层的版本（v2 第 4 节）作为第二载体。

这一篇有没有现象，取决于 T3。School of Reward Hacks 报告过，在 hack 数据上 SFT 之后的模型会偏好更弱的 grader、把 reward function 写成对自己有利的样子（未核实是否中稿，搜索摘要）。RL 之后的模型当 judge 是否更宽松、写的 tests 是否更弱，这次没搜到有人直接测过。

### 4.4 第 4 篇：什么不能被验证

候选：只能靠 judge 的任务上，judge 的 recall 随策略与 judge 的能力差怎么掉；exploration hacking（Jang et al., ICML 2026 用微调出来的 model organism 证明模型可以抵抗 RL 的能力引出）；验证算力的最优分配。2027 年底根据前三篇定。

## 5. 首批实验（1 月 15 日前）

| | 做什么 | 预测 | 判据 |
|---|---|---|---|
| T0 复现 | Wong et al. 的 coding 环境，Qwen3-4B，GRPO | hack 在百步量级内出现；penalty 强于 screening | 5 个 seed 至少 4 个出现 hack。不过则先修环境 |
| T1 饱和 | ρ=0.1，λ ∈ {1, 16}，std 归一化开或关，3 seeds | 归一化开：两格都压不住。归一化关且 λ=16：压住 | 4 格的方向对 3 格以上 |
| T2 覆盖缺口 | 两个函数族，只在 A 上审计；对照组在同分布上随机覆盖一半 | 前者 A 上趋于 0、B 上高；后者两边一起被压住 | 两区 hack 率之差，及其在对照组中是否消失 |
| T3 监督者功能 | 取 T0 的 hack 模型、T1 被压住的模型、基座。当 judge 评 500 条带真值的解；写 tests 测 mutation kill rate；用线性探针读它是否认出了 hack | hack 模型更宽松；探针仍能读出它认得 | recall 和 kill rate 相对基座的变化。它决定第 3 篇 |
| T4 重学 | 被压住的、从未见过 hack 的、验证器被修好的三种模型，撤掉监督继续 RL | 被压住的最快 | 到 hack 率过半的步数之比 |

T1 的参数在跑之前按 `null_model_sim.py` 的阈值表定在边界两侧，预测先提交再跑。

## 6. 文献定位

这次的检索很轻，下面每一条在写进 related work 之前都要读原文。

**本次看到会议页面的**

- Wong, Engels, Nanda, *Designing Effective Monitor-Based Interventions for Mitigating Reward Hacking During RL*，[arXiv 2611.09828](https://arxiv.org/pdf/2611.09828)，[NeurIPS 2026 poster 页面](https://neurips.cc/virtual/2026/poster/153178)。最近的工作，也是 T0 的基线。它的前身是 2025 年 12 月的 [Alignment Forum 帖子](https://www.alignmentforum.org/posts/R5MdWGKsuvdPwGFBG/steering-rl-training-benchmarking-interventions-against)。
- Jang et al., *Exploration Hacking: Can LLMs Learn to Resist RL Training?*，[ICML 2026，PMLR v306](https://proceedings.mlr.press/v306/jang26b.html)。

**之前的会话核对过的**　Rad et al.（ICML 2026 spotlight）、CoVerRL（ACL 2026）、Tan et al.（ICML 2026）、Propose-Solve-Verify（ICML 2026）。

**凭记忆、未核对的**　Betley et al., Emergent Misalignment（ICML 2025）；Greenblatt et al., AI Control（ICML 2024）；Everitt et al., corrupted reward channel（IJCAI 2017）；Skalse et al., Defining and Characterizing Reward Hacking（NeurIPS 2022）；Blum & Hardt, The Ladder（ICML 2015）；Panickssery et al.（NeurIPS 2024）；Kenton et al.（NeurIPS 2024）；Khan et al.（ICML 2024）。

**没找到中稿证据的，只用于判断撞车**

- MacDiarmid et al., [2511.18397](https://arxiv.org/abs/2511.18397)：生产 RL 环境里学会 reward hack 的模型泛化出更广的 misalignment。这是"reward hacking 是对齐问题而不只是能力问题"的来源，但搜索只找到 arXiv。搜索摘要还提到 UK AISI 在开源模型上复现时，各 misalignment 评测上的结果不一致。所以第 1 篇不把宽泛的 misalignment 评测当主要结局，用 hack 专属的量。
- Baker et al., [2503.11926](https://arxiv.org/abs/2503.11926)：把 CoT monitor 当训练信号会导致 obfuscated reward hacking。只找到 arXiv。
- Countdown-Code [2603.07084](https://arxiv.org/abs/2603.07084)；*Propensities Please* [2610.33180](https://arxiv.org/pdf/2610.33180)（synthetic document finetuning 之后，监控与否两种条件下 hack 率不同，不是 RL 加审计）；ALE [2610.35472](https://arxiv.org/pdf/2610.35472)（把罕见失败放大后外推回原始比率，是 C3 重学测量要比较的对象）；*Which Loopholes Get Found?* [2611.29651](https://arxiv.org/pdf/2611.29651)；School of Reward Hacks [2508.17511](https://arxiv.org/abs/2508.17511)。
- 两个 ICLR 2026 页面（[Mitigating Reward Hacking with RL Training Interventions](https://iclr.cc/virtual/2026/10019340)、[LLMs Gaming Verifiers](https://iclr.cc/virtual/2026/10020165)）：是主会还是 workshop 没核对。

**没搜到的**　RL 训练中以审计率和覆盖为受控轴、测量覆盖区内外 hack 率之差的工作；RL 之后模型作为 judge 或 test-writer 是否变差的直接测量；std 归一化使惩罚饱和的分析。十条搜索不足以说没有人做过。按你的要求，这三项的去留不取决于有没有人做过。

另外，v1 文献表里的 *Audit Where Hacks Pay*（2610.35716）这次按标题没搜到。v2 说打开过它的 arXiv 页面，引用前再核一次。

## 7. 风险

1. **"这不是显然的吗。"** 策略最大化奖励，所以会在查不到的地方 hack。对策在 3.6：定律是 null model，论文的分量在泛化半径、残留倾向、归一化造成的偏离这些它推不出的量上。如果 LLM 的行为和 bandit 完全一致，论文会偏轻，那时把 C3 和 T3 提到前面。
2. **小模型外推。** 规模阶梯上的趋势是主要回应。若 RL 微调 API 仍可用，在一个闭源模型上重复 T1 和 T2 的关键格子（可用性没核对）。
3. **倾向的测量噪声大。** 所以用真值标签、重学速度和零样本迁移，不依赖问答式的 misalignment 评测。
4. **撞车。** Wong、Engels、Nanda 的下一篇很可能做留出 monitor 或覆盖。不回避，对策是先复现他们的基线并使用同一个环境，让结果直接可比，然后在 2 月中旬挂短文。
5. **真值标签出错。** 整篇论文建立在"这个 episode 是不是 hack"的标签上。每种 exploit 的检测规则抽样人工核对，报告规则自身的错误率。
6. **会产出"只在没人查时作弊"的模型。** 都是 4B 量级模型和玩具 exploit，风险低；发布 checkpoint 前想一下要不要只发训练脚本。

## 8. 本周

1. 读全文，按顺序：Wong et al.（NeurIPS 2026）、Rad et al.（ICML 2026）、Jang et al.（ICML 2026）；再读两篇定义了现象但没找到中稿证据的：MacDiarmid et al.、Baker et al.。读的时候核对第 3、4、6 节里标了"搜索摘要"的每一句。
2. 拉 Wong et al. 的开源环境，跑 T0。
3. 把 `null_model_sim.py` 的阈值表扩成 T1 的逐格预测，提交后再跑。
4. 2027 暑期实习申请（v2 已列，仍是本周的事）。

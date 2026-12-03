# 文献核查：验证受限的自我改进（截至 2026-12-03）

核查方式：网页搜索，再逐篇读 arXiv 摘要页和 HTML 正文。长文后半段被抓取工具截断，方法和结果细节有一部分来自工具的摘要而不是原文。标 ⚠ 的条目只看了摘要或搜索摘要。**写 related work 之前必须读全文。**

上一轮对话的分享链接是浏览器渲染页面，抓不到正文，所以这份核查没能和原来的扫描逐条对照。

## 〇、同日晚间复核（以此为准）

16 篇逐一打开了 arXiv 摘要页，全部存在。下列条目与原表不符，引用前以这里为准；标"工具摘要"的仍未逐字核对。

- **2607.05904**：原表"FPR 0.54 → 0.75–0.82"在论文里找不到。摘要：judge 通过率 0.72 → 0.94，真实准确率 0.20。正文 Qwen3-4B 的 FPR 0.65 → 0.91（工具摘要）。核心实验 2 轮。先独立作答再评分使 FPR 从 0.719 降到 0.012，即论文已给出漂移方向的部分解释。作者 Chenyu Zhou，单人。
- **2611.13218**：摘要原话 "depends on neither the verifier's error rate nor universality alone"。原表"universality 决定方向"说重了。
- **2601.04411**：有 Time-dependent noise 一节，称 ODE 框架可推广到时变噪声、实验用固定噪声率（工具摘要）。"明确留作 future work"未能逐字确认。
- **2606.09711 PRIME**：PRIME 指一种习得的能力（Proxy Reward Internalization and Mechanistic Exploitation），不是探针方法名。"领先约 40 步"和模型清单摘要里没有。
- **2605.25189**：论文不用 TDGA 这个名字，方法叫 trusted-direction projection。CCA 摘要里没有。
- **2502.14948 Sol-Ver**："FPR 逐轮下降"摘要里没有，只有终点增益。
- **2606.21090**：摘要没说验证器完美，只说 binary CodeGrader reward。
- **2607.07663**：第 8 节第一个开放问题的标题是 "The exchange rate of grounding"（工具摘要）。

原表漏掉的：

| 论文 | 要点 | 没做的 |
|---|---|---|
| Zhou et al., *The Verifier is the Curriculum*, [2607.09709](https://arxiv.org/abs/2607.09709) | 代码多轮拒绝采样自蒸馏，3 轮；假阳性有代价、假阴性几乎没有；增益对纯度近似线性。Qwen3 4B/8B/14B | 逐轮的门错误率；真值预算；课程。**与第 1 篇最近** |
| Le, *A PAC Theory of Post-Training*, [2612.02327](https://arxiv.org/abs/2612.02327) | 多轮复利递推；假阳性下限决定抹除速度 | 只有 parity 玩具；固定合成错误率 |
| Sun et al., [2507.00075](https://arxiv.org/abs/2507.00075) | solver–verifier gap 的唯象 ODE | 不跟踪 TPR/FPR |
| Lin, [2606.14629](https://arxiv.org/abs/2606.14629) | 冻结验证器引导 VLM 自训练，held-out 回退 | 单轮 |
| Srikanth et al., [2609.26457](https://arxiv.org/abs/2609.26457) | harness 层 RSI，私有评测做闸门；结果与基线无法明确区分，原因是评测噪声 | 不训练权重；不扫预算 |

搜到但没读的：RSI Arena [2610.33624](https://arxiv.org/abs/2610.33624)、SpecForge [2610.15708](https://arxiv.org/abs/2610.15708)、Local-First RSI [2611.40944](https://arxiv.org/abs/2611.40944)、Veritas [2611.13336](https://arxiv.org/abs/2611.13336)、hacker–fixer [2606.08960](https://arxiv.org/abs/2606.08960)。

## 一、结论

1. **单次 RL 训练 + 噪声验证器这一块已经饱和。** 2026 年下半年至少有 10 篇，其中多篇是单人或独立研究者的预注册研究。原计划第 1 篇的"最小版本"（一个家族、两种验证器、四档预算、八代）如果只在这个层面出一张图，到 2027 年 5 月会被当成增量。
2. **三块仍然空着**，而且有综述明确点名：
   - 多代循环里验证器的有效可靠性怎么随策略漂移（现有理论都假设噪声率恒定，Rad et al. 明确把非恒定情形留作 future work）。
   - 维持改进所需的最小外部真值供给率。RSI 综述 2607.07663 第 8 节把它列为第一个开放问题，说没有人刻画过。
   - 跨模型家族的定量预测。综述 2610.17824 统计的 46 篇训练研究里 44 篇只用 Qwen ⚠。
3. **"梯度对齐度"没有人按原计划的定义做过**（代理目标梯度与小真值集梯度的余弦，作为计时的预警量）。但预警这件事已有三个竞争者：PRIME 的探针、TDGA 的方向漂移、Tsinghua 的 hack mass 符号。新论文必须和它们在同等标签预算下比。

## 二、已经被占的结论

### A. 单次 RL 训练中的验证器噪声

| 论文 | 结论 | 设置 | 没做的 |
|---|---|---|---|
| Rad et al., *Rate or Fate? RLVεR*, [2601.04411](https://arxiv.org/abs/2601.04411) | GRPO 下的 replicator 动力学。相变变量是 Youden 指数 J = TPR − FPR：J>0 噪声只改变收敛速度，J<0 错误模式被放大 | Qwen2.5-3B，Python 单元测试，合成 Bernoulli 翻转，约 1.4k 步，5 seeds | 多代；非恒定噪声率（明确留作 future work）；真值预算；跨家族；预警量 |
| Cai et al., [2510.00915](https://arxiv.org/abs/2510.00915) | 非对称噪声信道，backward / forward 修正，条件是 ρ0+ρ1<1 | Qwen、Llama 共 4 个模型，数学题，恒定噪声率 | 实例相关噪声（作者自述）；多代 |
| Zhang, *When the Reward Suite Is Leaky*, [2607.11022](https://arxiv.org/abs/2607.11022) | 自然 FP（过 MBPP 不过 MBPP+）的预注册对照。held-out 效应很小（差 0.20 pt，上界 0.75 pt）。机制是"选择已有的错误模式"，FP 发生率基本持平 | Qwen2.5-Coder-1.5B、deepseek-coder-1.3b、Llama-3.2-1B，GRPO 400 步，5 seeds | 多代；课程推进；真值预算。训练前的静态 leakiness 审计与 rewarded-FP mass 的 Spearman 为 0.80 |
| Li, Pandey, Chen, *Wrong the Same Way*, [2611.13218](https://arxiv.org/abs/2611.13218) | hack 的 universality（被多少 prompt 共享）决定方向：少数 prompt 共享的被抑制，多数共享的被放大 | 10 万参数 transformer，个位数乘法，注入式泄漏 | 作者自述与 LM 的联系是未检验的假设 |
| Arunkumar et al., *Optimistic Verifiers Get Hacked*, [2611.21538](https://arxiv.org/abs/2611.21538) | 七种验证器退化对应四种表型（hacked / starved / diluted / harmless）；与模型无关的验证器审计能预测表型 | Qwen3-4B LoRA，合成授权策略任务，150 步 | 拟合常数未通过独立复现（作者自述）；多代；预算 |
| Gupta & Joshi, *Checking the Checkers*, [2610.17824](https://arxiv.org/abs/2610.17824) | 58 篇综述：误差的结构比误差率重要；随机误差主要减速，可利用的 FP 在低误差率下也能造成平台或塌缩 | 无实验 | 提到每 10 步穿插一次可信 oracle 把平台变成延迟、每 2 步才能防塌缩 ⚠ |
| Li et al. (Tsinghua), *Audit Where Hacks Pay*, [2610.35716](https://arxiv.org/abs/2610.35716) | 强验证器预算有限时，优先审计弱通过数最少的整组。预算 0.1 压不住，0.2 可以。起点 checkpoint 上 hack mass 的符号预测 33/39 次运行 | Qwen3-4B、Qwen2.5-3B，GRPO 只训 40 步 | 更长训练后 hack 是否回来未测；跨家族；多代 |

### B. 预警和梯度方向

| 论文 | 信号 | 证据 | 与"梯度对齐度"的关系 |
|---|---|---|---|
| Deng et al., TDGA, [2605.25189](https://arxiv.org/abs/2605.25189) | 干净 SFT 步骤的参数变化做 SVD 得到可信子空间，RL 梯度投影上去；用 CCA 度量方向漂移 | Qwen2.5-3B 单次运行，没有 seeds，没有领先时间 | 结构上最近。它是干预，漂移度量是事后诊断 |
| Beigi et al., PRIME, [2606.09711](https://arxiv.org/abs/2606.09711) | 模型对"正确性、代理是否接受、可利用差距"的自评，外加残差流线性探针 | 探针分数领先持续 hacking 约 40 步；Qwen2.5-Coder 1.5B–32B、Llama-3.1-8B、OLMo-7B | 唯一有计时证据的。非梯度。构造诊断集需要 gold 标签 |
| Ackermann et al., [2602.18037](https://arxiv.org/abs/2602.18037)，ICML 2026 | 梯度范数正则 | 梯度范数上升与 hacking 同时出现，无领先量 | 作者自己说监测梯度范数可能有误导 |
| Shihab et al., EST, [2507.05619](https://arxiv.org/abs/2507.05619) | 黑盒扰动检测 | 领先约 3 个 checkpoint | 非梯度，正文数字有内部不一致 |

### C. 多代循环与合成数据

| 论文 | 结论 | 设置 | 没做的 |
|---|---|---|---|
| Yi et al., [2510.16657](https://arxiv.org/abs/2510.16657)，ICLR 2026 | 有外部验证器过滤时不会 collapse，但长期收敛到验证器的 knowledge center；验证器有偏则先升后平甚至反转 | 线性回归理论；VAE；SmolLM2-135M 15 轮 | LLM 规模；误差结构；真值预算扫描 |
| Qiao et al., [2606.13732](https://arxiv.org/abs/2606.13732)，ICML 2026 | 验证器只见局部分布时，选择本身有偏并加速 collapse | 高斯理论；扩散模型 | LLM 实验只在附录 ⚠ |
| Fava, *Self-Improvement as Numerical Continuation*, [GitHub](https://github.com/Thalesclf/self_improvement) | 把递归自训练看成 predictor-corrector 延拓。标签误差的一维递推，超过临界步长不连续塌缩；验证器完美时另有覆盖失败。ECSI 控制器不用真值估计标签误差 | numpy MLP 学 Kepler 方程 | README 写明 LLM 实验"尚未运行"。没找到 arXiv 号，正文 PDF 没读成 ⚠ |
| Lin, *Self-Improvement Can Self-Regress*, [2606.21090](https://arxiv.org/abs/2606.21090) | REINFORCE 代码后训练的 pass@1 先升后崩，归因于任务内过度优化 | Qwen2.5 3B / 7B，连续多个 20 步 campaign | 不分析验证器误差。说明**验证器完美也会崩**，是必须隔离的混淆因素 |
| *More Convincing, Not More Correct*, [2607.05904](https://arxiv.org/abs/2607.05904) ⚠ | self-play 把无参考 LLM judge 的 FPR 从 0.54 推到 0.75–0.82，真实准确率不变 | LLM judge | 验证器漂移向上的直接证据 |
| Sol-Ver, [2502.14948](https://arxiv.org/abs/2502.14948) ⚠ | 同一模型兼做 solver 和测试生成，测试的 FPR 逐轮下降 | 代码 | 验证器漂移向下的证据。和上一条方向相反，没有人解释过差别 |
| CoVerRL, [2603.17775](https://arxiv.org/abs/2603.17775)，ACL 2026 ⚠ | 多数投票的无标签 RL 会陷入 consensus trap；生成器和验证器共同进化能缓解 | Qwen、Llama，数学 | 方法论文，不测边界 |
| 共同进化验证器方法：[2610.11464](https://arxiv.org/abs/2610.11464)、[2607.12790](https://arxiv.org/abs/2607.12790)、[2606.26294](https://arxiv.org/abs/2606.26294) ⚠ | 让验证器本身成为进化对象 | agent 场景 | 都是方法，不是测量 |

### D. 背景

- Song et al., *Mind the Gap*, [2412.02674](https://arxiv.org/abs/2412.02674)，ICLR 2025：generation-verification gap。
- *When To Solve, When To Verify*, [2504.01005](https://arxiv.org/abs/2504.01005)：推理时生成和验证的算力分配。训练循环里的对应问题没查到，第 4 篇的位置还在。
- Zenil et al., [2601.05280](https://arxiv.org/abs/2601.05280)：没有外部信号的自训练不能无界改进的理论论证。
- 综述：[2603.25681](https://arxiv.org/abs/2603.25681)（TMLR）、[2607.07663](https://arxiv.org/abs/2607.07663)（1,250 篇，第 8 节的开放问题清单值得全文读）。

## 三、仍然空着的

| 空白 | 为什么还空着 | 对应原计划 |
|---|---|---|
| 多代循环中验证器有效可靠性 J_t 的漂移方向和速度 | 理论都假设恒定噪声率；经验上 2607.05904 和 Sol-Ver 方向相反 | 第 1 篇的核心 |
| 课程自己推进时的误差放大 | Zhang 在固定任务分布上测到的效应很小；没有人测过难度随代际上升的情形 | 第 1 篇 |
| 维持改进的最小真值供给率 | 综述点名的开放问题；Tsinghua 只做了单次训练内的分配 | 第 1 篇的预算轴，第 3 篇 |
| 跨家族的定量边界预测 | 现有研究多为单家族 | 第 1 篇的成功标准 |
| 预警信号在同等标签预算下的横向比较 | PRIME、TDGA、hack mass 符号各做各的，互相没比过 | 第 1 篇 |
| 验证误差里哪些靠算力、哪些靠信息 | 2611.21538 有表型分类，没有可约 / 不可约的定量分解 | 第 2 篇 |
| 训练循环的算力最优分配 | 只有推理时的结果 | 第 4 篇 |

## 四、先读全文的 10 篇

1. Rad et al. 2601.04411：理论起点，要正面回应它的"rate, not fate"。
2. Zhang 2607.11022：自然 FP 的对照设计和预注册写法。
3. Li, Pandey, Chen 2611.13218：universality 机制。
4. Tsinghua 2610.35716：预算审计，第 3 篇的直接竞争者。
5. Yi et al. 2510.16657：多代理论。
6. Fava 的 PDF：一维递推和 ECSI。
7. 2607.05904：judge 漂移的测量方法。
8. PRIME 2606.09711：预警信号的评估协议。
9. TDGA 2605.25189：梯度方向的基线。
10. 综述 2607.07663 第 8 节。

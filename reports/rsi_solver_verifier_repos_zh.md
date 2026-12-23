# Solver 与 Verifier 共进化的代码选型

核查日期为 2026 年 12 月 13 日。目标是让两个模型有独立参数。Solver 在固定题库上重新作答，Verifier 的判决影响 Solver 奖励，Solver 的回答又能进入下一轮 Verifier 训练。需要能冻结后者，也需要能单独替换它的训练数据来源。背景见[误差传播调研](rsi_verifier_coevolution_prior_art_zh.md)。

**优先复用已录用论文的双模型训练代码，选 RL Tango。优先用 slime，选 slime-n 的双模型示例，按 RL Tango 的思路改奖励和数据流。** 这是两条实现路线。三份主要仓库分别核查了会议录或作者说明、仓库版本、关键训练文件和根目录许可证。没有确认到同时满足“论文已录用、作者提供 slime 训练代码、独立 Solver 与 Verifier 双向反馈”的项目。

## 1. RL Tango 最接近两套独立权重的实验

[NeurIPS 2025 会议录](https://papers.nips.cc/paper_files/paper/2025/hash/ad06e23fe0c39b9de6e0cefe3b701f45-Abstract-Conference.html) · [作者仓库 kaiwenzha/rl-tango](https://github.com/kaiwenzha/rl-tango/tree/411ed834e1c99a41b8165e588f446c423a35bfc3/) · verl，Apache-2.0

- [启动参数](https://github.com/kaiwenzha/rl-tango/blob/411ed834e1c99a41b8165e588f446c423a35bfc3/scripts/run_rl_tango.sh#L109-L132)默认先训练 40 步 Verifier，此后每 3 步 Generator 配 1 步 Verifier。[角色配置](https://github.com/kaiwenzha/rl-tango/blob/411ed834e1c99a41b8165e588f446c423a35bfc3/verl/trainer/main_rl_tango.py#L85-L101)将启用和训练分开。冻结对照保留 `verifier.enable=true`，设 `verifier.trainable=false`。从共同检查点分组后应对齐 Solver 实际更新步数，单看总步数会混入不同训练量。
- [Solver 奖励](https://github.com/kaiwenzha/rl-tango/blob/411ed834e1c99a41b8165e588f446c423a35bfc3/verl/trainer/ppo/rl_tango_trainer.py#L577-L603)有一个容易漏掉的细节。脚本默认 `GROUND_TRUTH_WEIGHT=1.0`，最终答案分数由真值决定，Verifier 另有[过程反馈](https://github.com/kaiwenzha/rl-tango/blob/411ed834e1c99a41b8165e588f446c423a35bfc3/verl/trainer/ppo/rl_tango_trainer.py#L639-L657)。即便把权重设为 0，判决无法解析时仍回退到真值。研究二元误判时，建议单列一个配置，用可解析的最终判决作 Solver 正确性奖励，关掉过程奖励，单报未解析比例并预定处理办法。保留原配方作为方法参照。
- [Verifier 更新入口](https://github.com/kaiwenzha/rl-tango/blob/411ed834e1c99a41b8165e588f446c423a35bfc3/verl/trainer/ppo/rl_tango_trainer.py#L695-L727)会让当前 Solver 另外生成解答，并依据真值构造标签。[判决与正确性奖励](https://github.com/kaiwenzha/rl-tango/blob/411ed834e1c99a41b8165e588f446c423a35bfc3/verl/workers/verifier_worker.py#L245-L265)和[混淆矩阵](https://github.com/kaiwenzha/rl-tango/blob/411ed834e1c99a41b8165e588f446c423a35bfc3/verl/trainer/ppo/rl_tango_trainer.py#L771-L798)已经分开。要切断本组新答案的反馈，在这个入口改读 Baseline 同轮、同题的回答。原版属于外部真值帮助纠错，纯自举需另换为投票标签。
- [作者配置](https://github.com/kaiwenzha/rl-tango/blob/411ed834e1c99a41b8165e588f446c423a35bfc3/README.md)用 4 台各 8 张 A100，SFT 数据准备还使用 70B 模型。[依赖](https://github.com/kaiwenzha/rl-tango/blob/411ed834e1c99a41b8165e588f446c423a35bfc3/setup.py#L35-L43)限定 transformers ≤4.51.3、vLLM ≤0.6.3。缩到现有 Qwen3-1.7B-Base 时需先验证推理后端兼容性。作者硬件配置不能理解为最低需求。

## 2. slime-n 是最接近需求的 slime 实现

[slime-n/slime-n 固定版本](https://github.com/slime-n/slime-n/tree/42869181ccce4abb706d9491c6d7ce302d0ea934/) · [Generator + Verifier 示例](https://github.com/slime-n/slime-n/blob/42869181ccce4abb706d9491c6d7ce302d0ea934/examples/multi_policy_generator_verifier/README.md) · Apache-2.0。它是对 THUDM/slime 的多策略扩展，未核实该示例对应已录用论文的官方实现。

同一题先生成 8 个初答，Verifier 逐个批评，再各修订一次。[配置文件](https://github.com/slime-n/slime-n/blob/42869181ccce4abb706d9491c6d7ce302d0ea934/examples/multi_policy_generator_verifier/config.yaml)给两个 Qwen3-0.6B 分配独立训练配置与保存路径。脚本分别配置 4 卡分开运行、2 卡共置运行。仓库有 [Qwen3-1.7B 配置](https://github.com/slime-n/slime-n/blob/42869181ccce4abb706d9491c6d7ce302d0ea934/scripts/models/qwen3-1.7B.sh)，这个双模型示例在该规模的显存、速度和效果尚未实测。

| 要修改的位置 | 原实现与建议 |
|---|---|
| [回答和判决](https://github.com/slime-n/slime-n/blob/42869181ccce4abb706d9491c6d7ce302d0ea934/examples/multi_policy_generator_verifier/agent_system.py#L293-L350) | 第一、二次回答均由规则打分，Verifier 得到第二次回答的规则分。approve/reject 只记日志。要直接研究判分反馈，先保留初答和判决，用干预后的判决训练 Solver。Verifier 单独按判决与标签是否一致训练 |
| [样本分组](https://github.com/slime-n/slime-n/blob/42869181ccce4abb706d9491c6d7ce302d0ea934/examples/multi_policy_generator_verifier/rollout_with_verifier.py)、[优势处理](https://github.com/slime-n/slime-n/blob/42869181ccce4abb706d9491c6d7ce302d0ea934/examples/multi_policy_generator_verifier/postprocess.py) | 去掉修订会让每题 Solver 样本从 16 变 8。同步调整分组数、批量和跨轮优势处理。若每个答案需要独立的 GRPO 组，须对同一答案采样多次判决，并检查组内奖励是否有差异 |
| [冻结参考配置](https://github.com/slime-n/slime-n/blob/42869181ccce4abb706d9491c6d7ce302d0ea934/examples/multi_policy_opd_sglang/config.yaml#L141-L162) | 可参考推理专用 SGLang 引擎，关闭训练与权重推送。还需让生成函数保留判决并停止向冻结角色提交训练样本 |
| [评测](https://github.com/slime-n/slime-n/blob/42869181ccce4abb706d9491c6d7ce302d0ea934/examples/multi_policy_generator_verifier/eval_fn.py#L121-L136) | 已区分正确与错误初答上的判别准确率，跳过不可解析判决。补充分子、分母、未解析率和固定答案跨轮复判。始终用未加噪的独立标准评测 |

**共享机器不要原样运行示例脚本。** [分开运行脚本](https://github.com/slime-n/slime-n/blob/42869181ccce4abb706d9491c6d7ce302d0ea934/examples/multi_policy_generator_verifier/run-qwen3-0.6B-generator-verifier.sh#L1-L10)和[共置脚本](https://github.com/slime-n/slime-n/blob/42869181ccce4abb706d9491c6d7ce302d0ea934/examples/multi_policy_generator_verifier/run-qwen3-0.6B-generator-verifier-colocate.sh#L1-L10)开头会强制结束当前权限下可匹配的 Python、Ray、SGLang 进程。另写仅管理本作业的启动脚本，以免打断已有实验。

另有 [Consensus Debate 示例](https://github.com/slime-n/slime-n/blob/42869181ccce4abb706d9491c6d7ce302d0ea934/examples/multi_policy_consensus_debate/README.md)参考 [ICLR 2025 Multiagent Finetuning](https://proceedings.iclr.cc/paper_files/paper/2025/hash/1d50221b03ced7152d8750c9d1e66cba-Abstract-Conference.html)。可借鉴投票反馈，critic 在此处修改答案，未承担独立二元判分。

## 3. 另两份已录用工作的代码适合借鉴什么

- [ACL 2026 主会 CoVerRL](https://aclanthology.org/2026.acl-long.1376/) · [ZJU-REAL/CoVerRL](https://github.com/ZJU-REAL/CoVerRL/tree/7cd9822503c684a7539328918bee22f7b59efafb/recipe/cover_rl)。verl 0.6.x，Apache-2.0。提供 MATH-7500 数据和[四卡配置](https://github.com/ZJU-REAL/CoVerRL/blob/7cd9822503c684a7539328918bee22f7b59efafb/recipe/cover_rl/scripts/gpu/cover_rl.sh#L1-L23)。可借鉴[区分真值审计和多数票伪标签](https://github.com/ZJU-REAL/CoVerRL/blob/7cd9822503c684a7539328918bee22f7b59efafb/recipe/cover_rl/cover_rl_multi_turn_rollout_loop.py#L172-L210)。解题、验证和修订使用[同一个生成工作组](https://github.com/ZJU-REAL/CoVerRL/blob/7cd9822503c684a7539328918bee22f7b59efafb/recipe/cover_rl/cover_rl_multi_turn_rollout_loop.py#L216-L246)，只移除验证损失仍会因 Solver 更新改变验证行为。
- [ICML 2026 RLAnything](https://proceedings.mlr.press/v306/wang26jf.html) · [Open-AgentRL](https://github.com/Gen-Verse/Open-AgentRL/blob/506ec70ffb4701eb823c683452ed47967849ebdb/coding_rl.py#L279-L294)。代码任务按轮训练策略和单元测试生成器。但[公开脚本中的策略奖励](https://github.com/Gen-Verse/Open-AgentRL/blob/506ec70ffb4701eb823c683452ed47967849ebdb/reward/llm_rl_reward.py#L205-L218)来自原测试通过率，不能只因两个模型都更新就认定存在我们要求的判分反馈。

## 4. 最先验证什么

用同一批已经判分的答案做离线检查。只对原拒绝回答按 10% 概率放行，或只对原放行回答按 10% 概率拒绝。检查真正传给 Solver 优势计算的分数发生变化，确认真值、Verifier 训练标签和评测保持原样。训练中每一步持续施加同样的条件概率。单独记录干预前后相对真值的 FPR 和 FNR。分支从同一检查点起步，比较冻结、复用 Baseline 答案更新、本组答案更新三种方式。

本次对上述三个主要仓库的 10 个 Python 文件做了语法解析，4 个启动脚本通过 bash -n。没有执行上游训练脚本、安装训练依赖或更改现有任务。这里给出的是源码选型，尚未验证端到端可运行性。

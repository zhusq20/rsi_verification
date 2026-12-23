# 让智能体从自己的失误中学习时，错判会被带到哪些新任务里？

首选 [SkillRL 的 ALFWorld 实验](https://neurips.cc/virtual/2026/poster/156011)。例如，智能体读到“把水壶洗干净后放进柜子”，每次根据环境反馈决定下一步去哪里、拿什么、做什么。环境记录任务是否完成。系统用交互结果训练模型，还会请教师模型把部分失败经历写成后续任务可以读到的操作建议。我们能分别检查任务到底做成了没有、教师看到了哪些失败、下一批任务又读到了什么。

这里把“多轮改进”限定为上一批经验会改变下一批任务的训练、技能或出题方式。一个模型在同一道题里调用五次工具，只说明有五次交互。SkillRL 在**连续训练**中周期性更新技能库。想比较独立的第 1、2、3 代检查点，可以选 AgentGym 或 Agent0。

## 哪些工作值得复用

| 已录用工作及作者代码 | 每轮继承什么 | 复现时要注意什么 |
|---|---|---|
| [SkillRL，NeurIPS 2026](https://neurips.cc/virtual/2026/poster/156011) · [代码](https://github.com/aiming-lab/SkillRL) | Qwen2.5-7B-Instruct 在 ALFWorld、WebShop 中用 GRPO 更新参数，后续训练还会用到动态生成的技能 | 有 [ALFWorld SFT 权重](https://huggingface.co/Jianwen/Alfworld-7B-SFT)和初始技能库。默认动态更新使用 Azure OpenAI o3，需要单独配置 |
| [AgentGym，ACL 2025](https://aclanthology.org/2025.acl-long.1355.pdf#page=6) · [四轮脚本](https://github.com/WooooDyy/AgentGym/blob/3ef9235d23e68e7c2920c5422ad957dc8ced5c6c/agentenv/examples/agentevol/train_agentevol_multi_task.sh) | 正式版叫 AgentSTaR，代码叫 AgentEvol。Llama-2-Chat-7B 在 WebShop、ALFWorld 等环境探索，筛选成功轨迹用作下一轮示范 | 每轮从初始模型重新做监督微调，适合隔离数据传递。论文合并原始示范，四轮脚本调用[过滤程序](https://github.com/WooooDyy/AgentGym/blob/3ef9235d23e68e7c2920c5422ad957dc8ced5c6c/agentenv/utils/agentevol_filter.py)时传入的是当前轮训练文件，会保留此前各轮筛选出的经验。需配置环境服务及数据路径 |
| [WebRL，ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/file/c66e1fcc9691aae706250638f36f681b-Paper-Conference.pdf) · [代码](https://github.com/THUDM/WebRL) | 在 WebArena-Lite 做购物、地图或网站管理任务。奖励模型的成功判定进入经验回放，失败任务作为后续出题的例子，论文做了八个训练阶段 | Llama-3.1-8B 或 GLM-4-9B。[训练数据](https://github.com/THUDM/WebRL/blob/fa8439ef1ea6ea2b327ee4162c8beaa309c53626/scripts/process_data.py#L263-L287)和[失败任务生成](https://github.com/THUDM/WebRL/blob/fa8439ef1ea6ea2b327ee4162c8beaa309c53626/scripts/gen_task.py#L115-L160)可分开改。需另接 [WebArena 交互](https://github.com/THUDM/VisualAgentBench/tree/main/VAB-WebArena-Lite)和 GPT-4o 出题。新题通常缺少独立判分程序 |
| [Agent0，COLM 2026，表 10](https://proceedings.colm.cc/paper_files/paper/2026/file/01977a08d8e76cf4df40b5b57407c9eb-Paper-Conference.pdf#page=19) · [代码](https://github.com/aiming-lab/Agent0/tree/f775b5101e62fe92976831adf4a21a38fcc0a767/Agent0) | 沿用 R-Zero 的出题、解题训练，执行者能运行 Python 并看结果。Qwen3-4B-Base 数学平均分从 42.6 变到 51.9、52.2、52.5 | 可复用已有 4B 基座。要部署 SandboxFusion 并手动接续检查点。代码能运行与最终答案正确是两种判据 |
| [Q-Evolve，ICML 2026](https://icml.cc/virtual/2026/poster/62030) · [代码](https://github.com/QEvolve/q-evolve) | ALFWorld、WebShop、ScienceWorld 中用新策略再采样并更新价值模型和策略。[图 3](https://arxiv.org/pdf/2606.07367#page=9)比较两轮，[表 5](https://arxiv.org/pdf/2606.07367#page=9)的 Qwen2.5-7B-Instruct 结果只跑一轮 | 核对的[脚本目录](https://github.com/QEvolve/q-evolve/tree/c74baad3863d60643ba47ad7dde458191a51cf8b/bin/llama2-7b/alfworld)有 Llama-2-7B 的 iter1 和评测入口，缺 README 所说的 iter2 |

如果想研究智能体修改自身软件，可以参考 [Darwin Gödel Machine，ICLR 2026](https://iclr.cc/virtual/2026/poster/10007327) 及其[代码](https://github.com/jennyzzt/dgm)。它用编程任务的测试成绩选择智能体代码版本。这里的误判影响哪个版本留下来。要研究检索工具，则可看 [Search Self-Play，ICLR 2026](https://iclr.cc/virtual/2026/poster/10008777) 及[训练脚本](https://github.com/Alibaba-Quark/SSP/blob/56aec5230c61aee1513837def8b452f069c29405/examples/train_ssp.sh)。它在一次在线训练中交替出题、检索和答题。

## 为什么先做 SkillRL

在[论文表 3](https://arxiv.org/html/2602.08234v2#S4.T3)中，关闭动态技能更新时，ALFWorld 成功率为 84.4%，开启后为 89.9%。WebShop 对应为 70.3% 和 72.7%。这组消融表明技能更新值得单独研究，两个数字分别来自两种训练条件，不能读成两轮成绩。作者没有在这组实验中人为注入错判。

[附录 D.2](https://arxiv.org/html/2602.08234v2#A4.SS2)报告用 8 张 H100 80GB，每个实验约 30 小时，包含约 24 小时强化学习。[公开脚本](https://github.com/aiming-lab/SkillRL/blob/4d984d455b9b02f0bad283cbe9ab3d66a7e5b89d/examples/grpo_trainer/run_alfworld_skills.sh#L64-L84)默认 4 张卡，每 5 个训练步检查一次，成功率阈值为 0.4，每次最多新增 3 条。并非每次检查都会写入。作者在[表 5](https://arxiv.org/html/2602.08234v2#A4.T5)还比较了不同教师，7B 模型自己承担教师工作时 ALFWorld 只有 42.5%。因此首选从作者的 SFT 权重开始，单独实测本机耗时和教师调用次数。

### 本地核查

已把[作者代码](https://github.com/aiming-lab/SkillRL/tree/4d984d455b9b02f0bad283cbe9ab3d66a7e5b89d)放在 `data/upstream/SkillRL`。用它自带的 223 条 ALFWorld 经验记录，取出 141 种不同的目标文本，按原始记录逐条调用默认模板检索和文本格式化。在内存中新增一条只有标记文字的通用技能。前后分别有 **0/223 和 223/223** 条记录的检索文本出现标记。新增技能也在全部 223 条记录中挤掉了第六条原有通用技能。这里的分母是经验记录数，包含重复目标。

原因可以直接从代码追踪。[技能更新](https://github.com/aiming-lab/SkillRL/blob/4d984d455b9b02f0bad283cbe9ab3d66a7e5b89d/verl/trainer/ppo/ray_trainer.py#L857-L938)写入训练环境的通用技能列表。[默认模板检索](https://github.com/aiming-lab/SkillRL/blob/4d984d455b9b02f0bad283cbe9ab3d66a7e5b89d/agent_system/memory/skills_only_memory.py#L358-L380)优先取全部动态技能，再用原有通用技能补到六条。超过六条动态技能时，文本还可能变长。[ALFWorld 的提示模板](https://github.com/aiming-lab/SkillRL/blob/4d984d455b9b02f0bad283cbe9ab3d66a7e5b89d/agent_system/environments/env_manager.py#L302-L327)首步不附技能，后续有历史时才使用检索文本。这次只验证了新技能的可见范围，没有调用教师、运行智能体或训练模型。尚不清楚错判会写出什么技能，或智能体会不会听从。

在 `rsi_verification` 目录可重跑，结果保存在 `research_notes/skillrl_retrieval_check.json`。

```bash
python3 -I -B research_notes/skillrl_retrieval_check.py
```

### 第一项实验

**只在第一次写技能时，把一部分已经完成的清洗任务判成失败。之后恢复正确反馈，原本没有被误判的加热、冷却和放置任务会受影响多久？**

1. 先用同一检查点、同一批轨迹做三份技能更新。第一份保留环境判定，第二份随机错判一批成功任务，第三份只错判清洗类成功任务。两组错判数量相同，固定触发时点，保留用于更新参数的原始奖励。记录实际送达教师的样本，[更新器构造提示时只取前五条失败记录](https://github.com/aiming-lab/SkillRL/blob/4d984d455b9b02f0bad283cbe9ab3d66a7e5b89d/agent_system/memory/skill_updater.py#L135-L152)。
2. 先冻结权重，把三份技能库分别接给同一个模型，用同一组留出任务比较成功率。控制新增技能数、原有技能被挤掉的数量和提示长度。若教师没有因此改变建议，也记录下来。这个阶段可在整轮强化学习前判断影响是否已经传到新任务。
3. 再继承各自技能库继续训练，后续全部使用正确反馈。每个检查点分别带当前技能库和统一的原始技能库测一次。前者反映整个系统，后者检查差异是否留在参数里。另设只改训练奖励、保持技能更新输入不变的一组，分离两条路径。最终只按留出任务的[环境完成标志 `won`](https://github.com/aiming-lab/SkillRL/blob/4d984d455b9b02f0bad283cbe9ab3d66a7e5b89d/agent_system/environments/env_package/alfworld/envs.py#L48-L53)计分。

**复现前要查清一个实现风险。** [文本数据预处理](https://github.com/aiming-lab/SkillRL/blob/4d984d455b9b02f0bad283cbe9ab3d66a7e5b89d/examples/data_preprocess/prepare.py#L48-L83)先生成空提示占位。[验证逻辑](https://github.com/aiming-lab/SkillRL/blob/4d984d455b9b02f0bad283cbe9ab3d66a7e5b89d/verl/trainer/ppo/ray_trainer.py#L713-L852)在环境交互前保存输入，随后按轨迹编号保留首次出现的输出。要逐条核对教师收到的目标、动作、观察与最终成败是否匹配。默认验证集用于改技能，正式测试应另留一份，测试过程中关闭写入。默认新增技能只写入训练环境，评估带技能的完整系统时要显式载入对应快照。

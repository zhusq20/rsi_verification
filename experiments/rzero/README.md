# 用 R-Zero 做两轮本地训练检查

论文选择、实测数字与适用范围见 [基线说明](../../reports/rsi_infra_zh.md)。这里固定 [R-Zero 代码版本](https://github.com/Chengsong-Huang/R-Zero/tree/5699329d018d79535b7910abdedf5a6eebf355fd) 与 [Qwen3-4B-Base 权重版本](https://huggingface.co/Qwen/Qwen3-4B-Base/tree/906bfd4b4dc7f14ee4320094d8b41684abff8539)。实验只用原始奖励。复现脚本没有注入人为噪声。

## 准备

在 `rsi_verification` 根目录执行。训练环境与项目的 Python 3.12 环境分开。本机用 Linux x86-64、Python 3.10、CUDA 12、PyTorch 2.7.0、FlashAttention 2.7.4.post1、vLLM 0.9.1 和 NVIDIA L20X 验证。安装脚本补充了上游漏列的 stopit，使用有现成二进制包的 PyAV 17.1.0。准备阶段需要下载公开文件，训练和判分阶段只使用本地文件。

```bash
work=$(mktemp -d /tmp/rzero.XXXXXXXX)
bash experiments/rzero/prepare.sh "$work/env"
source "$work/env/bin/activate"
CUDA_VISIBLE_DEVICES=0 bash experiments/rzero/run.sh check "$work/check"
```

`prepare.sh` 校验三份权重和 MATH-500 数据的 SHA-256。已准备的上游仓库在 `data/upstream/R-Zero`，权重在 `data/models/Qwen3-4B-Base`。如已有相同环境，可直接激活。需要从本地快盘读取相同模型时，设置 `RZERO_BASE` 为权重目录。每次运行使用新的输出目录，避免复用旧的投票或检查点。

## 两种运行规模

```bash
CUDA_VISIBLE_DEVICES=0 bash experiments/rzero/run.sh sample "$work/sample"
artifacts=$(mktemp -d /dev/shm/rzero.XXXXXXXX)
CUDA_VISIBLE_DEVICES=1,2,3 bash experiments/rzero/run.sh smoke "$artifacts/smoke"
```

- `check` 在上游副本上应用 [补丁](local.patch)，验证训练模块、调度器和一个真实错标案例。回放用的 9 份答案来自本次基座抽样，已保存在 [divisors.json](results/divisors.json)。
- `sample` 用未训练的同一个基座分别出题和作答。生成 48 条，解析成功的每题抽 9 份解答。保留原始输出、投票和本地 Parquet。新抽样未必会出现同一题。
- `smoke` 用前两张卡训练，第三张卡负责出题、回答和评测。先评测基座，再训练两轮，每轮依次更新出题模型、构造本轮题集、更新解题模型和评测。每个角色走两步，第一步学习率为 0。解题模型每步接收 4 个问题，每题采样 5 份回答。每轮候选池有 64 条，至少需要 4 道通过筛选且能放入上下文的问题。如果不足，脚本会停止，保留原始数据供检查。
- 运行目录需要容纳四组完整训练状态与合并后的模型，本机每组约 55 GiB。上面的内存盘示例适用于有约 250 GiB 以上可用空间且主机内存充足的机器，也可使用容量充足的本地磁盘。本次分阶段运行把独立评测放在另一张空闲卡上，与训练重叠执行。这里的脚本按顺序执行，节省一张卡。

## 查看结果

- `logs/q1.log`、`logs/s1.log`、`logs/q2.log`、`logs/s2.log` 记录两个角色的训练。合并权重在 `models/<角色及轮次>/global_step_2/actor/huggingface`。每次导出后 [compare.py](compare.py) 逐元素比较同一角色的前后权重，跳过与词嵌入共享的输出层。零变化或非有限值会令流程失败。
- `generated_question/` 保存生成记录、每题的投票明细、进入训练池的 Parquet。[audit.py](audit.py) 核对筛选结果。按最高票数选伪标签，票数最高的答案可能没有过半。缺失答案可能被提取成字符串 `None`，上游会将它计入投票，若它胜出则在入池前过滤。
- `evaluation/{base,s1,s2}.json` 保存同一套 MATH-500 题目及逐题结果。[summarize.py](summarize.py) 检查三次题目与参考答案的顺序，分别统计上游本地初筛和训练函数中正确性这一项的通过数与前后变化。没有调用 GPT-4o。[reference_check.py](reference_check.py) 另测两套评分能否识别装入答案框的标准答案，不改变主评测。
- 训练和构造题集时，默认上限从 4096 缩短为 1024 个 token。token 是模型一次处理的文字片段，可以短至一个数字或一个词的一部分。上限针对新生成部分，题目不计入，遇停止符可提前结束。独立基座抽样和 MATH-500 评测保留 4096 的上限。MATH-500 每题读入提示和问题后，每一步都取概率最高的下一个文字片段，最终只评分一次。
- 只用本目录入口。上游原始启动脚本含面向全机 Python 进程的清理命令和向外部平台上传数据的步骤。补丁保留作者的题目提示、投票算法、奖励、GRPO、FSDP 和模型合并逻辑，改用本地子进程与文件传递，不启动远程服务，不上传记录。出题训练的四行空数据仅用来触发作者的固定出题提示。内部验证被关闭，留出集单独评测。

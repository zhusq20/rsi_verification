# ALFWorld 文本环境在本机的验证

**可以直接在当前容器里运行，无须另起 Docker。** [SkillRL 的启动脚本](https://github.com/aiming-lab/SkillRL/blob/4d984d455b9b02f0bad283cbe9ab3d66a7e5b89d/examples/grpo_trainer/run_alfworld_skills.sh#L64-L83)选用 `AlfredTWEnv`，靠文字描述房间和物品，由 TextWorld 执行动作。[ALFWorld 官方说明](https://github.com/alfworld/alfworld#quickstart)区分了文本和视觉安装选项。这里没有启动三维模拟器、显示服务或额外容器，测试进程看不到 GPU。

## 实测范围

| 检查 | 结果 |
|---|---|
| SkillRL 训练集索引 | 原始配置识别出 3,553 个训练任务 |
| 已见场景验证集 `valid_seen` | 140 个任务全部按参考动作到达目标，共 812 个参考动作 |
| 未见场景验证集 `valid_unseen` | 134 个任务全部按参考动作到达目标，共 788 个参考动作 |
| 原版 Ray 环境和技能提示 | 同一任务启动 8 个独立环境。第一个按参考动作把两条毛巾移到台面，第 8 步得 10 分且完成。其余 7 个仅执行观察动作，同一步得 0 分且尚未完成。后续提示均含技能，重置后能切换到下一题 |

验证集测试调用 SkillRL 的 `AlfredTWEnv` 和奖励函数，按任务文件内的 `walkthrough` 执行动作。批量为 16，最后一批只统计未重复的任务。六类任务共计 274 个，计时分别为 45.57 和 28.40 秒。计时包含环境初始化、重置与动作执行，不含 Python 导入、模型推理或训练。数据见 `results/validation.json`。

并行测试另外经过 SkillRL 的动作解析、Ray 工作进程、环境管理器和模板技能检索，逐步奖励见 `results/group.json`。在全新虚拟环境中用相同版本依赖重装后，还用两个工作进程复查了分数和重置。这些测试使用固定动作，**没有测量任何模型的成功率**。正式评测时不能把参考动作交给模型。

## 本机复查方法

从 `rsi_verification` 根目录执行。仓库内已缓存本次核对过的 SkillRL 源码和两个官方压缩包。新建的临时目录用于安装和解压，减少共享文件系统上大量小文件的读取。两个压缩包共约 104 MiB，配对解压后约 1.1 GiB。

```bash
set -eu
test_dir="$PWD/experiments/alfworld"
export SKILL="$PWD/data/upstream/SkillRL"
test "$(git -C "$SKILL" rev-parse HEAD)" = 4d984d455b9b02f0bad283cbe9ab3d66a7e5b89d
work=$(mktemp -d /tmp/alf.XXXXXXXX)
cd "$work"
python3 -m venv --system-site-packages env
export PATH="$work/env/bin:$PATH"
python -m pip install uv==0.13.15
uv pip install --python "$work/env/bin/python" --no-deps -r "$test_dir/requirements-host.txt"
export ALFWORLD_DATA="$work/data" PYTHONPATH="$SKILL" PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES='' RAY_USAGE_STATS_ENABLED=0 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python "$test_dir/prepare_data.py"
python "$test_dir/smoke.py" group
python "$test_dir/smoke.py" validation
```

`requirements-host.txt` 记录本机新增包，依赖已有 Python 3.10、PyTorch 2.6.0、TorchVision 0.21.0、Transformers 4.40.0、SciPy 和 scikit-learn。两项容易遗漏的导入是 `sentence-transformers` 和 `faiss-cpu`，默认模板模式也会加载对应模块。首次安装会用 C++ 和 CMake 编译 Fast Downward。压缩包缺失时，脚本会根据[官方数据下载器](https://github.com/alfworld/alfworld/blob/master/scripts/alfworld-download)的地址下载并检查 SHA256。只取匹配的任务描述和已生成的文本游戏文件。

## 完整 SkillRL 的剩余工作

- 原脚本为训练启动 16 组、每组 8 个环境，另有 64 个验证环境。本次只验证了一个 8 环境组。正式放大并发前应测启动延迟、CPU 和内存占用。
- 原版[动态技能更新器](https://github.com/aiming-lab/SkillRL/blob/4d984d455b9b02f0bad283cbe9ab3d66a7e5b89d/agent_system/memory/skill_updater.py#L17-L41)使用 Azure OpenAI o3，当前会话没有相应配置。环境本身和固定技能检索无需调用该服务。
- 还没有在本机做 7B 模型推理、GRPO 参数更新或动态技能生成。下一步可先用作者的 [SFT 权重](https://huggingface.co/Jianwen/Alfworld-7B-SFT)做小批量自主交互。若验证数据用于生成技能，最终评测需保留独立任务。

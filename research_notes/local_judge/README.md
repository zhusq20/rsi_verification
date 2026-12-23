# 本机 Judge 的复现方法

[选型报告](../../reports/rsi_local_judge_zh.md) · [模型文件清单](weights.json) · [80 份试判](main.json) · [120 份复查](recheck.json)

从 `rsi_verification/` 执行。需要 Bash、Python 3.10 以上、httpx 和支持所用 GGUF 的 llama.cpp。重建题单和评分时需要项目的 Tango 环境以及 `runs/tango/baseline-03/` 下的存档。生成判分请求时，只把指定题面、候选最终答案和所选模式需要的参考答案发给本机的回环地址。

## 1. 模型与服务

[weights.json](weights.json) 固定了 Hugging Face 仓库、提交、原文件名、字节数和 SHA-256。简称 `08b`、`2b`、`4b`、`9b` 属于 Qwen3.5，`35b` 代表 Qwen3.6-35B-A3B，`27b` 代表 Qwen3.6-27B，`38b` 代表 **Qwen3.8-27B**，`ink` 代表 Inkling 2 Mini。[Unsloth 的 Inkling 文件说明](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/blob/main/Mainline_Support/README.md)要求把文件后缀改为 `.gguf`。下载脚本自动处理。

本机已存 4B、35B 及其可用的 CUDA 服务端，文件分别位于 `data/models/local_judge/` 和 `runs/local_judge/llama-bin/`。这两个目录在 Git 之外。下面用 35B 演示，选择一张空闲 GPU 替换示例编号。已有文件只校验摘要，缺少文件时会从 Hugging Face 下载。共享磁盘首次读取可能较慢。

```bash
export LLAMA_SERVER="$PWD/runs/local_judge/llama-bin/llama-server"
model=$(python experiments/tango/fetch_judge_gguf.py 35b)
CUDA_VISIBLE_DEVICES=0 JUDGE_CONTEXT=5120 \
  bash experiments/tango/serve_local_judge.sh "$model" 18647 35b
```

服务监听 `127.0.0.1:18647`，没有鉴权。只在可信本机运行，结束后用 Ctrl+C 释放显存。换机器时可用以下命令编译本次使用的 [llama.cpp 提交](https://github.com/ggml-org/llama.cpp/tree/0f8f3d7b93ffb4db5b0ab5b159fe94b13d6593c9)，按 GPU 调整 CUDA 架构。

```bash
git clone https://github.com/ggml-org/llama.cpp runs/local_judge/llama.cpp
git -C runs/local_judge/llama.cpp checkout 0f8f3d7b93ffb4db5b0ab5b159fe94b13d6593c9
cmake -S runs/local_judge/llama.cpp -B runs/local_judge/build -G Ninja \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DGGML_NATIVE=ON \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_WEBUI=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build runs/local_judge/build --target llama-server --parallel 8
export LLAMA_SERVER="$PWD/runs/local_judge/build/bin/llama-server"
```

## 2. 准备两批问题，发送请求并计分

另开终端，使用项目的 Tango Python 环境。每次写入新目录。试判集按问题、候选和原规则标签核对摘要。第二批排除第一批题目，使用另外有完整回答的训练题。两批都只取最终答案，去掉重复的题面与答案组合，保留对应的核验标签供事后计分。

```bash
source experiments/tango/env.sh
out=$(mktemp -d)
python experiments/tango/judge_panel.py --export "$out/panel.jsonl"
python experiments/tango/judge_recheck.py --export "$out/other.jsonl"
python experiments/tango/local_judge.py "$out/main/35b-verify-long" \
  --inputs "$out/panel.jsonl" --model 35b --port 18647 --mode verify \
  --max-tokens 4096 --temperature 0 --trials 1 --concurrency 16
python experiments/tango/local_judge.py "$out/recheck/35b-verify" \
  --inputs "$out/other.jsonl" --model 35b --port 18647 --mode verify \
  --max-tokens 4096 --temperature 0 --trials 1 --concurrency 16
python experiments/tango/score_local_judges.py "$out/main"
python experiments/tango/judge_recheck.py --score "$out/recheck"
```

若有未判，客户端会先写出结果，再以非零状态退出。计分脚本仍会保留未判，并区分其原标签。原始运行在 `runs/local_judge/main/` 与 `runs/local_judge/recheck/`。使用上面最后两条命令并替换输入目录可重新汇总。逐次文件包括种子、结束原因、判决、输出摘要和用量。记录不包含隐藏推理。单次运行的耗时从开始发送判分请求算到全部响应返回，不含加载模型和启动服务的时间。

## 3. 各目录对应的设置

| 目录后缀 | 模式 | 有参考答案 | 输出上限 | 每次请求上下文容量 | 温度 | 每份次数 |
|---|---|---|---:|---:|---:|---:|
| direct | direct | 否，直接答 YES 或 NO | 32 | 2048 | 0.2 | 3 |
| reference | reference | 是，判断等价 | 32 | 2048 | 0.2 | 3 |
| verify-first | verify | 否，先验算 | 1280 | 2048 | 0.2 | 1 |
| brief-greedy | brief | 否，限制验算篇幅 | 1280 | 2048 | 0 | 1 |
| reference-greedy | reference | 是，判断等价 | 1280 | 2048 | 0 | 1 |
| verify-long | verify | 否，先验算 | 4096 | 5120 | 0 | 1 |

输出上限和上下文容量均以 token 为单位。token 是模型一次处理的文字片段，短至一个数字或词的一部分。输出用量来自服务返回的 `completion_tokens`，包含服务计入的思考和结束标记，不含题目。每台服务有 16 个并发槽，`JUDGE_CONTEXT` 设置每槽的上下文容量。复查的模型名目录使用 reference-greedy，`35b-verify` 使用 verify-long。三个重复判分使用不同种子，只有第一次用于统计误判，另两次检查一致性。较长的验算只统计一轮完整请求，未用三票表决。

切换提示、温度或上限都会影响结果。此处比较实际可部署的组合，不把差距归因于单个因素。两种温度均关闭提示缓存。温度为零时每一步取概率最高的文字片段，批次顺序和数值误差仍可能改变结果。

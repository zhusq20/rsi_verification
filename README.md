# RSI Verification

[项目进度](PROJECT_STATUS_zh.md) · [研究路线图](reports/AI_Verification_RSI_Alignment_Research_Plan.md) · [论文 PDF](paper/Beyond-Stricter-Verification.pdf) · [中文简报](paper/Beyond-Stricter-Verification-zh.pdf)

实验代码和配置见 [experiments](experiments)，研究记录见 [research_notes](research_notes)。论文的实验设计、结果表说明与复核步骤见 [signal_replay](experiments/signal_replay/README.md)。

## 实验数据和复核包

[Hugging Face 私有数据集](https://huggingface.co/datasets/zsqzz/rsi-verification) 需要授权访问。下载所需压缩包和 SHA256SUMS 后，在下载目录执行 `sha256sum --ignore-missing -c SHA256SUMS`。

- `tables.zip` 保存实验表格和分析记录。解压到仓库根目录即可恢复相对路径。
- `summaries.zip` 保存各实验的顶层记录、项目进度页链接的报告和权重恢复说明。请在全新检出中解压到根目录，以免覆盖本地运行记录。
- `paper.zip` 是独立复核包。解压后进入其中的论文目录，使用 Python 3.10 或更高版本执行 `python -I -B -S check.py`，核对文件摘要和主要统计量。

这些归档不含训练检查点、优化器状态、完整逐步采样记录或上游模型与数据缓存。复算论文表格无需 GPU，重新训练需要另行准备模型和输入数据。

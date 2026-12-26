# 从氨基酸序列预测酶的最适催化 pH

只给定酶的氨基酸序列，能多准确地估计其催化活性最高时的 pH？本项目在同一数据划分上比较传统理化与组成特征、冻结的蛋白质语言模型表征，以及特征拼接和预测加权两种组合方法。

## 主要结果

验证集选出的 **M7** 使用冻结的 **ESM-2 150M**。对第 30 层的残基向量取均值，得到每条序列的 640 维表征，标准化后送入径向基核支持向量回归器（RBF-SVR）。选定参数为 C = 1、ε = 0.1、γ = 0.0015625。

| 本地课程数据划分 | 记录数 | RMSE |
| --- | ---: | ---: |
| 验证集 | 760 | 0.884863 |
| 测试集 | 1,971 | 0.832142 |
| 测试集排除与开发集完全重合的序列后 | 1,947 | 0.834378 |

完整测试集的 **MAE 为 0.582533，R² 为 0.480515**。标准化器与回归器仅在 7,124 条训练记录上拟合，验证集用于调参和选模，锁定后未合并重训。

测试集中有 24 条记录的完整序列也出现在训练集或验证集中。最后一行是在同一组预测上排除这些记录后的结果。该检查只排除了完全相同的序列，近缘序列仍可能跨集合出现，不能据此推断模型对全新蛋白家族的泛化能力。

## 克隆与离线自检

在 Linux 上用 Bash 执行。克隆后两条检查命令只需要 GNU Coreutils、Python 3.12 和 Bash，无需联网、GPU、实验数据或第三方 Python 包。

```bash
git clone https://github.com/zhuangma509-cpu/enzyme-phopt-prediction.git
cd enzyme-phopt-prediction
sha256sum -c SHA256SUMS
python3.12 -B check_source.py
```

检查覆盖清单中的文件摘要、Python 和 Shell 语法、命令路径与依赖声明，不会启动实验，也无法单凭源码复核上述指标。

## 完整复现

请先阅读[复现指南](REPRODUCE.md)，按顺序准备输入、提取特征、选择并锁定模型。正式测试需单独获准，执行一次后使用保存的预测与标签配对做分析。仓库仅提供源码、配置和说明，未附数据、模型权重、逐条预测或实验存档。

- **数据**　向课程提供方申请原版 `pHopt_data.csv`，只读放在 `$HOME/下载/pHopt_data.csv`。课程文件 MD5 为 `09037e7c366b147bd56680853c0e0708`，[Zenodo v2](https://zenodo.org/records/14252615) 同名文件公布的 MD5 为 `d5d0887710e70f2aa5153c15178a6d08`。两者字节不同，不能直接替代。研究背景见 [Gado 等的论文](https://doi.org/10.1038/s42256-025-01026-6)。
- **环境**　Linux x86_64、Python 3.12、uv、curl 和支持 CUDA 12.8 的 NVIDIA 驱动及 GPU。详见[固定依赖](work/env/requirements.txt)。
- **权重**　按发布方许可取得 [ESM-2 150M 检查点](https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t30_150M_UR50D.pt)。环境脚本会下载缺失的权重并检查摘要。架构与用法见 [ESM 项目文档](https://github.com/Biohub/esm-archive#available-models-and-datasets)。

| 外部输入 | 预期 SHA-256 |
| --- | --- |
| 课程 CSV | `87a0f500a73cbb3f525b48b9311411b12449d142f1ea0fc81e23cbdc74e84b20` |
| ESM-2 检查点 | `881c7176cf198ef8dec26a3c375d40eb58d0c33df95c22562ca6cc6d3f812c62` |

## 源码导航

| 目录 | 用途 |
| --- | --- |
| [work/env](work/env) · [work/esm](work/esm) | 安装依赖、校验权重、提取并检查序列表征 |
| [work/models](work/models) | 提取 437 维传统特征，按[预设规则](work/models/rules.json)比较 M0–M9 并锁定模型 |
| [work/preflight](work/preflight) | 核验数据划分、特征、参数搜索与验证集预测 |
| [work/evaluation](work/evaluation) · [work/audit](work/audit) | 检查序列重合与相似度，执行一次评估，计算并复核指标和区间 |
| [work/nature/charts](work/nature/charts) · [work/report](work/report) | 实验流程图、绘图脚本与字体准备工具 |

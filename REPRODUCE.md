# 复现实验

先按[首页](README.md)克隆到全新目录并完成离线检查。以下命令均从仓库根目录用 Bash 执行。首次运行请从[新实验的准备](#新实验的准备)开始。不要在已有评估记录的目录重新训练或测试。

## 已有实验存档时的只读复核

以下命令仅在**已备齐完整实验存档**的原根目录运行。需原环境、权重、锁文件列出的源码、模型和特征等文件，以及相似度、执行标记、预测、配对、回执和分析结果。仓库不分发这些实验产物。

```bash
sha256sum -c work/esm/weights.sha256
.venv/bin/python -B work/audit/check.py
```

这两条命令不读原 CSV，也不重新预测。独立复核重算已存配对的指标、区间、相似度、分组及误差案例，无法单靠存档证明原始标签、预测来源或运行次数。

## 新实验的准备

- **数据**　向课程提供方申请原始课程版 `pHopt_data.csv`，按授权只读放在 `$HOME/下载/pHopt_data.csv`。保留原编码、换行、顺序和重复记录。使用 Split、Sequence、EC Number、Accession、Organism、pHopt 列。原始划分 Training 7,124、Validation 760、Testing 1,971。公开 [Zenodo v2](https://zenodo.org/records/14252615) 同名文件与课程版摘要不同，不能直接代替。先核对下面的 SHA-256，与 `work/models/rules.json` 一致才继续。校验只读取文件字节。
- **软件**　Linux x86_64，Python 3.12（原环境 3.12.3）、uv、Bash、curl、sha256sum，支持 CUDA 12.8 的 NVIDIA 驱动与 GPU。完整固定版本见 `work/env/requirements.txt`，包括 torch 2.9.1+cu128、fair-esm 2.0.0。不要启用 -O、-OO 或 PYTHONOPTIMIZE，校验依赖断言。仅加载本次生成的可信模型。
- **权重**　按发布方许可使用 [ESM-2 150M 原始检查点](https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t30_150M_UR50D.pt)。路径 `work/esm/esm2_t30_150M_UR50D.pt`，592,774,773 字节，SHA-256 为 `881c7176cf198ef8dec26a3c375d40eb58d0c33df95c22562ca6cc6d3f812c62`。下一节首条命令会通过 uv 安装依赖，权重缺失时用 curl 下载，最后校验权重。仅在允许联网时执行该安装步骤。离线环境请事先配好同版本 .venv、预置权重，用 `uv pip check --python .venv/bin/python` 和 `sha256sum -c work/esm/weights.sha256` 代替首条安装命令。
- **绘图字体**　仅重绘图 2–12 需要。见文末。第三方依赖、数据、检查点及字体分别遵循各自授权，仓库不含其二进制文件。

```bash
printf '%s  %s\n' '87a0f500a73cbb3f525b48b9311411b12449d142f1ea0fc81e23cbdc74e84b20' "$HOME/下载/pHopt_data.csv" | sha256sum -c -
```

## 开发、验证和锁定

每步成功再继续。重开终端后须回到根目录并重新设置 `py=.venv/bin/python`。

```bash
bash work/env/recreate.sh
py=.venv/bin/python
"$py" -B work/models/prepare.py
"$py" -B work/evaluation/similarity.py
"$py" -B work/evaluation/overlap.py
"$py" -B work/evaluation/selftest.py
"$py" -B -u work/models/fit.py M0 M1 M2 M3 M4 M5
"$py" -B work/models/experiment.py explain
"$py" -B work/preflight/check.py
bash work/esm/launch.sh --tokens 4096
"$py" -B work/esm/check.py
"$py" -B -u work/models/fit.py M6 M7 M8
"$py" -B work/models/experiment.py lock
"$py" -B work/models/experiment.py check
"$py" -B work/preflight/lockcheck.py
sha256sum work/models/lock.json
```

| 目录 | 处理与主要产物 |
| --- | --- |
| work/models | prepare 跳过测试标签，仅序列作输入，首条记录 row_id 为 0。生成无标签 metadata.csv、dev_labels.csv、train.csv、audit.json、437 列 traditional.npy 与 groups.json。 |
| work/evaluation | similarity、overlap 用无标签序列计算对训练集的最大三肽集合 Jaccard 和完整重合，输出 similarity.csv、similarity.json、overlap.json。仅供分析。 |
| work/esm | launch 调用 extract.py，对 9,774 条唯一序列取冻结第 30 层残基均值，生成 unique-*.npy、按原行展开的 9,855 × 640 features.npy 与 metadata.json。check 检查索引、文件摘要及数值。 |
| work/models | fit 按 rules.json 搜索 M0–M8，标准化器和回归器只拟合训练集，验证集用于早停、调参与比较。保存各模型 .joblib、.json 和 _pred.csv。M4/M5 另测种子 43、44，不改变主种子 42 的选择。explain 生成 stability.csv、permutation.csv 和 30 次置换明细 perm_repeats.csv。 |
| work/models | experiment 的 lock 步骤选出 M0–M5 和 M6–M7 各自的父模型，比较 M9 的 11 个权重，M8 独立参选。按未取整验证 RMSE 与最小值之差严格小于 0.005 筛选，再按成本层、MAE、RMSE、编号选择。不合并重训。输出 M9.json、M9_pred.csv、validation.csv、scores.csv、ablation.csv、lock.json。 |
| work/preflight | check 核对固定课程划分、重合、特征及传统验证结果。lockcheck 还核对 ESM 索引、预定网格、重载验证预测、消融与锁定文件，列出已有评估标记。检查针对原数据与实验设计，不适用于任意 CSV。 |

**在此停下。** 负责人须独立核验新锁文件、规则、验证集重载和执行标记，确认 `Started markers []`。耗时、时间戳、设备与浮点差异可能改变锁摘要或结果。不得沿用旧摘要、通过脚本自动传入新摘要，或直接调用默认指向 Testing 的 predict_locked()。

## 单独授权后的一次正式评估

仅获准后手工替换占位符，执行一次。中断或报错即停止，保留现场，不删除标记，不重试。

```bash
"$py" -B work/evaluation/evaluate_once.py \
    --authorized-lock-sha256 '经人工核准的新锁摘要'
```

依次生成 started.json、predictions.csv、opening.json、pairs.csv、receipt.json。先持久化盲预测，再解析测试标签。只有成功生成回执后才执行下列分析。

```bash
.venv/bin/python -B work/evaluation/analyze.py
```

分析验证配对文件摘要，从保存的配对行生成 metrics.csv、bootstrap.csv、groups.csv、worst10.csv 和 summary.json。误差为预测减真值，区间采用种子 42 的 2,000 次逐行配对 Bootstrap 百分位数。测试结果不得反馈选模。新目录会产生含序列、标签和逐行预测的文件，请按授权保管。

## 结果核验和绘图

新实验完成分析后，可用 `.venv/bin/python -B work/audit/check.py` 对照原实验。原核验包含 M7 胜出、两档命中数、极端行计数和分组数等特定断言。两套绘图也检查 M7 与 M9 并列、M5 置换等条件。若新结果不同，保留结果并记录差异，勿改断言、回调参数或再开测试。

图 1 可离线打开 `work/nature/charts/fig01.html`，由原流程片段与相关样式独立封装。图 2–12 请先按许可安装 Noto Sans CJK Regular（原字形版本 2.004，例如 Linux 的 fonts-noto-cjk）。辅助脚本默认从 `/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc` 提取 SC 常规体，如位置不同，先设置环境变量 PHOPT_NOTO_TTC 指向该 TTC 的完整路径。若已经提供对应的 `work/report/sc.otf`，跳过第一条命令。

```bash
.venv/bin/python -B work/report/font.py
.venv/bin/python -B work/nature/charts/render.py
.venv/bin/python -B work/nature/charts/mobile/render.py
```

桌面版先写 checks.json，移动版据此核对来源和统计量。两目录各产出 fig02–fig12 的 SVG、PNG 及校验记录。字体和渲染环境可能影响布局。

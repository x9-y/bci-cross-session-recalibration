# BCI 跨 session 再校准（开源仓库草稿）

一个面向**头皮 EEG 运动想象 BCI 跨 session 漂移**的小型、可复现基准，并附带**有创 BCI 低标签再校准**的分析摘要。

**项目主页：** <https://x9-y.github.io/bci-cross-session-recalibration/>

**作者：** 熊柄棋（Bingqi Xiong），安乡县职业中专学校 · [GitHub](https://github.com/x9-y)

> 研究原型，不是医疗器械，也不是临床结论。官方 FALCON EvalAI minival 和 hidden test 分数已报告；见 `results/h1_official_metric/evalai_hidden_test.json`。

## 内容

- `bci_drift_pipeline/`：可安装的 EEG 跨 session 评估包
  - 加载/预处理五个公开运动想象数据集（四个 MOABB 数据集 + 通过 NEMAR 获取的 Kaya2018）；
  - 方法：CSP+LDA baseline、EA、RA-TS、CORAL；
  - 可选目标 session 校准（`csp_cal`、`ra_ts_cal`）；
  - 提供 CLI、CSV/JSON 输出和对比图。
- `experiments/h1/`：FALCON H1 分析脚本（数据不随仓库分发，需按 DUA 自行获取）。
- `experiments/eeg_label_efficiency.py`、`experiments/eeg_drift_vs_gain.py`：EEG 标签效率扫描和“漂移-校准收益”逐被试分析（原始四个数据集）。
- `bci_drift_pipeline/kaya_nemar.py`、`results/Kaya2018/`：第五个 EEG 数据集适配器与 5 名可跨 session 被试的结果。
- `submission/h1_fewshot/`：带逐 session 输出校准的流式 `BCIDecoder`、拟合/验证脚本和 Dockerfile（模型与校准文件不随仓库分发）。
- `results/`：五个数据集的逐被试结果，包含 Kaya2018（5 名可跨 session 被试）、BCI IV 2b（9 名被试）和 Zhou2016（4 名被试）。
- `docs/results-summary.md`：EEG 与有创 H1 结果摘要（英文）。
- `docs/technical-report-draft.md`：英文技术报告/预印本草稿（工作稿，未同行评审）。
- `docs/figures/`：草稿中使用的结果图。
- `docs/collaboration-brief-en.md`、`docs/collaboration-brief-zh.md`：合作 one-pager。
- `docs/data-and-ethics.md`：数据来源、许可与限制；`docs/h2-feasibility.md`：FALCON H2 数据/环境可行性说明（无 H2 解码结果）。
- `tests/`：基础单元/冒烟测试。

## 快速开始

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
bci-drift --list-datasets
```

或以模块方式运行：

```powershell
python -m bci_drift_pipeline --list-datasets
python -m bci_drift_pipeline --dataset BNCI2014_001 --subjects 1 `
  --methods baseline,ea,ra_ts,coral,csp_cal,ra_ts_cal --cal-fracs 0.10
```

第一次运行需要通过 MOABB/NEMAR 下载公开数据到 MNE 缓存。

## 主要 EEG 结果

跨 session 平均准确率：

| 数据集 | 同 session | baseline | EA | RA-TS | RA-TS + 10% 标签 |
|---|---:|---:|---:|---:|---:|
| BCI IV 2a（9 人，4 类） | 68.2% | 60.6% | 63.7% | 70.4% | **75.2%** |
| BNCI2015-001（12 人，2 类） | 81.4% | 75.6% | 78.8% | 81.6% | **83.4%** |
| BCI IV 2b（9 人，2 类） | 67.0% | 62.6% | 64.3% | 65.8% | **68.9%** |
| Zhou2016（4 人，3 类） | 80.0% | 67.2% | 75.2% | 79.3% | **82.0%** |
| Kaya2018（5 人，3 类，1 s trial） | 55.7% | 43.2% | 45.8% | 49.9% | **58.9%** |

详见 [docs/results-summary.md](docs/results-summary.md)。

标签效率扫描显示：原始四套 EEG 数据上，**只用 5% 的目标 session 标签即可达到 10% 标签的效果**；Kaya2018 作为第五个数据集只在默认 10% 标签预算下评测。详见 [docs/results-summary.md](docs/results-summary.md) 和 `results/eeg_label_efficiency/`。

## 有创 H1 摘要

- FALCON H1（draft；T5，176 units，7 维速度）：在官方风格 metric（完整 eval_mask、variance-weighted R²）下，零样本跨日 raw R² 为 −1.71，EA 可提到 −0.60；在全部 13 个 held-in session（156 个有序跨日对）上，只用 1/2/3/5 个目标 trial 的逐维输出仿射校准可把 raw 从约 −1.56 提到 +0.023/+0.051/+0.061/+0.067、EA 从 −0.58 提到 +0.017/+0.040/+0.050/+0.055（每个预算下 468/468 个 pair×seed 改善）。多 session 源模型上方向一致：leave-one-session-out 0.106 → 0.128/0.186、leave-one-date-out −0.011 → 0.114/0.167（1/5 个 trial）。只标 1 个 trial 时，按预测方差最大选择得到 R² 0.026（随机 0.018，oracle 0.048）。更严格的 held-out-calib 跨文件测试没有显示收益，隐藏测试仍是决定性的。
- 官方 FALCON local minival baseline（官方 sklearn sample decoder）：**Held In R² Mean = 0.1937 ± 0.0405**。
- **官方 EvalAI hidden test（2026-12-26）**：校准版 Held Out R² = **0.1266 ± 0.0251**，base 为 0.1261 ± 0.0221（差 +0.0005，基本持平）；两者 Held In R² 均为 0.1709。held-in 上的校准收益没有迁移到 hidden held-out。local minival 与 EvalAI 一致（0.193676 vs 0.193678）。结果见 `results/h1_official_metric/evalai_hidden_test.json`。
- 官方 hidden held-out 测试本地不可得；FALCON H1 数据有 Data Use Agreement，不能再分发。

有创 H1 的分析脚本已放在 [experiments/h1/](experiments/h1/)；FALCON 原始数据与特征缓存受 DUA 限制不随仓库分发。中文详细报告另行维护，主要结果见 [docs/results-summary.md](docs/results-summary.md)。

## 局限

- 研究代码，不可用于临床。
- 部分方法为 transductive（使用目标 session 无标签数据），不是“零目标数据”。
- EEG 结果为特定预处理 + 简单分类器下的结果，不是 SOTA 声明。
- H1 结果使用 draft 数据和线性模型，不是官方 leaderboard 结果。

## 许可与数据

- 代码：MIT License。
- 数据：不包含；EEG 数据仍遵循原数据许可；FALCON 数据遵循 DUA，不能再分发。

## 合作

我们正在寻找拥有**长期有创 BCI 数据**、且能提供临床/工程环境的合作者，欢迎阅读合作 brief 并联系。

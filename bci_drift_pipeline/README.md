# BCI 跨 session 解码漂移流水线

这是一个可复用的 CLI/模块，把前面的 BCI 跨日漂移实验整理成：
- 统一的 MOABB 数据加载与预处理；
- 统一的评价方法：baseline、EA、RA-TS、CORAL、目标 session 校准；
- 可复现的 CLI、CSV/JSON 输出与结果图。

## 支持的数据集

```powershell
python -m bci_drift_pipeline --list-datasets
```

当前内置：

| 名称 | 任务 | 被试 | 通道 | session | 机会水平 |
|---|---|---:|---:|---:|---:|
| `BNCI2014_001` | BCI IV 2a，4 类运动想象 | 9 | 22 EEG | 2 | 25% |
| `BNCI2015_001` | 2 类运动想象 | 12 | 13 EEG | 2–3 | 50% |
| `BNCI2014_004` | BCI IV 2b，2 类运动想象 | 9 | 3 EEG | 5 | 50% |
| `Zhou2016` | 3 类运动想象（左/右手、脚） | 4 | 14 EEG | 3 | 33% |

## 用法

在仓库根目录（本文件所在工作区）运行：

```powershell
& 'C:\Users\admin\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe' `
  -m bci_drift_pipeline `
  --dataset BNCI2014_001 `
  --subjects 1-9 `
  --methods baseline,ea,ra_ts,coral,csp_cal,ra_ts_cal `
  --cal-fracs 0.10 `
  --output-dir bci_drift_pipeline_runs
```

快速单被试试跑：

```powershell
& 'C:\Users\admin\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe' `
  -m bci_drift_pipeline `
  --dataset BNCI2014_001 --subjects 1 `
  --methods baseline,ra_ts,ra_ts_cal --cal-fracs 0.10
```

默认输出到 `bci_drift_runs/<dataset>/`：

- `results.csv`：逐被试准确率；
- `summary.json`：均值/标准差 + 配对检验 + 机会水平；
- `methods.png`：方法比较图。

## 方法说明

预处理：只取 EEG 通道、平均参考、8–30 Hz 带通、按数据集需要重采样到 250 Hz；cue 后 0.5–3.5 s 截取 epoch；使用 MOABB 事件标注。

- `baseline`：CSP + 收缩 LDA，source session 训练，target session 测试。
- `ea`：每个 session 用平均 trial 协方差白化（无标签），再做 CSP+LDA。
- `ra_ts`：每个 session 用 Riemannian mean 白化（无标签），拟合 Tangent Space，再做标准化 LDA。
- `coral`：CSP 特征上用目标特征的协方差做 CORAL 对齐（无标签），再训练 LDA。
- `csp_cal`：source + 目标 session 的一部分带标签 trials，重训 CSP+LDA。
- `ra_ts_cal`：RA-TS 特征 + 目标 session 的一部分带标签 trials，重训线性分类器；同时输出同测试集的 RA-TS 无标签参考（`ra_ts_same_test_*`）。

当前默认：对每个被试的所有有序 session 对取平均；`--pair-limit` 可限制数量（用于快速试验）。

## 作为模块使用

```python
from bci_drift_pipeline.datasets import get_spec
from bci_drift_pipeline.runner import run_experiment

df, summary, out_dir = run_experiment(
    dataset_name="BNCI2014_001",
    subjects=[1],
    methods=["baseline", "ra_ts", "ra_ts_cal"],
    cal_fracs=(0.10,),
    output_dir="bci_drift_pipeline_runs",
)
```

## 注意

- 这是头皮 EEG 研究/评测流水线，不是医疗设备或临床工具。
- 无标签方法使用目标 session 的无标签 trials，属于 transductive 对齐，不是“零目标数据”。
- 代码中内嵌了可复现实验，但结果依赖 MOABB/NEMAR 的版本与数据缓存。

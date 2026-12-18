"""Generate B's paper tables and result chapters from analysis CSV files.

All numbers in the generated markdown come from:
- results/analysis/performance_by_k.csv
- results/analysis/resources_summary.csv

Run from the project root. Outputs go to paper/ (never outputs/).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

DATASET = "california_housing"
METRICS = {
    "test_metrics_rmse": "RMSE",
    "test_metrics_mae": "MAE",
    "test_metrics_r2": "R²",
}
MODEL_LABELS = {
    "dummy": "Dummy",
    "hist_gradient_boosting": "HistGradientBoosting",
    "mlp": "MLP",
    "tabm": "TabM",
}
TABM_KS = (1, 4, 8, 16)


def _fmt(value: float, std: float | None = None, digits: int = 4) -> str:
    if pd.isna(value):
        return "—"
    if std is None or pd.isna(std):
        return f"{value:.{digits}f}"
    return f"{value:.{digits}f} ± {std:.{digits}f}"


def _fmt_delta(value: float, digits: int = 4) -> str:
    return f"{value:+.{digits}f}"


def _metric_row(
    performance: pd.DataFrame,
    model: str,
    k: int,
    metric: str,
) -> pd.Series:
    rows = performance[
        (performance["dataset"] == DATASET)
        & (performance["model"] == model)
        & (performance["k"] == k)
        & (performance["metric"] == metric)
    ]
    if len(rows) != 1:
        raise ValueError(f"Expected one row for {model=}, {k=}, {metric=}")
    return rows.iloc[0]


def _metric_value(performance: pd.DataFrame, model: str, k: int, metric: str) -> float:
    return float(_metric_row(performance, model, k, metric)["value_mean"])


def _metric_std(performance: pd.DataFrame, model: str, k: int, metric: str) -> float:
    return float(_metric_row(performance, model, k, metric)["value_std"])


def _resource_row(resources: pd.DataFrame, model: str, k: int) -> pd.Series:
    rows = resources[
        (resources["dataset"] == DATASET)
        & (resources["model"] == model)
        & (resources["k"] == k)
    ]
    if len(rows) != 1:
        raise ValueError(f"Expected one resource row for {model=}, {k=}")
    return rows.iloc[0]


def _housing_main_table(performance: pd.DataFrame) -> str:
    lines = [
        "| 模型 | k | RMSE | MAE | R² | 运行数 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    entries = [
        ("dummy", 1),
        ("hist_gradient_boosting", 1),
        ("mlp", 1),
        *(("tabm", k) for k in TABM_KS),
    ]
    for model, k in entries:
        cells = [
            MODEL_LABELS[model],
            str(k),
        ]
        for metric in METRICS:
            row = _metric_row(performance, model, k, metric)
            cells.append(_fmt(float(row["value_mean"]), float(row["value_std"])))
        rmse_row = _metric_row(performance, model, k, "test_metrics_rmse")
        cells.append(str(int(rmse_row["n_runs"])))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _housing_k_trend_table(performance: pd.DataFrame, resources: pd.DataFrame) -> str:
    rmse_k1 = _metric_value(performance, "tabm", 1, "test_metrics_rmse")
    lines = [
        "| k | RMSE | ΔRMSE vs k=1 | Δ% vs k=1 | MAE | R² | 训练秒 | 参数量 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k in TABM_KS:
        rmse = _metric_value(performance, "tabm", k, "test_metrics_rmse")
        delta = rmse - rmse_k1
        pct = delta / rmse_k1 * 100
        mae = _metric_value(performance, "tabm", k, "test_metrics_mae")
        r2 = _metric_value(performance, "tabm", k, "test_metrics_r2")
        resource = _resource_row(resources, "tabm", k)
        lines.append(
            "| "
            + " | ".join(
                [
                    str(k),
                    _fmt(
                        rmse, _metric_std(performance, "tabm", k, "test_metrics_rmse")
                    ),
                    _fmt_delta(delta),
                    f"{pct:+.2f}%",
                    _fmt(mae),
                    _fmt(r2),
                    _fmt(float(resource["training_seconds_mean"]), digits=2),
                    f"{int(resource['parameter_count_mean']):,}",
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def _housing_efficiency_table(resources: pd.DataFrame) -> str:
    lines = [
        "| 模型 | k | 训练秒 | 推理秒 | 参数量 | 峰值 Python 内存 (MiB) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    entries = [
        ("dummy", 1),
        ("hist_gradient_boosting", 1),
        ("mlp", 1),
        *(("tabm", k) for k in TABM_KS),
    ]
    for model, k in entries:
        row = _resource_row(resources, model, k)
        memory_mib = float(row["peak_python_memory_bytes_mean"]) / (1024**2)
        lines.append(
            "| "
            + " | ".join(
                [
                    MODEL_LABELS[model],
                    str(k),
                    _fmt(float(row["training_seconds_mean"]), digits=2),
                    _fmt(float(row["inference_seconds_mean"]), digits=4),
                    f"{int(row['parameter_count_mean']):,}",
                    f"{memory_mib:.3f}",
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def _data_status_table(performance: pd.DataFrame) -> str:
    run_ids: dict[str, set[str]] = {}
    for row in performance.itertuples():
        run_ids.setdefault(str(row.dataset), set()).update(str(row.run_ids).split(","))
    lines = ["| 数据集 | 已汇总运行数 |", "|---|---:|"]
    for dataset in sorted(run_ids):
        lines.append(f"| {dataset} | {len(run_ids[dataset])} |")
    lines.append(f"| 合计 | {sum(len(values) for values in run_ids.values())} |")
    return "\n".join(lines)


def _hypotheses_table(performance: pd.DataFrame, resources: pd.DataFrame) -> str:
    rmse = {
        k: _metric_value(performance, "tabm", k, "test_metrics_rmse") for k in TABM_KS
    }
    train = {
        k: float(_resource_row(resources, "tabm", k)["training_seconds_mean"])
        for k in TABM_KS
    }
    inference = {
        k: float(_resource_row(resources, "tabm", k)["inference_seconds_mean"])
        for k in TABM_KS
    }
    parameters = {
        k: float(_resource_row(resources, "tabm", k)["parameter_count_mean"])
        for k in TABM_KS
    }
    h1_gain = rmse[1] - rmse[8]
    h1_pct = h1_gain / rmse[1] * 100
    return "\n".join(
        [
            "| 假设 | 证据 | 结论 |",
            "|---|---|---|",
            (
                "| H1：增大 k 改善回归性能 | "
                f"RMSE 从 k=1 的 {rmse[1]:.4f} 降至 k=8 的 {rmse[8]:.4f}，"
                f"改善 {h1_gain:.4f}（{h1_pct:.2f}%） | 有支持，但幅度有限 |"
            ),
            (
                "| H2：收益随 k 递减 | "
                f"k=1→4 改善 {rmse[1] - rmse[4]:.4f}，"
                f"k=4→8 改善 {rmse[4] - rmse[8]:.4f}，"
                f"k=8→16 变化 {rmse[16] - rmse[8]:+.4f} | 有支持，k=16 已无稳定收益 |"
            ),
            (
                "| H3：集成成本增长快于收益 | "
                f"训练时间 k=16/k=1 = {train[16] / train[1]:.2f}×，"
                f"推理时间 = {inference[16] / inference[1]:.2f}×，"
                f"参数量 = {parameters[16] / parameters[1]:.2f}× | 有支持 |"
            ),
        ]
    )


def _regression_chapter(performance: pd.DataFrame, resources: pd.DataFrame) -> str:
    rmse = {
        k: _metric_value(performance, "tabm", k, "test_metrics_rmse") for k in TABM_KS
    }
    mae = {
        k: _metric_value(performance, "tabm", k, "test_metrics_mae") for k in TABM_KS
    }
    r2 = {k: _metric_value(performance, "tabm", k, "test_metrics_r2") for k in TABM_KS}
    std = {k: _metric_std(performance, "tabm", k, "test_metrics_rmse") for k in TABM_KS}
    dummy = _metric_value(performance, "dummy", 1, "test_metrics_rmse")
    hgb = _metric_value(performance, "hist_gradient_boosting", 1, "test_metrics_rmse")
    mlp = _metric_value(performance, "mlp", 1, "test_metrics_rmse")
    best_k = min(TABM_KS, key=lambda k: rmse[k])
    best_rmse = rmse[best_k]
    k1_to_k8 = rmse[1] - rmse[8]
    k1_to_k8_pct = k1_to_k8 / rmse[1] * 100
    k8_to_k16 = rmse[16] - rmse[8]
    k8_to_k16_pct = k8_to_k16 / rmse[8] * 100
    mlp_gain = mlp - rmse[1]
    mlp_gain_pct = mlp_gain / mlp * 100
    hgb_gap = best_rmse - hgb
    hgb_gap_pct = hgb_gap / hgb * 100
    mlp_mae = _metric_value(performance, "mlp", 1, "test_metrics_mae")
    mlp_r2 = _metric_value(performance, "mlp", 1, "test_metrics_r2")
    dummy_gain = dummy - rmse[1]
    dummy_gain_pct = dummy_gain / dummy * 100
    return f"""# 回归结果（California Housing）

> 本文件由 `scripts/generate_paper_tables.py` 根据
> `results/analysis/performance_by_k.csv` 与
> `results/analysis/resources_summary.csv` 自动生成。
> 数值不要手工抄写；重跑脚本即可更新。每个均值对应 `results/runs/` 中
> 五个训练种子 42、52、62、72、82 的成功运行，`run_ids` 保留在 CSV 中。

## 主表

{_housing_main_table(performance)}

表 1：California Housing 测试集指标，格式为均值 ± 标准差。Dummy 只运行一次。

## k 趋势

{_housing_k_trend_table(performance, resources)}

表 2：TabM 随 k 的回归指标与训练开销。ΔRMSE 为相对 k=1 的变化，负值表示改善。

TabM 的 RMSE 从 k=1 的 {rmse[1]:.4f} 降至 k=8 的 {rmse[8]:.4f}，
绝对改善 {k1_to_k8:.4f}（{k1_to_k8_pct:.2f}%）；MAE 从 {mae[1]:.4f} 降至
{mae[8]:.4f}，R² 从 {r2[1]:.4f} 升至 {r2[8]:.4f}。k=8 是本次实验的
最佳 TabM 配置，但 k=16 的 RMSE 为 {rmse[16]:.4f}，比 k=8
变化 {k8_to_k16:+.4f}（{k8_to_k16_pct:+.2f}%），没有继续改善。

## 与 Dummy、MLP、HistGradientBoosting 的比较

- 相对 Dummy 的 RMSE {dummy:.4f}，TabM k=1 改善 {dummy_gain:.4f}
  （{dummy_gain_pct:.2f}%）。
- TabM k=1 的 RMSE {rmse[1]:.4f} 优于 MLP 的 {mlp:.4f}，改善
  {mlp_gain:.4f}（{mlp_gain_pct:.2f}%）。这说明在相近的神经网络接口下，
  TabM 的共享参数集成在 k=1 时已有优势，但该比较仍混合了架构差异。
- HistGradientBoosting 的 RMSE {hgb:.4f} 仍优于最佳 TabM 的 {best_rmse:.4f}；
  TabM 落后 {hgb_gap:.4f}（{hgb_gap_pct:.2f}%）。因此本次实验没有证明
  神经网络在 California Housing 上超过强树模型。
- 最佳 TabM 为 k={best_k}，其 RMSE 为 {best_rmse:.4f}。

## k=1 对比

k=1 时 TabM 与普通 MLP 都是单输出神经网络，但实现不同：MLP 是
`CourseMLP`（128 隐单元、ReLU、dropout 0.1），TabM 是共享参数的
BatchEnsemble 风格结构。表 1 中 TabM k=1 的 RMSE/MAE/R² 分别为
{rmse[1]:.4f}/{mae[1]:.4f}/{r2[1]:.4f}，MLP 为
{mlp:.4f}/{mlp_mae:.4f}/{mlp_r2:.4f}。因此本数据上 TabM k=1 优于
本项目的 MLP 基线，但不能把差异全部归因于成员数。

## 负结果与不确定性

- k=8 到 k=16 的 RMSE 变化 {k8_to_k16:+.4f}，小于两组五个种子的标准差
  （k=8 为 {std[8]:.4f}，k=16 为 {std[16]:.4f}），不能认为 k=16 更差或更好；
  更合理的结论是“超过 k=8 后没有稳定收益”。
- 所有神经网络模型都不如 HistGradientBoosting；TabM 的集成收益不足以弥补
  与强树模型的差距。
- 残差 vs 预测值、高误差样本、目标上限 5.00001 和异方差分析需要
  `results/runs/california_housing_*/predictions.npz`；当前仓库只有
  `result.json`，因此这些分析在 `paper/efficiency-limitations.md` 中留作
  阻塞项，未编造数值。

## Covertype 占位

Covertype 的正式结果尚未交付，本文暂不填写 Covertype 主表、分类
错误分析或跨数据集结论。待 A 提供结果后，使用同一套
`scripts/aggregate_summary.py` / `scripts/plot_analysis.py` 重新生成。
"""


def _efficiency_chapter(performance: pd.DataFrame, resources: pd.DataFrame) -> str:
    rmse = {
        k: _metric_value(performance, "tabm", k, "test_metrics_rmse") for k in TABM_KS
    }
    train = {
        k: float(_resource_row(resources, "tabm", k)["training_seconds_mean"])
        for k in TABM_KS
    }
    inference = {
        k: float(_resource_row(resources, "tabm", k)["inference_seconds_mean"])
        for k in TABM_KS
    }
    parameters = {
        k: float(_resource_row(resources, "tabm", k)["parameter_count_mean"])
        for k in TABM_KS
    }
    memory = {
        k: float(_resource_row(resources, "tabm", k)["peak_python_memory_bytes_mean"])
        for k in TABM_KS
    }
    hgb_train = float(
        _resource_row(resources, "hist_gradient_boosting", 1)["training_seconds_mean"]
    )
    mlp_train = float(_resource_row(resources, "mlp", 1)["training_seconds_mean"])
    marginal = {
        (1, 4): (train[4] - train[1]) / 3,
        (4, 8): (train[8] - train[4]) / 4,
        (8, 16): (train[16] - train[8]) / 8,
    }
    return f"""# 效率与局限

> 本文件由 `scripts/generate_paper_tables.py` 根据
> `results/analysis/resources_summary.csv` 与
> `results/analysis/performance_by_k.csv` 自动生成。
> 所有结果均为 California Housing、CPU 环境下的五种子均值；硬件为
> i7-12700H CPU（见 README）。

## 假设定义

- H1：在共享参数架构下，增大成员数 k 能改善回归性能。
- H2：随着 k 增大，性能收益递减。
- H3：训练/推理成本随 k 增长快于性能收益，存在实际可接受的 k 区间。

## 资源汇总

{_housing_efficiency_table(resources)}

表 3：效率指标。峰值内存来自 `peak_python_memory_bytes`，只统计 Python
分配器追踪的内存，不等同于进程 RSS 或 GPU 显存。

## 成本分析

- TabM k=1 的训练时间为 {train[1]:.2f} 秒，k=16 为 {train[16]:.2f} 秒，
  增加 {train[16] / train[1]:.2f} 倍；推理时间从 {inference[1]:.4f} 秒升至
  {inference[16]:.4f} 秒（{inference[16] / inference[1]:.2f} 倍）。
- 参数量从 {int(parameters[1]):,} 增至 {int(parameters[16]):,}，仅
  {parameters[16] / parameters[1]:.2f} 倍，说明 TabM 的共享参数设计确实
  降低了参数成本；但训练时间并未同比例下降。
- 边际训练成本约为：k=1→4 每个新增成员 {marginal[(1, 4)]:.2f} 秒，
  k=4→8 {marginal[(4, 8)]:.2f} 秒，k=8→16 {marginal[(8, 16)]:.2f} 秒。
  该数值受早停轮数和 CPU 波动影响，只用于量级比较。
- 与基线相比，TabM k=1 训练时间 {train[1]:.2f} 秒，是
  HistGradientBoosting 的 {train[1] / hgb_train:.1f} 倍、MLP 的
  {train[1] / mlp_train:.1f} 倍；最佳 TabM k=8 的训练时间为
  {train[8]:.2f} 秒。
- 峰值 Python 内存在各 k 之间约为 {min(memory.values()) / (1024**2):.3f}–
  {max(memory.values()) / (1024**2):.3f} MiB，没有明显增长，但该指标
  不足以评估完整内存占用。

## H1/H2/H3 回答

{_hypotheses_table(performance, resources)}

- **H1**：有支持但幅度有限。k=1→8 的 RMSE 改善
  {rmse[1] - rmse[8]:.4f}（{(rmse[1] - rmse[8]) / rmse[1] * 100:.2f}%），
  不如 HistGradientBoosting 与最佳 TabM 的差距大。
- **H2**：有支持。k=8→16 的 RMSE 变化 {rmse[16] - rmse[8]:+.4f}，
  落在种子波动范围内，说明收益已饱和。
- **H3**：有支持。k=16 相对 k=1 训练时间 {train[16] / train[1]:.2f} 倍、
  推理时间 {inference[16] / inference[1]:.2f} 倍，而 RMSE 仅改善
  {(rmse[1] - rmse[16]) / rmse[1] * 100:.2f}%。若追求性价比，k=4 或
  k=8 比 k=16 更合理；若追求绝对精度，强树模型仍更优。

## 局限

- 当前只覆盖 Adult 与 California Housing；Covertype 尚未交付，不能给出
  三数据集完整结论。已汇总运行数见 `paper/tables/data_status.md`。
- 仅使用 i7-12700H CPU，未测 GPU；训练时间受早停轮数、后台负载和
  Python 解释器影响，不能直接外推到其他硬件。
- `peak_python_memory_bytes` 只记录 Python 分配器追踪的内存，不含
  解释器、库和系统缓存，不能作为完整内存结论。
- 未进行系统超参数搜索；MLP 和 TabM 使用固定的小型课程配置，树模型
  也使用默认参数，模型间比较存在调参预算不一致的风险。
- 五个种子只给出均值和标准差，未做正式显著性检验；k 之间的微小差异
  应谨慎解释。
- 测试集只在最终配置评估，但本项目仍属于课程复现，不构成生产环境
  性能承诺。

## 伦理与使用边界

数据来自公开的 UCI Adult、StatLib California Housing 和 scikit-learn
Covertype；California Housing 涉及社会经济属性，模型预测不应被用于
真实的信贷、租房、保险定价或其他高风险决策。仓库不包含个人身份信息，
也不应把本项目的 RMSE 排名当作公平性或因果结论。

## 成员裁剪与残差分析：阻塞项

以下分析需要 `results/runs/california_housing_*/predictions.npz` 中的
`member_outputs` 与测试集预测，但当前仓库只有 `result.json`，没有
`predictions.npz` / `member_outputs.npz`：

- 成员多样性、成员误差相关矩阵、集成 vs 最优单成员、k=16 随机裁剪到
  k=4/8 的曲线：由 `scripts/member_diversity_pruning.py` 生成，暂未运行。
- 残差 vs 预测值、高误差样本 CSV、目标上限 5.00001、异方差和高房价
  样本分析：由 `scripts/regression_error_analysis.py` 生成，暂未运行。

阻塞解除后执行：

```bash
python scripts/regression_error_analysis.py --predictions-root results/runs
python scripts/member_diversity_pruning.py --predictions-root results/runs
```

两脚本均使用保存的测试集预测；成员随机裁剪不使用验证集选择，结论仅作
描述性分析。在预测文件补齐前，本文不填写相关数值。
"""


def generate(analysis_dir: Path, paper_dir: Path) -> list[Path]:
    performance = pd.read_csv(analysis_dir / "performance_by_k.csv")
    resources = pd.read_csv(analysis_dir / "resources_summary.csv")
    paper_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = paper_dir / "tables"
    tables_dir.mkdir(exist_ok=True)
    tables = {
        "housing_main": _housing_main_table(performance),
        "housing_k_trend": _housing_k_trend_table(performance, resources),
        "housing_efficiency": _housing_efficiency_table(resources),
        "hypotheses": _hypotheses_table(performance, resources),
        "data_status": _data_status_table(performance),
    }
    outputs: list[Path] = []
    for name, content in tables.items():
        path = tables_dir / f"{name}.md"
        path.write_text(content + "\n", encoding="utf-8")
        outputs.append(path)
    regression_path = paper_dir / "regression-results.md"
    regression_path.write_text(
        _regression_chapter(performance, resources), encoding="utf-8"
    )
    outputs.append(regression_path)
    efficiency_path = paper_dir / "efficiency-limitations.md"
    efficiency_path.write_text(
        _efficiency_chapter(performance, resources), encoding="utf-8"
    )
    outputs.append(efficiency_path)
    return outputs


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate B paper tables/chapters from results/analysis CSVs."
    )
    parser.add_argument(
        "--analysis",
        type=Path,
        default=Path("results/analysis"),
        help="Directory containing performance_by_k.csv and resources_summary.csv.",
    )
    parser.add_argument(
        "--paper",
        type=Path,
        default=Path("paper"),
        help="Paper output directory.",
    )
    return parser


def main() -> None:
    args = _parser().parse_args()
    for path in generate(args.analysis, args.paper):
        print(path)


if __name__ == "__main__":
    main()

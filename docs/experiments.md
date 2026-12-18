# 实验设置与结果说明

## 固定实验设置

- 数据集：Adult（二分类，A）、Covertype（七分类，A）、California Housing（回归，B）。
- 模型：Dummy、HistGradientBoosting、MLP、TabM。
- 训练种子：42、52、62、72、82；TabM 成员数 `k`：1、4、8、16。
- 固定划分：60% 训练、20% 验证、20% 测试；分类任务分层抽样；预处理只在训练集拟合。
- 神经网络：AdamW，学习率 0.002，批大小 256，最多 50 轮，验证损失或 RMSE 连续 8 轮无改善早停。
- 分类指标：ROC-AUC、macro-F1、log loss；回归指标：RMSE、MAE、R²。
- 分类集成先对每个成员计算类别概率，再在成员维度平均；回归直接在成员维度平均预测值。

## 配置文件字段

`configs/default.yaml` 与 `configs/smoke.yaml` 使用相对路径，字段包含：

| 字段 | 含义 | 对应训练入口 |
|---|---|---|
| `dataset` | 数据集名称 | `ExperimentConfig.dataset` |
| `model` | `dummy`、`hist_gradient_boosting`、`mlp`、`tabm` | `ExperimentConfig.model` |
| `seed` | 随机种子 | `ExperimentConfig.seed` |
| `k` | TabM 成员数 | `ExperimentConfig.k` |
| `batch_size` | 批大小 | `ExperimentConfig.batch_size` |
| `max_epochs` | 最大训练轮数 | `ExperimentConfig.max_epochs` |
| `patience` | 早停耐心值 | `ExperimentConfig.patience` |
| `lr` | 学习率 | `ExperimentConfig.learning_rate` |
| `device` | `auto`、`cpu` 或 `cuda` | `ExperimentConfig.device` |
| `data_dir` | 数据缓存目录，默认 `./data/cache` | 环境变量 `TABM_DATA_HOME` |
| `output_dir` | 结果输出目录 | 显式参数或 handoff 输出根 |

`configs/smoke.yaml` 另含 `max_samples: 512`，用于缩小数据量做快速检查。

## `result.json` 字段

每次成功运行在 `results/runs/<run_id>/result.json` 保存以下字段：

- 运行标识：`dataset`、`model`、`seed`、`k`、`status`、`error_message`、`task`。
- 配置快照：`batch_size`、`max_epochs`、`patience`、`learning_rate`、`max_samples`、`device`、`device_used`。
- 数据规模：`n_train`、`n_validation`、`n_test`、`n_features_after_preprocessing`、`epochs_run`。
- 可追溯信息：`split_identifier`、`git_commit`。
- 效率：`training_seconds`、`inference_seconds`、`parameter_count`、`peak_python_memory_bytes`。
- 指标：`validation_metrics`、`test_metrics`，分类包含 `roc_auc`、`macro_f1`、`log_loss`，回归包含 `rmse`、`mae`、`r2`。

环境元数据由 `scripts/enrich_env_metadata.py` 后处理补充，不写入训练源码，也不覆盖原始结果。

## 主表数值与原始 run 的对应关系

主表中的每个数值都是 `results/runs/` 下对应五个种子运行 `result.json` 的算术平均：

- Adult 的 ROC-AUC 主表单元格：读取 `results/runs/adult_<model>_k<k>_seed<seed>/result.json` 的 `test_metrics.roc_auc`，对 `seed ∈ {42,52,62,72,82}` 求均值，例如 `tabm`、`k=4` 对应五个 `adult_tabm_k4_seed*/result.json`。
- California Housing 的 RMSE 主表单元格：读取 `results/runs/california_housing_<model>_k<k>_seed<seed>/result.json` 的 `test_metrics.rmse`，对五个种子求均值。
- 常数基线只运行一次（`seed=42`），主表直接取其 `test_metrics.*`。
- `results/adult-summary/verified.csv`、`results/housing-summary/verified.csv` 和汇总脚本输出均保留 `run_id` 或 `source_file` 以便回溯。

当前 `results/runs/` 有 62 组成功记录：Adult 31 组、California Housing 31 组；Covertype 尚缺 31 组，因此最终跨数据集主表与 `handoff.py report` 需等 A 交付后完成。

## 已知风险：`training.py:_split` 与 `splits.py` 未统一

`src/tabm_course/training.py` 当前使用 `sklearn.model_selection.train_test_split` 完成 60/20/20 划分，并通过 `split_identifier`（训练、验证、测试索引拼接后的 SHA-256）记录结果；而 `src/tabm_course/splits.py` 提供了 `make_split_indices` 接口。训练器尚未调用该接口，两个实现获得的索引顺序或划分方式可能不一致。本次 P1 不修改 `src/`，仅记录该风险；后续需要与 A 确认唯一划分接口和 split identifier 后再决定是否在冻结前统一。

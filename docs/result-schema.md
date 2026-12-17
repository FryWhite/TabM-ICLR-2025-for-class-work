# 结果字段契约

## 原始运行目录

每个正式或练习运行位于 `<output_root>/<dataset>_<model>_k<k>_seed<seed>/`，至少包含：

- `result.json`：逐次运行的配置、指标与效率字段。
- `predictions.npz`：测试集标签、索引、集成预测；神经网络运行还包含 `member_outputs`。
- `complete.json`：正式 handoff 运行完成标记，包含配置和源码摘要。
- `best_model.pt`：神经网络运行保存的最优检查点（不提交 Git）。

## `result.json` 必备字段

| 字段 | 类型 | 说明 |
|---|---|---|
| `dataset` | string | `adult`、`covertype`、`california_housing` |
| `model` | string | `dummy`、`hist_gradient_boosting`、`mlp`、`tabm` |
| `seed` | int | 训练种子 |
| `k` | int | 成员数；非 TabM 模型写作 1 |
| `batch_size` | int | 批大小 |
| `max_epochs` | int | 最大轮数 |
| `patience` | int | 早停耐心值 |
| `learning_rate` | float | 学习率 |
| `max_samples` | int/null | 调试采样上限；正式运行为 `null` |
| `device` | string | 请求设备 |
| `device_used` | string | 实际设备 |
| `task` | string | `classification` 或 `regression` |
| `split_identifier` | string | 划分索引摘要 |
| `git_commit` | string | 运行时代码提交 |
| `n_train` / `n_validation` / `n_test` | int | 样本数 |
| `n_features_after_preprocessing` | int | 预处理后特征数 |
| `epochs_run` | int | 实际训练轮数 |
| `training_seconds` | float | 训练耗时 |
| `inference_seconds` | float | 测试推理耗时 |
| `parameter_count` | int | 参数量 |
| `peak_python_memory_bytes` | int | Python 追踪的峰值内存 |
| `validation_metrics` | object | 验证集指标 |
| `test_metrics` | object | 测试集指标 |
| `status` | string | 成功为 `success` |
| `error_message` | string/null | 失败信息 |

## 汇总输出契约

- `scripts/aggregate_summary.py` 默认读取 `results/runs`，默认写入 `results/review`；可通过 `--results`、`--output` 指定相对路径。
- 逐运行明细 `all_runs.csv` 必须包含 `run_id` 和 `source_file`，用于回溯原始 `result.json`。
- `summary.csv`、`main_table.csv`、`performance_by_k.csv`、`time_by_k.csv`、`resources_by_k.csv` 只由成功运行聚合，禁止手工填数。
- 每个图表对应一个 CSV 数据表，图与表写入同一输出目录。

## 环境元数据

`scripts/enrich_env_metadata.py` 读取原始 `result.json`，在独立输出目录生成增强副本与 `environment_summary.json`，记录 Python、平台和主要依赖版本、CUDA 可用性等环境信息。该脚本不修改 `src/`，不覆盖原始 `result.json`，输出默认写入 `results/enriched` 或 `--output` 指定目录。

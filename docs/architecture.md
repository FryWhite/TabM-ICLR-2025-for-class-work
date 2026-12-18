# 代码架构与边界

## 目录职责

- `src/tabm_course/`：冻结的训练、数据、划分、度量、集成和 handoff 源码。课程红线要求不修改其中任何 `.py` 文件；模型入口、结果字段和划分逻辑的变更必须先由双方确认，不能在本次分析阶段直接改。
- `scripts/`：后处理、核验、汇总和环境元数据补全脚本。只读取原始结果并写入 `results/` 或显式指定的输出目录，不写 `outputs/`，不修改 `src/`。
- `configs/`：可复现实验配置样例。配置中的 `lr` 对应 `ExperimentConfig.learning_rate`，`data_dir` 默认 `./data/cache`，与 `TABM_DATA_HOME=./data/cache` 对应。
- `tests/`：单元测试与最小端到端测试。测试使用合成小数据，不依赖下载课程数据集。
- `results/`：已发布的逐运行结果与汇总表、图。`results/runs/<run_id>/result.json` 是汇总的唯一数值来源，汇总脚本不得手工填写均值。
- `docs/`：实验契约、结果字段、协作与历史遗留说明。
- `paper/`：论文和答辩稿骨架；P1 仅保留占位、方法和实验设置草稿。

## 数据流

1. `src/tabm_course/datasets.py` 读取或下载数据，缓存目录由环境变量 `TABM_DATA_HOME` 控制，推荐相对路径 `./data/cache`。
2. `src/tabm_course/training.py` 负责划分、仅训练集拟合的预处理、训练、早停、推理与 `result.json` / `predictions.npz` 写入。
3. `src/tabm_course/handoff.py` 负责正式运行、`complete.json` 标记和完成度检查。
4. `scripts/aggregate_summary.py` 与 `scripts/efficiency_summary.py` 只读原始 `result.json`，生成主表、均值/标准差、性能-k、时间-k、参数量和峰值内存汇总及图。
5. `scripts/enrich_env_metadata.py` 只读原始结果，在独立输出目录生成附带环境元数据的副本，不回写原始 `result.json`。

## 历史遗留与注意事项

- `src/tabm_course/datasets.py` 中仍存在旧默认路径 `D:/DeepLearningTools/datasets`。本次不改 `src/`，运行时请显式设置 `TABM_DATA_HOME=./data/cache`（Linux/macOS 下 handoff 已默认使用 `cache`，Windows 本地需自行设置）。
- `scripts/Start-TaskEnvironment.ps1` 原先硬编码 `D:\DeepLearningTools` 并引用不存在的 `scripts\Install-Miniconda.ps1`。现已改为默认项目内相对目录 `.tools/Miniconda3`，可通过环境变量 `DL_TOOLS_HOME` 覆盖；脚本仅检查已安装的 Miniconda，不再引用缺失的安装脚本。
- `scripts/housing_batch.py` 的数据目录改为相对路径 `./data/cache/statlib`，不再硬编码 D 盘绝对路径。
- `src/tabm_course/training.py` 的 `_split` 尚未调用 `src/tabm_course/splits.py` 的 `make_split_indices`，详见 `docs/experiments.md` 中的划分风险说明。

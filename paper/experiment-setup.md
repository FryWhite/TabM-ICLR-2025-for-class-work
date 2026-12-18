# 实验设置

## 数据

| 数据集 | 任务 | 来源 | 目标/标签 |
|---|---|---|---|
| Adult | 二分类 | UCI Adult（`adult.zip`） | 收入是否超过 50K |
| Covertype | 七分类 | scikit-learn `fetch_covtype` | 森林覆盖类型 |
| California Housing | 回归 | scikit-learn `fetch_california_housing` | 房价中位数（单位：10 万美元） |

Adult 与 Covertype 使用分层抽样划分；California Housing 使用普通随机划分。
数据缓存位置由 `TABM_DATA_HOME` 控制，默认 `D:/DeepLearningTools/datasets`。
本项目不把数据缓存、`outputs/` 或 `results/runs/` 中的大文件提交到 git。

## 划分与预处理

- 固定划分种子 42，按 60%/20%/20% 分为训练、验证、测试。
- 实现上先做 80%/20% 的 train+validation/test 划分，再对 train+validation
  做 75%/25% 划分，得到最终 60%/20%/20%；分类任务在两次划分中均分层。
- 预处理只在训练集拟合：数值列使用中位数填补 + 标准化，类别列使用众数填补 +
  one-hot 编码（未知类别忽略）；验证集和测试集只做 transform。
- `result.json` 保存 `n_train`、`n_validation`、`n_test`、
  `n_features_after_preprocessing` 和 `split_identifier`。后者是训练、验证、
  测试索引拼接后的 SHA-256，便于核对划分是否一致。

**已知风险**：`src/tabm_course/training.py:_split` 当前调用
`sklearn.model_selection.train_test_split`，而 `src/tabm_course/splits.py`
另有 `make_split_indices` 接口，训练器尚未使用后者。两种实现可能产生不同
索引顺序或划分细节。本阶段不修改冻结源码，只记录该风险；最终提交前需与 A
确认唯一划分接口和 `split_identifier` 的语义。

## 模型与训练

| 模型 | 配置 |
|---|---|
| Dummy | 分类先验分布；回归训练集均值；只运行种子 42 |
| HistGradientBoosting | scikit-learn 默认参数；`random_state` 与训练种子一致 |
| MLP | `CourseMLP`：128 隐单元、ReLU、dropout 0.1、单成员输出 |
| TabM | `TabM.make`，默认 3 blocks、宽度 512、ReLU、dropout 0.1；`k=1/4/8/16` |

- 训练种子：42、52、62、72、82；每个主表数值为五个种子的均值与标准差。
- 神经网络：AdamW，学习率 0.002，批大小 256，最多 50 轮；分类监控验证
  log loss，回归监控验证 RMSE，连续 8 轮无改善早停，并恢复最佳 checkpoint。
- 所有神经网络实验在 i7-12700H CPU 上运行，未使用 GPU；正式 Covertype
  计划在 Linux CUDA 环境运行。
- 未进行系统超参数搜索。MLP、TabM 和树模型均使用固定的课程配置，因此模型
  间比较存在调参预算不一致的风险。
- 测试集只在最佳验证 checkpoint 上评估一次，不用于选择模型或 `k`。

## 指标与聚合

- 分类：ROC-AUC、macro-F1、log loss；二分类 ROC-AUC 使用正类概率，多分类
  使用 one-vs-rest、macro 平均。
- 回归：RMSE、MAE、R²。
- 效率：训练秒、推理秒、参数量、Python 峰值内存；时间由
  `time.perf_counter()` 记录，内存由 `tracemalloc` 记录。
- 汇总脚本读取 `results/runs/<run_id>/result.json`，按数据集、模型和 `k`
  对五个种子求均值/标准差，并保留 `run_ids` 以便回溯。
- 主表数值不手工抄写；回归与效率章节由
  `scripts/generate_paper_tables.py` 从 `results/analysis/*.csv` 生成。

## 当前结果状态与可追溯性

当前已汇总运行数由脚本生成到
[`paper/tables/data_status.md`](tables/data_status.md)。Adult 与 California
Housing 的主表已可生成；Covertype 正式结果待 A 交付，因此本阶段不填写
Covertype 主表或跨数据集结论。

每次运行目录包含：

- `result.json`：配置快照、指标、资源、`split_identifier`、`git_commit`。
- `complete.json`：运行完成标记与源码摘要。
- `best_model.pt`：神经网络最佳 checkpoint。
- 训练源码按设计还会写出 `predictions.npz`（测试标签、测试索引、集成预测，
  TabM/MLP 另含 `member_outputs`），但当前发布的结果记录只有
  `result.json`/`complete.json`，没有 `predictions.npz`。因此残差图和成员
  裁剪分析被阻塞，详见 `paper/efficiency-limitations.md`。

## 复现与检查

在项目根目录运行：

```bash
python -m tabm_course.cli smoke
python -m tabm_course.cli aggregate --results results/runs --output outputs/review
python scripts/plot_analysis.py
python scripts/generate_paper_tables.py
ruff check .
ruff format --check .
python -m pytest -q
```

正式训练命令见 `README.md`；本阶段不重跑正式实验，也不修改
`src/tabm_course/` 下的冻结源码。

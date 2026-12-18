# 效率与局限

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

| 模型 | k | 训练秒 | 推理秒 | 参数量 | 峰值 Python 内存 (MiB) |
|---|---:|---:|---:|---:|---:|
| Dummy | 1 | 0.00 | 0.0000 | 0 | 0.097 |
| HistGradientBoosting | 1 | 0.98 | 0.0230 | 0 | 3.553 |
| MLP | 1 | 23.71 | 0.0575 | 1,281 | 10.850 |
| TabM | 1 | 70.41 | 0.0948 | 533,001 | 0.877 |
| TabM | 4 | 81.86 | 0.1559 | 546,852 | 0.871 |
| TabM | 8 | 140.35 | 0.2883 | 565,320 | 0.879 |
| TabM | 16 | 243.41 | 0.4706 | 602,256 | 0.877 |

表 3：效率指标。峰值内存来自 `peak_python_memory_bytes`，只统计 Python
分配器追踪的内存，不等同于进程 RSS 或 GPU 显存。

## 成本分析

- TabM k=1 的训练时间为 70.41 秒，k=16 为 243.41 秒，
  增加 3.46 倍；推理时间从 0.0948 秒升至
  0.4706 秒（4.97 倍）。
- 参数量从 533,001 增至 602,256，仅
  1.13 倍，说明 TabM 的共享参数设计确实
  降低了参数成本；但训练时间并未同比例下降。
- 边际训练成本约为：k=1→4 每个新增成员 3.82 秒，
  k=4→8 14.62 秒，k=8→16 12.88 秒。
  该数值受早停轮数和 CPU 波动影响，只用于量级比较。
- 与基线相比，TabM k=1 训练时间 70.41 秒，是
  HistGradientBoosting 的 72.0 倍、MLP 的
  3.0 倍；最佳 TabM k=8 的训练时间为
  140.35 秒。
- 峰值 Python 内存在各 k 之间约为 0.871–
  0.879 MiB，没有明显增长，但该指标
  不足以评估完整内存占用。

## H1/H2/H3 回答

| 假设 | 证据 | 结论 |
|---|---|---|
| H1：增大 k 改善回归性能 | RMSE 从 k=1 的 0.5163 降至 k=8 的 0.5040，改善 0.0123（2.38%） | 有支持，但幅度有限 |
| H2：收益随 k 递减 | k=1→4 改善 0.0070，k=4→8 改善 0.0053，k=8→16 变化 +0.0006 | 有支持，k=16 已无稳定收益 |
| H3：集成成本增长快于收益 | 训练时间 k=16/k=1 = 3.46×，推理时间 = 4.97×，参数量 = 1.13× | 有支持 |

- **H1**：有支持但幅度有限。k=1→8 的 RMSE 改善
  0.0123（2.38%），
  不如 HistGradientBoosting 与最佳 TabM 的差距大。
- **H2**：有支持。k=8→16 的 RMSE 变化 +0.0006，
  落在种子波动范围内，说明收益已饱和。
- **H3**：有支持。k=16 相对 k=1 训练时间 3.46 倍、
  推理时间 4.97 倍，而 RMSE 仅改善
  2.26%。若追求性价比，k=4 或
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

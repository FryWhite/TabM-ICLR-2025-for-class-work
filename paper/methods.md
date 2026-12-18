# 方法

## 研究问题与假设

本项目研究参数高效集成在表格数据上的收益与成本：在不复制完整 MLP 的前提下，
增加 TabM 的集成成员数 `k` 是否能改善预测，以及训练/推理开销如何随 `k` 变化。
三个可检验假设如下：

- **H1**：在共享参数架构下，增大成员数 `k` 能改善回归性能。
- **H2**：随着 `k` 增大，性能收益递减。
- **H3**：训练/推理成本随 `k` 增长快于性能收益，存在实际可接受的 `k` 区间。

H1/H2 在 California Housing 上回答，H3 同时使用指标和资源记录回答；Covertype
结果待交付后再补充分类侧结论。

## TabM 的参数高效集成

实验使用作者发布的 TabM Python 包 0.0.3，通过
`TabM.make(n_num_features=..., cat_cardinalities=None, d_out=..., k=...)`
调用，未修改上游代码。本项目不传入 `arch_type`，因此使用该版本的默认
`arch_type="tabm"`：3 个 MLP block、隐藏宽度 512、ReLU、dropout 0.1，
`k` 由实验配置显式指定。

TabM 在一个模型内并行维护 `k` 个成员。成员共享输入表示和 backbone 权重，
通过 BatchEnsemble 风格的成员级缩放参数区分，并由
`LinearEnsemble` 产生每个成员的输出。对一个批次的特征 `X`，成员输出为

```text
H = f_theta(X) ∈ R^{B × k × d_out}
```

其中 `B` 是批大小，`d_out` 是分类类别数或回归输出维度（回归为 1）。
训练时 `k` 个成员接收同一批次和同一标签，但各自产生输出；分类损失为

```text
L_cls = (1 / (B k)) Σ_b Σ_i CE(H[b, i, :], y[b])
```

回归损失为

```text
L_reg = (1 / (B k)) Σ_b Σ_i (H[b, i, 1] - y[b])^2
```

预测时先聚合成员，再计算测试指标。分类对每个成员的 logits 做 softmax，
再在成员维度平均：

```text
p̄[b, c] = (1 / k) Σ_i softmax(H[b, i, :])[c]
```

回归直接平均成员预测：

```text
ŷ[b] = (1 / k) Σ_i H[b, i, 1]
```

`k=1` 是本实验的控制组：它仍使用 TabM 的共享参数结构，但只有一个成员，
因此可与 `k=4/8/16` 比较“增加成员”的边际效果。

## 基线

- **Dummy**：分类使用先验类别分布，回归使用训练集目标均值；只运行一次，
  作为“无特征学习”的下界。
- **HistGradientBoosting**：scikit-learn 的直方图梯度提升树，使用默认参数，
  `random_state` 与训练种子一致；作为强表格基线。
- **MLP**：项目内 `CourseMLP`，结构为 `Linear(n_features, 128) → ReLU →
  Dropout(0.1) → Linear(128, d_out)`，输出增加一个长度为 1 的成员维，
  因而与 TabM 共用成员聚合和评估接口。该 MLP 只有一个成员，不是集成。

因此，“MLP vs TabM k=1”比较的是两种不同实现，“TabM k=1 vs k>1”才直接
对应成员数的变化。论文解释结果时会区分这两类比较。

## 评估与效率指标

- 分类：ROC-AUC、macro-F1、log loss。二分类使用正类概率计算 ROC-AUC；
  多分类使用 one-vs-rest、macro 平均。
- 回归：RMSE、MAE、R²。
- 效率：训练墙钟时间、推理墙钟时间、`model.parameters()` 参数量、
  `tracemalloc` 统计的 Python 峰值内存。
- 每个主表单元格为五个训练种子（42、52、62、72、82）的均值，同时报告
  标准差；常数基线只运行种子 42。

时间与内存只用于同一环境内的量级比较。`peak_python_memory_bytes` 仅覆盖
Python 分配器追踪的内存，不等同于进程 RSS 或 GPU 显存；训练时间也会受
早停轮数、CPU 负载和解释器开销影响。

## 可复现性与边界

- 数据划分种子固定为 42，训练种子只控制模型初始化、批顺序等训练随机性。
- 预处理只在训练集拟合，验证集用于早停，测试集只用于最终评估。
- 每次运行保存配置快照、`split_identifier`、`git_commit`、指标和资源记录；
  汇总表由脚本从 `results/runs/` 重新生成。
- 本项目是课程复现，不做生产部署，也不把模型排名解释为公平性或因果结论。
- 由于正式结果记录缺少 `predictions.npz`，成员裁剪和残差分析暂不填写数值，
  详见 `paper/efficiency-limitations.md`。

## 参考文献

- TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling,
  ICLR 2025, arXiv:2410.24210.
- BatchEnsemble: An Alternative Approach to Efficient Ensemble and Lifelong
  Learning, ICLR 2020.

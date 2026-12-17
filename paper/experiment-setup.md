# 实验设置（草稿占位）

- 数据集：Adult、Covertype、California Housing；固定划分种子 42，训练/验证/测试占 60%/20%/20%，分类分层抽样，预处理只在训练集拟合。
- 模型：Dummy、HistGradientBoosting、MLP、TabM；TabM 成员数 `k=1,4,8,16`。
- 随机种子：42、52、62、72、82；每个主表数值为五个训练种子结果的均值。
- 训练：AdamW，学习率 0.002，批大小 256，最多 50 轮，验证损失或 RMSE 连续 8 轮无改善早停。
- 指标：分类 ROC-AUC、macro-F1、log loss；回归 RMSE、MAE、R²；同时记录训练/推理时间、参数量与 Python 峰值内存。
- 当前结果状态：Adult 与 California Housing 各 31 组已完成，Covertype 31 组待 A 交付；详细字段与划分风险见 `docs/experiments.md`。

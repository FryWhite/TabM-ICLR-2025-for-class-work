# 双人协作与 GPU 排期

队员 A 负责数据、Adult、Covertype、分类指标和分类错误分析。队员 B 负责统一训练器、California Housing、结果汇总、效率测量和 CI。双方都必须独立运行一次 MLP 与一次 `TabM(k=4)`。

开发分支使用 `feature/data-pipeline`、`feature/classification-experiments`、`feature/model-training`、`feature/regression-experiments`、`feature/result-reporting` 和 `docs/paper`。禁止直接在 `main` 上开发。A 审查 B 的模型 PR，B 审查 A 的数据 PR。

GPU 顺序：先用 CPU 完成冒烟和基线，再由 A 按 `k=1,4,8,16` 完成 Covertype；B 的 California Housing 默认使用 CPU。每次占用前登记姓名、数据集、配置、开始时间和预计结束时间。密码只用于登录，禁止进入仓库和日志。

交叉验收时，A 检查回归指标和残差解释；B 检查成员概率平均方式与分类指标。两人各自重跑对方的一项小样本实验，最终贡献按 Git、配置、日志、图表和文字证据填写。

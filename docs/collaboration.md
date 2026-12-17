# 双人协作与 GPU 排期

队员 A 负责数据、Adult、Covertype、分类指标和分类错误分析。队员 B 负责统一训练器、California Housing、结果汇总、效率测量和 CI。双方都必须独立运行一次 MLP 与一次 `TabM(k=4)`。

开发分支使用 `feature/data-pipeline`、`feature/classification-experiments`、`feature/model-training`、`feature/regression-experiments`、`feature/result-reporting` 和 `docs/paper`。禁止直接在 `main` 上开发。A 审查 B 的模型 PR，B 审查 A 的数据 PR。

GPU 顺序：先用 CPU 完成冒烟和基线，再由 A 按 `k=1,4,8,16` 完成 Covertype；B 的 California Housing 默认使用 CPU。每次占用前登记姓名、数据集、配置、开始时间和预计结束时间。密码只用于登录，禁止进入仓库和日志。

交叉验收时，A 检查回归指标和残差解释；B 检查成员概率平均方式与分类指标。两人各自重跑对方的一项小样本实验，最终贡献按 Git、配置、日志、图表和文字证据填写。

## 当前阶段与数据路径

- 当前分支：`feature/b-p1-p2-docs-scripts`；P1 只新增配置、文档、汇总/环境脚本、测试和论文骨架，不修改 `src/tabm_course/`。
- 数据缓存统一使用环境变量 `TABM_DATA_HOME`，默认相对路径 `./data/cache`；`configs/` 配置同样使用 `./data/cache` 与 `./results/` 相对路径。
- `src/tabm_course/datasets.py` 仍保留旧默认值 `D:/DeepLearningTools/datasets`，按红线本次不修改源码；运行前必须显式设置 `TABM_DATA_HOME=./data/cache`。
- `scripts/Start-TaskEnvironment.ps1` 已移除对不存在的 `scripts\Install-Miniconda.ps1` 的引用，并改用项目内相对目录 `.tools/Miniconda3`（可用 `DL_TOOLS_HOME` 覆盖）。
- `scripts/housing_batch.py` 的缓存目录已改为相对路径 `./data/cache/statlib`。
- Covertype 正式结果尚缺 31 组；`handoff.py report` 在三个数据集 93 组齐全前失败属于预期，不修改 `handoff.py`。

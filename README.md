# TabM 表格深度学习课程复现

我们研究增加共享参数的集成成员数能带来多少预测收益，以及需要多少训练时间。采用 [ICLR 2025 论文](https://arxiv.org/abs/2410.24210) 作者的 [TabM](https://github.com/yandex-research/tabm) Python 包（实验版本 0.0.3，Apache-2.0），通过 TabM.make 调用，未修改上游代码。本仓库的 MIT 许可适用于自编代码。

团队通过开发分支和 Pull Request 交叉审查。当前阶段为 Adult 与 California Housing 实验，Covertype 待完成。

## 阶段结果

| 数据集 | 测试指标 | 树模型 | MLP | TabM k=1 | k=4 | k=8 | k=16 |
|---|---|---:|---:|---:|---:|---:|---:|
| [Adult](results/adult-summary/verified.csv) | ROC-AUC ↑ | 0.9284 | 0.9121 | 0.9121 | 0.9127 | 0.9135 | 0.9146 |
| [California Housing](results/housing-summary/verified.csv) | RMSE ↓ | 0.4694 | 0.5758 | 0.5163 | 0.5093 | 0.5040 | 0.5046 |

每行按 42、52、62、72、82 五个训练种子求均值。另有常数基线各一次。固定划分种子 42，训练、验证、测试占 60%、20%、20%，分类分层抽样。预处理仅拟合训练集。神经网络使用 AdamW、学习率 0.002、批大小 256、最多 50 轮，验证损失或 RMSE 连续 8 轮无改善即停止。分类平均成员概率，回归平均预测值。

两项实验均使用 i7-12700H CPU。房价任务从 8 到 16 个成员，平均训练时间由 140 秒升至 243 秒，RMSE 基本持平。详见 [房价统计](results/housing-summary/housing.csv)、[残差图](results/housing-summary/residuals.png)、[分类统计](results/adult-summary/summary.csv) 和 [混淆矩阵](results/adult-summary/tabm-16.png)。图示种子为 42。

## 运行和检查

使用 Python 3.11。在 Linux 或 GitHub Actions 的独立环境中执行以下命令。

```bash
python -m pip install -e ".[dev]" "tabm==0.0.3"
python -m tabm_course.cli smoke
ruff check .
ruff format --check .
python -m pytest -q
```

smoke 使用合成数据，在 outputs/smoke 保存 JSON。Windows 本地安装 D 盘 Miniconda 后，在项目根目录使用临时环境运行 Adult 练习。

```powershell
$env:PYTHONPATH=(Resolve-Path src).Path
.\scripts\Start-TaskEnvironment.ps1 -TaskName adult-demo -Command 'python -m tabm_course.handoff adult-demo'
```

将上面的 Command 内容替换为下表命令即可执行对应任务。练习和正式结果分别在 outputs/practice 和 outputs/formal。首次下载需联网。

| 任务 | 命令 |
|---|---|
| Adult 正式训练及核验 | `python scripts/adult_summary.py --train` |
| 房价练习 | `python scripts/housing_batch.py --demo` |
| 房价正式训练及核验 | `python scripts/housing_batch.py` |
| Covertype GPU 试跑及正式训练 | Linux CUDA 环境下先执行 `python -m tabm_course.handoff gpu-demo`，通过后执行 `python -m tabm_course.handoff gpu` |
| 从已发布记录生成表格和曲线 | `python -m tabm_course.cli aggregate --results results/runs --output outputs/review` |

[62 组记录](results/runs)保留原始配置和指标。git_commit 指向建仓前本地工作区的基准提交，当时存在未提交文件。complete.json 的 source 为当次源码摘要，公开版经过格式整理。peak_python_memory_bytes 只统计 Python 分配器跟踪的内存。详见[数据说明](data/README.md)和[分工](docs/collaboration.md)。

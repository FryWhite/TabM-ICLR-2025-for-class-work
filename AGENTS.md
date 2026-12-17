# 项目红线（必须遵守）

1. 严禁修改 `src/tabm_course/` 下任何 `.py` 文件（训练、划分、评估、handoff 均冻结）。所有新增分析、绘图、后处理、测试辅助代码只能放 `scripts/`、`tests/`、`configs/`、`docs/`、`paper/`。
2. 严禁 `git add .` 或提交 `outputs/`、`.venv/`、`__pycache__/`、根目录 PDF/Word/截图、任何数据集缓存。只允许显式 `git add` 你新增/修改的文本文件。
3. 严禁现在打冻结 commit 或 push main。冻结 commit `feat: freeze training source for covertype formal run` 必须等 A 的 PR 合并进 main 后再执行。
4. 不运行 `python -m tabm_course.handoff report` 去改 handoff.py；现在缺 Covertype 31 组，且路径约定未对齐，失败是预期。
5. 所有脚本必须可复现、无绝对路径、支持 `--help`，输出写到 `results/` 或明确参数指定目录。
6. 每次改完必须运行：`ruff check .`、`ruff format --check .`、`python -m pytest -q`、`python -m tabm_course.cli smoke`。
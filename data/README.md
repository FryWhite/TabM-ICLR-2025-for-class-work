# 数据说明

| 数据集 | 来源 | 任务 | 负责人 |
|---|---|---|---|
| Adult | UCI Adult（合并 adult.data 与 adult.test 后按课程方案重新划分） | 二分类 | A |
| Covertype | scikit-learn Forest Covertypes | 七分类 | A |
| California Housing | [StatLib houses.zip](https://lib.stat.cmu.edu/datasets/houses.zip)，20640 行，按 scikit-learn 转换为 8 个特征，房价单位为十万美元 | 回归 | B |

程序首次运行时下载数据到环境变量 `TABM_DATA_HOME` 指定的目录，默认相对路径 `./data/cache`。旧版 `src/tabm_course/datasets.py` 中的 D 盘默认值需在运行时显式设置 `TABM_DATA_HOME=./data/cache` 覆盖；按项目红线本次不修改源码。原始数据、处理后数据和划分缓存不得提交到普通 Git 历史。

每次实验使用随机种子固定的 60% 训练、20% 验证、20% 测试划分。分类任务采用分层划分。缺失值填补、标准化和独热编码只在训练集上 `fit`，验证集与测试集只执行 `transform`。

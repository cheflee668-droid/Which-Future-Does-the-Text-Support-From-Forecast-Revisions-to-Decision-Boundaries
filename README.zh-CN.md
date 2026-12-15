# SWiFT 中文快速开始

[English](README.md) · [完整复现说明](docs/REPRODUCIBILITY.md) · [数据字典](data/README.md) · [论文数值核查](results/README.md)

两条通知分别批准不同的需求方案。预期总需求相差 156.7 件，两次最优订货量却都是 1,600 件。这个例子说明，读懂通知、改变预测和改变订货决策是三个可以分别检验的问题。

本仓库对应论文 *Evaluating Language Understanding Through Forecasts and Decisions*。方法名 SWiFT 的全称是 Scenario Weighting in Forecasting with Text。SWiFT (Qwen3.5-9B) 表示采用 Qwen3.5-9B 作为冻结读者。Python 包名和命令保留 decisionjev。核心实现位于 [src/decisionjev](src/decisionjev/)，复现实验使用 [scripts](scripts/) 和 [results](results/) 下的入口。

## 在本地运行

建议使用 Python 3.11 或 3.12。在仓库根目录打开终端，使用独立的 Python 环境执行以下命令。离线复算只依赖 NumPy，重新拟合新增的订货策略还需要 SciPy，安装后无需联网、模型权重或 API 密钥。

~~~bash
python -m pip install -e ".[test]"
python -m decisionjev verify
python examples/first_pair.py
python -m pytest -q
~~~

`verify` 检查 112 份归档文件。示例会打印两条原始通知、Qwen3.5-9B 选中的方案，以及两次建议订货量。

## 复现实验

~~~bash
python -m decisionjev replay --output reports/replay.json
python -m decisionjev regenerate
python -m decisionjev refit --model both --output reports/refit.json
python scripts/export_orders.py --model 9B --output reports/orders.csv
python results/check.py
~~~

| 想看什么 | 运行入口 | 预期结果 |
| --- | --- | --- |
| WIT 的预测修正和交换分析 | `replay` | Economy 上 Qwen3.5-9B 将 MSE 从 2.275 降到 1.332，降幅 41.46% |
| 合成数据能否按原始种子生成 | `regenerate` | 训练 480 对、验证 96 对、测试 320 对、改写 320 对、Dispatch 128 对 |
| 重新训练线性层 | `refit` | 从冻结特征重拟合分类头和决策边界头，检查各测试集上的预测 |
| 每条通知的订货结果 | `export_orders.py` | 640 行 CSV，包含权重、获批方案、订货量、实际成本和后悔值 |
| 论文数值、消融和置信区间 | `results/check.py` | 逐项比对归档统计量与论文片段，并打印通过的检查 |

`--model 2B` 和 `--model 9B` 分别表示 Qwen3.5-2B 和 Qwen3.5-9B。模块命令省略 `--output` 会直接打印 JSON。脚本不会覆盖已有文件，重复运行时请指定新的输出文件名。

## Full、Half 和三站天气实验

`replay`、`refit` 和 `export_orders.py` 默认使用 Full，即模拟器给出的事件概率 `p`。加上 `--rule half` 可复现将概率降至 `p/2` 的敏感性分析。两种设置使用同一批通知和真实需求。

~~~bash
python -m decisionjev replay --rule half
python -m decisionjev refit --model 9B --rule half
python results/full/report.py
python results/full/ablation.py
python results/bridge/score_visibility.py
python results/bridge/inventory.py
python results/bridge/wit.py
~~~

[库存实验](results/full/)覆盖两种读取器、两个数值预测模型、改写和 Dispatch 迁移。[天气实验](results/bridge/)使用得梅因最早的 20 个日期确定修正幅度，随后分别评估得梅因 40 天、滑铁卢 35 天、梅森城 37 天。三个站点存在日期重合。相对纯数值基线，未在提示中标明基线的 SWiFT 在留出站点梅森城将 MSE 从 19.81 降至 14.01，将模拟规划后悔值从 11.09 降至 6.72。直接提取公告温度区间的规则在该站点表现更好。

## 答案不变时，决策会变吗？

~~~bash
python results/bridge/language_score.py
python results/bridge/contrast.py
python results/bridge/language_table.py
~~~

在 40 个日期、112 个站点案例中，每个案例都包含预测起点前发布的两版真实公报。交换显示顺序后，24 个案例至少有一个随机种子的规划决策发生变化。其中 12 个案例的两个首选温度均未改变。另有 6 个案例的首选答案变化，三个种子的决策均不变。[实验说明](results/bridge/README.md)给出了原文核对、增强规则、删除温度描述和逐日配对检验的方法。这些探索性对照复用了原来的评测日期。

每对库存通知的方案记录和词频相同。只使用这些特征，等权策略能达到共同订单的最低期望成本。使用 Chronos-Bolt 时，9B 读取器根据授权关系选择方案，使原始通知上的期望超额成本从 1.794 降至 0.237。基于实际模拟需求的后悔值另行计算。

## 订货策略和时间评估

~~~bash
python results/policy/score.py
python results/temporal/dates_table.py
python results/temporal/table.py
~~~

[订货策略](results/policy/)使用 480 对通知训练、96 对通知选择参数，另用 2,048 对新生成的通知测试。要从实际需求重新拟合策略，可执行以下命令。原有 refit 命令继续使用方案标签训练分类头。

~~~bash
python -m pip install -e ".[policy]"
python results/policy/orders.py
~~~

| 新通知上的平均遗憾，越低越好 | 概率减半 | 完整概率 | 均匀加权训练 | 成本加权训练 |
| --- | ---: | ---: | ---: | ---: |
| SWiFT (Qwen3.5-2B) | 5.309 | 3.431 | 3.532 | 3.659 |
| SWiFT (Qwen3.5-9B) | 5.006 | 2.980 | 3.113 | 3.381 |

两种学习策略都使用完整事件概率。新测试中，直接按完整概率决策的平均遗憾最低。[配对检验](results/policy/results.json)包含六组预先指定的比较。

[时间评估](results/temporal/)涵盖按日期分组的 40 个误差值、Qwen2.5-7B-Instruct 对照和 60 个预报前已发布公告的天气窗口。WIT 报告的原始发布时间仍无法核实。表中带剑号的结果包含读者模型发布前的事件，仅供回溯比较。

## 如何理解结果

库存测试集的 320 对通知里，Qwen3.5-9B 在 292 对中把两条通知都判对了，在 Full 下，131 对可能改变最优订单，实际有 102 对改变了订货量。Half 下这两个数字分别是 64 和 49。用 `reports/orders.csv` 可以逐对检查这种差异。

离线模式用已保存的模型输出和逐窗口统计量重算 WIT 的 MSE，MAE 明确标为 `archived_mae`。要从真实观测值重算两项误差并运行官方指标，请按[复现指南](docs/REPRODUCIBILITY.md)获取固定版本的 WhatIfTSF。指南也给出了用本地 GPU 权重重新提取分数、特征和预测路径的命令。

仓库包含主要实验、订货策略和时间评估，以及论文表格和图的核查代码。其他对照方法和硬件计时使用归档统计量。完整模型权重、原始 WIT 文本、服务器配置和历史开发目录均未打包。

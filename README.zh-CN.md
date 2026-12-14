# DecisionJev 中文快速开始

[English](README.md) · [完整复现说明](docs/REPRODUCIBILITY.md) · [数据字典](data/README.md) · [论文数值核查](results/README.md)

两条通知分别批准不同的需求方案。预期总需求相差 156.7 件，两次最优订货量却都是 1,600 件。这个例子说明，读懂通知、改变预测和改变订货决策是三个可以分别检验的问题。

本仓库对应论文 *Which Future Does the Text Support? From Forecast Revisions to Decision Boundaries*。核心实现位于 [src/decisionjev](src/decisionjev/)，复现实验使用 [scripts](scripts/) 和 [results](results/) 下的入口。

## 在本地运行

建议使用 Python 3.11 或 3.12。在仓库根目录打开终端，使用独立的 Python 环境执行以下命令。CPU 复现只依赖 NumPy，安装后无需联网、模型权重或 API 密钥。

~~~bash
python -m pip install -e ".[test]"
python -m decisionjev verify
python examples/first_pair.py
python -m pytest -q
~~~

`verify` 检查 18 份归档文件。示例会打印两条原始通知、Qwen3.5-9B 选中的方案，以及两次建议订货量。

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

## 如何理解结果

库存测试集的 320 对通知里，Qwen3.5-9B 在 292 对中把两条通知都判对了，但只有 49 对改变了订货量。即使直接在两个方案之间切换，也只有 64 对能改变最优订单。用 `reports/orders.csv` 可以逐对检查这种差异。

离线模式用已保存的模型输出和逐窗口统计量重算 WIT 的 MSE，MAE 明确标为 `archived_mae`。要从真实观测值重算两项误差并运行官方指标，请按[复现指南](docs/REPRODUCIBILITY.md)获取固定版本的 WhatIfTSF。指南也给出了用本地 GPU 权重重新提取分数、特征和预测路径的命令。

仓库包含两套主要实验、选定论文表格和图的核查代码。其他对照方法和硬件计时使用归档统计量。完整模型权重、原始 WIT 文本、服务器配置和历史开发目录均未打包。
